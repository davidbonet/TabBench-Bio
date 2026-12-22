"""Tuning specifications, split isolation and result compatibility."""

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tabbench_bio import cli
from tabbench_bio.config import load_config, resolve_nan_policy
from tabbench_bio.model_registry import model_entry
from tabbench_bio.result_store import _merge_cell_config
from tabbench_bio.sample_fallback import _assert_compatible_configs
from tabbench_bio.tuning import candidates, selection_split, tuning_fingerprint, tuning_specs

ROSTER = json.loads((Path(__file__).parents[1] / "configs/models/rf_tuned.json").read_text())
SPEC = tuning_specs(ROSTER)["RF-TUNED"]


@pytest.mark.parametrize(
    "policies,expected",
    [
        (None, "native"),
        ({"default": "zero"}, "zero"),
        ({"RF": "median", "default": "zero"}, "median"),
        ({"RF-TUNED": "mean", "RF": "median", "default": "zero"}, "mean"),
    ],
)
def test_variant_nan_policy_precedence(policies, expected):
    config = {"nan_policy": policies, "model_tuning": {"RF-TUNED": SPEC}}
    assert resolve_nan_policy(config, "RF-TUNED") == expected


def test_fallback_rejects_different_inherited_nan_policies():
    config = {"models": ["RF-TUNED"], "model_tuning": {"RF-TUNED": SPEC}}
    target = {**config, "nan_policy": {"RF": "median"}}
    source = {**config, "nan_policy": {"RF": "mean"}}
    with pytest.raises(AssertionError, match="non-sample config differs"):
        _assert_compatible_configs(target, source, "RF-TUNED")
    source["nan_policy"]["RF-TUNED"] = "median"
    _assert_compatible_configs(target, source, "RF-TUNED")


@pytest.mark.parametrize(
    "parent,counts",
    [
        ("RF", {"classification": 8, "regression": 9}),
        ("XT", {"classification": 13, "regression": 13}),
        ("XGB", {"classification": 21, "regression": 21}),
        ("LR", {"classification": 7, "regression": 7}),
        ("ILTM", {"classification": 26, "regression": 26}),
    ],
)
def test_shipped_grids_load_for_both_tasks(tmp_path, debug_config, parent, counts):
    roster = Path(__file__).parents[1] / f"configs/models/{parent.lower()}_tuned.json"
    key = f"{parent}-TUNED"
    spec = tuning_specs(json.loads(roster.read_text()))[key]
    config = {k: v for k, v in debug_config.items() if not k.startswith("dataset_names")}
    config.update(datasets_classification=[], datasets_regression=[], models=str(roster))
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    loaded = load_config(path)
    assert loaded["models"] == [key]
    assert loaded["model_tuning"] == {key: spec}
    for task in ("classification", "regression"):
        grid = candidates(spec, task)
        assert {} not in grid and len(grid) == counts[task]


def test_every_shipped_grid_places_untuned_default_first():
    expected = {
        "iltm_tuned.json": {
            "classification": {"checkpoint": "xgbrconcat"},
            "regression": {"checkpoint": "xgbrconcat"},
        },
        "lr_tuned.json": {
            "classification": {"C": 1.0},
            "regression": {"alpha": 1.0},
        },
        "rf_tuned.json": {
            "classification": {"max_features": "sqrt", "min_samples_leaf": 1},
            "regression": {"max_features": 1.0, "min_samples_leaf": 1},
        },
        "xt_tuned.json": {
            "classification": {"bootstrap": False},
            "regression": {"bootstrap": False},
        },
        "xgb_tuned.json": {
            "classification": {"learning_rate": 0.3, "max_depth": 6, "n_estimators": 100},
            "regression": {"learning_rate": 0.3, "max_depth": 6, "n_estimators": 100},
        },
        "mlp_tuned.json": {
            "classification": {
                "dropout_prob": 0.1,
                "hidden_size": 128,
                "learning_rate": 0.001,
                "num_layers": 3,
            },
            "regression": {
                "dropout_prob": 0.1,
                "hidden_size": 128,
                "learning_rate": 0.001,
                "num_layers": 3,
            },
        },
    }
    models_dir = Path(__file__).parents[1] / "configs/models"
    shipped = sorted(p.name for p in models_dir.glob("*_tuned.json"))
    assert shipped == sorted(expected)
    for filename, task_defaults in expected.items():
        roster = json.loads((models_dir / filename).read_text(encoding="utf-8"))
        _, spec = next(iter(tuning_specs(roster).items()))
        for task, default_candidate in task_defaults.items():
            assert candidates(spec, task)[0] == default_candidate


def test_grid_omits_default_and_has_stable_candidates():
    grid = candidates(SPEC, "classification")
    assert {} not in grid and len(grid) == 8
    reg_grid = candidates(SPEC, "regression")
    assert {} not in reg_grid and len(reg_grid) == 9
    assert reg_grid[0] == {"max_features": 1.0, "min_samples_leaf": 1}
    assert reg_grid[1:] == grid
    task_spec = {
        **SPEC,
        "grid": {
            "classification": [{}, {"max_depth": [2]}],
            "regression": [{}, {"max_depth": [4]}],
        },
    }
    assert candidates(task_spec, "regression")[1] == {"max_depth": 4}
    assert tuning_fingerprint(SPEC) != tuning_fingerprint(task_spec)


def test_mlp_grid_uses_registered_parent_and_supported_architecture_parameters():
    roster = json.loads((Path(__file__).parents[1] / "configs/models/mlp_tuned.json").read_text())
    spec = tuning_specs(roster)["NN_TORCH-TUNED"]
    assert spec["base_model"] == "NN_TORCH"
    assert model_entry(roster[0])["device"] == "gpu"
    for task in ("classification", "regression"):
        grid = candidates(spec, task)
        assert {} not in grid and len(grid) == 17
        assert grid[0] == {
            "num_layers": 3,
            "hidden_size": 128,
            "learning_rate": 0.001,
            "dropout_prob": 0.1,
        }
        assert {c["num_layers"] for c in grid} == {2, 3, 4}
        assert {c["hidden_size"] for c in grid} == {64, 128}
        assert {c["learning_rate"] for c in grid} == {0.0003, 0.001}
        assert {c["dropout_prob"] for c in grid} == {0.0, 0.1, 0.2}


@pytest.mark.parametrize("grid", [[], [{}, {}], [{"max_depth": []}], [{"ag_args": [{}]}]])
def test_invalid_grids_are_rejected(grid):
    entry = copy.deepcopy(ROSTER[0])
    entry["tuning"]["grid"] = grid
    with pytest.raises((AssertionError, ValueError)):
        tuning_specs([entry])


def test_grouped_holdout_is_deterministic_and_disjoint():
    frame = pd.DataFrame({"x": np.arange(80), "target": [0, 1] * 40}, index=range(100, 180))
    groups = pd.Series(np.repeat(np.arange(20), 4), index=frame.index)
    train, valid = selection_split(frame, groups, SPEC, True)
    assert set(groups.iloc[train]).isdisjoint(groups.iloc[valid])
    assert set(train) | set(valid) == set(range(80))
    again = selection_split(frame, groups, SPEC, True)
    np.testing.assert_array_equal(valid, again[1])


def test_missing_class_in_group_holdout_fails():
    frame = pd.DataFrame({"target": [0] * 10 + [1] * 10})
    groups = frame["target"].copy()
    with pytest.raises(AssertionError, match="every class"):
        selection_split(frame, groups, SPEC, True)


def test_loading_roster_keeps_resolved_tuning(tmp_path, debug_config):
    config = {k: v for k, v in debug_config.items() if not k.startswith("dataset_names")}
    config.update(datasets_classification=[], datasets_regression=[], models="models.json")
    (tmp_path / "models.json").write_text(json.dumps(ROSTER))
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    loaded = load_config(path)
    assert loaded["models"] == ["RF-TUNED"]
    assert loaded["model_tuning"] == {"RF-TUNED": SPEC}


def test_merge_tuned_with_default_but_reject_changed_protocol():
    base = {"models": ["RF"], "model_limits": {}, "model_overrides": {}}
    tuned = {**base, "models": ["RF-TUNED"], "model_tuning": {"RF-TUNED": SPEC}}
    merged = _merge_cell_config(base, tuned, "reference")
    assert merged["models"] == ["RF", "RF-TUNED"]
    assert merged["model_tuning"] == tuned["model_tuning"]
    changed = copy.deepcopy(tuned)
    changed["model_tuning"]["RF-TUNED"]["seed"] += 1
    with pytest.raises(AssertionError, match="model_tuning"):
        _merge_cell_config(tuned, changed, "reference")


def test_cli_accepts_tuning_roster(monkeypatch):
    captured = []
    monkeypatch.setattr(cli, "run_model", captured.append)
    monkeypatch.setattr("sys.argv", ["tabbench-bio", "RF-TUNED", "--model-config", "grid.json"])
    cli.main()
    assert captured[0].model_config == "grid.json"
