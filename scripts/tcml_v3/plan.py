"""Plan a clean-slate TabBench-Bio v3.0 sweep for TCML SLURM execution."""

from __future__ import annotations

import argparse
import ast
import json
import math
import sys
from pathlib import Path

EXPECTED_TIME_LIMIT_S = 3600
EXPECTED_CELL_COUNT = 28
DEFAULT_GRID = "grid_sweep_all.json"
# Capped full-sample cell that includes every enabled dataset (unlike cap_full, which
# excludes gp-maize-FT and gp-switchgrass-HT by explicit width-budget policy).
FREEZE_REFERENCE_CELL = "cap_25000"


def _repo_root(explicit: str | None) -> Path:
    if explicit is not None:
        return Path(explicit).resolve()
    return Path(__file__).resolve().parents[2]


def _cell_name(cap: int | None, n_train: int | None) -> str:
    name = f"cap_{'full' if cap is None else cap}"
    return name if n_train is None else f"{name}_n{n_train}"


def _load_roster_entries(repo_root: Path, grid: dict) -> list[dict]:
    models_dir = repo_root / "configs"
    base_spec = grid["models"]
    assert isinstance(base_spec, str), "The grid must reference a models JSON file"
    base_entries = json.loads((models_dir / base_spec).read_text(encoding="utf-8"))
    assert isinstance(base_entries, list) and base_entries

    tuned_entries: list[dict] = []
    for path in sorted((models_dir / "models").glob("*_tuned.json")):
        items = json.loads(path.read_text(encoding="utf-8"))
        assert isinstance(items, list) and items, f"Empty tuned roster: {path}"
        tuned_entries.extend(items)

    entries = [*base_entries, *tuned_entries]
    keys = [entry["key"] for entry in entries]
    assert len(keys) == len(set(keys)), f"Duplicate model keys in v3 roster: {keys}"
    return entries


def _job_shards(
    model_key: str, n_train: int | None, grid: dict
) -> list[tuple[int | None, int, int]]:
    """Return ``(seed_index, num_shards, shard_index)`` slices that fit inside 24h SLURM walls."""
    if model_key == "AUTOGLUON" or n_train is None or n_train >= 500:
        # The full registry uses four shards. Small explicit rosters fit in one.
        rosters = [grid["datasets"], grid["datasets_regression"]]
        shards = 4
        if all(isinstance(names, list) for names in rosters):
            shards = math.ceil(sum(map(len, rosters)) / 18)
            assert shards > 0, "Empty rerun roster"
        return [
            (seed_index, shards, shard_index)
            for seed_index in range(grid["cv_folds"])
            for shard_index in range(shards)
        ]
    return [(None, 1, 0)]


def _registry_devices_stdlib(repo_root: Path) -> dict[str, str]:
    """Read each model's default device from ``model_registry.py`` using stdlib AST only."""
    registry_path = repo_root / "src/tabbench_bio/model_registry.py"
    tree = ast.parse(registry_path.read_text(encoding="utf-8"), filename=str(registry_path))
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_name = node.target.id
            value = node.value
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            target_name = node.targets[0].id
            value = node.value
        else:
            continue
        if target_name != "EXECUTION_REGISTRY":
            continue
        assert isinstance(value, ast.Dict)
        devices: dict[str, str] = {}
        for k_node, v_node in zip(value.keys, value.values):
            assert isinstance(k_node, ast.Constant) and isinstance(k_node.value, str)
            assert isinstance(v_node, ast.Call)
            device = None
            for kw in v_node.keywords:
                if kw.arg == "device":
                    assert isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str)
                    device = kw.value.value
            assert device in ("cpu", "gpu"), (
                f"Missing device for {k_node.value} in EXECUTION_REGISTRY"
            )
            devices[k_node.value] = device
        return devices
    raise AssertionError(f"EXECUTION_REGISTRY not found in {registry_path}")


def _grid_path(repo_root: Path, grid_name: str) -> Path:
    assert Path(grid_name).name == grid_name and grid_name.endswith(".json"), (
        "Pass the grid filename under configs/ without a directory"
    )
    return repo_root / "configs" / grid_name


def _count_jobs_stdlib(repo_root: Path, grid_name: str = DEFAULT_GRID) -> tuple[int, int]:
    """Compute (cpu_count, gpu_count) using stdlib only so login-node submit.sh needs no venv."""
    grid = json.loads(_grid_path(repo_root, grid_name).read_text(encoding="utf-8"))
    assert grid["time_limit"] == EXPECTED_TIME_LIMIT_S, (
        f"Expected 1h ({EXPECTED_TIME_LIMIT_S}s) time_limit, got {grid['time_limit']}"
    )
    entries = _load_roster_entries(repo_root, grid)
    model_cells = grid["model_cells"] if "model_cells" in grid else {}
    registry_devices = _registry_devices_stdlib(repo_root)

    cpu_count = 0
    gpu_count = 0
    cell_specs = [
        (_cell_name(cap, n_train), n_train) for cap in grid["caps"] for n_train in grid["samples"]
    ]
    assert len(cell_specs) == EXPECTED_CELL_COUNT, (
        f"Expected {EXPECTED_CELL_COUNT} cells, got {len(cell_specs)}"
    )
    for cell, n_train in cell_specs:
        for entry in entries:
            key = entry["key"]
            if key == "DUMMY":
                continue
            if key in model_cells and cell not in model_cells[key]:
                continue
            base_key = entry["base_model"] if "base_model" in entry else key
            device = entry["device"] if "device" in entry else registry_devices[base_key]
            n_shards = len(_job_shards(key, n_train, grid))
            if device == "cpu":
                cpu_count += n_shards
            else:
                assert device == "gpu", f"{key}: invalid device {device!r}"
                gpu_count += n_shards
    return cpu_count, gpu_count


def _assert_clean_run_root(root: Path) -> None:
    """Refuse to plan over an existing v2.0 or partially populated run directory."""
    control_jobs = root / "control/jobs.json"
    results_dir = root / "results"
    assert not control_jobs.exists(), f"Refusing to overwrite existing job plan: {control_jobs}"
    assert not (results_dir / "results.sqlite").exists(), (
        f"Refusing to overwrite existing results.sqlite in {results_dir}"
    )
    assert not (results_dir / "split_manifest.json").exists(), (
        f"Refusing to overwrite existing split_manifest.json in {results_dir}"
    )
    writers_dir = results_dir / "writers"
    assert not (writers_dir.is_dir() and any(writers_dir.iterdir())), (
        f"Refusing to reuse existing writer bundles in {writers_dir}"
    )


def build_plan(
    *,
    run_root: Path,
    venv_root: Path | None = None,
    repo_root: Path | None = None,
    grid_name: str = DEFAULT_GRID,
) -> dict:
    """Write all 28 cell configs and ``control/jobs.json`` for a clean-slate v3.0 run."""
    # Delayed imports so --count-only works on a login node with stdlib Python only.
    from tabbench_bio.config import (
        cell_name,
        config_for_cell,
        load_config,
        model_limits,
        model_overrides,
        resolve_list,
    )
    from tabbench_bio.io_utils import atomic_write_json
    from tabbench_bio.model_registry import MODEL_REGISTRY, canonical_model_key, model_entry
    from tabbench_bio.tuning import tuning_specs

    repo = (repo_root or _repo_root(None)).resolve()
    root = run_root.resolve()
    _assert_clean_run_root(root)
    venvs = (venv_root or (root / ".venvs")).resolve()
    results_dir = root / "results"
    cache_dir = root / ".cache"
    control_dir = root / "control"
    results_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    control_dir.mkdir(parents=True, exist_ok=True)

    grid_path = _grid_path(repo, grid_name)
    grid = json.loads(grid_path.read_text(encoding="utf-8"))
    assert grid["time_limit"] == EXPECTED_TIME_LIMIT_S, (
        f"Expected 1h ({EXPECTED_TIME_LIMIT_S}s) time_limit, got {grid['time_limit']}"
    )
    cv_folds = int(grid["cv_folds"])

    raw_entries = _load_roster_entries(repo, grid)
    resolved_entries = [model_entry(entry) for entry in raw_entries]
    for entry in resolved_entries:
        base_key = canonical_model_key(
            entry["base_model"] if "base_model" in entry else entry["key"]
        )
        assert base_key in MODEL_REGISTRY, f"Unknown or retired model in roster: {entry['key']}"

    model_cells = grid["model_cells"] if "model_cells" in grid else {}
    datasets_clf = resolve_list(grid["datasets"], str(grid_path.parent))
    datasets_reg = resolve_list(grid["datasets_regression"], str(grid_path.parent))

    cells_plan: list[dict] = []
    cpu_jobs: list[dict] = []
    gpu_jobs: list[dict] = []
    env_models: dict[str, set[str]] = {}

    for cap in grid["caps"]:
        for n_train in grid["samples"]:
            cell = cell_name(cap, n_train)
            cell_entries = [
                entry
                for entry in resolved_entries
                if entry["key"] not in model_cells or cell in model_cells[entry["key"]]
            ]
            ordered_keys = list(dict.fromkeys(["DUMMY", *(entry["key"] for entry in cell_entries)]))
            cell_dir = results_dir / cell
            cell_dir.mkdir(parents=True, exist_ok=True)
            cfg_path = cell_dir / "config.json"
            cell_config = config_for_cell(
                cap,
                n_train,
                datasets=datasets_clf,
                datasets_regression=datasets_reg,
                models=ordered_keys,
                limits=model_limits(cell_entries),
                overrides=model_overrides(cell_entries),
                n_rep=1,
                cv_folds=cv_folds,
                time_limit=grid["time_limit"],
                out_dir=str(cell_dir),
                cache_dir=str(cache_dir),
                test_size=grid["test_size"],
                random_state=grid["random_state"],
                min_samples_per_class=grid["min_samples_per_class"],
                tuning=tuning_specs(cell_entries) or None,
            )
            atomic_write_json(cfg_path, cell_config)
            load_config(str(cfg_path))
            cells_plan.append({"cell": cell, "config_path": str(cfg_path)})
            n_cell_datasets = len(cell_config["datasets_classification"]) + len(
                cell_config["datasets_regression"]
            )

            for entry in cell_entries:
                key = entry["key"]
                base_key = canonical_model_key(
                    entry["base_model"] if "base_model" in entry else key
                )
                profile = entry["environment"]
                device = entry["device"]
                env_models.setdefault(profile, set()).add(base_key)
                if key == "DUMMY":
                    # DUMMY is pre-populated across all 28 cells in the prepare stage.
                    continue
                for seed_index, num_shards, shard_index in _job_shards(key, n_train, grid):
                    if key == "AUTOGLUON" or n_train is None or n_train >= 500:
                        folds_per_task = cv_folds if seed_index is None else 1
                        worst_case_splits = folds_per_task * math.ceil(n_cell_datasets / num_shards)
                        assert worst_case_splits <= 18, (
                            f"{cell}/{key} worst-case {worst_case_splits}h exceeds 24h wall margin"
                        )
                    job = {
                        "cell": cell,
                        "config_path": str(cfg_path),
                        "model": key,
                        "base_model": base_key,
                        "environment": profile,
                        "device": device,
                        "seed_index": seed_index,
                        "num_shards": num_shards,
                        "shard_index": shard_index,
                    }
                    if device == "cpu":
                        job["job_id"] = f"cpu-{len(cpu_jobs):04d}"
                        cpu_jobs.append(job)
                    else:
                        assert device == "gpu", f"{key}: invalid device {device!r}"
                        job["job_id"] = f"gpu-{len(gpu_jobs):04d}"
                        gpu_jobs.append(job)

    assert len(cells_plan) == EXPECTED_CELL_COUNT, (
        f"Expected {EXPECTED_CELL_COUNT} cells, generated {len(cells_plan)}"
    )
    assert any(cell["cell"] == FREEZE_REFERENCE_CELL for cell in cells_plan), (
        f"Missing freeze reference cell {FREEZE_REFERENCE_CELL}"
    )

    plan = {
        "schema_version": 3,
        "grid": grid_name,
        "repo_root": str(repo),
        "run_root": str(root),
        "venv_root": str(venvs),
        "results_dir": str(results_dir),
        "cache_dir": str(cache_dir),
        "freeze_cell": FREEZE_REFERENCE_CELL,
        "cv_folds": cv_folds,
        "time_limit": grid["time_limit"],
        "environments": {profile: sorted(models) for profile, models in sorted(env_models.items())},
        "cells": cells_plan,
        "cpu_jobs": cpu_jobs,
        "gpu_jobs": gpu_jobs,
    }
    atomic_write_json(control_dir / "jobs.json", plan)
    return plan


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build clean-slate TCML v3.0 job plan.")
    parser.add_argument("--repo-root", default=None, help="Repository checkout root.")
    parser.add_argument("--grid", default=DEFAULT_GRID, help="Grid filename under configs/.")
    parser.add_argument("--run-root", default=None, help="Fresh run root directory.")
    parser.add_argument(
        "--venv-root", default=None, help="Fresh venv root (default: <run-root>/.venvs)."
    )
    parser.add_argument(
        "--count-only",
        action="store_true",
        help="Print '<cpu_count> <gpu_count>' using stdlib only (no files written).",
    )
    args = parser.parse_args(argv)
    repo = _repo_root(args.repo_root)
    if args.count_only:
        cpu_count, gpu_count = _count_jobs_stdlib(repo, args.grid)
        print(f"{cpu_count} {gpu_count}")
        return
    assert args.run_root, "--run-root is required unless --count-only is passed"
    plan = build_plan(
        run_root=Path(args.run_root),
        venv_root=Path(args.venv_root) if args.venv_root else None,
        repo_root=repo,
        grid_name=args.grid,
    )
    print(
        f"Planned {len(plan['cells'])} cells, {len(plan['cpu_jobs'])} CPU jobs, "
        f"{len(plan['gpu_jobs'])} GPU jobs across {len(plan['environments'])} environments "
        f"in {plan['run_root']}"
    )


if __name__ == "__main__":
    main(sys.argv[1:])
