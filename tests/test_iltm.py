"""Exercise the native iLTM adapter without downloading weights."""

import importlib
import sys
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from tabbench_bio.dataset import TaskType
from tabbench_bio.model_registry import MODEL_REGISTRY
from tabbench_bio.models.estimator import EstimatorModel, estimator_factory
from tabbench_bio.predictions import compute_predictions
from tabbench_bio.time_budget import UnitTimeoutError, _time_budget


@pytest.fixture
def fits(monkeypatch):
    calls = []

    class FakeILTM:
        def __init__(self, **params):
            self.params = params

        def set_params(self, **params):
            self.params.update(params)

        def fit(self, X, y, *, eval_set, fit_max_time):
            assert X.index.equals(y.index)
            if eval_set is not None:
                X_val, y_val = eval_set
                assert X_val.index.equals(y_val.index)
                assert X.columns.equals(X_val.columns)
                assert X.index.intersection(X_val.index).empty
            self.classes_ = np.unique(y)
            self.columns = X.columns
            calls.append((self.params, X, y, eval_set, fit_max_time))
            if fit_max_time == 0:
                raise TimeoutError("iLTM fit time budget expired")

        def predict_proba(self, X):
            assert X.columns.equals(self.columns)
            return np.full((len(X), len(self.classes_)), 1.0 / len(self.classes_))

        def predict(self, X):
            assert X.columns.equals(self.columns)
            return np.full(len(X), 9.0)

    package = ModuleType("iltm")
    package.iLTMClassifier = package.iLTMRegressor = FakeILTM
    monkeypatch.setitem(sys.modules, "iltm", package)
    tfm = ModuleType("tabbench_bio.models._tfm")
    tfm.torch_device = lambda device, cpus, name: device
    monkeypatch.setitem(sys.modules, tfm.__name__, tfm)
    module_name = "tabbench_bio.models.iltm"
    monkeypatch.delitem(sys.modules, module_name, raising=False)
    adapter = importlib.import_module(module_name)
    monkeypatch.setattr(adapter, "version", lambda name: "0.1.8")
    yield calls
    sys.modules.pop(module_name, None)


def classifier(**kwargs):
    return EstimatorModel(
        estimator_factory("ILTM"), TaskType.Classification, num_cpus=2, random_state=5, **kwargs
    )


@pytest.mark.parametrize("n,k", [(20, 3), (20, 5), (50, 7), (50, 9), (50, 14), (100, 14)])
def test_small_multiclass_folds(fits, n, k):
    # Every failure shape in the v3.1.0 release. Include nonconsecutive row IDs
    # and taxonomic labels that XGBoost rejects.
    rows = np.arange(n)
    frame = pd.DataFrame(
        {"f0": rows, "[Eubacterium]": rows, "abundance<1": rows, "target": rows % k},
        index=3 * rows + 7,
    )
    model = classifier(time_limit=60)
    model.prepare()
    model.fit(frame)
    params, X, y, (X_val, y_val), remaining = fits[0]
    assert params == {"device": "cpu", "seed": 5, "n_jobs": 2, "checkpoint": "xgbrconcat"}
    assert 0 < remaining <= 60
    assert len(y_val) == k
    assert set(y) == set(y_val) == set(range(k))
    assert set(X.index) | set(X_val.index) == set(frame.index)
    assert list(X) == ["f0", "f1", "f2"]
    assert list(frame) == ["f0", "[Eubacterium]", "abundance<1", "target"]
    assert model.predict_proba(frame).index.equals(frame.index)


def test_regression_holdout_respects_groups(fits):
    frame = pd.DataFrame(
        {"x": np.arange(40), "target": np.arange(40) / 3}, index=np.arange(40) + 50
    )
    groups = pd.Series(np.repeat(np.arange(4), 10), index=frame.index)
    reg = EstimatorModel(
        estimator_factory("ILTM"), TaskType.Regression, num_cpus=4, random_state=13
    )
    reg.fit(frame, groups=groups)
    params, X, _, (X_val, _), remaining = fits[0]
    assert params["n_jobs"] == 4 and remaining is None
    assert set(groups.loc[X.index]).isdisjoint(groups.loc[X_val.index])
    assert reg.predict(frame).eq(9.0).all()


def test_rare_class_stays_in_training(fits):
    frame = pd.DataFrame({"x": range(20), "target": [0, 1] * 9 + [2, 1]})
    for groups in [None, pd.Series(np.arange(20) // 2)]:
        classifier().fit(frame, groups=groups)
        _, X, y, (X_val, y_val), _ = fits[-1]
        assert set(y) == {0, 1, 2} and set(y_val) == {0, 1}
        assert 18 in X.index
        if groups is not None:
            assert set(groups.loc[X.index]).isdisjoint(groups.loc[X_val.index])


def test_training_only_study_still_provides_labels_for_training(fits):
    # Three studies from the NAFLD dataset.
    # F4 forces GSE174478 into training. That study also supplies F1 and F3.
    groups = pd.Series(["GSE162694"] * 2 + ["GSE174478"] * 4 + ["GSE240729"] * 7)
    frame = pd.DataFrame({"x": range(13), "target": [0, 2, 1, 1, 3, 4, 0, 1, 2, 2, 2, 2, 3]})
    model = classifier()
    model.fit(frame, groups=groups)
    _, X, y, (X_val, y_val), _ = fits[0]
    assert set(groups.loc[X.index]) == {"GSE162694", "GSE174478"}
    assert set(groups.loc[X_val.index]) == {"GSE240729"}
    assert set(y) == {0, 1, 2, 3, 4}
    assert set(y_val) == {0, 1, 2, 3}
    assert model.get_fit_stats()["iltm_validation_rows"] == 7


def test_single_eligible_group_can_be_the_holdout(fits):
    frame = pd.DataFrame({"x": range(5), "target": [0, 1, 2, 0, 1]})
    classifier().fit(frame, groups=pd.Series(["A", "A", "A", "B", "B"]))
    _, X, _, (X_val, _), _ = fits[0]
    assert list(X.index) == [0, 1, 2]
    assert list(X_val.index) == [3, 4]


def test_no_random_split_when_a_holdout_is_impossible(fits):
    frame = pd.DataFrame({"x": range(8), "target": [0, 1] * 4})
    model = classifier()
    model.fit(frame, groups=pd.Series([0] * 8))
    params, X, _, eval_set, _ = fits[0]
    assert eval_set is None and len(X) == 8
    assert params["finetuning_val_frac"] == 0
    assert not params["tree_select_best_model"]
    assert not params["retrieval_alpha_adaptive"]
    assert model.get_fit_stats()["iltm_validation_rows"] == 0

    # A new fit must restore the native settings.
    model.fit(frame)
    assert "retrieval_alpha_adaptive" not in fits[-1][0]
    assert model.get_fit_stats()["iltm_validation_rows"] == 2


def test_incompatible_groups_cannot_trigger_internal_row_splits(fits):
    # Each of the three labels occurs in a different pair of groups. No
    # two-way split of these three groups can represent every label twice.
    frame = pd.DataFrame({"x": range(6), "target": [0, 1, 1, 2, 2, 0]})
    classifier().fit(frame, groups=pd.Series([0, 0, 1, 1, 2, 2]))
    assert fits[0][3] is None
    assert not fits[0][0]["tree_select_best_model"]


def test_remaining_time_is_capped_by_the_outer_deadline(fits):
    frame = pd.DataFrame({"x": range(20), "target": [0, 1] * 10})
    with _time_budget(30):
        classifier(time_limit=100).fit(frame)
    assert 0 < fits[0][-1] <= 30


def test_backend_timeout_is_recorded_as_a_unit_timeout(fits, monkeypatch):
    monkeypatch.setattr(sys.modules["tabbench_bio.models.iltm"], "remaining_time", lambda: 0.0)
    frame = pd.DataFrame({"x": range(20), "target": [0, 1] * 10})
    with pytest.raises(UnitTimeoutError, match="iLTM fit time budget expired"):
        classifier().fit(frame)


def test_reject_parameter_overrides(fits):
    with pytest.raises(AssertionError, match="ILTM does not accept parameters"):
        classifier(params={"checkpoint": "other"})


def test_reject_imputation_before_the_internal_split():
    assert MODEL_REGISTRY["ILTM"].inner_validation
    config = {"subsample": None, "models": ["ILTM"], "nan_policy": {"ILTM": "median"}}
    with pytest.raises(AssertionError, match="would leak validation statistics"):
        compute_predictions(config)
