"""Focused tests for EstimatorModel, native baselines, MLP, and TFM factories."""

import ast
import importlib
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import TransformedTargetRegressor

from tabbench_bio import predictions
from tabbench_bio.dataset import TaskType
from tabbench_bio.model_registry import MODEL_CATEGORY, MODEL_DISPLAY, MODEL_REGISTRY
from tabbench_bio.models import baselines
from tabbench_bio.models.estimator import EstimatorModel, estimator_factory, verify_estimator
from tabbench_bio.models.external_service import (
    ExternalServiceUnavailableError,
    ModelLimitError,
)
from tabbench_bio.predictions import _apply_nan_policy
from tabbench_bio.result_store import ResultRepository
from tabbench_bio.tuning import selection_split


def _clf_data(n=80, n_classes=3, with_nan=True, with_cat=False):
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(rng.normal(size=(n, 5)), columns=[f"f{i}" for i in range(5)])
    if with_cat:
        frame["cat"] = pd.Series(["x", "y"] * (n // 2), dtype="category")
    if with_nan:
        frame.iloc[0, 0] = np.nan
        frame.iloc[-1, 1] = np.nan
    labels = np.array([f"cls_{i}" for i in range(n_classes)])
    frame["target"] = labels[np.arange(n) % n_classes]
    frame.index = pd.Index([f"row_{i}" for i in range(n)])
    return frame.iloc[: int(n * 0.75)], frame.iloc[int(n * 0.75) :]


def _reg_data(n=80, offset=500.0, scale=25.0, with_nan=True, with_cat=False):
    rng = np.random.default_rng(11)
    frame = pd.DataFrame(rng.normal(size=(n, 5)), columns=[f"f{i}" for i in range(5)])
    if with_cat:
        frame["cat"] = pd.Series(["x", "y"] * (n // 2), dtype="category")
    if with_nan:
        frame.iloc[0, 0] = np.nan
    frame["target"] = offset + scale * (2.0 * frame["f1"] - frame["f2"])
    frame.index = pd.Index([f"row_{i}" for i in range(n)])
    return frame.iloc[: int(n * 0.75)], frame.iloc[int(n * 0.75) :]


@pytest.mark.parametrize("key", ["DUMMY", "KNN", "LR", "RF", "XT", "NN_TORCH"])
@pytest.mark.parametrize("with_cat", [False, True])
def test_native_baselines_and_mlp_classification_and_regression(key, with_cat):
    if key == "NN_TORCH":
        pytest.importorskip("torch")
    params = {"num_epochs": 5, "hidden_size": 16, "num_layers": 2} if key == "NN_TORCH" else {}
    train_c, test_c = _clf_data(with_cat=with_cat)
    clf = EstimatorModel(
        estimator_factory(key),
        TaskType.Classification,
        num_cpus=2,
        device="cpu",
        random_state=42,
        params=params,
    )
    clf.fit(train_c)
    proba = clf.predict_proba(test_c)
    pred = clf.predict(test_c)
    assert proba.shape == (len(test_c), 3)
    assert list(proba.columns) == ["cls_0", "cls_1", "cls_2"]
    assert proba.index.equals(test_c.index)
    assert pred.index.equals(test_c.index)
    assert np.isfinite(proba.to_numpy()).all()
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    pd.testing.assert_series_equal(pred, proba.idxmax(axis=1).rename("target"))

    train_r, test_r = _reg_data(with_cat=with_cat)
    reg = EstimatorModel(
        estimator_factory(key),
        TaskType.Regression,
        num_cpus=2,
        device="cpu",
        random_state=42,
        params=params,
    )
    reg.fit(train_r)
    pred_r = reg.predict(test_r)
    assert pred_r.shape == (len(test_r),)
    assert pred_r.index.equals(test_r.index)
    assert np.isfinite(pred_r.to_numpy()).all()
    assert 300.0 < float(pred_r.mean()) < 700.0


def test_lr_regression_uses_explicit_alpha():
    est = baselines.create_lr(
        "regression",
        num_cpus=1,
        device="cpu",
        random_state=0,
        params={"alpha": 4.0},
        time_limit=None,
    )
    assert est.named_steps["model"].alpha == pytest.approx(4.0)


def test_knn_clamps_neighbors_on_small_folds():
    train = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "target": ["a", "b", "a", "b"]})
    test = pd.DataFrame({"x": [0.5, 2.5]}, index=[10, 11])
    model = EstimatorModel(estimator_factory("KNN"), TaskType.Classification, num_cpus=1)
    model.fit(train)
    assert model.estimator.named_steps["model"].effective_n_neighbors_ == 4
    proba = model.predict_proba(test)
    assert proba.shape == (2, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_apply_nan_policy_handles_mixed_types_and_all_nan_columns():
    train = pd.DataFrame(
        {
            "num": [1.0, np.nan, 3.0],
            "all_nan": [np.nan, np.nan, np.nan],
            "cat": pd.Series(["a", "b", "a"], dtype="category"),
            "target": [0, 1, 0],
        }
    )
    test = pd.DataFrame(
        {
            "num": [np.nan, 5.0],
            "all_nan": [np.nan, np.nan],
            "cat": pd.Series(["b", "a"], dtype="category"),
            "target": [1, 0],
        }
    )
    for policy in ("median", "mean", "zero"):
        tr_out, te_out = _apply_nan_policy(train, test, policy)
        assert not tr_out[["num", "all_nan"]].isna().any().any()
        assert not te_out[["num", "all_nan"]].isna().any().any()
        assert tr_out["cat"].dtype.name == "category"


def test_mlp_deterministic_and_gpu_fail_fast(monkeypatch):
    torch = pytest.importorskip("torch")
    from tabbench_bio.models import mlp

    train_c, test_c = _clf_data(n=60, n_classes=2)
    params = {"num_layers": 2, "hidden_size": 16, "num_epochs": 5, "dropout_prob": 0.1}
    first = EstimatorModel(
        mlp.create_mlp,
        TaskType.Classification,
        num_cpus=1,
        device="cpu",
        random_state=7,
        params=params,
    ).fit(train_c)
    second = EstimatorModel(
        mlp.create_mlp,
        TaskType.Classification,
        num_cpus=1,
        device="cpu",
        random_state=7,
        params=params,
    ).fit(train_c)
    pd.testing.assert_frame_equal(first.predict_proba(test_c), second.predict_proba(test_c))

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        EstimatorModel(
            mlp.create_mlp, TaskType.Classification, num_cpus=1, device="cuda", random_state=7
        ).fit(train_c)


def test_estimator_model_validates_targets_groups_and_outputs():
    single = pd.DataFrame({"x": [1.0, 2.0, 3.0], "target": ["only", "only", "only"]})
    with pytest.raises(AssertionError, match="1 class"):
        EstimatorModel(estimator_factory("DUMMY"), TaskType.Classification).fit(single)

    nan_target = pd.DataFrame({"x": [1.0, 2.0, 3.0], "target": [0.0, 1.0, np.nan]})
    with pytest.raises(AssertionError, match="Missing classification targets"):
        EstimatorModel(estimator_factory("DUMMY"), TaskType.Classification).fit(nan_target)

    inf_target = pd.DataFrame({"x": [1.0, 2.0, 3.0], "target": [0.0, 1.0, np.inf]})
    with pytest.raises(AssertionError, match="Non-finite numeric classification targets"):
        EstimatorModel(estimator_factory("DUMMY"), TaskType.Classification).fit(inf_target)

    valid = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "target": ["a", "b", "a", "b"]})
    with pytest.raises(AssertionError, match="does not accept biological groups"):
        EstimatorModel(estimator_factory("DUMMY"), TaskType.Classification).fit(
            valid, groups=pd.Series([0, 0, 1, 1], index=valid.index)
        )

    class BrokenClassifier:
        def fit(self, X, y):
            self.classes_ = np.array([0, 1])
            return self

        def predict_proba(self, X):
            return np.array([[0.7, 0.7]] * len(X))

    bad_clf = EstimatorModel(lambda *a, **kw: BrokenClassifier(), TaskType.Classification)
    bad_clf.fit(pd.DataFrame({"x": [1.0, 2.0], "target": ["a", "b"]}))
    with pytest.raises(ValueError, match="Invalid classification probabilities"):
        bad_clf.predict_proba(pd.DataFrame({"x": [3.0]}))

    class BrokenRegressor:
        def fit(self, X, y):
            return self

        def predict(self, X):
            return np.full(len(X), np.nan)

    bad_reg = EstimatorModel(lambda *a, **kw: BrokenRegressor(), TaskType.Regression)
    bad_reg.fit(pd.DataFrame({"x": [1.0, 2.0], "target": [10.0, 20.0]}))
    with pytest.raises(ValueError, match="Invalid regression predictions"):
        bad_reg.predict(pd.DataFrame({"x": [3.0]}))


def test_estimator_model_reorders_permuted_classes():
    class ReversedClassifier:
        def fit(self, X, y):
            self.classes_ = np.array([1, 0])
            return self

        def predict_proba(self, X):
            return np.tile([0.8, 0.2], (len(X), 1))

    model = EstimatorModel(lambda *a, **kw: ReversedClassifier(), TaskType.Classification)
    model.fit(pd.DataFrame({"x": [0.0, 1.0], "target": ["alpha", "beta"]}))
    proba = model.predict_proba(pd.DataFrame({"x": [2.0]}, index=["q0"]))
    assert list(proba.columns) == ["alpha", "beta"]
    np.testing.assert_allclose(proba.to_numpy(), [[0.2, 0.8]])


def test_estimator_model_passes_raw_regression_targets():
    seen = {}

    class RecordingRegressor:
        def fit(self, X, y):
            seen["y"] = y.to_numpy(dtype=float)
            self._mean = float(seen["y"].mean())
            return self

        def predict(self, X):
            return np.full(len(X), self._mean)

    raw_y = np.array([10.0, 20.0, 500.0])
    model = EstimatorModel(lambda *a, **kw: RecordingRegressor(), TaskType.Regression)
    with pytest.raises(AssertionError, match="fitted before prediction"):
        model.predict(pd.DataFrame({"x": [3.0]}))
    with pytest.raises(AssertionError, match="Non-finite regression targets"):
        model.fit(pd.DataFrame({"x": [0.0, 1.0], "target": [1.0, np.nan]}))
    model.fit(pd.DataFrame({"x": [0.0, 1.0, 2.0], "target": raw_y}))
    np.testing.assert_allclose(seen["y"], raw_y)
    pred = model.predict(pd.DataFrame({"x": [3.0]}, index=["q0"]))
    assert pred.iloc[0] == pytest.approx(raw_y.mean())


@pytest.mark.parametrize("key", ["RF", "XT"])
@pytest.mark.parametrize(("offset", "scale"), [(0.0, 1e-9), (1e9, 1.0)])
def test_tree_baselines_survive_extreme_regression_target_scales(key, offset, scale):
    train_r, test_r = _reg_data(n=80, offset=offset, scale=scale, with_nan=False)
    model = EstimatorModel(
        estimator_factory(key),
        TaskType.Regression,
        num_cpus=2,
        device="cpu",
        random_state=42,
    )
    model.fit(train_r)
    pred = model.predict(test_r)
    y_true = test_r["target"].to_numpy(dtype=float)
    r2 = 1.0 - np.sum((y_true - pred.to_numpy()) ** 2) / np.sum((y_true - y_true.mean()) ** 2)
    assert r2 > 0.5, f"{key} collapsed at offset={offset}, scale={scale}: r2={r2:.3f}"


def test_xgb_regression_wraps_target_standardization(monkeypatch):
    class FakeXGBRegressor:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    fake_xgb = ModuleType("xgboost")
    fake_xgb.XGBRegressor = FakeXGBRegressor
    monkeypatch.setitem(sys.modules, "xgboost", fake_xgb)

    est = baselines.create_xgb(
        "regression",
        num_cpus=2,
        device="cpu",
        random_state=7,
        params={},
        time_limit=None,
    )
    assert isinstance(est, TransformedTargetRegressor)


def test_mlp_regression_target_scaling_and_edge_cases():
    pytest.importorskip("torch")
    from tabbench_bio.models import mlp

    unfitted = mlp.TabularMLP("regression", num_cpus=1, num_epochs=2)
    with pytest.raises(AssertionError, match="fitted before prediction"):
        unfitted.predict(pd.DataFrame({"x": [1.0]}))
    with pytest.raises(AssertionError, match="Non-finite regression targets"):
        unfitted.fit(pd.DataFrame({"x": [1.0, 2.0]}), pd.Series([1.0, np.nan]))

    # Constant target and single-row target stay finite and predict the training value.
    const_mlp = mlp.TabularMLP("regression", num_cpus=1, num_epochs=5, hidden_size=8, num_layers=1)
    const_mlp.fit(pd.DataFrame({"x": [0.0, 1.0, 2.0]}), pd.Series([42.0, 42.0, 42.0]))
    const_pred = const_mlp.predict(pd.DataFrame({"x": [0.5, 1.5]}))
    assert np.isfinite(const_pred).all()
    assert np.allclose(const_pred, 42.0, atol=2.0)

    one_mlp = mlp.TabularMLP("regression", num_cpus=1, num_epochs=2, hidden_size=8, num_layers=1)
    one_mlp.fit(pd.DataFrame({"x": [1.0]}), pd.Series([1000.0]))
    one_pred = one_mlp.predict(pd.DataFrame({"x": [1.0]}))
    assert np.isfinite(one_pred).all()

    # Large-scale linear target is invariant to affine rescaling of y.
    train_unit, test_unit = _reg_data(n=80, offset=0.0, scale=1.0, with_nan=False)
    train_big, test_big = _reg_data(n=80, offset=1e4, scale=1e3, with_nan=False)
    mlp_params = {"num_epochs": 100, "hidden_size": 32, "num_layers": 2}
    unit_mlp = EstimatorModel(
        estimator_factory("NN_TORCH"),
        TaskType.Regression,
        num_cpus=2,
        device="cpu",
        random_state=42,
        params=mlp_params,
    )
    big_mlp = EstimatorModel(
        estimator_factory("NN_TORCH"),
        TaskType.Regression,
        num_cpus=2,
        device="cpu",
        random_state=42,
        params=mlp_params,
    )
    unit_mlp.fit(train_unit)
    big_mlp.fit(train_big)
    pred_unit = unit_mlp.predict(test_unit)
    pred_big = big_mlp.predict(test_big)
    np.testing.assert_allclose(pred_big.to_numpy(), pred_unit.to_numpy() * 1e3 + 1e4, rtol=1e-4)
    y_true = test_big["target"].to_numpy(dtype=float)
    r2 = 1.0 - np.sum((y_true - pred_big.to_numpy()) ** 2) / np.sum((y_true - y_true.mean()) ** 2)
    assert r2 > 0.75


def test_firepfn_wraps_dataframe_classifier_and_normalizes_nullable_numerics(monkeypatch, tmp_path):
    seen = {}
    ckpt = tmp_path / "fire-pfn.ckpt"
    ckpt.write_bytes(b"fake-firepfn-weights")

    class FakeFirePFNClassifier:
        def __init__(self, **kwargs):
            seen["init"] = kwargs

    class FakeDataFrameClassifier:
        def __init__(self, inner):
            seen["wrapped"] = inner

        def fit(self, X, y):
            seen["fit_X"] = X.copy()
            seen["fit_y"] = np.asarray(y)
            self.classes_ = np.unique(y)
            return self

        def predict_proba(self, X):
            seen["pred_X"] = X.copy()
            return np.full((len(X), len(self.classes_)), 1.0 / len(self.classes_))

        def predict(self, X):
            return self.classes_[self.predict_proba(X).argmax(axis=1)]

    fake_firepfn = ModuleType("firepfn")
    fake_firepfn.FirePFNClassifier = FakeFirePFNClassifier
    fake_encoding = ModuleType("firepfn.encoding")
    fake_encoding.make_dataframe_classifier = lambda est: FakeDataFrameClassifier(est)
    fake_hf = ModuleType("huggingface_hub")
    fake_hf.hf_hub_download = lambda *a, **kw: str(ckpt)
    fake_torch = ModuleType("torch")
    fake_torch.cuda = ModuleType("torch.cuda")
    fake_torch.cuda.is_available = lambda: False
    fake_torch.set_num_threads = lambda n: None

    monkeypatch.setitem(sys.modules, "firepfn", fake_firepfn)
    monkeypatch.setitem(sys.modules, "firepfn.encoding", fake_encoding)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.delitem(sys.modules, "tabbench_bio.models._tfm", raising=False)
    monkeypatch.delitem(sys.modules, "tabbench_bio.models.firepfn", raising=False)
    monkeypatch.setenv("FIREPFN_MODEL_PATH", str(ckpt))

    firepfn_mod = importlib.import_module("tabbench_bio.models.firepfn")
    firepfn_mod._checkpoint.cache_clear()
    monkeypatch.setattr(firepfn_mod, "sha256_file", lambda _p: firepfn_mod.CHECKPOINT_SHA256)

    train = pd.DataFrame(
        {
            "num_na": pd.Series([1, pd.NA, 3, 4], dtype="Int64"),
            "flt_na": pd.Series([1.5, 2.5, pd.NA, 4.5], dtype="Float64"),
            "flag": pd.Series([True, False, pd.NA, True], dtype="boolean"),
            "cat": pd.Series(["a", "b", pd.NA, "a"], dtype="string"),
            "target": ["neg", "pos", "neg", "pos"],
        }
    )
    test = pd.DataFrame(
        {
            "num_na": pd.Series([pd.NA, 2], dtype="Int64"),
            "flt_na": pd.Series([3.5, pd.NA], dtype="Float64"),
            "flag": pd.Series([False, pd.NA], dtype="boolean"),
            "cat": pd.Series(["b", "c"], dtype="string"),
        },
        index=["q0", "q1"],
    )

    model = EstimatorModel(
        firepfn_mod.create_firepfn,
        TaskType.Classification,
        num_cpus=2,
        device="cpu",
        random_state=13,
    )
    model.fit(train)
    proba = model.predict_proba(test)
    assert seen["init"]["random_state"] == 13
    assert seen["fit_X"]["num_na"].dtype == np.float64
    assert seen["fit_X"]["flt_na"].dtype == np.float64
    assert np.isnan(seen["fit_X"]["num_na"].iloc[1])
    assert str(seen["fit_X"]["flag"].dtype) == "boolean"
    assert str(seen["fit_X"]["cat"].dtype) == "string"
    assert seen["pred_X"]["num_na"].dtype == np.float64
    assert list(proba.columns) == ["neg", "pos"]
    assert proba.shape == (2, 2)


def test_kumo_large_uses_sdm_030_uncached_forward_and_strips_select_columns(monkeypatch):
    seen = {}

    class FakeSelectColumns:
        pass

    class FakeStep:
        pass

    class FakeSequential(tuple):
        def __new__(cls, *steps):
            return super().__new__(cls, steps)

    class FakeRecipe:
        def __init__(self):
            self.features = FakeSequential(FakeStep(), FakeSelectColumns(), FakeStep())

    class FakeTable:
        def __init__(self, columns, device):
            self.columns = columns
            self.device = device

        def to(self, device):
            return FakeTable(self.columns, device)

    class FakeTensor:
        def __init__(self, arr):
            self._arr = np.asarray(arr, dtype=np.float32)

        def float(self):
            return self

        def mean(self, dim=-1):
            return FakeTensor(self._arr.mean(axis=dim))

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

        def __getitem__(self, item):
            return FakeTensor(self._arr[item])

    class FakeOutput:
        def __init__(self, columns, values):
            self.columns = {"numerical": columns}
            self.numerical = FakeTensor(values)

    class FakeSubModel:
        def load_state_dict(self, state, assign=False):
            seen["load_state_dict"] = (state, assign)

    class FakeKumoTabular:
        def __init__(self, **kwargs):
            seen["init"] = kwargs
            self.models = {kwargs["task"]: FakeSubModel()}

        def default_recipe(self):
            return FakeRecipe()

        def __call__(self, **kwargs):
            seen["forward"] = kwargs
            if seen["init"]["task"] == "regression":
                return FakeOutput(["q001", "q002"], [[10.0, 20.0], [30.0, 50.0]])
            return FakeOutput(["1", "0"], [[0.8, 0.2], [0.1, 0.9]])

    class FakeGenerator:
        def __init__(self, device):
            self.device = device

        def manual_seed(self, seed):
            seen["seed"] = seed
            return self

    class FakeContext:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    fake_sdm = ModuleType("sdm")
    fake_sdm.Stype = type("Stype", (), {"numerical": "numerical"})
    fake_sdm.infer_stypes = lambda df: {"x": "numerical"}
    fake_sdm.TableTensor = type(
        "TableTensor",
        (),
        {"from_pandas": staticmethod(lambda df, **kw: FakeTable(list(df.columns), kw["device"]))},
    )
    fake_sdm_models = ModuleType("sdm.models")
    fake_sdm_models.KumoTabular = FakeKumoTabular
    fake_sdm.models = fake_sdm_models
    fake_sp = ModuleType("sdm.processing")
    fake_sp.Sequential = FakeSequential
    fake_sp.SelectColumns = FakeSelectColumns
    fake_sdm.processing = fake_sp

    fake_hf = ModuleType("huggingface_hub")
    fake_hf.hf_hub_download = lambda **kw: (seen.setdefault("download", []).append(kw), "ckpt.pt")[
        1
    ]

    fake_torch = ModuleType("torch")
    fake_torch.float16 = "float16"
    fake_torch.Generator = FakeGenerator
    fake_torch.load = lambda path, map_location=None, weights_only=None: {"w": path}
    fake_torch.inference_mode = FakeContext
    fake_torch.cuda = ModuleType("torch.cuda")
    fake_torch.cuda.is_available = lambda: False
    fake_torch.set_num_threads = lambda n: None
    fake_torch.amp = ModuleType("torch.amp")
    fake_torch.amp.autocast = FakeContext

    monkeypatch.setitem(sys.modules, "sdm", fake_sdm)
    monkeypatch.setitem(sys.modules, "sdm.models", fake_sdm_models)
    monkeypatch.setitem(sys.modules, "sdm.processing", fake_sp)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.delitem(sys.modules, "tabbench_bio.models._tfm", raising=False)
    monkeypatch.delitem(sys.modules, "tabbench_bio.models.kumo_tabular", raising=False)

    kumo_mod = importlib.import_module("tabbench_bio.models.kumo_tabular")

    clf = EstimatorModel(
        kumo_mod.create_kumo_large,
        TaskType.Classification,
        num_cpus=2,
        device="cpu",
        random_state=11,
    )
    clf.fit(pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "target": ["a", "b", "a", "b"]}))
    assert seen["init"] == {
        "task": "classification",
        "size": "large",
        "pretrained": False,
        "device": "meta",
    }
    assert seen["download"][-1] == {
        "repo_id": "nvidia/Kumo-Tabular",
        "filename": "large/classifier.pt",
        "revision": kumo_mod.CHECKPOINT_REVISION,
    }
    assert clf.estimator._x_context.device == "cpu"
    proba = clf.predict_proba(pd.DataFrame({"x": [4.0, 5.0]}, index=["q0", "q1"]))
    assert seen["seed"] == 11
    assert seen["forward"]["num_estimators"] == 8
    assert seen["forward"]["estimator_batch_size"] == 1
    assert not any(isinstance(s, FakeSelectColumns) for s in seen["forward"]["recipe"].features)
    assert list(proba.columns) == ["a", "b"]
    np.testing.assert_allclose(proba.to_numpy(), [[0.2, 0.8], [0.9, 0.1]])

    reg = EstimatorModel(
        kumo_mod.create_kumo_large,
        TaskType.Regression,
        num_cpus=2,
        device="cpu",
        random_state=17,
    )
    reg.fit(pd.DataFrame({"x": [0.0, 1.0, 2.0], "target": [10.0, 20.0, 30.0]}))
    pred = reg.predict(pd.DataFrame({"x": [3.0, 4.0]}, index=["r0", "r1"]))
    np.testing.assert_allclose(pred.to_numpy(), [15.0, 40.0])

    med_clf = EstimatorModel(
        kumo_mod.create_kumo_medium,
        TaskType.Classification,
        num_cpus=2,
        device="cpu",
        random_state=19,
    )
    med_clf.fit(pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "target": ["a", "b", "a", "b"]}))
    assert seen["init"]["size"] == "medium"
    assert seen["download"][-1] == {
        "repo_id": "nvidia/Kumo-Tabular",
        "filename": "medium/classifier.pt",
        "revision": kumo_mod.CHECKPOINT_REVISION,
    }


def test_tabsil_1_5_and_lightpfn_2_adapters(monkeypatch):
    fake_torch = ModuleType("torch")
    fake_torch.cuda = ModuleType("torch.cuda")
    fake_torch.cuda.is_available = lambda: False
    fake_torch.set_num_threads = lambda n: None
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.delitem(sys.modules, "tabbench_bio.models._tfm", raising=False)

    # 1. TabSil 1.5
    tabsil_seen = {}

    class FakeTabSil:
        def __init__(self, ref, **kw):
            tabsil_seen["ref"] = ref
            tabsil_seen["kw"] = kw

        def fit(self, X, y):
            self.classes_ = np.unique(y)
            return self

        def predict_proba(self, X):
            return np.full((len(X), len(self.classes_)), 1.0 / len(self.classes_))

        def predict(self, X):
            return np.full(len(X), 3.5)

    fake_tabsil = ModuleType("tabsil")
    fake_tabsil.TabSilClassifier = FakeTabSil
    fake_tabsil.TabSilRegressor = FakeTabSil
    monkeypatch.setitem(sys.modules, "tabsil", fake_tabsil)
    monkeypatch.delitem(sys.modules, "tabbench_bio.models.tabsil", raising=False)
    tabsil_mod = importlib.import_module("tabbench_bio.models.tabsil")
    monkeypatch.setattr(tabsil_mod, "version", lambda pkg: "0.2.3")
    ts_clf = EstimatorModel(
        tabsil_mod.create_tabsil_1_5,
        TaskType.Classification,
        num_cpus=2,
        device="cpu",
        random_state=7,
    )
    ts_clf.fit(pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "target": ["a", "b", "a", "b"]}))
    assert tabsil_seen["ref"] == tabsil_mod.CHECKPOINT_REF
    assert tabsil_seen["kw"] == {"device": "cpu", "random_state": 7}
    assert ts_clf.predict_proba(pd.DataFrame({"x": [4.0]})).shape == (1, 2)

    # 2. LightPFN 2
    lpfn2_seen = {}

    class FakeLightPFN2:
        def __init__(self, **kw):
            lpfn2_seen["kw"] = kw

        def fit(self, X, y):
            self.classes_ = np.unique(y)
            return self

        def predict_proba(self, X):
            return np.full((len(X), len(self.classes_)), 1.0 / len(self.classes_))

        def predict(self, X):
            return np.full(len(X), 2.5)

    fake_lpfn = ModuleType("lightpfn")
    fake_lpfn.LightPFNClassifier = FakeLightPFN2
    fake_lpfn.LightPFNRegressor = FakeLightPFN2
    monkeypatch.setitem(sys.modules, "lightpfn", fake_lpfn)
    monkeypatch.delitem(sys.modules, "tabbench_bio.models.lightpfn_2", raising=False)
    lpfn2_mod = importlib.import_module("tabbench_bio.models.lightpfn_2")
    profile = Path(__file__).parents[1] / "environments/lightpfn2.txt"
    pin = next(line for line in profile.read_text().splitlines() if line.startswith("lightpfn=="))
    monkeypatch.setattr(lpfn2_mod, "version", lambda pkg: pin.removeprefix("lightpfn=="))
    lp2_clf = EstimatorModel(
        lpfn2_mod.create_lightpfn_2,
        TaskType.Classification,
        num_cpus=3,
        device="cpu",
        random_state=5,
    )
    lp2_clf.fit(pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "target": ["a", "b", "a", "b"]}))
    assert lpfn2_seen["kw"] == {
        "device": "cpu",
        "n_threads": 3,
        "random_state": 5,
        "max_features": None,
        "repo_id": "ueuegio/LightPFN",
        "revision": lpfn2_mod.CHECKPOINT_REVISION,
    }
    assert lp2_clf.predict_proba(pd.DataFrame({"x": [4.0]})).shape == (1, 2)


def test_seldon_040_uses_native_cache_options(monkeypatch):
    seen = {}

    class FakeSelectColumns:
        pass

    class FakeStep:
        pass

    class FakeSeldonRecipe:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

        def features(self):
            return [FakeStep(), FakeSelectColumns(), FakeStep()]

    class FakeBackend:
        def __init__(self, kwargs):
            seen["options"] = kwargs
            self.estimator = type("Est", (), {"recipe": FakeSeldonRecipe(half_shuffle=True)})()
            self.classes_ = None

        def fit(self, X, y):
            seen["recipe"] = self.estimator.recipe
            self.classes_ = np.unique(y)
            return self

        def predict(self, X):
            return np.full(len(X), 12.5)

        def predict_proba(self, X):
            return np.full((len(X), len(self.classes_)), 1.0 / len(self.classes_))

    class FakeClassifier:
        @classmethod
        def from_config(cls, checkpoint_name, **kwargs):
            seen["mode"] = ("clf", checkpoint_name)
            return FakeBackend(kwargs)

    class FakeRegressor:
        @classmethod
        def from_pretrained(cls, checkpoint_name, **kwargs):
            seen["mode"] = ("reg", checkpoint_name)
            return FakeBackend(kwargs)

    fake_sdm = ModuleType("sdm")
    fake_sp = ModuleType("sdm.processing")
    fake_sp.SelectColumns = FakeSelectColumns
    fake_sdm.processing = fake_sp
    fake_neuralk = ModuleType("neuralk_oss")
    fake_neuralk.SeldonClassifier = FakeClassifier
    fake_neuralk.SeldonRegressor = FakeRegressor
    fake_neuralk.SeldonRecipe = FakeSeldonRecipe
    fake_torch = ModuleType("torch")
    fake_torch.cuda = ModuleType("torch.cuda")
    fake_torch.cuda.is_available = lambda: False
    fake_torch.set_num_threads = lambda n: None

    monkeypatch.setitem(sys.modules, "sdm", fake_sdm)
    monkeypatch.setitem(sys.modules, "sdm.processing", fake_sp)
    monkeypatch.setitem(sys.modules, "neuralk_oss", fake_neuralk)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.delitem(sys.modules, "tabbench_bio.models._tfm", raising=False)
    monkeypatch.delitem(sys.modules, "tabbench_bio.models.seldon", raising=False)

    seldon_mod = importlib.import_module("tabbench_bio.models.seldon")
    clf = EstimatorModel(
        seldon_mod.create_seldon, TaskType.Classification, num_cpus=2, device="cpu"
    )
    clf.fit(pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "target": ["a", "b", "a", "b"]}))
    assert seen["mode"] == ("clf", "seldon")
    assert seen["options"]["query_chunk_size"] == 16
    assert seen["options"]["estimator_batch_size"] == 1
    assert seen["options"]["max_cache_gb"] == 0.0
    assert not any(isinstance(s, FakeSelectColumns) for s in seen["recipe"].features())
    proba = clf.predict_proba(pd.DataFrame({"x": [4.0]}, index=["q0"]))
    assert proba.shape == (1, 2)

    reg = EstimatorModel(
        seldon_mod.create_seldon_mini, TaskType.Regression, num_cpus=2, device="cpu"
    )
    reg.fit(pd.DataFrame({"x": [0.0, 1.0], "target": [10.0, 20.0]}))
    assert seen["mode"] == ("reg", "seldon-mini")
    assert seen["options"]["max_cache_gb"] == 0.0
    pred = reg.predict(pd.DataFrame({"x": [2.0]}, index=["r0"]))
    assert pred.iloc[0] == pytest.approx(12.5)


def test_geneicl_110_selects_task_checkpoints_and_supports_many_classes(monkeypatch, tmp_path):
    seen = {}
    cls_ckpt = tmp_path / "C20RFbal_s0.pt"
    reg_ckpt = tmp_path / "R20RFs20Yv_s0.pt"
    cls_ckpt.write_bytes(b"cls")
    reg_ckpt.write_bytes(b"reg")

    class FakeGeneICL:
        def __init__(self, **kwargs):
            seen["init"] = kwargs
            self.classes_ = None

        def fit(self, X, y):
            seen["fit_shape"] = X.shape
            if seen["init"]["mode"] == "classification":
                self.classes_ = np.unique(y)
            return self

        def predict_proba(self, X):
            return np.full((len(X), len(self.classes_)), 1.0 / len(self.classes_))

        def predict(self, X):
            return np.full(len(X), 7.5)

    fake_geneicl = ModuleType("geneicl")
    fake_geneicl.CKPT_CLS = cls_ckpt
    fake_geneicl.CKPT_REG = reg_ckpt
    fake_geneicl.GeneICL = FakeGeneICL
    fake_torch = ModuleType("torch")
    fake_torch.cuda = ModuleType("torch.cuda")
    fake_torch.cuda.is_available = lambda: False
    fake_torch.set_num_threads = lambda n: None

    monkeypatch.setitem(sys.modules, "geneicl", fake_geneicl)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.delitem(sys.modules, "tabbench_bio.models._tfm", raising=False)
    monkeypatch.delitem(sys.modules, "tabbench_bio.models.geneicl", raising=False)

    geneicl_mod = importlib.import_module("tabbench_bio.models.geneicl")
    monkeypatch.setattr(
        geneicl_mod,
        "sha256_file",
        lambda p: (
            geneicl_mod.CLS_CHECKPOINT_SHA256
            if p == cls_ckpt
            else geneicl_mod.REG_CHECKPOINT_SHA256
        ),
    )

    clf = EstimatorModel(
        geneicl_mod.create_geneicl, TaskType.Classification, num_cpus=1, device="cpu"
    )
    clf.fit(pd.DataFrame({"x": np.arange(24, dtype=float), "target": np.arange(24) % 12}))
    assert seen["init"] == {
        "mode": "classification",
        "ckpt": cls_ckpt,
        "device": "cpu",
        "inference": "normal",
    }
    proba = clf.predict_proba(pd.DataFrame({"x": [1.0, 2.0]}, index=["q0", "q1"]))
    assert proba.shape == (2, 12)

    reg = EstimatorModel(geneicl_mod.create_geneicl, TaskType.Regression, num_cpus=1, device="cpu")
    reg.fit(pd.DataFrame({"x": [0.0, 1.0, 2.0], "target": [1.0, 2.0, 3.0]}))
    assert seen["init"]["ckpt"] == reg_ckpt
    assert reg.predict(pd.DataFrame({"x": [3.0]}, index=["r0"])).iloc[0] == pytest.approx(7.5)


def test_pytabkit_wrapper_handles_groups_continuous_nans_and_small_cells(monkeypatch):
    seen = {}

    class FakeRealMLP:
        def __init__(self, **kwargs):
            seen["init"] = kwargs

        def fit(self, X, y, *, X_val, y_val):
            assert not X.select_dtypes(include=[np.number]).isna().any().any()
            assert not X_val.select_dtypes(include=[np.number]).isna().any().any()
            seen["train_index"] = list(X.index)
            seen["val_index"] = list(X_val.index)
            self.classes_ = np.unique(y)
            return self

        def predict_proba(self, X):
            assert not X.select_dtypes(include=[np.number]).isna().any().any()
            return np.full((len(X), len(self.classes_)), 1.0 / len(self.classes_))

    fake_pkg = ModuleType("pytabkit")
    fake_pkg.RealMLP_TD_Classifier = FakeRealMLP
    fake_torch = ModuleType("torch")
    fake_torch.cuda = ModuleType("torch.cuda")
    fake_torch.cuda.is_available = lambda: False
    monkeypatch.setitem(sys.modules, "pytabkit", fake_pkg)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    train, test = _clf_data(n=80, n_classes=2, with_nan=True)
    groups = pd.Series(np.repeat(np.arange(15), 4), index=train.index)
    model = EstimatorModel(
        baselines.create_realmlp,
        TaskType.Classification,
        num_cpus=2,
        device="cpu",
        random_state=42,
    )
    model.fit(train, groups=groups)
    train_groups = set(groups.loc[seen["train_index"]])
    val_groups = set(groups.loc[seen["val_index"]])
    assert train_groups.isdisjoint(val_groups)
    assert seen["init"]["n_cv"] == 1 and seen["init"]["n_refit"] == 0
    assert model.predict_proba(test).shape == (len(test), 2)

    # Small 20-row, 5-class cell expands validation_fraction cleanly instead of failing.
    small_train, small_test = _clf_data(n=25, n_classes=5, with_nan=True)
    small_train = pd.concat([small_train, small_test.iloc[:2]])  # 20 rows, 5 classes
    small_model = EstimatorModel(
        baselines.create_realmlp, TaskType.Classification, num_cpus=1, device="cpu", random_state=0
    )
    small_model.fit(small_train)
    assert small_model.predict_proba(small_test).shape == (len(small_test), 5)


def test_grouped_selection_split_finds_valid_class_balanced_split():
    # Six pure-class groups (3 per class); seed 1 fails on a single draw but succeeds in bounded search.
    frame = pd.DataFrame(
        {"x": np.arange(12, dtype=float), "target": [0] * 6 + [1] * 6},
    )
    groups = pd.Series([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5], index=frame.index)
    train_idx, valid_idx = selection_split(
        frame, groups, {"validation_fraction": 0.34, "seed": 1}, True
    )
    assert set(groups.iloc[train_idx]).isdisjoint(groups.iloc[valid_idx])
    assert set(frame["target"].iloc[train_idx]) == {0, 1} == set(frame["target"].iloc[valid_idx])


def test_wrap_many_class_requires_seed_and_wraps_above_threshold(monkeypatch):
    pytest.importorskip("torch")
    from tabbench_bio.models import _tfm

    base = object()
    assert _tfm.wrap_many_class(base, n_classes=10, max_classes=10, random_state=7) is base

    class FakeManyClass:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    fake_mod = ModuleType("tabpfn_extensions.many_class")
    fake_mod.ManyClassClassifier = FakeManyClass
    monkeypatch.setitem(sys.modules, "tabpfn_extensions.many_class", fake_mod)
    wrapped = _tfm.wrap_many_class(base, n_classes=12, max_classes=10, random_state=7)
    assert isinstance(wrapped, FakeManyClass)
    assert wrapped.kwargs == {"estimator": base, "alphabet_size": 10, "random_state": 7}


def test_verify_estimator_checks_required_backend_packages(monkeypatch):
    verify_estimator("RF")
    monkeypatch.setitem(sys.modules, "xgboost", None)
    with pytest.raises(ModuleNotFoundError):
        verify_estimator("XGB")
    assert "tabpfn_extensions" in MODEL_REGISTRY["TABPFN-V3.5"].required_packages
    assert "tabpfn_extensions" in MODEL_REGISTRY["TABPFN-WIDE-5K-NE3"].required_packages
    for pkg in ("autogluon.tabular", "catboost", "tabicl", "tabdpt"):
        assert pkg in MODEL_REGISTRY["AUTOGLUON"].required_packages


def test_pytabkit_wrapper_has_zero_validation_leakage_for_categories_and_targets():
    captured = {}

    class FakePyTabKitReg:
        def fit(self, X, y, *, X_val, y_val):
            captured["X_tr"] = X.copy()
            captured["X_val"] = X_val.copy()
            captured["y_tr"] = y.copy()
            captured["y_val"] = y_val.copy()
            return self

        def predict(self, X):
            return np.zeros(len(X), dtype=float)

    def make_train(val_cat: str, val_target_scale: float) -> pd.DataFrame:
        rows = []
        for idx in range(20):
            rows.append(
                {
                    "num": float(idx) if idx % 3 else np.nan,
                    "cat": pd.NA if idx == 1 else ("A" if idx < 10 else "B"),
                    "target": float(idx) * 2.0,
                }
            )
        frame = pd.DataFrame(rows)
        frame["cat"] = frame["cat"].astype("string")
        # Perturb rows that fall into the validation split when we run the second pass.
        frame.attrs["val_cat"] = val_cat
        frame.attrs["val_target_scale"] = val_target_scale
        return frame

    base = make_train("B", 1.0)
    # Identify which rows land in validation for random_state=0.
    train_idx, valid_idx = selection_split(
        base, None, {"validation_fraction": 0.2, "seed": 0}, False
    )

    perturbed = base.copy()
    perturbed.iloc[valid_idx, perturbed.columns.get_loc("cat")] = "UNSEEN_VAL_CATEGORY"
    perturbed.iloc[valid_idx, perturbed.columns.get_loc("target")] = 1e6

    runs = []
    for frame in (base, perturbed):
        captured.clear()
        model = EstimatorModel(
            lambda task, **kw: baselines._PyTabKitEstimator(
                FakePyTabKitReg(), classification=False, random_state=0
            ),
            TaskType.Regression,
            num_cpus=1,
            random_state=0,
        )
        model.fit(frame)
        # All columns passed to PyTabKit must be purely numeric and NaN-free.
        assert all(pd.api.types.is_numeric_dtype(dt) for dt in captured["X_tr"].dtypes)
        assert not captured["X_tr"].isna().any().any()
        assert not captured["X_val"].isna().any().any()
        runs.append((captured["X_tr"], captured["y_tr"], model.predict(frame.iloc[:2])))

    pd.testing.assert_frame_equal(runs[0][0], runs[1][0])
    pd.testing.assert_series_equal(runs[0][1], runs[1][1])
    pd.testing.assert_series_equal(runs[0][2], runs[1][2])


def test_nullable_string_and_boolean_columns_do_not_crash_native_encoders():
    rng = np.random.default_rng(1)
    X_train = pd.DataFrame(
        {
            "num": rng.normal(size=24),
            "txt": pd.Series(["a", pd.NA, "b", "a"] * 6, dtype="string"),
            "flag": pd.Series([True, False, pd.NA, True] * 6, dtype="boolean"),
            "target": [0, 1] * 12,
        }
    )
    X_test = pd.DataFrame(
        {
            "num": rng.normal(size=6),
            "txt": pd.Series(["a", pd.NA, "unseen", "b", "a", pd.NA], dtype="string"),
            "flag": pd.Series([pd.NA, True, False, True, pd.NA, False], dtype="boolean"),
        }
    )
    for key in ("LR", "RF", "KNN"):
        model = EstimatorModel(estimator_factory(key), TaskType.Classification, num_cpus=1)
        model.fit(X_train)
        proba = model.predict_proba(X_test)
        assert proba.shape == (6, 2)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=0.0, atol=1e-5)

    torch = pytest.importorskip("torch")
    assert torch is not None
    from tabbench_bio.models import _tfm

    mlp = EstimatorModel(
        estimator_factory("NN_TORCH"),
        TaskType.Classification,
        num_cpus=1,
        params={"num_epochs": 2, "hidden_size": 16},
    )
    mlp.fit(X_train)
    assert mlp.predict_proba(X_test).shape == (6, 2)

    enc = _tfm.CategoricalEncoder()
    enc_tr = enc.fit_transform(X_train.drop(columns="target"))
    enc_te = enc.transform(X_test)
    assert enc_tr.shape == (24, 3) and enc_te.shape == (6, 3)


def test_grouped_selection_split_handles_rare_minority_groups_deterministically():
    # 100 two-row groups where only 2 groups carry the minority class (seed 216 misses 16 GSS draws).
    groups = pd.Series(np.repeat(np.arange(100), 2))
    target = np.zeros(200, dtype=int)
    target[:4] = 1  # groups 0 and 1
    frame = pd.DataFrame({"x": np.arange(200, dtype=float), "target": target})
    spec = {"validation_fraction": 0.2, "seed": 216}
    train_idx, valid_idx = selection_split(frame, groups, spec, True)
    assert set(groups.iloc[train_idx]).isdisjoint(groups.iloc[valid_idx])
    assert set(frame["target"].iloc[train_idx]) == {0, 1}
    assert set(frame["target"].iloc[valid_idx]) == {0, 1}
    train_idx2, valid_idx2 = selection_split(frame, groups, spec, True)
    np.testing.assert_array_equal(train_idx, train_idx2)
    np.testing.assert_array_equal(valid_idx, valid_idx2)


def test_estimator_rejects_fractional_classes_and_out_of_range_probabilities():
    train = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "target": ["a", "b", "a", "b"]})
    test = pd.DataFrame({"x": [0.5, 2.5]})

    class FractionalClasses:
        def fit(self, X, y):
            self.classes_ = np.array([0.2, 1.2])
            return self

        def predict_proba(self, X):
            return np.full((len(X), 2), 0.5)

    with pytest.raises(AssertionError, match="Non-integer"):
        EstimatorModel(
            lambda task, **kw: FractionalClasses(), TaskType.Classification, num_cpus=1
        ).fit(train)

    class OverOneProba:
        def fit(self, X, y):
            self.classes_ = np.array([0, 1])
            return self

        def predict_proba(self, X):
            return np.tile([1.00001, 0.0], (len(X), 1))

    model = EstimatorModel(lambda task, **kw: OverOneProba(), TaskType.Classification, num_cpus=1)
    model.fit(train)
    with pytest.raises(ValueError, match="Invalid classification probabilities"):
        model.predict_proba(test)


def test_checked_xgb_fails_fast_when_cuda_falls_back_to_cpu(monkeypatch):
    class FakeBooster:
        def save_config(self):
            return '{"learner": {"generic_param": {"device": "cpu"}}}'

    class FakeXGB:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def fit(self, X, y):
            self.classes_ = np.array([0, 1])
            return self

        def get_booster(self):
            return FakeBooster()

        def predict_proba(self, X):
            return np.full((len(X), 2), 0.5)

    fake_xgb = ModuleType("xgboost")
    fake_xgb.build_info = lambda: {"USE_CUDA": True}
    fake_xgb.XGBClassifier = FakeXGB
    monkeypatch.setitem(sys.modules, "xgboost", fake_xgb)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    train = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "target": [0, 1, 0, 1]})
    model = EstimatorModel(
        estimator_factory("XGB"), TaskType.Classification, num_cpus=1, device="cuda"
    )
    with pytest.raises(RuntimeError, match="XGBoost ran on 'cpu'"):
        model.fit(train)

    fake_xgb.build_info = lambda: {"USE_CUDA": False}
    with pytest.raises(RuntimeError, match="lacks CUDA support"):
        EstimatorModel(estimator_factory("XGB"), TaskType.Classification, num_cpus=1, device="cuda")


def test_compute_predictions_fails_fast_on_retired_model_key(monkeypatch):
    monkeypatch.setattr(predictions, "ResultRepository", lambda *a: pytest.fail("Wrote results"))
    with pytest.raises(AssertionError, match="Unknown or retired model"):
        predictions.compute_predictions({"subsample": None, "models": ["TABICL"]})
    with pytest.raises(AssertionError, match="Model overrides are only supported for AUTOGLUON"):
        predictions.compute_predictions(
            {"subsample": None, "models": ["RF"], "model_overrides": {"RF": {"optimize": True}}}
        )
    monkeypatch.setattr(predictions, "_load_autogluon_model", lambda: object)
    with pytest.raises(AssertionError, match="AUTOGLUON does not support ensemble=false"):
        predictions.compute_predictions(
            {
                "subsample": None,
                "models": ["AUTOGLUON"],
                "model_overrides": {"AUTOGLUON": {"ensemble": False}},
            }
        )
    with pytest.raises(AssertionError, match="Unsupported AUTOGLUON override"):
        predictions.compute_predictions(
            {
                "subsample": None,
                "models": ["AUTOGLUON"],
                "model_overrides": {"AUTOGLUON": {"optimize": True}},
            }
        )
    with pytest.raises(AssertionError, match="Unknown or retired model in model_overrides"):
        predictions.compute_predictions(
            {
                "subsample": None,
                "models": ["RF"],
                "model_overrides": {"AUTOGLUON_TYPO": {"presets": "extreme"}},
            }
        )
    with pytest.raises(AssertionError, match="AUTOGLUON presets must be a non-empty string"):
        predictions.compute_predictions(
            {
                "subsample": None,
                "models": ["AUTOGLUON"],
                "model_overrides": {"AUTOGLUON": {"presets": 123}},
            }
        )
    with pytest.raises(AssertionError, match="would leak validation statistics"):
        predictions.compute_predictions(
            {
                "subsample": None,
                "models": ["REALMLP"],
                "nan_policy": {"REALMLP": "median"},
            }
        )
    with pytest.raises(AssertionError, match="Unknown nan_policy"):
        predictions.compute_predictions(
            {"subsample": None, "models": ["RF"], "nan_policy": {"RF": "medain"}}
        )
    with pytest.raises(AssertionError, match="Unknown or retired model in nan_policy"):
        predictions.compute_predictions(
            {"subsample": None, "models": ["RF"], "nan_policy": {"TABICL": "median"}}
        )
    with pytest.raises(AssertionError, match="Non-canonical model key in model_overrides"):
        predictions.compute_predictions(
            {
                "subsample": None,
                "models": ["AUTOGLUON"],
                "model_overrides": {"autogluon": {"presets": "extreme"}},
            }
        )


def test_force_cpu_skips_gpu_hardware_requirement_in_preflight(monkeypatch, tmp_path):
    seen = {}

    class StopError(RuntimeError):
        pass

    def fake_hw(*, gpu_required):
        seen["gpu_required"] = gpu_required
        raise StopError("checked hardware")

    monkeypatch.setenv("TABBENCH_FORCE_CPU", "1")
    monkeypatch.setattr(predictions, "check_reference_hardware", fake_hw)
    with pytest.raises(StopError):
        predictions.compute_predictions(
            {"subsample": None, "models": ["XGB"], "output_dir": str(tmp_path)}
        )
    assert seen["gpu_required"] is False


def test_estimator_rejects_duplicate_features_and_mislabeled_proba_dataframe():
    dup_train = pd.DataFrame([[0.0, 1.0, 0], [1.0, 0.0, 1]], columns=["x", "x", "target"])
    with pytest.raises(AssertionError, match="Duplicate columns"):
        EstimatorModel(estimator_factory("RF"), TaskType.Classification, num_cpus=1).fit(dup_train)

    train = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "target": ["a", "b", "a", "b"]})
    test = pd.DataFrame({"x": [0.5, 2.5]}, index=[10, 20])

    class DupFrameProba:
        def fit(self, X, y):
            self.classes_ = np.array([0, 1])
            return self

        def predict_proba(self, X):
            return pd.DataFrame([[0.4, 0.6], [0.7, 0.3]], index=X.index, columns=[1, 1])

    model = EstimatorModel(lambda task, **kw: DupFrameProba(), TaskType.Classification, num_cpus=1)
    model.fit(train)
    with pytest.raises(AssertionError, match="duplicates"):
        model.predict_proba(test)

    class ReversedIndexProba:
        def fit(self, X, y):
            self.classes_ = np.array([0, 1])
            return self

        def predict_proba(self, X):
            return pd.DataFrame([[0.4, 0.6], [0.7, 0.3]], index=X.index[::-1], columns=[0, 1])

    rev_model = EstimatorModel(
        lambda task, **kw: ReversedIndexProba(), TaskType.Classification, num_cpus=1
    )
    rev_model.fit(train)
    with pytest.raises(AssertionError, match="index is misaligned"):
        rev_model.predict_proba(test)


def test_selection_split_handles_overlapping_group_cycles_and_rare_iid_classes():
    # Grouped counterexample: g0={0,2}, g1={0}, g2={1,2}, g3={1} -> feasible split {g0,g3}/{g1,g2}.
    groups = pd.Series(["g0", "g0", "g1", "g1", "g2", "g2", "g3", "g3"])
    frame = pd.DataFrame({"x": np.arange(8, dtype=float), "target": [0, 2, 0, 0, 1, 2, 1, 1]})
    spec = {"validation_fraction": 0.2, "seed": 0}
    tr, va = selection_split(frame, groups, spec, True)
    assert set(groups.iloc[tr]).isdisjoint(groups.iloc[va])
    assert set(frame["target"].iloc[tr]) == {0, 1, 2} == set(frame["target"].iloc[va])

    # Ten disjoint 4-group paths where each edge has its own class.
    path_groups, path_targets = [], []
    cls_id = 0
    for comp in range(10):
        g = [f"c{comp}_g{i}" for i in range(4)]
        c0, c1, c2 = cls_id, cls_id + 1, cls_id + 2
        cls_id += 3
        for grp, lbl in (
            (g[0], c0),
            (g[1], c0),
            (g[1], c1),
            (g[2], c1),
            (g[2], c2),
            (g[3], c2),
        ):
            path_groups.append(grp)
            path_targets.append(lbl)
    path_frame = pd.DataFrame(
        {"x": np.arange(len(path_targets), dtype=float), "target": path_targets}
    )
    tr_p, va_p = selection_split(path_frame, pd.Series(path_groups), spec, True)
    assert set(pd.Series(path_groups).iloc[tr_p]).isdisjoint(pd.Series(path_groups).iloc[va_p])
    assert (
        set(path_frame["target"].iloc[tr_p])
        == set(path_targets)
        == set(path_frame["target"].iloc[va_p])
    )

    # Two-group holdout with validation_fraction=0.8 must clamp to 1 validation group cleanly.
    two_grp = pd.Series(["g0", "g0", "g1", "g1"])
    two_frame = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "target": [0, 1, 0, 1]})
    tr2, va2 = selection_split(two_frame, two_grp, {"validation_fraction": 0.8, "seed": 0}, True)
    assert set(two_grp.iloc[tr2]).isdisjoint(two_grp.iloc[va2])
    assert set(two_frame["target"].iloc[tr2]) == {0, 1} == set(two_frame["target"].iloc[va2])

    # IID counterexamples: 18 class-0 rows and 2 class-1 rows with 20% and 80% validation.
    iid_frame = pd.DataFrame({"x": np.arange(20, dtype=float), "target": [0] * 18 + [1, 1]})
    for frac, expected_val in ((0.2, 4), (0.8, 16)):
        tr_iid, va_iid = selection_split(
            iid_frame, None, {"validation_fraction": frac, "seed": 0}, True
        )
        assert len(va_iid) == expected_val and len(tr_iid) == 20 - expected_val
        assert (
            set(iid_frame["target"].iloc[tr_iid]) == {0, 1} == set(iid_frame["target"].iloc[va_iid])
        )


def test_public_display_and_category_preserve_retired_historical_models():
    assert MODEL_DISPLAY["TABDPT"] == "TabDPT"
    assert MODEL_CATEGORY["TABDPT"] == "Tabular Foundation"
    assert MODEL_DISPLAY["MITRA"] == "MITRA"
    assert MODEL_CATEGORY["CAT"] == "Gradient Boosting"


def test_zero_autogluon_imports_in_peer_codepaths():
    root = Path(__file__).resolve().parents[1] / "src/tabbench_bio"
    files = list((root / "models").glob("*.py")) + [
        root / "predictions.py",
        root / "doctor.py",
        root / "model_run.py",
        root / "tuning.py",
        root / "model_registry.py",
        root / "time_budget.py",
    ]
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("autogluon"), f"{path}: imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("autogluon"), f"{path}: imports {node.module}"
    for key, spec in MODEL_REGISTRY.items():
        if key != "AUTOGLUON":
            assert spec.estimator is not None


def _setup_prediction_run(monkeypatch, tmp_path, debug_config, key, frames):
    class Benchmark:
        _key_list = [name for name, _ in frames]
        _task_type_list = [TaskType.Classification] * len(frames)

        def __len__(self):
            return len(frames)

        def __iter__(self):
            for name, (train, test) in frames:
                yield train, test, name, TaskType.Classification

    debug_config.update(
        output_dir=str(tmp_path / "run"), models=["DUMMY", key], train_subsample=None
    )
    repository = ResultRepository(debug_config["output_dir"], debug_config)
    for name, (_, test) in frames:
        classes = sorted(test["target"].unique())
        repository.write(
            {
                "dataset": name,
                "model": "DUMMY",
                "status": "pass",
                "reason": "",
                "task_type": "classification",
            },
            seed=0,
            prediction=test[["target"]],
            ground_truth=test[["target"]],
            probability=pd.DataFrame(1.0 / len(classes), index=test.index, columns=classes),
        )
    monkeypatch.setattr(predictions, "configure_benchmark", lambda config: Benchmark())
    monkeypatch.setattr(predictions, "get_seeds", lambda config: [0])
    monkeypatch.setattr(predictions, "_set_global_seeds", lambda seed: None)


def test_external_service_unavailable_leaves_splits_pending_and_halts_model(
    monkeypatch, tmp_path, debug_config
):
    train, test = _clf_data(n=20, n_classes=2, with_nan=False)
    _setup_prediction_run(
        monkeypatch,
        tmp_path,
        debug_config,
        "TABPFN-V4-API",
        [("ds_0", (train, test)), ("ds_1", (train, test))],
    )
    calls = []

    class OutageEstimator:
        def fit(self, X, y):
            calls.append(len(X))
            raise ExternalServiceUnavailableError("quota exhausted")

    monkeypatch.setattr(
        predictions, "estimator_factory", lambda key: lambda task, **kw: OutageEstimator()
    )
    predictions.compute_predictions(debug_config)
    repo = ResultRepository(debug_config["output_dir"], debug_config)
    assert repo.current(0, "ds_0", "TABPFN-V4-API") is None
    assert repo.current(0, "ds_1", "TABPFN-V4-API") is None
    assert len(calls) == 1


def test_model_limit_error_and_hard_max_cells_record_design_skips(
    monkeypatch, tmp_path, debug_config
):
    train, test = _clf_data(n=20, n_classes=2, with_nan=False)
    _setup_prediction_run(
        monkeypatch,
        tmp_path,
        debug_config,
        "TABPFN-V4-API",
        [("ds_cells", (train, test)), ("ds_classes", (train, test))],
    )

    class LimitEstimator:
        def fit(self, X, y):
            raise ModelLimitError("too many classes", reason="class_limit")

    monkeypatch.setattr(
        predictions, "estimator_factory", lambda key: lambda task, **kw: LimitEstimator()
    )
    predictions.compute_predictions(debug_config)
    repo = ResultRepository(debug_config["output_dir"], debug_config)
    assert (
        repo.current(0, "ds_classes", "TABPFN-V4-API").status,
        repo.current(0, "ds_classes", "TABPFN-V4-API").reason,
    ) == ("skip", "class_limit")

    # Pre-fit hard_max_cells skip before instantiating EstimatorModel.
    orig_spec = MODEL_REGISTRY["TABPFN-V4-API"]
    tight_spec = orig_spec.__class__(**{**orig_spec.__dict__, "hard_max_cells": 10})
    monkeypatch.setitem(MODEL_REGISTRY, "TABPFN-V4-API", tight_spec)
    _setup_prediction_run(
        monkeypatch,
        tmp_path / "hard",
        debug_config,
        "TABPFN-V4-API",
        [("ds_big", (train, test))],
    )
    monkeypatch.setattr(
        predictions,
        "EstimatorModel",
        lambda *a, **kw: pytest.fail("hard_max_cells must skip before EstimatorModel"),
    )
    predictions.compute_predictions(debug_config)
    hard_repo = ResultRepository(debug_config["output_dir"], debug_config)
    attempt = hard_repo.current(0, "ds_big", "TABPFN-V4-API")
    assert (attempt.status, attempt.reason) == ("skip", "model_limit")


def test_tabpfn_v4_api_preflight_error_mapping_and_fit_timing(monkeypatch, tmp_path):
    assert MODEL_REGISTRY["TABPFN-V4-API"].required_packages == ("tabpfn_client",)
    assert MODEL_REGISTRY["TABPFN-V4-API"].hard_max_cells == 20_480_000_000

    fake_httpx = ModuleType("httpx")

    class FakeTransportError(Exception):
        pass

    fake_httpx.TransportError = FakeTransportError

    fake_errors = ModuleType("tabpfn_client.errors")
    for name in (
        "CappedRetryableServerError",
        "EmptyResponseError",
        "FitFailedError",
        "FittedModelNotFoundError",
        "PredictFailedError",
        "PredictionGoneError",
        "RetryableServerError",
    ):
        setattr(fake_errors, name, type(name, (Exception,), {}))

    class FakeStreamedServerError(Exception):
        def __init__(self, message: str, status_code: int):
            super().__init__(message)
            self.status_code = status_code

    fake_errors.StreamedServerError = FakeStreamedServerError

    fake_config = ModuleType("tabpfn_client.config")
    fake_config.CONNECTION_ERROR = RuntimeError("Could not connect to server")

    fake_client = ModuleType("tabpfn_client.client")

    class FakeServiceClient:
        token = None

        @classmethod
        def get_access_token(cls):
            return cls.token

    fake_client.ServiceClient = FakeServiceClient

    fake_service = ModuleType("tabpfn_client.service_wrapper")

    class FakeAuthClient:
        CACHED_TOKEN_FILE = tmp_path / "missing_token"

    fake_service.UserAuthenticationClient = FakeAuthClient

    fit_calls = []

    class FakeTabPFNClassifier:
        @classmethod
        def create_default_for_version(cls, version, **kwargs):
            assert version == "v4"
            assert kwargs["ignore_pretraining_limits"] is True
            return cls()

        def fit(self, X, y):
            fit_calls.append(len(X))
            self.classes_ = np.unique(y)
            self._timings = {"fit": {"fit_s": 0.4}, "predict": None}
            return self

        def predict_proba(self, X):
            self._timings = {"fit": {"fit_s": 0.4}, "predict": {"predict_s": 0.2}}
            return np.full((len(X), len(self.classes_)), 1.0 / len(self.classes_))

        def get_timings(self):
            return self._timings

    fake_pkg = ModuleType("tabpfn_client")
    fake_pkg.TabPFNClassifier = FakeTabPFNClassifier
    fake_pkg.TabPFNRegressor = FakeTabPFNClassifier

    for name, mod in (
        ("httpx", fake_httpx),
        ("tabpfn_client", fake_pkg),
        ("tabpfn_client.client", fake_client),
        ("tabpfn_client.config", fake_config),
        ("tabpfn_client.errors", fake_errors),
        ("tabpfn_client.service_wrapper", fake_service),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, "tabbench_bio.models.tabpfn_v4_api", raising=False)
    monkeypatch.delenv("TABPFN_TOKEN", raising=False)
    monkeypatch.delenv("TABBENCH_TABPFN4_CACHE", raising=False)

    with pytest.raises(ExternalServiceUnavailableError, match="No TabPFN access token"):
        verify_estimator("TABPFN-V4-API")

    monkeypatch.setenv("TABPFN_TOKEN", "test-token")
    verify_estimator("TABPFN-V4-API")

    mod = importlib.import_module("tabbench_bio.models.tabpfn_v4_api")
    for err in (
        fake_config.CONNECTION_ERROR,
        fake_errors.PredictFailedError("503"),
        fake_errors.StreamedServerError("stream failed", 503),
        TimeoutError("poll timed out"),
        RuntimeError("No TabPFN access token found."),
        RuntimeError("Download permanently failed: 503"),
    ):
        assert isinstance(mod._translate_sdk_error(err), ExternalServiceUnavailableError)

    cls_err = mod._translate_sdk_error(
        ValueError(
            "Number of classes 12 exceeds the maximal number of 10 classes supported by TabPFN."
        )
    )
    assert isinstance(cls_err, ModelLimitError) and cls_err.reason == "class_limit"
    for msg in (
        "The training upload has 99 cells, exceeding the maximum of 10.",
        "Not even one test row fits in a predict call: too wide",
    ):
        lim_err = mod._translate_sdk_error(ValueError(msg))
        assert isinstance(lim_err, ModelLimitError) and lim_err.reason == "model_limit"

    train, test = _clf_data(n=20, n_classes=2, with_nan=False)
    live = EstimatorModel(mod.create_model, TaskType.Classification, num_cpus=1)
    live.fit(train)
    assert len(fit_calls) == 1
    assert "train_time_s" in live.get_fit_stats()
    assert live.get_fit_stats()["api_timings"]["fit"] == {"fit_s": 0.4}
    live.predict_proba(test)
    assert live.get_fit_stats()["api_timings"]["predict"] == {"predict_s": 0.2}

    monkeypatch.setenv("TABBENCH_TABPFN4_CACHE", str(tmp_path / "api_cache"))
    cached_miss = EstimatorModel(mod.create_model, TaskType.Classification, num_cpus=1)
    cached_miss.fit(train)
    cached_miss.predict_proba(test)
    assert len(fit_calls) == 2
    assert "train_time_s" in cached_miss.get_fit_stats()
    assert "inference_time_s" in cached_miss.get_fit_stats()

    cached_hit = EstimatorModel(mod.create_model, TaskType.Classification, num_cpus=1)
    cached_hit.fit(train)
    cached_hit.predict_proba(test)
    assert len(fit_calls) == 2
    assert cached_hit.get_fit_stats()["reused_prediction"] is True
    assert cached_hit.get_fit_stats()["train_time_s"] == cached_miss.get_fit_stats()["train_time_s"]
