"""Prediction generation step for the benchmark pipeline (Step 1).

Trains each (model, dataset, seed) combination and commits predictions to a
transactional writer bundle. Supports resume from all available bundles unless
``overwrite=True``. Measures train/inference time, peak memory, GPU power
(pynvml), and CPU energy (Intel RAPL).

Usage
-----
::

    from tabbench_bio.config import load_config
    from tabbench_bio.predictions import compute_predictions

    config = load_config("configs/benchmark_v0.1.json")
    compute_predictions(config)
"""

import copy
import gc
import importlib.util
import json
import logging
import os
import random
import shutil
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import cache
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import psutil as _psutil
from tqdm import tqdm

from tabbench_bio.benchmark import configure_benchmark
from tabbench_bio.config import resolve_nan_policy
from tabbench_bio.coverage import DESIGN_SKIPS
from tabbench_bio.dataset import TaskType
from tabbench_bio.exclusions import materialize_dummy_skips, materialize_exclusions
from tabbench_bio.gpu_exclusivity import (
    GpuContentionError,
    assert_exclusive_from_environment,
)
from tabbench_bio.io_utils import atomic_write_json
from tabbench_bio.logging_utils import LOG_FORMAT, log_has_memory_failure, run_file_logger
from tabbench_bio.model_registry import (
    MODEL_REGISTRY,
    REGULAR_MAX_FEATURES,
    canonical_model_key,
)
from tabbench_bio.models.estimator import EstimatorModel, estimator_factory, resolve_num_cpus
from tabbench_bio.models.external_service import (
    ExternalServiceUnavailableError,
    ModelLimitError,
)
from tabbench_bio.models.tuned import TunedModel
from tabbench_bio.resource_guard import check_reference_hardware
from tabbench_bio.result_store import ResultRepository, StoredAttempt, is_slurm_oom
from tabbench_bio.seeds import get_seeds
from tabbench_bio.split_manifest import validate_prepared
from tabbench_bio.time_budget import UnitTimeoutError, _time_budget
from tabbench_bio.tuning import tuning_fingerprint

logger = logging.getLogger(__name__)


def _load_autogluon_model():
    """Import the optional AutoGluon reference wrapper lazily."""
    return import_module("tabbench_bio.model").AutoGluonModel


def _autogluon_memory_errors() -> tuple[type[BaseException], ...]:
    if "autogluon.core.utils.exceptions" not in sys.modules:
        return ()
    module = sys.modules["autogluon.core.utils.exceptions"]
    return (module.NotEnoughCudaMemoryError, module.NotEnoughMemoryError)


# Models whose upstream package implements classification only: a regression unit for one of
# these is excluded by design (``classification_only``), not counted as a model failure.
CLASSIFICATION_ONLY_MODELS = {
    key for key, spec in MODEL_REGISTRY.items() if "regression" not in spec.supported_tasks
}
# Bump only when memory handling changes materially. OOMs written by an older version are
# retried once; current-version OOMs remain terminal on ordinary restarts.
MEMORY_RETRY_VERSION = 1
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def _set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _assert_ground_truth_frame_compatible(saved: pd.DataFrame, data_test: pd.DataFrame) -> None:
    """Refuse to reuse results if a bundled held-out target has changed."""
    expected = data_test[["target"]].sort_index()
    # CSV inference converts numeric-looking string class labels (for example
    # OpenML-1084's "1", "2", "3") to integers. Normalize only when the in-memory
    # target is genuinely string-valued; numeric regression targets retain strict
    # numeric comparison semantics.
    expected_non_null = expected["target"].dropna()
    if (
        not expected_non_null.empty
        and expected_non_null.map(lambda value: isinstance(value, str)).all()
    ):
        saved = saved.copy()
        expected = expected.copy()
        saved["target"] = saved["target"].astype("string")
        expected["target"] = expected["target"].astype("string")
    pd.testing.assert_frame_equal(saved, expected, check_dtype=False)


def _stored_predictions_are_valid(
    repository: ResultRepository,
    attempt: StoredAttempt,
    data_test: pd.DataFrame,
    task_type: TaskType,
) -> bool:
    """Validate bundled result structure before treating a pass as complete."""
    try:
        expected_index = data_test.sort_index().index
        prediction = repository.dataframe(attempt, "prediction")
        ground_truth = repository.dataframe(attempt, "ground_truth")
        if prediction is None or ground_truth is None:
            return False
        prediction = prediction.sort_index()
        ground_truth = ground_truth.sort_index()
        if "target" not in prediction or not prediction.index.equals(expected_index):
            return False
        _assert_ground_truth_frame_compatible(ground_truth, data_test)
        if task_type == TaskType.Classification:
            probability = repository.dataframe(attempt, "probability")
            if probability is None:
                return False
            probability = probability.sort_index()
            if probability.empty or not probability.index.equals(expected_index):
                return False
        return True
    except (AssertionError, OSError, ValueError, pd.errors.ParserError):
        return False


def _is_current_memory_failure_record(
    record: dict, current_model_limit: dict | None = None
) -> bool:
    current_oom = (
        "reason" in record
        and record["reason"] in {"fit_oom", "inference_oom"}
        and "memory_retry_version" in record
        and record["memory_retry_version"] == MEMORY_RETRY_VERSION
    )
    current_prior = (
        current_model_limit is not None
        and "enforce_memory_prior" in current_model_limit
        and current_model_limit["enforce_memory_prior"]
        and record.get("reason") == "model_limit"
        and record.get("memory_prior_max_cells") == current_model_limit["max_cells"]
        and record.get("memory_prior_version") == current_model_limit["memory_prior_version"]
    )
    return is_slurm_oom(record) or current_oom or current_prior


def _memory_prior_skip_details(
    model_limits: dict,
    model_name: str,
    n_train: int,
    n_features: int,
) -> dict | None:
    """Return a calibrated pre-fit skip when this unit exceeds a model's safe boundary."""
    assert n_train > 0 and n_features > 0
    if model_name not in model_limits:
        return None
    prior = model_limits[model_name]
    # Frozen configs written before memory priors became advisory contain only
    # ``max_cells``. Treat absence of an explicit opt-in as advisory so an old run can
    # continue under newer code without turning historical observations into skips.
    if "enforce_memory_prior" not in prior or not prior["enforce_memory_prior"]:
        return None
    max_cells = prior["max_cells"]
    prior_version = prior["memory_prior_version"]
    assert isinstance(max_cells, int) and max_cells > 0
    assert isinstance(prior_version, int) and prior_version > 0
    assert prior["enforce_memory_prior"] is True
    required_cells = n_features * n_train
    if required_cells <= max_cells:
        return None
    return {
        "n_features": n_features,
        "required_cells": required_cells,
        "memory_prior_max_cells": max_cells,
        "memory_prior_version": prior_version,
        "recommended_max_n_train": max_cells // n_features,
    }


# ---------------------------------------------------------------------------
# Memory tracking
# ---------------------------------------------------------------------------


class _PsutilMemoryTracker:
    _POLL_S = 0.05

    def __init__(self):
        self._peak_mb = 0.0
        self._stop = threading.Event()
        self._thread = None

    def _poll(self):
        proc = _psutil.Process()
        while not self._stop.is_set():
            try:
                rss = proc.memory_info().rss / (1024**2)
                if rss > self._peak_mb:
                    self._peak_mb = rss
            except Exception:
                break
            self._stop.wait(self._POLL_S)

    def __enter__(self):
        self._stop.clear()
        self._peak_mb = _psutil.Process().memory_info().rss / (1024**2)
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)

    @property
    def peak_mb(self) -> float:
        return round(self._peak_mb, 2)


def _memory_tracker():
    return _PsutilMemoryTracker()


# ---------------------------------------------------------------------------
# Power / energy tracking
# ---------------------------------------------------------------------------

try:
    import pynvml as _pynvml

    _pynvml.nvmlInit()
    _HAS_PYNVML = True
except Exception:
    _pynvml = None
    _HAS_PYNVML = False

_RAPL_PATH = "/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj"
_RAPL_MAX_PATH = "/sys/class/powercap/intel-rapl/intel-rapl:0/max_energy_range_uj"


def _read_rapl():
    try:
        with open(_RAPL_PATH) as f:
            return int(f.read().strip())
    except Exception:
        return None


_HAS_RAPL = os.path.isfile(_RAPL_PATH) and _read_rapl() is not None


def _visible_gpu_handle():
    import torch

    if not torch.cuda.is_available():
        return None
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    uuid = str(device.uuid)
    if not uuid.startswith(("GPU-", "MIG-")):
        uuid = "GPU-" + uuid
    return _pynvml.nvmlDeviceGetHandleByUUID(uuid)


@cache
def _gpu_power_handle(process_id: int):
    if not _HAS_PYNVML:
        return None
    try:
        return _visible_gpu_handle()
    except (ImportError, AttributeError, RuntimeError, _pynvml.NVMLError) as exc:
        logger.warning("GPU power measurement unavailable: %s", exc)
        return None


_CUDA_WARMED = False


def _warmup_cuda() -> None:
    """Initialize the CUDA context once per process before timed GPU fits."""
    global _CUDA_WARMED
    if _CUDA_WARMED or importlib.util.find_spec("torch") is None:
        return
    import torch

    if torch.cuda.is_available():
        torch.zeros(1, device="cuda")
        torch.cuda.synchronize()
        _CUDA_WARMED = True


def _cuda_sync() -> None:
    """Wait for queued CUDA work to finish before stopping fit or inference timers."""
    if "torch" in sys.modules:
        torch_mod = sys.modules["torch"]
        if torch_mod.cuda.is_available():
            torch_mod.cuda.synchronize()


class _PowerTracker:
    _POLL_S = 0.1

    def __init__(self):
        self._gpu_samples: list[float] = []
        self._gpu_handle = None
        self._elapsed_s = 0.0
        self._cpu_energy_j: float | None = None
        self._stop = threading.Event()
        self._thread = None

    def _poll_gpu(self):
        while not self._stop.is_set():
            try:
                mw = _pynvml.nvmlDeviceGetPowerUsage(self._gpu_handle)
                self._gpu_samples.append(mw / 1000.0)
            except Exception:
                pass
            self._stop.wait(self._POLL_S)

    def __enter__(self):
        self._start = time.perf_counter()
        self._gpu_samples = []
        self._gpu_handle = _gpu_power_handle(os.getpid())
        if self._gpu_handle is not None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._poll_gpu, daemon=True)
            self._thread.start()
        self._cpu_start = _read_rapl() if _HAS_RAPL else None
        return self

    def __exit__(self, *_):
        self._elapsed_s = time.perf_counter() - self._start
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        if _HAS_RAPL and self._cpu_start is not None:
            end = _read_rapl()
            if end is not None:
                delta = end - self._cpu_start
                if delta < 0:
                    try:
                        with open(_RAPL_MAX_PATH) as f:
                            delta += int(f.read().strip())
                    except Exception:
                        pass
                self._cpu_energy_j = delta / 1e6

    @property
    def gpu_mean_power_w(self):
        return (
            round(sum(self._gpu_samples) / len(self._gpu_samples), 2) if self._gpu_samples else None
        )

    @property
    def gpu_energy_j(self):
        if self._gpu_samples and self._elapsed_s > 0:
            return round(sum(self._gpu_samples) / len(self._gpu_samples) * self._elapsed_s, 2)
        return None

    @property
    def cpu_energy_j(self):
        return round(self._cpu_energy_j, 2) if self._cpu_energy_j is not None else None


# ---------------------------------------------------------------------------
# Per-model NaN handling
# ---------------------------------------------------------------------------

#: Valid per-model missing-value policies. ``native``/``none`` keep NaNs so the model
#: (or AutoGluon's internal pipeline) handles them; the rest fill from *training*
#: statistics. The benchmark's drop-high-missing + variance cap run upstream and are
#: shared across models; only this fill step is per-model.
_NAN_POLICIES = ("native", "none", "median", "mean", "zero")


def _apply_nan_policy(
    train: pd.DataFrame, test: pd.DataFrame, policy: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fill feature NaNs per *policy*, fitting fill values on TRAIN only (no leakage).

    ``native``/``none`` is a no-op — NaNs are left for the model / AutoGluon to handle
    internally. ``median``/``mean`` fill from the training-column statistic; ``zero``
    fills with 0. The identical per-column fill is applied to *test*. Returns new frames
    (originals untouched); the label column is never imputed.
    """
    if policy in ("native", "none"):
        return train, test
    if policy not in _NAN_POLICIES:
        raise ValueError(f"Unknown nan policy {policy!r}; expected one of {_NAN_POLICIES}.")

    assert train.columns.is_unique and test.columns.is_unique, (
        "Feature frames must have unique column names"
    )
    assert "target" in train.columns, "Training frame must contain a 'target' column"
    num_cols = list(train.drop(columns="target").select_dtypes(include=[np.number]).columns)
    if not num_cols:
        return train, test
    train_arr = train[num_cols].to_numpy(dtype=float, copy=True)
    if policy == "zero":
        fill_vals = np.zeros(len(num_cols), dtype=float)
    else:
        fill_vals = np.zeros(len(num_cols), dtype=float)
        non_empty = ~np.isnan(train_arr).all(axis=0)
        if non_empty.any():
            if policy == "median":
                fill_vals[non_empty] = np.nanmedian(train_arr[:, non_empty], axis=0)
            else:  # "mean"
                fill_vals[non_empty] = np.nanmean(train_arr[:, non_empty], axis=0)
    assert np.isfinite(fill_vals).all(), "Non-finite NaN fill values"

    def _fill_numeric(
        frame: pd.DataFrame, cols: list[str], vals: np.ndarray, data: np.ndarray | None = None
    ) -> pd.DataFrame:
        if not cols:
            return frame.copy()
        arr = frame[cols].to_numpy(dtype=float, copy=True) if data is None else data
        mask = np.isnan(arr)
        if not mask.any():
            return frame.copy()
        np.copyto(arr, np.broadcast_to(vals, arr.shape), where=mask)
        filled = pd.DataFrame(arr, index=frame.index, columns=cols)
        col_set = set(cols)
        other_cols = [c for c in frame.columns if c not in col_set]
        if not other_cols:
            return filled
        return pd.concat([frame[other_cols], filled], axis=1)[frame.columns]

    train = _fill_numeric(train, num_cols, fill_vals, data=train_arr)
    test_idx = [i for i, c in enumerate(num_cols) if c in test.columns]
    test_cols = [num_cols[i] for i in test_idx]
    test = _fill_numeric(test, test_cols, fill_vals[test_idx])
    return train, test


# ---------------------------------------------------------------------------
# Adaptive inference batching
# ---------------------------------------------------------------------------


def _is_cuda_oom(error: BaseException) -> bool:
    """Return whether *error* or its explicit cause is a CUDA OOM."""
    current: BaseException | None = error
    while current is not None:
        if "cuda out of memory" in str(current).lower():
            return True
        try:
            import torch

            if isinstance(current, torch.cuda.OutOfMemoryError):
                return True
        except ImportError:
            pass
        current = current.__cause__
    return False


def _is_stage_oom(error: BaseException, stage: str, active_log_path: str) -> bool:
    """Recognise typed memory errors and AutoGluon's generic fit wrapper."""
    return (
        isinstance(error, _autogluon_memory_errors())
        or _is_cuda_oom(error)
        or (
            stage == "fit"
            and "no models were trained successfully" in str(error).lower()
            and log_has_memory_failure(active_log_path)
        )
    )


def _clear_cuda_after_oom() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _predict_with_oom_batching(
    predict_fn,
    data_test: pd.DataFrame,
) -> tuple[pd.Series | pd.DataFrame, int, int]:
    """Predict in order, halving the query batch after a CUDA OOM.

    The first attempt uses the complete test set. Halving continues until a
    batch succeeds or batch size one also OOMs. Every retry remains inside the
    caller's inference time budget. Training data and model state are unchanged.
    """
    assert len(data_test) > 0, "Cannot predict an empty test set."

    batch_size = len(data_test)
    oom_retries = 0
    while True:
        chunks = []
        try:
            for start in range(0, len(data_test), batch_size):
                stop = min(start + batch_size, len(data_test))
                chunks.append(predict_fn(data_test.iloc[start:stop]))
            predictions = pd.concat(chunks)
            assert predictions.index.equals(data_test.index), (
                "Batched prediction changed the test-row index or order."
            )
            return predictions, batch_size, oom_retries
        except Exception as error:
            if not _is_cuda_oom(error) or batch_size == 1:
                raise
            previous_batch_size = batch_size
            batch_size = max(1, batch_size // 2)
            oom_retries += 1
            del chunks
            _clear_cuda_after_oom()
            logger.warning(
                "CUDA OOM during inference; reducing query batch from %d to %d (retry %d).",
                previous_batch_size,
                batch_size,
                oom_retries,
            )


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------


@contextmanager
def _timed():
    t = [0.0]
    start = time.perf_counter()
    try:
        yield t
    finally:
        t[0] = time.perf_counter() - start


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def prepare_splits(config, seed_index: int | None = None):
    """Materialize every train/test split into the on-disk cache (no model fitting).

    Run once, single-threaded, before launching multi-GPU shard workers. The processed-split
    cache is shared by all workers (same seed + param hash) but its pickle writes are not
    concurrency safe, so the workers must only ever *read* it. Iterating the benchmark
    computes and caches each split (see ``TabBenchBio.__getitem__``); here we exhaust the
    iterator and discard the data, leaving a fully warmed cache for the parallel workers.
    """
    logger.info("=" * 60 + "\nSTEP 0: Preparing (caching) dataset splits")
    seeds = get_seeds(config)
    if seed_index is not None:
        seeds = [seeds[seed_index]]
    for seed in seeds:
        logger.info("--- Seed %s (prepare) ---", seed)
        config["random_state"] = seed
        _set_global_seeds(seed)
        benchmark = configure_benchmark(config)
        n_cached = sum(1 for _ in benchmark)
        logger.info("Cached %d split(s) for seed %s", n_cached, seed)


def compute_predictions(
    config,
    seed_index: int | None = None,
    overwrite: bool = False,
    reverse: bool = False,
    num_shards: int = 1,
    shard_index: int = 0,
):
    """Train all models and commit their outputs to this host's writer bundle.

    Parameters
    ----------
    config : dict
        Loaded benchmark configuration.
    seed_index : int | None
        Run only this zero-based seed index (for parallel seed execution).
    overwrite : bool
        Re-run even when a passing attempt already exists. The new artifact must be
        identical; changed implementations require a new experiment directory.
    reverse : bool
        Iterate datasets in reverse order (useful for forward+reverse parallel jobs).
    num_shards, shard_index : int
        Assign each dataset and all its models to one of ``num_shards`` workers using
        its index in the original dataset roster. Used for multi-GPU
        execution — launch one worker per GPU (each pinned with ``CUDA_VISIBLE_DEVICES``)
        with the same ``num_shards`` and a distinct ``shard_index``. The cell ordering is
        deterministic, so workers partition the grid without overlap. Warm the split cache
        first (``--step prepare``) so the workers only read it (the cache is not concurrency
        safe to write). Processes on one host serialize transactions into one writer bundle;
        bundles from different hosts are consolidated later.
    """
    config = copy.deepcopy(config)
    # Kept in frozen configs; per-model training subsampling was removed.
    assert config["subsample"] is None, "Per-model subsampling is no longer supported"
    config["models"] = list(dict.fromkeys(["DUMMY", *config["models"]]))
    if num_shards < 1 or not (0 <= shard_index < num_shards):
        raise ValueError(f"invalid shard {shard_index}/{num_shards}")
    autogluon_model_cls = (
        _load_autogluon_model()
        if any(canonical_model_key(m) == "AUTOGLUON" for m in config["models"])
        else None
    )
    cpu_forced = "TABBENCH_FORCE_CPU" in os.environ and os.environ["TABBENCH_FORCE_CPU"] == "1"
    gpu_required = False
    model_tuning_cfg = config["model_tuning"] if "model_tuning" in config else {}
    model_overrides_cfg = config["model_overrides"] if "model_overrides" in config else {}
    assert isinstance(model_overrides_cfg, dict), "model_overrides must be a dictionary"
    for over_key, over_val in model_overrides_cfg.items():
        assert isinstance(over_val, dict), f"model_overrides[{over_key!r}] must be a dictionary"
        is_tuned_key = over_key in model_tuning_cfg
        over_parent = model_tuning_cfg[over_key]["base_model"] if is_tuned_key else over_key
        canonical_over = canonical_model_key(over_parent)
        assert is_tuned_key or over_key == canonical_over, (
            f"Non-canonical model key in model_overrides: {over_key!r} (expected {canonical_over!r})"
        )
        assert canonical_over in MODEL_REGISTRY, (
            f"Unknown or retired model in model_overrides: {over_key!r}"
        )
        if canonical_over == "AUTOGLUON":
            unsupported = set(over_val) - {"presets", "ensemble"}
            assert not unsupported, f"Unsupported AUTOGLUON override(s): {sorted(unsupported)}"
            assert "ensemble" not in over_val or over_val["ensemble"] is True, (
                "AUTOGLUON does not support ensemble=false"
            )
            if "presets" in over_val:
                assert isinstance(over_val["presets"], str) and over_val["presets"].strip(), (
                    f"AUTOGLUON presets must be a non-empty string, got {over_val['presets']!r}"
                )
        else:
            assert not over_val, (
                f"Model overrides are only supported for AUTOGLUON, got {over_key}: {over_val}"
            )
    if "nan_policy" in config and config["nan_policy"] is not None:
        nan_policies = config["nan_policy"]
        assert isinstance(nan_policies, dict), "nan_policy must be a dictionary or null"
        for pol_key, pol_val in nan_policies.items():
            assert pol_val in _NAN_POLICIES, (
                f"Unknown nan_policy for {pol_key!r}: {pol_val!r} (valid: {sorted(_NAN_POLICIES)})"
            )
            if pol_key != "default":
                is_tuned_pol = pol_key in model_tuning_cfg
                pol_parent = model_tuning_cfg[pol_key]["base_model"] if is_tuned_pol else pol_key
                canonical_pol = canonical_model_key(pol_parent)
                assert is_tuned_pol or pol_key == canonical_pol, (
                    f"Non-canonical model key in nan_policy: {pol_key!r} (expected {canonical_pol!r})"
                )
                assert canonical_pol in MODEL_REGISTRY, (
                    f"Unknown or retired model in nan_policy: {pol_key!r}"
                )
    for key in config["models"]:
        parent = model_tuning_cfg[key]["base_model"] if key in model_tuning_cfg else key
        canonical_parent = canonical_model_key(parent)
        assert canonical_parent in MODEL_REGISTRY, (
            f"Unknown or retired model {key!r} (base {canonical_parent!r})"
        )
        spec = MODEL_REGISTRY[canonical_parent]
        # A tuned parent may also hold out rows inside each candidate fit.
        if spec.inner_validation:
            nan_pol_cfg = resolve_nan_policy(config, key)
            assert nan_pol_cfg in ("native", "none", "zero"), (
                f"{key} uses internal validation; outer nan_policy={nan_pol_cfg!r} "
                f"would leak validation statistics"
            )
        if spec.device == "gpu" and not cpu_forced:
            gpu_required = True
    allocation = check_reference_hardware(gpu_required=gpu_required)
    logger.info("=" * 60 + "\nSTEP 1: Computing Predictions")

    _gpu_power_handle(os.getpid())
    mem_backend = "psutil"
    output_dir = config["output_dir"]
    repository = ResultRepository(output_dir, config)
    active_split = (
        Path(os.environ["TABBENCH_ACTIVE_SPLIT"]) if "TABBENCH_ACTIVE_SPLIT" in os.environ else None
    )
    guarded_gpu = "TABBENCH_BIO_GPU_GUARD_TOKEN" in os.environ and bool(
        os.environ["CUDA_VISIBLE_DEVICES"]
    )

    def record_skip(seed, key, model_name, n_train, n_test, reason, error, **details):
        assert reason in DESIGN_SKIPS, reason
        record = {
            "dataset": key,
            "model": model_name,
            "n_train_samples": n_train,
            "n_test_samples": n_test,
            "status": "skip",
            "reason": reason,
            "error": error,
            "timestamp": datetime.now(UTC).isoformat(),
        }
        assert not set(record).intersection(details)
        specifications = config["model_tuning"] if "model_tuning" in config else {}
        if model_name in specifications:
            record["tuning"] = {
                "fingerprint": tuning_fingerprint(specifications[model_name]),
                "specification": specifications[model_name],
                "status": "skipped",
            }
        record.update(details)
        repository.write(record, seed=seed)
        if model_name == "DUMMY":
            materialize_dummy_skips(repository, [seed], config["models"], [key])

    cache_dir = config["cache_dir"]
    autogluon_path = (
        os.path.join(cache_dir, "autogluon") if cache_dir else os.path.join(".cache", "autogluon")
    )
    if autogluon_model_cls is not None:
        os.makedirs(autogluon_path, exist_ok=True)

    seeds = get_seeds(config)
    if seed_index is not None:
        seeds = [seeds[seed_index]]

    model_names = config["models"]
    autogluon_time_limit = config["autogluon_time_limit"]
    autogluon_presets = config["autogluon_presets"]
    model_size_limits = config["model_limits"]
    model_overrides = config["model_overrides"]
    model_tuning = config["model_tuning"] if "model_tuning" in config else {}
    # Grid sample-axis budget for this cell; used to recognise cells whose budget exceeds
    # the data and are therefore duplicates of the full-sample cell.
    train_subsample = config["train_subsample"]

    # Per-model NaN handling: ``nan_policy`` maps model key -> fill policy, with an
    # optional "default" entry; unlisted models keep NaNs ("native") for AutoGluon to
    # impute internally. The fill is fit on each model's training split at predict time.
    nan_policy = config["nan_policy"]
    if nan_policy:
        logger.info("NaN handling policy: %s", nan_policy)

    unavailable_models: set[str] = set()

    for seed in seeds:
        if all(model_name in unavailable_models for model_name in model_names):
            break
        logger.info("--- Seed %s ---", seed)
        config["random_state"] = seed
        _set_global_seeds(seed)
        benchmark = configure_benchmark(config)

        # Assign ownership before exclusions or reversal can change dataset positions.
        owned = [
            (key, task)
            for index, (key, task) in enumerate(
                zip(benchmark._key_list, benchmark._task_type_list, strict=True)
            )
            if index % num_shards == shard_index
        ]
        benchmark._key_list = [key for key, _ in owned]
        benchmark._task_type_list = [task for _, task in owned]
        excluded = materialize_exclusions(repository, [seed], model_names, benchmark._key_list)
        excluded |= materialize_dummy_skips(repository, [seed], model_names, benchmark._key_list)
        if excluded:
            benchmark._task_type_list = [
                task
                for key, task in zip(benchmark._key_list, benchmark._task_type_list)
                if key not in excluded
            ]
            benchmark._key_list = [key for key in benchmark._key_list if key not in excluded]

        validated_splits = set()
        if reverse:
            benchmark._key_list = list(reversed(benchmark._key_list))
            benchmark._task_type_list = list(reversed(benchmark._task_type_list))

        pbar = tqdm(total=len(benchmark) * len(model_names), desc=f"Seed {seed}")
        results = []

        # Keep DUMMY and every dependent model on the same shard for each split.
        for data_train, data_test, key, task_type in benchmark:
            if all(model_name in unavailable_models for model_name in model_names):
                break
            for model_name in model_names:
                pbar.set_description(f"Seed {seed} | {key} | {model_name}")
                if model_name in unavailable_models:
                    pbar.update(1)
                    continue
                if model_name != "DUMMY":
                    dummy = repository.current(seed, key, "DUMMY")
                    assert dummy is not None, f"DUMMY must run first: {seed}/{key}"
                    if dummy.status != "pass":
                        materialize_dummy_skips(repository, [seed], model_names, [key])
                        pbar.update(1)
                        continue

                if data_train is None or data_test is None:
                    record_skip(
                        seed,
                        key,
                        model_name,
                        None if data_train is None else len(data_train),
                        None if data_test is None else len(data_test),
                        "empty_split_after_filtering",
                        "Dataset filtering left no usable train or test split",
                    )
                    pbar.update(1)
                    continue

                if repository.split_manifest is not None and key not in validated_splits:
                    validate_prepared(
                        repository.split_manifest,
                        seed,
                        key,
                        data_train,
                        data_test,
                        check_versions=False,
                    )
                    validated_splits.add(key)

                # An empty train or test split can't be fit (AutoGluon's internal
                # holdout split raises on n_samples=0). Record the skip and move on with
                # a single line instead of letting fit() emit a full traceback.
                if len(data_train) == 0 or len(data_test) == 0:
                    logger.warning(
                        "Skipping %s / %s: empty split (train=%d, test=%d).",
                        key,
                        model_name,
                        len(data_train),
                        len(data_test),
                    )
                    record_skip(
                        seed,
                        key,
                        model_name,
                        len(data_train),
                        len(data_test),
                        "empty_split",
                        f"empty_split: train={len(data_train)}, test={len(data_test)}",
                    )
                    pbar.update(1)
                    continue

                # Duplicate grid cell: this cell's sample budget exceeds the data, so
                # _subsample_train was a no-op and the fit is byte-identical to the
                # full-sample cell's. Running it again would spend compute to produce a
                # second copy of one result, and reporting it would draw a learning curve
                # that appears to extend past the data and flatten there.
                if train_subsample is not None and len(data_train) < train_subsample:
                    record_skip(
                        seed,
                        key,
                        model_name,
                        len(data_train),
                        len(data_test),
                        "duplicate_cell",
                        f"duplicate_cell: only {len(data_train)} training rows available for "
                        f"train_subsample={train_subsample}; identical to the full-sample cell",
                    )
                    pbar.update(1)
                    continue

                parent = canonical_model_key(
                    model_tuning[model_name]["base_model"]
                    if model_name in model_tuning
                    else model_name
                )
                spec = MODEL_REGISTRY[parent]
                n_features = data_train.shape[1] - 1
                if spec.hard_max_cells is not None:
                    required_cells = max(len(data_train), len(data_test)) * n_features
                    if required_cells > spec.hard_max_cells:
                        record_skip(
                            seed,
                            key,
                            model_name,
                            len(data_train),
                            len(data_test),
                            "model_limit",
                            f"{parent} supports at most {spec.hard_max_cells} cells; "
                            f"split requires {required_cells}",
                            required_cells=required_cells,
                            hard_max_cells=spec.hard_max_cells,
                        )
                        pbar.update(1)
                        continue
                if task_type == TaskType.Classification and spec.max_classes is not None:
                    n_classes = pd.concat([data_train["target"], data_test["target"]]).nunique()
                    if n_classes > spec.max_classes:
                        record_skip(
                            seed,
                            key,
                            model_name,
                            len(data_train),
                            len(data_test),
                            "class_limit",
                            f"{parent} supports at most {spec.max_classes} classes; task has {n_classes}",
                        )
                        pbar.update(1)
                        continue

                # Skip classification-only models for regression datasets
                if task_type == TaskType.Regression and parent in CLASSIFICATION_ONLY_MODELS:
                    record_skip(
                        seed,
                        key,
                        model_name,
                        len(data_train),
                        len(data_test),
                        "classification_only",
                        f"{model_name} only supports classification tasks",
                    )
                    pbar.update(1)
                    continue

                # Skip constant-target datasets for regression
                if task_type == TaskType.Regression:
                    assert "target" in data_train.columns
                    if data_train["target"].std() == 0:
                        record_skip(
                            seed,
                            key,
                            model_name,
                            len(data_train),
                            len(data_test),
                            "constant_target",
                            "constant_target: all training target values are equal",
                        )
                        pbar.update(1)
                        continue

                current_model_limit = (
                    model_size_limits[model_name] if model_name in model_size_limits else None
                )
                prior = repository.current(seed, key, model_name)
                if prior is not None and model_name in model_tuning:
                    assert "tuning" in prior.record and prior.record["tuning"]["fingerprint"] == (
                        tuning_fingerprint(model_tuning[model_name])
                    ), "Tuning protocol changed; use a new model key and output directory"
                prior_pass = prior is not None and prior.status == "pass"
                prior_current_memory_failure = (
                    prior is not None
                    and _is_current_memory_failure_record(prior.record, current_model_limit)
                )
                already_complete = prior_pass and _stored_predictions_are_valid(
                    repository, prior, data_test, task_type
                )
                if already_complete and not overwrite:
                    pbar.update(1)
                    continue
                # Start from the observed-safe sample region instead of spending a full fit
                # on a unit already beyond this model's calibrated feature x row boundary.
                # A saved pass remains authoritative, while --overwrite deliberately bypasses
                # the prior so a changed implementation can probe and recalibrate it.
                memory_skip = _memory_prior_skip_details(
                    model_size_limits, model_name, len(data_train), n_features
                )
                if memory_skip is not None and not overwrite and not prior_pass:
                    max_cells = memory_skip["memory_prior_max_cells"]
                    record_skip(
                        seed,
                        key,
                        model_name,
                        len(data_train),
                        len(data_test),
                        "model_limit",
                        f"exceeds calibrated {model_name} memory prior: {n_features} features x "
                        f"{len(data_train)} train rows = {memory_skip['required_cells']} > "
                        f"{max_cells} cells; start at <= "
                        f"{memory_skip['recommended_max_n_train']} train rows",
                        **memory_skip,
                    )
                    pbar.update(1)
                    continue
                # Legacy OOMs and typed OOMs from an older policy version are retried once.
                # Preserve current-version OOMs so restarts do not repeatedly burn GPU; a
                # future fix can bump MEMORY_RETRY_VERSION to target only these units.
                if prior_current_memory_failure and not overwrite:
                    pbar.update(1)
                    continue
                if active_split is not None and prior is not None and not overwrite:
                    # A restarted TCML worker owns only the still-missing results.
                    assert not prior_pass, (
                        f"Invalid saved predictions for {seed}/{key}/{model_name}"
                    )
                    pbar.update(1)
                    continue
                if (
                    prior is not None
                    and prior.status == "fail"
                    and prior.reason == "time_limit"
                    and not overwrite
                ):
                    pbar.update(1)
                    continue

                # Per-model fitting-regime override from the roster (configs/models/*.json).
                # Every benchmarked model runs the run-wide regime — one default
                # configuration, no HPO, no bagging — so the ranking compares models rather
                # than tuning budgets. AUTOGLUON declares its own regime there instead, which
                # is what makes it a best-case AutoML *reference* rather than a peer entry.
                over = model_overrides[model_name] if model_name in model_overrides else {}
                log_directory = tempfile.mkdtemp(prefix="tabbench-bio-unit-")
                log_path = os.path.join(log_directory, "run.log")
                y_pred = None
                y_proba = None
                leave_pending = False
                is_autogluon = parent == "AUTOGLUON"
                is_tuned = model_name in model_tuning
                uses_inner_validation = is_tuned or spec.inner_validation
                num_cpus = resolve_num_cpus()
                run_device = "cpu" if (spec.device == "cpu" or cpu_forced) else "cuda"
                with run_file_logger(log_path) as active_log_path:
                    nan_pol = resolve_nan_policy(config, model_name)
                    model = None

                    record = {
                        "dataset": key,
                        "model": model_name,
                        "task_type": (
                            "classification"
                            if task_type == TaskType.Classification
                            else "regression"
                        ),
                        "execution_device": run_device,
                        "nan_policy": nan_pol,
                        "n_train_samples": len(data_train),
                        "n_test_samples": len(data_test),
                        "n_features": n_features,
                        "regular_max_features": (
                            REGULAR_MAX_FEATURES[parent] if parent in REGULAR_MAX_FEATURES else None
                        ),
                        "above_regular_feature_limit": (
                            parent in REGULAR_MAX_FEATURES
                            and n_features > REGULAR_MAX_FEATURES[parent]
                        ),
                        "status": "pass",
                        # Machine-readable skip/fail category consumed by
                        # tabbench_bio.coverage; empty on a passing run.
                        "reason": "",
                        "error": "",
                        "timestamp": datetime.now(UTC).isoformat(),
                        "train_time_s": None,
                        "inference_time_s": None,
                        "inference_time_per_sample_ms": None,
                        "inference_batch_size": None,
                        "inference_proba_batch_size": None,
                        "inference_oom_retries": None,
                        "train_peak_memory_mb": None,
                        "inference_peak_memory_mb": None,
                        "memory_backend": mem_backend,
                        "memory_scope": "main_process_rss",
                        "cpu_energy_scope": "node_cpu_package_0" if _HAS_RAPL else None,
                        "gpu_power_scope": (
                            "cuda_device_total"
                            if (run_device == "cuda" and _gpu_power_handle(os.getpid()) is not None)
                            else None
                        ),
                        "n_models_trained": None,
                        "n_base_models": None,
                        "ag_total_fit_time_s": None,
                        "ag_time_per_model_s": None,
                        "train_gpu_power_w": None,
                        "train_gpu_energy_j": None,
                        "train_cpu_energy_j": None,
                        "inference_gpu_power_w": None,
                        "inference_gpu_energy_j": None,
                        "inference_cpu_energy_j": None,
                    }

                    record["hardware"] = (
                        json.loads(os.environ["TABBENCH_MODEL_HARDWARE"])
                        if "TABBENCH_MODEL_HARDWARE" in os.environ
                        else {}
                    )
                    record["hardware"].update(
                        {key: value for key, value in allocation.items() if value is not None}
                    )
                    if (
                        "TABBENCH_BIO_RESOURCE_TIER" in os.environ
                        and os.environ["TABBENCH_BIO_RESOURCE_TIER"] == "l40s"
                    ):
                        import torch

                        device = torch.cuda.get_device_properties(0)
                        record.update(
                            resource_tier="l40s",
                            gpu_name=device.name,
                            gpu_total_memory_bytes=device.total_memory,
                            allocated_cpus=int(
                                os.environ["TABBENCH_MODEL_CPUS"]
                                if "TABBENCH_MODEL_CPUS" in os.environ
                                else os.environ["SLURM_CPUS_PER_TASK"]
                            ),
                        )
                    if "TABBENCH_RESOURCE_PROFILE" in os.environ:
                        record.update(
                            resource_profile=os.environ["TABBENCH_RESOURCE_PROFILE"],
                            slurm_cpus_per_task=int(os.environ["SLURM_CPUS_PER_TASK"]),
                            slurm_memory_mb=int(os.environ["SLURM_MEM_PER_NODE"]),
                            cpu_affinity=sorted(os.sched_getaffinity(0)),
                        )
                    stage = "fit"
                    if is_tuned:
                        record["tuning"] = {
                            "fingerprint": tuning_fingerprint(model_tuning[model_name]),
                            "specification": model_tuning[model_name],
                            "status": "failed",
                            "candidates": [],
                        }
                    if active_split is not None:
                        atomic_write_json(
                            active_split,
                            {
                                "array": os.environ["SLURM_ARRAY_JOB_ID"],
                                "task": os.environ["SLURM_ARRAY_TASK_ID"],
                                "allocation": os.environ["SLURM_JOB_ID"],
                                "writer": repository.writer,
                                "cell": repository.cell,
                                "seed": seed,
                                "record": record,
                            },
                            indent=None,
                        )
                    try:
                        if guarded_gpu:
                            assert_exclusive_from_environment()
                        unit_deadline = time.monotonic() + autogluon_time_limit
                        training_groups = None
                        data_train_fit, data_test_fit = data_train, data_test
                        with _time_budget(unit_deadline - time.monotonic()):
                            if uses_inner_validation:
                                training_groups = benchmark.training_groups(key, data_train)
                                record["n_training_groups"] = (
                                    None
                                    if training_groups is None
                                    else int(training_groups.nunique())
                                )
                                record["inner_validation_protocol"] = (
                                    "biological_groups_v1"
                                    if training_groups is not None
                                    and training_groups.nunique() < len(data_train)
                                    else "iid"
                                )
                            else:
                                record["inner_validation_protocol"] = "none"
                            if is_tuned:
                                model = TunedModel(
                                    model_key=model_name,
                                    tuning=model_tuning[model_name],
                                    nan_policy=nan_pol,
                                    task_type=task_type,
                                    time_limit=autogluon_time_limit,
                                    num_cpus=num_cpus,
                                    device=run_device,
                                    random_state=seed,
                                )
                                record["tuning"] = model.tuning_record
                            elif is_autogluon:
                                assert autogluon_model_cls is not None
                                model = autogluon_model_cls(
                                    models=[model_name],
                                    task_type=task_type,
                                    autogluon_time_limit=autogluon_time_limit,
                                    autogluon_presets=(
                                        over["presets"] if "presets" in over else autogluon_presets
                                    ),
                                    autogluon_path=os.path.join(autogluon_path, key),
                                    device=run_device,
                                )
                            else:
                                factory = estimator_factory(parent)
                                assert factory is not None, f"No estimator factory for {parent}"
                                model = EstimatorModel(
                                    factory,
                                    task_type,
                                    num_cpus=num_cpus,
                                    device=run_device,
                                    random_state=seed,
                                    params=dict(spec.hyperparameters),
                                    time_limit=autogluon_time_limit,
                                )
                                if hasattr(model, "prepare"):
                                    model.prepare()
                            if run_device == "cuda":
                                _warmup_cuda()
                            with _memory_tracker() as tm, _PowerTracker() as tp, _timed() as tt:
                                # Per-model NaN policy: fit fill on this model's train, apply to test.
                                if not is_tuned:
                                    data_train_fit, data_test_fit = _apply_nan_policy(
                                        data_train_fit, data_test, nan_pol
                                    )
                                model.fit(data_train_fit, groups=training_groups)
                                if run_device == "cuda":
                                    _cuda_sync()
                        if guarded_gpu:
                            assert_exclusive_from_environment()
                        record["train_time_s"] = round(tt[0], 3)
                        record["train_peak_memory_mb"] = tm.peak_mb
                        record["train_gpu_power_w"] = tp.gpu_mean_power_w
                        record["train_gpu_energy_j"] = tp.gpu_energy_j
                        record["train_cpu_energy_j"] = tp.cpu_energy_j
                        record.update(model.get_fit_stats())

                        stage = "inference"
                        with _memory_tracker() as im, _PowerTracker() as ip:
                            with _time_budget(unit_deadline - time.monotonic()), _timed() as it:
                                if task_type == TaskType.Classification:
                                    y_proba, proba_batch_size, inference_oom_retries = (
                                        _predict_with_oom_batching(
                                            model.predict_proba, data_test_fit
                                        )
                                    )
                                    if is_autogluon:
                                        y_pred = model.predict_from_proba(y_proba)
                                    else:
                                        y_pred = y_proba.idxmax(axis=1).rename("target")
                                    inference_batch_size = proba_batch_size
                                else:
                                    y_pred, inference_batch_size, inference_oom_retries = (
                                        _predict_with_oom_batching(
                                            model.predict,
                                            data_test_fit,
                                        )
                                    )
                                if run_device == "cuda":
                                    _cuda_sync()
                        record["inference_time_s"] = round(it[0], 3)
                        record["inference_peak_memory_mb"] = im.peak_mb
                        record["inference_batch_size"] = inference_batch_size
                        if task_type == TaskType.Classification:
                            record["inference_proba_batch_size"] = proba_batch_size
                        record["inference_oom_retries"] = inference_oom_retries
                        record["inference_time_per_sample_ms"] = round(
                            it[0] / len(data_test) * 1000, 4
                        )
                        record["inference_gpu_power_w"] = ip.gpu_mean_power_w
                        record["inference_gpu_energy_j"] = ip.gpu_energy_j
                        record["inference_cpu_energy_j"] = ip.cpu_energy_j
                        post_stats = model.get_fit_stats()
                        record.update(post_stats)
                        if "inference_time_s" in post_stats:
                            record["inference_time_per_sample_ms"] = round(
                                post_stats["inference_time_s"] / len(data_test) * 1000, 4
                            )

                    except (Exception, UnitTimeoutError) as e:
                        if isinstance(e, GpuContentionError):
                            raise
                        if isinstance(e, ExternalServiceUnavailableError):
                            logger.error(
                                "External service unavailable for %s / %s; leaving split pending "
                                "and halting %s for this run: %s",
                                key,
                                model_name,
                                model_name,
                                e,
                            )
                            unavailable_models.add(model_name)
                            leave_pending = True
                        elif isinstance(e, ModelLimitError):
                            logger.info(
                                "Skipping %s / %s (%s): %s",
                                key,
                                model_name,
                                e.reason,
                                e,
                            )
                            record["status"] = "skip"
                            record["reason"] = e.reason
                            record["error"] = str(e)
                        # AutoGluon's internal holdout split raises this when an
                        # already-non-empty training set collapses to nothing after its
                        # rare-class filtering — common on tiny subsample cells. It's a
                        # benign skip, not a failure: log one line (no traceback) so the
                        # logs aren't flooded. The pre-fit check at the top of the loop
                        # only catches splits that are empty before AutoGluon runs.
                        elif isinstance(e, ValueError) and "train set will be empty" in str(e):
                            logger.info(
                                "Skipping %s / %s: empty split after AutoGluon class filtering.",
                                key,
                                model_name,
                            )
                            record["status"] = "skip"
                            record["reason"] = "empty_split_after_filtering"
                            record["error"] = "empty_split_after_filtering"
                        elif isinstance(e, UnitTimeoutError):
                            # Delivered no prediction inside the budget every model was given.
                            logger.error("Timeout for %s / %s: %s", key, model_name, e)
                            record["status"] = "fail"
                            record["reason"] = "time_limit"
                            record["error"] = str(e)
                        elif _is_stage_oom(e, stage, active_log_path):
                            logger.error(
                                "CUDA OOM during %s for %s / %s: %s", stage, key, model_name, e
                            )
                            record["status"] = "fail"
                            record["reason"] = f"{stage}_oom"
                            record["memory_retry_version"] = MEMORY_RETRY_VERSION
                            record["error"] = str(e)
                        else:
                            logger.error("Error for %s / %s: %s", key, model_name, e, exc_info=True)
                            record["status"] = "fail"
                            record["reason"] = "fit_error"
                            record["error"] = str(e)
                            if log_has_memory_failure(active_log_path):
                                record["log_memory_failure"] = True

                if guarded_gpu:
                    assert_exclusive_from_environment()
                if leave_pending:
                    if active_split is not None:
                        active_split.unlink()
                    shutil.rmtree(log_directory)
                    if is_autogluon and model is not None:
                        _cleanup_model(model)
                    del model
                    gc.collect()
                    pbar.update(1)
                    continue
                if model_name in model_tuning and record["status"] != "pass":
                    record["tuning"].update(status="failed", error=record["error"])
                    for candidate in record["tuning"]["candidates"]:
                        if candidate["status"] == "failed":
                            candidate["error"] = record["error"]
                passed = record["status"] == "pass"
                repository.write(
                    record,
                    seed=seed,
                    prediction=y_pred.sort_index() if passed else None,
                    probability=(
                        y_proba.sort_index()
                        if passed and task_type == TaskType.Classification
                        else None
                    ),
                    ground_truth=data_test[["target"]].sort_index() if passed else None,
                )
                if active_split is not None:
                    active_split.unlink()
                if model_name == "DUMMY":
                    materialize_dummy_skips(repository, [seed], model_names, [key])
                shutil.rmtree(log_directory)

                # Free GPU memory between runs
                if is_autogluon and model is not None:
                    _cleanup_model(model)
                del model
                gc.collect()
                gc.collect()
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                        torch.cuda.empty_cache()
                except ImportError:
                    pass

                results.append(record)
                pbar.update(1)

        pbar.close()
        _log_seed_summary(seed, results, repository)
        failed = [record for record in results if record["status"] == "fail"]
        if failed:
            # A failed unit is a recorded model outcome, not a harness crash: coverage.py
            # imputes it at the constant predictor, and complete_folds excludes a target
            # until all of its folds are recorded. Raising here instead aborted the whole
            # shard, so the cell's metrics never ran and every passing unit in it was
            # discarded — the ledger exists precisely so that is not the response.
            names = ", ".join(f"{r['dataset']}/{r['model']}" for r in failed[:10])
            suffix = " ..." if len(failed) > 10 else ""
            logger.error(
                "%d model run(s) failed for seed %s: %s%s. Recorded in %s; scoring follows "
                "coverage.impute_failures.",
                len(failed),
                seed,
                names,
                suffix,
                repository.writer_path,
            )


def _cleanup_model(model):
    """Clear AutoGluon internals and delete the on-disk predictor dir.

    The in-memory teardown breaks reference cycles so the predictor can be GC'd.
    The on-disk predictor directory is then removed: it is write-once / read-never
    once predictions, probabilities, and measurements are committed (resume keys off the
    result database, not this dir, and every new run gets a fresh ``uuid`` path), so leaving it
    behind only accumulates disk. Runs unconditionally after save, so it also sweeps
    the partial directory left by a failed ``fit()``.
    """
    try:
        if model.predictor is not None:
            # _learner / _trainer are AutoGluon internals: navigate defensively.
            learner = getattr(model.predictor, "_learner", None)
            trainer = getattr(learner, "_trainer", None) if learner else None
            if trainer is not None and hasattr(trainer, "models"):
                trainer.models.clear()
            model.predictor = None
    except Exception:
        pass

    path = model.autogluon_path
    if path and os.path.isdir(path):
        shutil.rmtree(path, ignore_errors=True)


def _log_seed_summary(seed, results, repository):
    all_records = [
        attempt.record
        for attempt in repository.current_attempts(cell=repository.cell)
        if attempt.seed == seed
    ]

    n_total = len(all_records)
    n_failed = sum(r.get("status") == "fail" for r in all_records)
    n_skipped = sum(r.get("status") == "skip" for r in all_records)
    n_this = len(results)
    n_this_failed = sum(r.get("status") == "fail" for r in results)
    n_this_skipped = sum(r.get("status") == "skip" for r in results)

    if n_total:
        logger.info(
            "Seed %s: %d this run (%d passed, %d skipped, %d failed) | "
            "%d pre-existing (%d skipped, %d failed). Stats: %s",
            seed,
            n_this,
            n_this - n_this_failed - n_this_skipped,
            n_this_skipped,
            n_this_failed,
            n_total - n_this,
            n_skipped - n_this_skipped,
            n_failed - n_this_failed,
            repository.writer_path,
        )
