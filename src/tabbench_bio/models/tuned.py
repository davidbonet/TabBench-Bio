"""Fixed-grid selection on an inner holdout followed by a fresh full-data refit."""

import math
import time
from importlib.metadata import version

import numpy as np
import pandas as pd

from tabbench_bio.dataset import TaskType
from tabbench_bio.metrics import PRIMARY_CLF_METRIC, PRIMARY_REG_METRIC, compute_metrics
from tabbench_bio.model_registry import MODEL_REGISTRY, canonical_model_key
from tabbench_bio.models.estimator import EstimatorModel, estimator_factory, resolve_num_cpus
from tabbench_bio.time_budget import UnitTimeoutError, _time_budget
from tabbench_bio.tuning import candidates, selection_split, tuning_fingerprint, validate_tuning


class TunedModel:
    """Native fixed-grid model selector wrapping :class:`EstimatorModel` directly.

    Candidate fit errors fail the whole unit. A search stopped by its time budget
    may select an already completed candidate, and is explicitly marked truncated.
    """

    def __init__(
        self,
        *,
        model_key: str,
        tuning: dict,
        nan_policy: str,
        task_type: TaskType,
        time_limit: float = 60.0,
        num_cpus: int | None = None,
        device: str = "cpu",
        random_state: int = 0,
    ) -> None:
        validate_tuning(model_key, tuning)
        assert task_type in (TaskType.Classification, TaskType.Regression), (
            f"Unsupported task type: {task_type}"
        )
        assert nan_policy in ("native", "none", "median", "mean", "zero"), (
            f"Unknown nan policy: {nan_policy!r}"
        )
        assert time_limit > 0, f"time_limit must be > 0, got {time_limit}"
        assert device in ("cpu", "cuda"), f"Invalid device: {device!r}"

        self.model_key = model_key
        self.base_model = canonical_model_key(tuning["base_model"])
        self.factory = estimator_factory(self.base_model)
        assert self.factory is not None, (
            f"Tuned base model has no native factory: {self.base_model}"
        )
        base_spec = MODEL_REGISTRY[self.base_model]
        self.base_params = dict(base_spec.hyperparameters)
        self._base_accepts_groups = base_spec.inner_validation

        self.tuning = tuning
        self.nan_policy = nan_policy
        self.task_type = task_type
        self.classification = task_type == TaskType.Classification
        self.time_limit = time_limit
        self.num_cpus = resolve_num_cpus() if num_cpus is None else num_cpus
        self.device = device
        self.random_state = random_state

        self.metric = PRIMARY_CLF_METRIC if self.classification else PRIMARY_REG_METRIC
        self._fill = pd.Series(dtype=float)
        self.model: EstimatorModel | None = None
        self._refit_completed = False

        task = "classification" if self.classification else "regression"
        self.tuning_record = {
            "model_key": model_key,
            "specification": tuning,
            "fingerprint": tuning_fingerprint(tuning),
            "metric": self.metric,
            "score_direction": "higher_is_better" if self.classification else "lower_is_better",
            "tie_break": "first candidate in declared grid order",
            "candidate_error_policy": "fail_unit_except_search_timeout",
            "status": "not_started",
            "budget_seconds": self.time_limit,
            "search_fraction": tuning["search_fraction"],
            "versions": {p: version(p) for p in ("scikit-learn", "tabbench-bio")},
            "candidates": [
                {"parameters": p, "status": "not_started"} for p in candidates(tuning, task)
            ],
            "selected_candidate": None,
            "search_truncated": False,
        }

    def _fit_fill(self, frame: pd.DataFrame) -> pd.DataFrame:
        if self.nan_policy in ("native", "none"):
            self._fill = pd.Series(dtype=float)
            return frame
        assert "target" in frame.columns, "Training frame must contain a 'target' column"
        numeric = frame.drop(columns="target").select_dtypes(include=[np.number])
        if numeric.empty:
            self._fill = pd.Series(dtype=float)
            return frame
        if self.nan_policy == "median":
            fill = numeric.median()
        elif self.nan_policy == "mean":
            fill = numeric.mean()
        else:
            fill = pd.Series(0.0, index=numeric.columns)
        # All-NaN numeric columns have undefined median/mean; fill explicitly with 0.0.
        fill = fill.fillna(0.0)
        assert np.isfinite(fill.to_numpy(dtype=float)).all(), "Non-finite NaN fill values"
        self._fill = fill
        return self._transform(frame)

    def _transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if self.nan_policy in ("native", "none") or self._fill.empty:
            return frame
        cols = [c for c in self._fill.index if c in frame.columns]
        if not cols:
            return frame
        out = frame.copy()
        out[cols] = out[cols].fillna(self._fill[cols])
        return out

    def _build_estimator(self, params: dict, *, time_limit: float) -> EstimatorModel:
        return EstimatorModel(
            self.factory,
            self.task_type,
            num_cpus=self.num_cpus,
            device=self.device,
            random_state=self.random_state,
            params={**self.base_params, **params},
            time_limit=time_limit,
        )

    def _score_candidate(self, model: EstimatorModel, valid: pd.DataFrame) -> float:
        y_true = valid["target"].to_numpy()
        if self.classification:
            y_proba = model.predict_proba(valid)
            y_pred = y_proba.idxmax(axis=1).to_numpy()
            metrics = compute_metrics(y_true, y_pred, TaskType.Classification, y_proba=y_proba)
        else:
            y_pred = model.predict(valid).to_numpy()
            metrics = compute_metrics(y_true, y_pred, TaskType.Regression)
        score = float(metrics[self.metric])
        assert math.isfinite(score), f"Non-finite validation score for {self.metric}: {score}"
        return score

    def fit(self, data_train: pd.DataFrame, *, groups: pd.Series | None = None) -> "TunedModel":
        started = time.monotonic()
        try:
            return self._fit(data_train, groups=groups, started=started)
        finally:
            audit = self.tuning_record
            audit["total_fit_time_s"] = time.monotonic() - started
            audit["candidates_attempted"] = sum(
                c["status"] != "not_started" for c in audit["candidates"]
            )
            audit["candidates_completed"] = sum(
                c["status"] == "completed" for c in audit["candidates"]
            )
            audit["search_truncated"] = audit["candidates_completed"] < len(audit["candidates"])
            if audit["status"] != "completed":
                audit["status"] = "failed"

    def _fit(
        self,
        data_train: pd.DataFrame,
        *,
        groups: pd.Series | None,
        started: float,
    ) -> "TunedModel":
        total_budget = self.time_limit
        total_deadline = started + total_budget
        search_deadline = started + total_budget * self.tuning["search_fraction"]
        audit = self.tuning_record
        audit["status"] = "searching"

        train_idx, valid_idx = selection_split(data_train, groups, self.tuning, self.classification)
        audit["split"] = {
            "train_row_ids": [str(x) for x in data_train.index[train_idx]],
            "validation_row_ids": [str(x) for x in data_train.index[valid_idx]],
            "grouped": groups is not None and groups.nunique() < len(groups),
        }

        inner_train = self._fit_fill(data_train.iloc[train_idx])
        inner_valid = self._transform(data_train.iloc[valid_idx])
        inner_groups = (
            groups.iloc[train_idx] if (groups is not None and self._base_accepts_groups) else None
        )

        scores: list[tuple[float, int]] = []
        for index, candidate in enumerate(audit["candidates"]):
            remaining = search_deadline - time.monotonic()
            if remaining <= 0:
                break
            candidate["status"] = "running"
            candidate_started = time.monotonic()
            candidate_model = None
            try:
                with _time_budget(remaining):
                    candidate_model = self._build_estimator(
                        candidate["parameters"], time_limit=remaining
                    )
                    candidate_model.fit(inner_train, groups=inner_groups)
                    fit_time = time.monotonic() - candidate_started
                    if stats := candidate_model.get_fit_stats():
                        candidate["fit_stats"] = stats
                    score = self._score_candidate(candidate_model, inner_valid)
                candidate.update(
                    status="completed",
                    validation_score=score,
                    fit_time_s=fit_time,
                )
                rank_key = score if self.classification else -score
                scores.append((rank_key, -index))
            except UnitTimeoutError as error:
                candidate.update(status="time_limit", error=str(error))
                if not scores:
                    raise
                break
            finally:
                candidate_model = None
                candidate["wall_time_s"] = time.monotonic() - candidate_started
                if candidate["status"] == "running":
                    candidate["status"] = "failed"

        audit["search_time_s"] = time.monotonic() - started
        if not scores:
            raise UnitTimeoutError("No candidate completed within the search budget")

        winner = -max(scores)[1]
        audit["selected_candidate"] = winner
        selected_params = dict(audit["candidates"][winner]["parameters"])
        audit["selected_parameters"] = selected_params
        audit["status"] = "refitting"

        remaining_refit = total_deadline - time.monotonic()
        if remaining_refit <= 0:
            raise UnitTimeoutError("No time remains for full-data refitting")

        refit_groups = groups if self._base_accepts_groups else None
        with _time_budget(remaining_refit):
            full_train = self._fit_fill(data_train)
            refitted = self._build_estimator(selected_params, time_limit=remaining_refit)
            refitted.fit(full_train, groups=refit_groups)
        self.model = refitted
        self._refit_completed = True
        if stats := refitted.get_fit_stats():
            audit["refit_stats"] = stats

        if time.monotonic() > total_deadline:
            raise UnitTimeoutError("Total search and refit budget exceeded")
        audit["status"] = "completed"
        return self

    def predict(self, data_test: pd.DataFrame) -> pd.Series:
        assert self.model is not None, "TunedModel must be fitted before prediction"
        return self.model.predict(self._transform(data_test))

    def predict_proba(self, data_test: pd.DataFrame) -> pd.DataFrame:
        assert self.model is not None, "TunedModel must be fitted before prediction"
        return self.model.predict_proba(self._transform(data_test))

    def get_fit_stats(self) -> dict:
        completed = [c for c in self.tuning_record["candidates"] if c["status"] == "completed"]
        n_models = len(completed) + (1 if self._refit_completed else 0)
        return {
            "n_models_trained": n_models,
            "n_base_models": n_models,
            "tuning": self.tuning_record,
        }
