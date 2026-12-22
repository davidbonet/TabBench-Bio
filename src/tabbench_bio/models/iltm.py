"""Native estimator factory for iLTM (Integrated Large Tabular Model)."""

import time
from importlib.metadata import version

import numpy as np
import pandas as pd
from iltm import iLTMClassifier, iLTMRegressor

from tabbench_bio.models._tfm import torch_device
from tabbench_bio.time_budget import UnitTimeoutError, remaining_time
from tabbench_bio.tuning import InfeasibleGroupSplitError, selection_split

CHECKPOINT_NAME = "xgbrconcat"


def _xgb_features(X):
    # XGBoost rejects brackets and '<' in names, including some taxonomic labels.
    if X.columns.astype(str).str.contains(r"[\[\]<]").any():
        return X.set_axis([f"f{i}" for i in range(X.shape[1])], axis="columns", copy=False)
    return X


def _validation_split(
    y: pd.Series, groups: pd.Series | None, *, classification: bool, seed: int
) -> tuple[np.ndarray, np.ndarray] | None:
    """Keep every label in training, including labels confined to one group."""
    assert y.index.is_unique, "Training row identifiers must be unique"
    eligible = y
    if classification:
        # A single group can contain several labels. Reserving it for training
        # can leave another label with only one eligible group.
        while len(eligible):
            if groups is None:
                keep = eligible.duplicated(keep=False)
            else:
                ids = groups.loc[eligible.index]
                unique = ids.groupby(eligible).transform("nunique") == 1
                keep = ~ids.isin(ids[unique])
            if keep.all():
                break
            eligible = eligible[keep]
        if eligible.nunique() < 2:
            return None

    if len(eligible) < 4:
        return None
    eligible_groups = groups.loc[eligible.index] if groups is not None else None
    if eligible_groups is not None and eligible_groups.value_counts().max() > len(eligible) - 2:
        return None
    # Preserve iLTM's 10% target. selection_split grows a stratified holdout
    # to at least one row per eligible class and preserves whole groups.
    spec = {"validation_fraction": max(0.1, 2 / len(eligible)), "seed": seed}
    try:
        _, valid = selection_split(
            eligible.to_frame("target"), eligible_groups, spec, classification
        )
    except InfeasibleGroupSplitError:
        # Even with two groups per class, overlapping labels can make the
        # assignment impossible. Never switch to a row-wise split.
        return None
    mask = y.index.isin(eligible.index[valid])
    return np.flatnonzero(~mask), np.flatnonzero(mask)


class _ILTMEstimator:
    def __init__(
        self,
        task: str,
        *,
        fit_device: str,
        num_cpus: int,
        random_state: int,
        params: dict,
        time_limit: float | None,
    ) -> None:
        self.regression = task == "regression"
        self.fit_device = fit_device
        self.num_cpus = num_cpus
        self.random_state = random_state
        self.params = {"checkpoint": CHECKPOINT_NAME, **params}
        self.time_limit = time_limit
        self.model = None
        self.validation_rows: int | None = None
        self.classes_: np.ndarray | None = None

    def prepare(self) -> None:
        if self.model is not None:
            return
        # iLTM resolves the selected checkpoint or checkpoint mix at construction.
        estimator = iLTMRegressor if self.regression else iLTMClassifier
        self.model = estimator(
            device=self.fit_device,
            seed=self.random_state,
            n_jobs=self.num_cpus,
            **self.params,
        )

    def fit(self, X, y, *, groups: pd.Series | None = None):
        started = time.monotonic()
        if self.validation_rows is not None:
            # A previous fit may have disabled internal validation.
            self.model = None
        self.prepare()
        assert self.model is not None
        X = _xgb_features(X)
        split = _validation_split(
            y, groups, classification=not self.regression, seed=self.random_state
        )
        if split is None:
            # No useful disjoint holdout. Suppress both internal random splits
            # so a singleton label or a biological group cannot be split off.
            self.model.set_params(
                finetuning_val_frac=0.0,
                tree_select_best_model=False,
                retrieval_alpha_adaptive=False,
            )
            eval_set = None
        else:
            train, valid = split
            eval_set = X.iloc[valid], y.iloc[valid]
            X, y = X.iloc[train], y.iloc[train]

        self.validation_rows = 0 if eval_set is None else len(eval_set[1])
        remaining = self.time_limit
        if remaining is not None:
            remaining = max(0.0, remaining - (time.monotonic() - started))
        # The outer deadline also covers preloading, preprocessing and CUDA warmup.
        budget = remaining_time()
        if budget is not None:
            remaining = budget if remaining is None else min(remaining, budget)
        try:
            self.model.fit(X, y, eval_set=eval_set, fit_max_time=remaining)
        except TimeoutError as error:
            # The tuner can still refit a previously completed candidate.
            raise UnitTimeoutError(str(error)) from error
        if not self.regression:
            self.classes_ = np.asarray(self.model.classes_)
        return self

    def get_fit_stats(self) -> dict:
        return {"iltm_validation_rows": self.validation_rows}

    def predict(self, X):
        assert self.model is not None
        return self.model.predict(_xgb_features(X))

    def predict_proba(self, X):
        assert not self.regression and self.model is not None
        return self.model.predict_proba(_xgb_features(X))


def create_iltm(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
) -> _ILTMEstimator:
    assert task in ("classification", "regression"), f"Unsupported task: {task}"
    if version("iltm") != "0.1.8":
        raise RuntimeError("ILTM requires iltm==0.1.8. Install the iltm profile.")
    fit_device = torch_device(device, num_cpus, "iLTM")
    return _ILTMEstimator(
        task,
        fit_device=fit_device,
        num_cpus=num_cpus,
        random_state=random_state,
        params=params,
        time_limit=time_limit,
    )
