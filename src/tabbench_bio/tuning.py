"""Versioned, finite grids and reproducible training-only selection splits."""

import hashlib
import json
import re

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, ParameterGrid, train_test_split

TUNABLE_MODELS = frozenset({"RF", "XT", "LR", "KNN", "XGB", "NN_TORCH", "ILTM"})


def tuning_specs(models):
    """Extract explicit tuned variants from a model roster."""
    specs = {}
    for entry in models:
        if not isinstance(entry, dict):
            continue
        assert ("base_model" in entry) == ("tuning" in entry), (
            "A tuned variant requires both base_model and tuning"
        )
        if "tuning" in entry:
            assert entry["key"] not in specs, "Duplicate tuned model key"
            assert "base_model" not in entry["tuning"], "Declare base_model beside tuning"
            spec = {"base_model": entry["base_model"], **entry["tuning"]}
            validate_tuning(entry["key"], spec)
            specs[entry["key"]] = spec
    return specs


def validate_tuning(key, spec):
    required = {
        "base_model",
        "protocol",
        "selection",
        "validation_fraction",
        "seed",
        "search_fraction",
        "grid",
    }
    assert set(spec) == required, f"Tuning fields must be {sorted(required)}"
    assert spec["base_model"] in TUNABLE_MODELS, "Unsupported tuning parent"
    assert re.fullmatch(r"[A-Z0-9][A-Z0-9_.-]*", key) and key != spec["base_model"]
    assert isinstance(spec["protocol"], str) and spec["protocol"].strip(), (
        "Missing protocol version"
    )
    assert spec["selection"] == "inner_holdout", "Only inner_holdout is supported"
    assert 0 < spec["validation_fraction"] < 1
    assert 0 < spec["search_fraction"] < 1, "Reserve part of the total budget for refitting"
    assert type(spec["seed"]) is int and spec["seed"] >= 0
    for task in ("classification", "regression"):
        candidates(spec, task)


def candidates(spec, task):
    """Expand a shared grid, or explicit classification/regression grids, in fixed order."""
    grid = spec["grid"]
    if isinstance(grid, dict) and set(grid) == {"classification", "regression"}:
        grid = grid[task]
    expanded = list(ParameterGrid(grid))
    assert expanded, "Include at least one grid candidate"
    encodings = [json.dumps(p, sort_keys=True, allow_nan=False) for p in expanded]
    assert len(set(encodings)) == len(encodings), "Duplicate grid candidates"
    assert all(not k.startswith("ag") for p in expanded for k in p), (
        "Grid entries may only change estimator parameters, not AutoGluon controls"
    )
    return expanded


def tuning_fingerprint(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _solve_group_component(
    comp_groups: list,
    comp_classes: list,
    group_classes: dict,
    class_to_groups: dict,
    order: dict,
    reserved_classes: set,
) -> tuple[set, set] | None:
    """Partition one connected component of groups so every class appears on both sides."""
    # Fast greedy pass first.
    train_g: set = set()
    valid_g: set = set()
    train_c = reserved_classes.copy()
    valid_c: set = set()
    greedy_ok = True
    for cls in sorted(comp_classes, key=lambda c: (len(class_to_groups[c]), str(c))):
        cands = sorted(class_to_groups[cls], key=lambda g: order[g])
        if cls not in valid_c:
            pick = next((g for g in cands if g not in train_g), None)
            if pick is None:
                greedy_ok = False
                break
            valid_g.add(pick)
            valid_c |= group_classes[pick]
        if cls not in train_c:
            pick = next((g for g in cands if g not in valid_g), None)
            if pick is None:
                greedy_ok = False
                break
            train_g.add(pick)
            train_c |= group_classes[pick]
    if greedy_ok:
        return train_g, valid_g

    # Exact deterministic iterative backtracking with early exit once all classes are covered.
    ordered_groups = sorted(comp_groups, key=lambda g: (-len(group_classes[g]), order[g]))
    class_list = list(comp_classes)
    assignment: dict = {}  # group -> 0 (train) or 1 (valid)
    max_steps = 10000
    steps = 0

    def _status() -> int:
        """Return 1 if every class is covered on both sides, 0 if still feasible, -1 if infeasible."""
        all_covered = True
        for cls in class_list:
            gs = class_to_groups[cls]
            has_tr = cls in reserved_classes or any(
                assignment[g] == 0 for g in gs if g in assignment
            )
            has_va = any(assignment[g] == 1 for g in gs if g in assignment)
            if has_tr and has_va:
                continue
            all_covered = False
            unassigned = sum(1 for g in gs if g not in assignment)
            if (not has_tr and not has_va and unassigned < 2) or (
                (not has_tr or not has_va) and unassigned < 1
            ):
                return -1
        return 1 if all_covered else 0

    # Iterative DFS frames: (index_in_ordered_groups, next_side_to_try)
    stack: list[list[int]] = [[0, 0]]
    while stack and steps < max_steps:
        frame = stack[-1]
        idx, side = frame[0], frame[1]
        if idx == len(ordered_groups):
            if _status() == 1:
                return (
                    {g for g, s in assignment.items() if s == 0},
                    {g for g, s in assignment.items() if s == 1},
                )
            stack.pop()
            continue
        if side >= 2:
            del assignment[ordered_groups[idx]]
            stack.pop()
            continue
        steps += 1
        g = ordered_groups[idx]
        assignment[g] = side
        frame[1] = side + 1
        state = _status()
        if state == 1:
            return (
                {grp for grp, s in assignment.items() if s == 0},
                {grp for grp, s in assignment.items() if s == 1},
            )
        if state == 0:
            stack.append([idx + 1, 0])
    return None


class InfeasibleGroupSplitError(AssertionError):
    """Whole groups cannot be assigned with all classes on both sides."""


def class_aware_group_split(
    y, groups, validation_fraction: float, seed: int, *, train_only_groups=()
):
    """Cover every eligible class on both sides, counting groups reserved for training."""
    infeasible_msg = (
        "Inner split must contain every class in both partitions; use a larger sample budget"
    )
    reserved = groups.isin(train_only_groups)
    reserved_classes = set(y[reserved])
    unique_groups = list(dict.fromkeys(groups[~reserved].tolist()))
    group_sizes = groups.value_counts().to_dict()
    group_classes = {g: set(vals.tolist()) for g, vals in y.groupby(groups, sort=False)}
    all_classes = set(y[~reserved])
    class_to_groups: dict = {cls: [] for cls in all_classes}
    for g in unique_groups:
        for cls in group_classes[g]:
            class_to_groups[cls].append(g)
    assert all(cls in reserved_classes or len(gs) >= 2 for cls, gs in class_to_groups.items()), (
        infeasible_msg
    )

    # Partition groups into connected components sharing classes so independent motifs
    # (e.g. disjoint paths/cycles) solve cleanly without combinatorial blowup.
    visited: set = set()
    components: list[tuple[list, list]] = []
    for g in unique_groups:
        if g in visited:
            continue
        stack = [g]
        comp_g: list = []
        comp_c: set = set()
        visited.add(g)
        while stack:
            cur = stack.pop()
            comp_g.append(cur)
            for cls in group_classes[cur]:
                if cls not in comp_c:
                    comp_c.add(cls)
                    for nxt in class_to_groups[cls]:
                        if nxt not in visited:
                            visited.add(nxt)
                            stack.append(nxt)
        components.append((comp_g, sorted(comp_c, key=str)))

    rng = np.random.default_rng(seed)
    order = {g: float(rng.random()) for g in unique_groups}
    target_val = max(
        1, min(len(unique_groups) - 1, round(len(unique_groups) * validation_fraction))
    )

    train_groups = set(train_only_groups)
    valid_groups: set = set()
    for comp_g, comp_c in components:
        solved = _solve_group_component(
            comp_g, comp_c, group_classes, class_to_groups, order, reserved_classes
        )
        if solved is None:
            raise InfeasibleGroupSplitError(infeasible_msg)
        tr_c, va_c = solved
        train_groups |= tr_c
        valid_groups |= va_c

    remaining = sorted(
        [g for g in unique_groups if g not in train_groups and g not in valid_groups],
        key=lambda g: order[g],
    )
    train_rows = sum(int(group_sizes[g]) for g in train_groups)
    valid_rows = sum(int(group_sizes[g]) for g in valid_groups)
    for g in remaining:
        if train_rows < 2:
            train_groups.add(g)
            train_rows += int(group_sizes[g])
        elif valid_rows < 2 or len(valid_groups) < target_val:
            valid_groups.add(g)
            valid_rows += int(group_sizes[g])
        else:
            train_groups.add(g)
            train_rows += int(group_sizes[g])

    assert train_rows >= 2 and valid_rows >= 2, "Inner split is too small"
    valid_mask = groups.isin(valid_groups).to_numpy()
    return np.flatnonzero(~valid_mask), np.flatnonzero(valid_mask)


def _class_aware_iid_split(y, validation_fraction: float, seed: int):
    """Deterministic stratified fallback when sklearn's proportional rounding drops rare classes."""
    infeasible_msg = (
        "Inner split must contain every class in both partitions; use a larger sample budget"
    )
    classes = sorted(set(y.tolist()), key=str)
    n_total = len(y)
    target_val = max(len(classes), round(n_total * validation_fraction))
    target_val = min(target_val, n_total - len(classes))
    assert target_val >= len(classes) and n_total - target_val >= len(classes), infeasible_msg

    rng = np.random.default_rng(seed)
    train_idx: list[int] = []
    valid_idx: list[int] = []
    remaining: list[int] = []
    y_values = y.to_numpy()
    for cls in classes:
        cls_pos = np.flatnonzero(y_values == cls)
        assert len(cls_pos) >= 2, infeasible_msg
        perm = rng.permutation(cls_pos)
        valid_idx.append(int(perm[0]))
        train_idx.append(int(perm[1]))
        remaining.extend(int(i) for i in perm[2:])

    rem_perm = rng.permutation(remaining)
    need_val = max(0, target_val - len(valid_idx))
    valid_idx.extend(int(i) for i in rem_perm[:need_val])
    train_idx.extend(int(i) for i in rem_perm[need_val:])
    return np.sort(np.asarray(train_idx, dtype=int)), np.sort(np.asarray(valid_idx, dtype=int))


def selection_split(frame, groups, spec, classification):
    """Select one reproducible holdout; fail when class/group separation is impossible."""
    assert frame.index.is_unique, "Training row identifiers must be unique"
    y = frame["target"]
    positions = np.arange(len(frame))
    if groups is not None:
        assert groups.index.equals(frame.index) and not groups.isna().any()
    if groups is not None and groups.nunique() < len(groups):
        n_groups = int(groups.nunique())
        assert n_groups >= 2, "Inner grouped split requires at least two biological groups"
        group_test_size = max(1, min(n_groups - 1, round(n_groups * spec["validation_fraction"])))
        splitter = GroupShuffleSplit(
            n_splits=16, test_size=group_test_size, random_state=spec["seed"]
        )
        all_classes = set(y)
        # Preserve the first valid draw. A whole study can have just one row
        # left after subsampling, even when other studies are large enough.
        for train, valid in splitter.split(frame, y, groups):
            if min(len(train), len(valid)) < 2:
                continue
            if not classification or set(y.iloc[train]) == all_classes == set(y.iloc[valid]):
                break
        else:
            if classification:
                train, valid = class_aware_group_split(
                    y, groups, spec["validation_fraction"], spec["seed"]
                )
            else:
                sizes = groups.value_counts()
                feasible = sizes[sizes.between(2, len(frame) - 2)]
                assert not feasible.empty, "Inner split is too small"
                held_out = groups.eq(feasible.index[0]).to_numpy()
                train, valid = positions[~held_out], positions[held_out]
        assert set(groups.iloc[train]).isdisjoint(groups.iloc[valid])
    elif classification:
        counts = y.value_counts()
        n_classes = len(counts)
        min_count = int(counts.min())
        val_frac = spec["validation_fraction"]
        val_rows = round(len(frame) * val_frac)
        train_rows = len(frame) - val_rows
        train, valid = None, None
        if (
            min_count >= 2
            and val_rows >= n_classes
            and train_rows >= n_classes
            and min_count * val_frac >= 1
            and min_count * (1.0 - val_frac) >= 1
        ):
            cand_train, cand_valid = train_test_split(
                positions,
                test_size=val_frac,
                random_state=spec["seed"],
                stratify=y,
            )
            if set(y.iloc[cand_train]) == set(y) == set(y.iloc[cand_valid]):
                train, valid = cand_train, cand_valid
        if train is None or valid is None:
            train, valid = _class_aware_iid_split(y, val_frac, spec["seed"])
    else:
        train, valid = train_test_split(
            positions,
            test_size=spec["validation_fraction"],
            random_state=spec["seed"],
            stratify=None,
        )
    if classification:
        assert set(y.iloc[train]) == set(y) == set(y.iloc[valid]), (
            "Inner split must contain every class in both partitions; use a larger sample budget"
        )
    assert len(train) >= 2 and len(valid) >= 2, "Inner split is too small"
    return train, valid
