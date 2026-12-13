"""Evaluate the other 21 archived classifiers with India event holdouts."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
import multiprocessing
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from joblib import parallel_backend
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK / "five_model_india"))
from benchmark import CUTOFFS, DEFAULT_INDIA, FEATURES, load_features, prepare, summarize
sys.path.insert(0, str(WORK / "repo"))
import models as repo

ARCHIVED = [
    "LGBM", "MLP", "H1 Stacking (RF+XGB+LGBM -> LR)", "H3 GA-XGBoost",
    "H4 CNN-BiLSTM", "H5 MLP-embedding + XGBoost", "H6 RF-feature-selection + LGBM",
    "M10 CatBoost Stacking", "M12 Autoencoder + XGBoost", "M13 Transformer + XGBoost",
    "M14 FT-Transformer", "M15 CNN + Attention", "M16 DNN Ensemble", "M17 GNN + XGBoost",
    "M18 Graph Attention Network", "M19 GraphSAGE + XGBoost", "M20 RBF-SVM",
    "M22 Standalone CatBoost", "M23 Explainable Boosting Machine", "M24 TabNet",
    "M25 Calibrated Ensemble",
]
GRAPHS = set(ARCHIVED[13:16])
RESULTS = HERE / "results"
MODEL_KEY = {name: f"model_{i:02}" for i, name in enumerate(ARCHIVED, 1)}
THREADS = int(os.environ.get("FLOOD_NATIVE_THREADS", "2"))
PARTITIONS = None
EVENTS = None
LABELS = None


def print_log(*parts):
    print(*parts, flush=True)


def graph_aggregate(self, own, coords, reference, ref_coords, training):
    """Same local distance projection and pooling, without a dense distance matrix."""
    factor = np.cos(np.deg2rad(np.mean(coords[:, 1])))
    keys = np.column_stack((ref_coords[:, 0] * factor, ref_coords[:, 1]))
    query = np.column_stack((coords[:, 0] * factor, coords[:, 1]))
    k = min(self.k, len(keys) - int(training))
    if k < 1:
        return np.zeros_like(own)
    indices = cKDTree(keys).query(query, k=np.arange(1, k + int(training) + 1), workers=1)[1]
    if training:
        # Exclude the query row and keep coincident rows from other events.
        own_ids = np.arange(len(indices))[:, None]
        keep = indices != own_ids
        order = np.argsort(~keep, axis=1, kind="stable")[:, :k]
        indices = np.take_along_axis(indices, order, axis=1)
        assert (indices != own_ids).all()
    values = reference[indices]
    if self.architecture == "sage_xgb":
        return values.max(axis=1)
    if self.architecture == "gat":
        scores = np.einsum("nkd,nd->nk", values, own) / np.sqrt(max(1, own.shape[1]))
        weights = np.exp(np.clip(scores - scores.max(axis=1, keepdims=True), -30, 30))
        weights /= weights.sum(axis=1, keepdims=True)
        return np.einsum("nk,nkd->nd", weights, values).astype(own.dtype)
    return values.mean(axis=1)


def adjust_threads(model):
    if hasattr(model, "get_params"):
        params = model.get_params(deep=True)
        changes = {key: THREADS for key in params if key.rsplit("__", 1)[-1] in ("n_jobs", "thread_count")}
        changes.update({key: 512 for key in params if key.rsplit("__", 1)[-1] == "cache_size"})
        for key in params:
            node, _, leaf = key.rpartition("__")
            obj = params.get(node, model)
            name = type(obj).__name__
            if leaf == "verbosity" and name in ("LGBMClassifier", "XGBClassifier"):
                changes[key] = -1 if name == "LGBMClassifier" else 0
        if type(model).__name__ == "LGBMClassifier":
            changes.update(verbosity=-1, force_col_wise=True)
        if type(model).__name__ == "StackingClassifier":
            changes.update(n_jobs=1)
            if "catboost" in params:
                changes.update(catboost__thread_count=THREADS)
        model.set_params(**changes)
    return model


def setup():
    global PARTITIONS, EVENTS, LABELS
    repo.torch.set_num_threads(THREADS)
    repo.torch.set_num_interop_threads(1)
    repo.SpatialGraphClassifier._aggregate = graph_aggregate
    # Thread caps also apply to estimators constructed during hybrid fit.
    for name in ("make_rf", "make_xgb", "make_lgbm"):
        original = getattr(repo, name)
        def create(*args, constructor=original, **kwargs):
            return adjust_threads(constructor(*args, **kwargs))
        setattr(repo, name, create)
    x = load_features("india", WORK / "locked_transfer/sampled")[FEATURES]
    source = pd.read_csv(DEFAULT_INDIA, usecols=["event", "flooded", "lon", "lat"])
    assert x.index.equals(source.index)
    events = source.event.to_numpy()
    LABELS = source.flooded.to_numpy()
    coords = source[["lon", "lat"]].to_numpy()
    EVENTS = tuple(sorted(set(events)))
    PARTITIONS = {}
    for size in (2, 3):
        for training in combinations(EVENTS, size):
            fit = np.isin(events, training)
            tr, te, _, _ = prepare(x.loc[fit], x.loc[~fit])
            ix = np.flatnonzero(~fit)
            PARTITIONS[training] = (tr, te, LABELS[fit], ix, events[ix], coords[fit], coords[~fit])


def build(name):
    baseline, hybrid = repo.get_models(fast=True)
    model = (baseline | hybrid)[name]
    # Keep standalone tree budgets comparable to the original main benchmark.
    if name == "M22 Standalone CatBoost":
        model = repo.make_catboost_standalone(iterations=400)
    if name == "M25 Calibrated Ensemble":
        model = repo.make_calibrated_ensemble(n_estimators=125)
    if name == "M23 Explainable Boosting Machine":
        model.set_params(classifier__max_rounds=2500, classifier__n_jobs=THREADS)
    if name in ("M12 Autoencoder + XGBoost", "M13 Transformer + XGBoost", "M14 FT-Transformer"):
        model.set_params(epochs=5)
    return adjust_threads(model)


def scores_for(name, training):
    tr, te, y, ix, events, c_tr, c_te = PARTITIONS[training]
    if name in GRAPHS:
        tr, te = np.column_stack((tr, c_tr)), np.column_stack((te, c_te))
    with parallel_backend("threading"), threadpool_limits(limits=1, user_api="blas"):
        m = build(name)
        m.fit(tr, y)
        assert np.array_equal(m.classes_, [0, 1]), (name, m.classes_)
        scores = np.asarray(m.predict_proba(te)[:, 1], dtype=float)
    assert len(scores) == len(ix) and np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all()
    return scores, ix, events


def tune_cutoff(name, excluded, inner):
    curves = []
    for validation in EVENTS:
        if validation == excluded:
            continue
        training = tuple(e for e in EVENTS if e not in (excluded, validation))
        p, ix, ids = inner[training]
        use = ids == validation
        outcome = LABELS[ix[use]].astype(bool)[:, None]
        called = p[use][:, None] > CUTOFFS
        curves.append(2 * (outcome & called).sum(axis=0) / (outcome.sum() + called.sum(axis=0)))
    curve = np.mean(curves, axis=0)
    chosen = np.flatnonzero(np.isclose(curve, curve.max(), rtol=0, atol=1e-12))[-1]
    return float(CUTOFFS[chosen]), float(curve[chosen])


def evaluate(name):
    start = time.monotonic()
    key = MODEL_KEY[name]
    path = RESULTS / f"{key}_scores.csv"
    if path.exists() and (RESULTS / f"{key}_predictions.csv.gz").exists():
        return name, "already verified on disk"
    inner = {}
    for training in combinations(EVENTS, 2):
        inner[training] = scores_for(name, training)
    rows, frames = [], []
    for excluded in EVENTS:
        cutoff, inner_f1 = tune_cutoff(name, excluded, inner)
        training = tuple(e for e in EVENTS if e != excluded)
        p, ix, events = scores_for(name, training)
        assert np.all(events == excluded)
        for policy, threshold in (("inner_tuned", cutoff), ("fixed_0.50", .50)):
            record = summarize(LABELS[ix], p, threshold)
            rows.append(dict(model=name, event=excluded, threshold_policy=policy, cutoff=threshold,
                             tuned_parameter="fixed repository configuration", chosen_value="see run settings",
                             inner_f1=inner_f1, **record))
        frames.append(pd.DataFrame({"row": ix, "event": excluded, "model": name, "flood": LABELS[ix],
                                    "score": p, "inner_tuned_cutoff": cutoff}))
    pd.concat(frames).to_csv(RESULTS / f"{key}_predictions.csv.gz", index=False)
    partial = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(partial, index=False)
    partial.replace(path)
    return name, f"complete in {time.monotonic() - start:.1f}s"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--names", nargs="*")
    args = parser.parse_args()
    names = args.names or ARCHIVED
    assert set(names) <= set(ARCHIVED)
    RESULTS.mkdir(exist_ok=True)
    failures = {}
    scheduling = [
        "H3 GA-XGBoost", "M20 RBF-SVM", "M23 Explainable Boosting Machine",
        "M25 Calibrated Ensemble", "M10 CatBoost Stacking", "H1 Stacking (RF+XGB+LGBM -> LR)",
    ]
    order = [name for name in scheduling if name in names] + [name for name in names if name not in scheduling]
    if args.workers == 0:
        setup()
        for name in order:
            print_log(*evaluate(name))
        return
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx, initializer=setup) as pool:
        jobs = {pool.submit(evaluate, name): name for name in order}
        for future in as_completed(jobs):
            name = jobs[future]
            try:
                print_log(*future.result())
            except Exception as exc:
                failures[name] = repr(exc)
                print_log("FAILED", name, repr(exc))
    if failures:
        pd.Series(failures, name="error").to_csv(RESULTS / "failures.csv")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
