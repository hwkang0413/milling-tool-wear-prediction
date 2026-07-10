"""Shared factory for the extra run-independent ML baselines.

Used by B1_S15, I1_S12, and I5_S5 so the model definitions stay identical
across baseline, feature-component ablation, and noise-augmentation sweeps.
"""
from __future__ import annotations

from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor

from _configs import load_model_config

EXTRA_ML_MODELS = ["ExtraTrees", "GradientBoosting", "KNN"]
EXTRA_ML_NEEDS_SCALE = frozenset(["KNN"])


def extra_model_seeds(name: str, smoke: bool = False) -> list[int]:
    if smoke:
        return [0]
    cfg_name = {
        "ExtraTrees": "extra_trees",
        "GradientBoosting": "gradient_boosting",
        "KNN": "knn",
    }[name]
    return list(load_model_config(cfg_name).get("seeds", [0]))


def make_extra_ml_model(name: str, seed: int):
    if name == "ExtraTrees":
        hp = load_model_config("extra_trees")["hyperparameters"]
        return ExtraTreesRegressor(
            n_estimators=int(hp["n_estimators"]),
            max_depth=hp["max_depth"],
            min_samples_leaf=int(hp["min_samples_leaf"]),
            max_features=hp["max_features"],
            bootstrap=bool(hp["bootstrap"]),
            n_jobs=int(hp["n_jobs"]),
            random_state=int(seed),
        )
    if name == "GradientBoosting":
        hp = load_model_config("gradient_boosting")["hyperparameters"]
        return GradientBoostingRegressor(
            n_estimators=int(hp["n_estimators"]),
            learning_rate=float(hp["learning_rate"]),
            max_depth=int(hp["max_depth"]),
            min_samples_leaf=int(hp["min_samples_leaf"]),
            subsample=float(hp["subsample"]),
            random_state=int(seed),
        )
    if name == "KNN":
        hp = load_model_config("knn")["hyperparameters"]
        return KNeighborsRegressor(
            n_neighbors=int(hp["n_neighbors"]),
            weights=str(hp["weights"]),
            p=int(hp["p"]),
        )
    raise ValueError(name)
