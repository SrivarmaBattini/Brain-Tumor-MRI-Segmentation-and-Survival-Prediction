import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .common import output, write_csv
from .data import MODALITIES, REGIONS, geometry, labels

VOLUMES = [f"{r}_cm3" for r in REGIONS]
COMPOSITION = [f"{r}_fraction" for r in ("ET", "TC", "edema", "necrotic")]
SHAPE = ["surface_mm2", "sphericity", "elongation"]
INTENSITIES = [f"{m}_{f}" for m in MODALITIES for f in ("mean", "std", "median")]


# The frozen bundle and its feature tables use this version-1 metadata.
# Preserve it for compatibility without enabling any optional extractors.
FEATURE_SETTINGS = {"radiomics": False, "bin_width": 0.25, "minimum_roi": 64}


def feature_groups():
    return {"P1": ["age"], "P2": ["age"], "P3": ["age", *VOLUMES],
            "P4": ["age", *VOLUMES, *COMPOSITION],
            "P5": ["age", *VOLUMES, *COMPOSITION, *SHAPE, *INTENSITIES]}


def extract(volume, mask, age):
    affine = geometry(volume.reference)
    voxel = abs(np.linalg.det(affine[:3, :3]))
    mask = labels(mask, "internal", "internal")
    features = {name: np.nan for name in feature_groups()["P5"]}
    features["age"] = age
    flags = []
    for name, classes in REGIONS.items():
        mm3 = float(np.isin(mask, classes).sum() * voxel)
        features[f"{name}_mm3"], features[f"{name}_cm3"] = mm3, mm3 / 1000
    total = features["WT_cm3"]
    if not total:
        return features, ["empty_tumor_mask"]
    for name in ("ET", "TC", "edema", "necrotic"):
        features[f"{name}_fraction"] = features[f"{name}_cm3"] / total
    full_wt = mask > 0
    wt = full_wt[volume.crop]
    if full_wt.sum() != wt.sum() or wt.all():
        return features, ["implausible_tumor_geometry"]
    linear = affine[:3, :3]
    padded = np.pad(wt, 1)
    area = sum(np.count_nonzero(np.diff(padded, axis=axis)) *
               np.linalg.norm(np.cross(linear[:, (axis + 1) % 3], linear[:, (axis + 2) % 3]))
               for axis in range(3))
    features["surface_mm2"] = float(area)
    features["sphericity"] = float((np.pi ** (1 / 3) * (6 * total * 1000) ** (2 / 3)) / area)
    coordinates = np.argwhere(wt) @ linear.T
    if len(coordinates) >= 3:
        eigenvalues = np.linalg.eigvalsh(np.cov(coordinates, rowvar=False))
        if eigenvalues[-1] > 0:
            features["elongation"] = float(np.sqrt(max(0, eigenvalues[-2]) / eigenvalues[-1]))
    for name, channel in zip(MODALITIES, volume.x):
        values = channel[wt]
        for key, value in [("mean", values.mean()), ("std", values.std()), ("median", np.median(values))]:
            features[f"{name}_{key}"] = float(value)
    return features, flags


class LogVolumes(BaseEstimator, TransformerMixin):
    def fit(self, x, y=None):
        self.columns_ = [key for key in x.columns if key in VOLUMES]
        return self

    def transform(self, x):
        result = x.replace([np.inf, -np.inf], np.nan).copy()
        for key in self.columns_:
            if (result[key] < 0).any():
                raise ValueError(f"Negative volume: {key}")
            result[key] = np.log1p(result[key])
        return result


class FilterFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, max_correlation=.97):
        self.max_correlation = max_correlation

    def fit(self, x, y=None):
        self.keep_ = []
        for i, column in enumerate(x.T):
            if np.std(column) < 1e-12:
                continue
            if all(abs(np.corrcoef(column, x[:, j])[0, 1]) < self.max_correlation for j in self.keep_):
                self.keep_.append(i)
        return self

    def transform(self, x):
        return x[:, self.keep_] if self.keep_ else np.zeros((len(x), 1))


class SelectFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, cap=12):
        self.cap = cap

    def fit(self, x, y):
        self.selector_ = SelectKBest(f_regression, k=min(self.cap, x.shape[1])).fit(x, y)
        return self

    def transform(self, x):
        return self.selector_.transform(x)


def pipeline(estimator):
    return Pipeline([
        ("log", LogVolumes()),
        ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
        ("filter", FilterFeatures()),
        ("select", SelectFeatures()),
        ("scale", StandardScaler() if isinstance(estimator, Ridge) else "passthrough"),
        ("regression", estimator),
    ])


def unusable(flags):
    return bool({"empty_tumor_mask", "implausible_tumor_geometry"}.intersection(flags))


def fit_survival(cfg, table, identity, segmentation_hash, destination=None):
    groups = feature_groups()
    valid = table.loc[~table["abstain"].astype(bool)].reset_index(drop=True)
    if len(valid) < 8 or table["patient_id"].duplicated().any():
        raise ValueError("Need at least eight usable unique development patients")
    y = valid["survival_days"].to_numpy()
    if not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("Survival development targets must be finite positive durations")
    seed = cfg["seed"]
    folds = list(KFold(n_splits=min(5, len(y) // 2), shuffle=True, random_state=seed).split(valid))
    models, results, inputs, fold_results = {}, [], {}, []
    for group, names in groups.items():
        candidates = {"median": (DummyRegressor(strategy="median"), {})} if group == "P1" else {
            "ridge": (Ridge(), {"regression__alpha": [.1, 1., 10., 100.]})}
        if group in {"P3", "P4", "P5"}:
            candidates["forest"] = (RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=1),
                                    {"regression__max_depth": [4, None], "regression__min_samples_leaf": [2, 5],
                                     "regression__max_features": [.5, 1.],
                                     "regression__n_estimators": cfg.get("forest_estimators", [150, 300])})
        for model_name, (regressor, grid) in candidates.items():
            key = f"{group}_{model_name}"
            search = GridSearchCV(pipeline(regressor), grid, scoring="neg_mean_absolute_error", cv=folds,
                                  error_score="raise", n_jobs=1)
            search.fit(valid[names], y)
            models[key], inputs[key] = search.best_estimator_, names
            x = valid[names]
            scores = []
            for fold, (training, validation) in enumerate(folds, 1):
                estimator = clone(search.best_estimator_).fit(x.iloc[training], y[training])
                scores.append(survival_metrics(y[validation], estimator.predict(x.iloc[validation])))
                fold_results.append({"model": key, "fold": fold, **scores[-1]})
            metrics = {}
            for metric in ("mae_days", "rmse_days", "r2", "spearman"):
                defined = [row[metric] for row in scores if row[metric] is not None]
                metrics[f"mean_{metric}"] = float(np.mean(defined)) if defined else None
                metrics[f"sd_{metric}"] = float(np.std(defined, ddof=1)) if len(defined) > 1 else None
            results.append({"model": key, "dev_cv_mae": -search.best_score_, **metrics,
                            "parameters": search.best_params_})
    selected = min(results, key=lambda r: r["dev_cv_mae"])["model"]
    bundle = {"models": models, "features": inputs, "selected": selected, "dev_ids": sorted(table["patient_id"]),
              "fit_ids": sorted(valid["patient_id"]), "cohort": identity, "segmentation_sha256": segmentation_hash,
              "feature_settings": dict(FEATURE_SETTINGS), "version": 1,
              "cv_results": results}
    path = destination or (output(cfg) / "survival_models" / "survival.joblib")
    path.parent.mkdir(exist_ok=True, parents=True)
    temporary = path.with_suffix(".tmp")
    joblib.dump(bundle, temporary)
    temporary.replace(path)
    write_csv(path.parent / "development_comparison.csv", pd.DataFrame(results))
    write_csv(path.parent / "development_folds.csv", pd.DataFrame(fold_results))
    return bundle


def predict_days(bundle, features, candidate=None):
    key = candidate or bundle["selected"]
    table = pd.DataFrame([features], columns=bundle["features"][key])
    return float(bundle["models"][key].predict(table)[0])


def category(value):
    return "short" if value < 300 else "intermediate" if value <= 450 else "long"


def survival_metrics(actual, predicted):
    a, p = np.asarray(actual), np.asarray(predicted)
    if not len(a):
        return {"n": 0}
    squared = (a - p) ** 2
    r2 = 1 - squared.sum() / ((a - a.mean()) ** 2).sum() if len(a) > 1 and np.ptp(a) else None
    rho = spearmanr(a, p).statistic if len(a) > 1 and np.ptp(a) and np.ptp(p) else None
    levels = ["short", "intermediate", "long"]
    y, yhat = [category(x) for x in a], [category(x) for x in p]
    cm = confusion_matrix(y, yhat, labels=levels)
    count = cm.sum(1)
    present = count > 0
    return {"n": len(a), "mae_days": float(np.abs(a - p).mean()), "mse_days2": float(squared.mean()),
            "rmse_days": float(np.sqrt(squared.mean())), "median_squared_error_days2": float(np.median(squared)),
            "r2": float(r2) if r2 is not None else None, "spearman": float(rho) if rho is not None else None,
            "accuracy": float(accuracy_score(y, yhat)), "balanced_accuracy": float(np.mean(np.diag(cm)[present] / count[present])),
            "macro_f1": float(f1_score(y, yhat, labels=levels, average="macro", zero_division=0)),
            "category_order": levels, "confusion_matrix": cm.tolist(),
            "small_sample": len(a) < 10}

