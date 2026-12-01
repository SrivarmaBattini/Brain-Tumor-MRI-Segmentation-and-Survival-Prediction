import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold

from .common import config, output, write_csv
from .data import load_cohort
from .workflow import bundle_path, verified_feature_table


def explain(cfg, with_shap=False):
    rows, splits = load_cohort(cfg)
    frame, segmentation_hash = verified_feature_table(cfg, rows, splits)
    bundle = joblib.load(bundle_path(cfg))
    if bundle["segmentation_sha256"] != segmentation_hash:
        raise ValueError("Explanation inputs and fitted model are incompatible")
    key = bundle["selected"]
    usable = frame[frame["patient_id"].isin(bundle["fit_ids"])]
    x = usable[bundle["features"][key]]
    y = usable["survival_days"]
    model = bundle["models"][key]
    arrays = []
    for train, validation in KFold(n_splits=min(5, len(y) // 2), shuffle=True, random_state=cfg["seed"]).split(x):
        estimator = clone(model).fit(x.iloc[train], y.iloc[train])
        permuted = permutation_importance(estimator, x.iloc[validation], y.iloc[validation], n_repeats=10,
                                          random_state=cfg["seed"], scoring="neg_mean_absolute_error")
        arrays.append(permuted.importances)
    values = np.concatenate(arrays, axis=1)
    ranking = pd.DataFrame({"feature": x.columns, "mean_increase_mae_days": values.mean(axis=1),
                            "std_days": values.std(axis=1)}).sort_values("mean_increase_mae_days")
    destination = output(cfg) / "plots" / "explainability"
    write_csv(destination / "development_permutation.csv", ranking)
    from .plots import plt, save

    fig, ax = plt.subplots(figsize=(8, 7))
    top = ranking.tail(15)
    ax.barh(top["feature"], top["mean_increase_mae_days"], xerr=top["std_days"])
    ax.set_xlabel("Increase in development-fold MAE (days)")
    save(fig, destination / "development_permutation.png")
    if with_shap:
        import shap

        def wrapped(values):
            return model.predict(pd.DataFrame(values, columns=x.columns))

        background = x.sample(min(12, len(x)), random_state=cfg["seed"])
        explanation = shap.Explainer(wrapped, background, algorithm="permutation")(
            x.sample(min(25, len(x)), random_state=cfg["seed"]), max_evals=10 * (2 * x.shape[1] + 1))
        shap.plots.beeswarm(explanation, show=False, max_display=15)
        save(plt.gcf(), destination / "development_shap.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Explain the selected survival model on development features")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--shap", action="store_true")
    args = parser.parse_args()
    explain(config(args.config), args.shap)

