"""Verify the completed study and export its fold and ablation reporting."""

import json

import joblib
import pandas as pd
import torch

from .common import ROOT, config, digest, file_hash, matches_frozen_source, output, read_json, write_json
from .data import load_cohort
from .plots import plt, save
from .workflow import bundle_path, chosen_checkpoint, eligible_development, fold_plan, verified_feature_table


def verify(cfg):
    root = output(cfg)
    rows, splits = load_cohort(cfg)
    cohort = digest(splits)
    lock = read_json(root / "final_lock.json")
    test = root / "metrics" / "test"
    completed = read_json(test / "completed.json")
    if (lock != completed["lock"] or cohort != lock["cohort"]
            or any(file_hash(test / name) != sha for name, sha in completed["results"].items())
            or not matches_frozen_source(lock["evaluation_code"])
            or file_hash(chosen_checkpoint(cfg)) != lock["segmentation"]
            or file_hash(bundle_path(cfg)) != lock["survival"]):
        raise ValueError("A frozen artifact, cohort or evaluator failed verification")
    table, _ = verified_feature_table(cfg, rows, splits)
    bundle = joblib.load(bundle_path(cfg))
    eligible = eligible_development(rows, splits)
    if set(bundle["fit_ids"]) != eligible or set(table.patient_id) != eligible:
        raise ValueError("The survival fit does not cover the verified eligible development cohort")
    records, seen = [], set()
    for fold, train, validation, prediction in fold_plan(rows, splits, cfg["seed"]):
        fit, early, held = set(train), set(validation), set(prediction)
        final = set(splits["test"])
        if fit & early or fit & held or early & held or (fit | early | held) & final or seen & held:
            raise ValueError(f"Overlapping cohort in fold {fold}")
        directory = root / "checkpoints" / "oof" / f"fold_{fold}"
        checkpoint = directory / "best.pth"
        sha = file_hash(checkpoint)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["contract"] != {"cohort": cohort, "training_ids": sorted(train), "validation_ids": sorted(validation)}:
            raise ValueError(f"Checkpoint provenance failed for fold {fold}")
        for pid in held & eligible:
            mask = root / "oof_masks" / f"{pid}.nii.gz"
            metadata = read_json(root / "oof_masks" / f"{pid}.json")
            if (metadata["patient_id"] != pid or metadata["fold"] != fold or metadata["cohort"] != cohort
                    or metadata["checkpoint_sha256"] != sha or metadata["segmentation_sha256"] != lock["segmentation"]
                    or metadata["mask_sha256"] != file_hash(mask)):
                raise ValueError(f"Mask provenance failed in fold {fold}")
        records.append({"fold": fold, "training_ids": sorted(fit), "validation_ids": sorted(early),
                        "prediction_ids": sorted(held), "eligible_prediction_ids": sorted(held & eligible),
                        "best_epoch": state["epoch"], "checkpoint_sha256": sha, "config": state["config"]})
        seen |= held
    if not eligible <= seen:
        raise ValueError("Missing eligible out-of-fold predictions")
    write_json(root / "manifests" / "verified_oof_folds.json", records)
    comparison = pd.read_csv(root / "survival_models" / "development_comparison.csv").sort_values("dev_cv_mae")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(comparison.model, comparison.dev_cv_mae, xerr=comparison.sd_mae_days)
    ax.invert_yaxis()
    ax.set(xlabel="Development MAE (days), with fold standard deviation", title="Survival feature ablations")
    save(fig, root / "plots" / "survival_ablation.png")
    selected = bundle["selected"]
    estimates = bundle["models"][selected].predict(table[bundle["features"][selected]])
    return {"verified_features": len(table), "verified_folds": len(records), "selected": selected,
            "fitted_development_estimate_range_days": [float(estimates.min()), float(estimates.max())],
            "negative_fitted_development_estimates": int((estimates < 0).sum())}


if __name__ == "__main__":
    print(json.dumps(verify(config("configs/phase2.yaml")), indent=2))
