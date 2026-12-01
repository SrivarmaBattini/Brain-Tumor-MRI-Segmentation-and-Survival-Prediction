import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .common import ROOT, digest, file_hash, matches_frozen_source, output, read_json, write_csv, write_json
from .data import discover, geometry, labels, load_aligned, load_cohort, load_volume, partition, patient_paths
from .segmentation import device_for, load_checkpoint, region_metrics, segment_patient, train, training_config
from .survival import FEATURE_SETTINGS, category, extract, feature_groups, predict_days, survival_metrics, unusable

NOTICE = "Academic research prototype. Outputs are unsuitable for individualized clinical prognosis."


def check_training_unlocked(cfg):
    if (output(cfg) / "final_lock.json").exists():
        raise RuntimeError("Final experiment already locked in this output directory")


def checkpoint_path(cfg, model=None):
    return output(cfg) / "checkpoints" / (model or cfg["model"]) / "best.pth"


def verify_checkpoint(state, splits, allowed, target=()):
    contract = state["contract"]
    training, validation = map(lambda key: set(contract[key]), ("training_ids", "validation_ids"))
    used = training | validation
    if (contract["cohort"] != digest(splits) or training & validation or not training or not validation
            or not used <= set(allowed) or used & set(target)):
        raise ValueError("Checkpoint cohort provenance does not match requested partition")


def chosen_checkpoint(cfg):
    selected = read_json(output(cfg) / "segmentation_selection.json")
    path = checkpoint_path(cfg, selected["model"])
    if file_hash(path) != selected["sha256"]:
        raise ValueError("Selected segmentation checkpoint changed")
    return path


def select_model(cfg):
    import torch

    from .plots import compare_segmenters

    _, splits = load_cohort(cfg)
    check_training_unlocked(cfg)
    candidates = []
    device = device_for(cfg)
    for name in ("resnet2d", "residual3d"):
        path = checkpoint_path(cfg, name)
        latest = torch.load(path.with_name("latest.pth"), map_location="cpu", weights_only=True)
        verify_checkpoint(latest, splits, splits["train"] + splits["validation"], splits["test"])
        if latest["epoch"] < cfg["epochs"] and latest["stale"] < latest["config"]["patience"]:
            raise ValueError(f"{name} has not finished the training budget or met early stopping")
        model, state = load_checkpoint(path, device)
        verify_checkpoint(state, splits, splits["train"] + splits["validation"], splits["test"])
        if set(state["contract"]["training_ids"]) != set(splits["train"]) or set(state["contract"]["validation_ids"]) != set(splits["validation"]):
            raise ValueError("Selection requires both architectures on the common development split")
        candidates.append({"model": name, "sha256": file_hash(path), "validation_dice": state["best_score"],
                           "parameters": state["parameter_count"],
                           "best_epoch": state["epoch"], "region_dice": state["history"][-1]["region_dice"],
                           "epoch_seconds": state["history"][-1]["seconds"],
                           "peak_cuda_reserved_bytes": max(row["peak_cuda_reserved"] for row in latest["history"]),
                           "completed_epochs": latest["epoch"],
                           "total_seconds": sum(row["seconds"] for row in latest["history"]),
                           "recorded_optimizer_updates": sum(row.get("optimizer_updates", 0) for row in latest["history"]),
                           "epochs_without_update_counts": [row["epoch"] for row in latest["history"] if "optimizer_updates" not in row]})
        del model
    for candidate in candidates:
        report_path = output(cfg) / "metrics" / f"validation_{candidate['model']}" / "segmentation_summary.json"
        report = read_json(report_path) if report_path.exists() else {}
        if report.get("checkpoint_sha256") != candidate["sha256"]:
            report = evaluate({**cfg, "model": candidate["model"]})
        if report["segmentation_successes"] != len(splits["validation"]):
            raise ValueError("Architecture comparison requires complete paired validation results")
        candidate["validation_regions"] = report["regions"]
        candidate["mean_full_volume_inference_seconds"] = report["mean_inference_seconds"]
    selected = max(candidates, key=lambda item: (item["validation_dice"],
                                                  -item["mean_full_volume_inference_seconds"],
                                                  -item["peak_cuda_reserved_bytes"]))
    write_json(output(cfg) / "segmentation_selection.json", {**selected, "candidates": candidates})
    compare_segmenters(output(cfg), candidates)
    return selected


def fold_plan(rows, split, seed):
    development = sorted(split["train"] + split["validation"])
    strata = [f"{rows[pid]['grade']}_{rows[pid]['survival_eligible']}" for pid in development]
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    for fold, (remaining, predicted) in enumerate(folds.split(development, strata), 1):
        train_rows, val_rows = partition([rows[development[i]] for i in remaining], .15, seed + fold)
        held = [development[i] for i in predicted]
        yield fold, sorted(p["patient_id"] for p in train_rows), sorted(p["patient_id"] for p in val_rows), held


def generate_oof(cfg, resume=False):
    check_training_unlocked(cfg)
    rows, splits = load_cohort(cfg)
    device = device_for(cfg)
    main = chosen_checkpoint(cfg)
    main_hash = file_hash(main)
    model, state = load_checkpoint(main, device)
    del model
    verify_checkpoint(state, splits, splits["train"] + splits["validation"], splits["test"])
    settings = {**cfg, **state["config"]}
    root = output(cfg)
    for fold, train_ids, val_ids, held in fold_plan(rows, splits, cfg["seed"]):
        print(f"Out-of-fold segmentation: fold {fold}/3", flush=True)
        directory = root / "checkpoints" / "oof" / f"fold_{fold}"
        path = directory / "best.pth"
        latest = directory / "latest.pth"
        snapshot = None
        if resume and latest.exists():
            model, snapshot = load_checkpoint(latest, device)
            del model
        completed = snapshot and (snapshot["epoch"] >= settings["epochs"] or snapshot["stale"] >= settings["patience"])
        if not completed:
            path = train(settings, rows, train_ids, val_ids, digest(splits), directory, resume and latest.exists())
        model, state = load_checkpoint(path, device)
        verify_checkpoint(state, splits, train_ids + val_ids, held + splits["test"])
        if set(state["contract"]["training_ids"]) != set(train_ids) or set(state["contract"]["validation_ids"]) != set(val_ids) or state["config"] != training_config(settings):
            raise ValueError("OOF checkpoint disagrees with fixed fold")
        checkpoint_sha = file_hash(path)
        for pid in held:
            if not rows[pid]["survival_eligible"]:
                continue
            mask_path = root / "oof_masks" / f"{pid}.nii.gz"
            metadata_path = root / "oof_masks" / f"{pid}.json"
            metadata = {"patient_id": pid, "fold": fold, "cohort": digest(splits), "label_space": "brats",
                        "checkpoint": path.relative_to(ROOT).as_posix(), "checkpoint_sha256": checkpoint_sha,
                        "segmentation_sha256": main_hash}
            if resume and mask_path.exists() and metadata_path.exists():
                existing = read_json(metadata_path)
                if existing == {**metadata, "mask_sha256": file_hash(mask_path)}:
                    continue
            segment_patient(model, state["config"], patient_paths(rows[pid]), device, mask_path)
            write_json(metadata_path, {**metadata, "mask_sha256": file_hash(mask_path)})
        del model


def eligible_development(rows, splits):
    return {pid for pid in splits["train"] + splits["validation"] if rows[pid]["survival_eligible"]}


def feature_table(cfg):
    check_training_unlocked(cfg)
    rows, splits = load_cohort(cfg)
    root = output(cfg)
    main_hash = file_hash(chosen_checkpoint(cfg))
    destination = root / "features"
    schema = {"feature_groups": feature_groups(), "cohort": digest(splits), "segmentation_sha256": main_hash,
              "settings": dict(FEATURE_SETTINGS),
              "units": {"age": "years", "volume_cm3": "cm³", "volume_mm3": "mm³", "surface_mm2": "mm²",
                        "survival_days": "days", "intensity": "within-modality z-score"},
              "label_space": "brats", "roi": "WT"}
    write_json(destination / "feature_schema.json", schema)
    frame, failures = [], []
    for fold, training, validation, held in fold_plan(rows, splits, cfg["seed"]):
        registered = None
        for pid in sorted(set(held) & eligible_development(rows, splits)):
            metadata = read_json(root / "oof_masks" / f"{pid}.json")
            mask = root / "oof_masks" / f"{pid}.nii.gz"
            if (metadata["patient_id"] != pid or metadata["fold"] != fold or metadata["cohort"] != digest(splits)
                    or metadata["label_space"] != "brats" or metadata["mask_sha256"] != file_hash(mask)
                    or metadata["segmentation_sha256"] != main_hash):
                raise ValueError(f"Invalid OOF mask provenance for {pid}")
            if registered is None:
                path = ROOT / metadata["checkpoint"]
                model, state = load_checkpoint(path, device_for(cfg))
                del model
                verify_checkpoint(state, splits, training + validation, held + splits["test"])
                registered = (metadata["checkpoint"], file_hash(path))
            if registered != (metadata["checkpoint"], metadata["checkpoint_sha256"]):
                raise ValueError(f"Inconsistent OOF checkpoint for {pid}")
            partial = destination / "patients" / f"{pid}.json"
            signature = digest([metadata, schema])
            cached = read_json(partial) if partial.exists() else {}
            if cached.get("signature") == signature:
                record, flags = cached["record"], cached["flags"]
            else:
                paths = patient_paths(rows[pid])
                volume = load_volume(paths)
                original = next(array for tag, array, _ in load_aligned({**paths, "seg": mask}) if tag == "seg")
                features, flags = extract(volume, labels(original, "brats", "internal"), rows[pid]["age"])
                features = {k: v if v is not None and np.isfinite(v) else None for k, v in features.items()}
                record = {**features, "patient_id": pid, "partition": "development", "fold": fold,
                          "checkpoint_sha256": metadata["checkpoint_sha256"], "mask_sha256": metadata["mask_sha256"],
                          "survival_days": rows[pid]["survival_days"], "abstain": unusable(flags),
                          "status": "abstained" if unusable(flags) else "flagged" if flags else "ok"}
                write_json(partial, {"signature": signature, "record": record, "flags": flags})
            frame.append(record)
            failures.extend({"patient_id": pid, "reason": flag} for flag in flags)
    table = pd.DataFrame(frame)
    write_csv(destination / "survival_features.csv", table)
    write_json(destination / "table_provenance.json", {"table_sha256": file_hash(destination / "survival_features.csv"), "schema": digest(schema)})
    write_csv(destination / "extraction_failures.csv", pd.DataFrame(failures, columns=["patient_id", "reason"]))
    return table


def verified_feature_table(cfg, rows, splits):
    directory = output(cfg) / "features"
    schema = read_json(directory / "feature_schema.json")
    provenance = read_json(directory / "table_provenance.json")
    csv = directory / "survival_features.csv"
    if (schema["cohort"] != digest(splits) or schema["segmentation_sha256"] != file_hash(chosen_checkpoint(cfg))
            or schema["settings"] != dict(FEATURE_SETTINGS)
            or schema["feature_groups"] != feature_groups() or provenance["schema"] != digest(schema)
            or provenance["table_sha256"] != file_hash(csv)):
        raise ValueError("Survival feature configuration or provenance changed")
    table = pd.read_csv(csv)
    if set(table["patient_id"]) != eligible_development(rows, splits) or table["patient_id"].duplicated().any():
        raise ValueError("Survival feature table differs from eligible development cohort")
    for row in table.itertuples():
        if row.partition != "development" or row.survival_days != rows[row.patient_id]["survival_days"]:
            raise ValueError("Invalid feature cohort or survival label")
    return table, schema["segmentation_sha256"]


def evaluate_volume(model, settings, paths, device, mask_path, bundle=None, age=None):
    volume, mask = segment_patient(model, settings, paths, device, mask_path)
    if bundle is None:
        return volume, mask, {}, [], {}
    features, flags = extract(volume, mask, age)
    estimates = {}
    if not unusable(flags):
        for candidate in bundle["models"]:
            prediction = predict_days(bundle, features, candidate)
            if np.isfinite(prediction):
                estimates[candidate] = prediction
            else:
                flags.append(f"{candidate}: nonfinite_prediction")
    return volume, mask, features, flags, estimates


def bundle_path(cfg):
    return output(cfg) / "survival_models" / "survival.joblib"


def validate_bundle(bundle, path, cfg):
    if bundle["version"] != 1 or bundle["segmentation_sha256"] != file_hash(path):
        raise ValueError("Survival model is incompatible with the segmentation checkpoint")
    if bundle["feature_settings"] != FEATURE_SETTINGS:
        raise ValueError("The saved model uses incompatible feature settings")


def predict(cfg, folder, age):
    if age is not None and not 0 < age <= 120:
        raise ValueError("Age must be between 0 and 120 years")
    path = chosen_checkpoint(cfg)
    bundle = joblib.load(bundle_path(cfg))
    validate_bundle(bundle, path, cfg)
    device = device_for(cfg)
    model, state = load_checkpoint(path, device)
    dest = output(cfg) / "predictions" / folder.name / "segmentation.nii.gz"
    _, _, features, flags, estimates = evaluate_volume(model, state["config"], discover(folder), device, dest, bundle, age)
    days = estimates.get(bundle["selected"])
    result = {"patient_id": folder.name, "segmentation": str(dest), "mask_label_space": "brats",
              "volumes_cm3": {k[:-4]: v for k, v in features.items() if k.endswith("_cm3")},
              "survival_days": days, "survival_category": category(days) if days is not None else None,
              "feature_quality_flags": flags, "checkpoint": str(path), "checkpoint_sha256": file_hash(path),
              "survival_model": bundle["selected"], "warnings": [NOTICE, *(["Age missing"] if age is None else [])]}
    write_json(dest.parent / "prediction.json", result)
    return result


def summarize_segmentation(frame, seed):
    rng = np.random.default_rng(seed)
    summary = {}
    for region, items in frame.groupby("region"):
        summary[region] = {}
        for key in ("dice", "iou", "hd95_mm", "sensitivity", "specificity", "precision"):
            values = items[key].dropna().to_numpy(dtype=float)
            if len(values):
                means = [rng.choice(values, size=len(values)).mean() for _ in range(1000)] if len(values) > 1 else []
                summary[region][key] = {"n": len(values), "undefined": len(items) - len(values),
                                         "mean": float(values.mean()), "median": float(np.median(values)),
                                         "std": float(values.std(ddof=1)) if len(values) > 1 else None,
                                         "bootstrap_ci95": np.percentile(means, [2.5, 97.5]).tolist() if means else None}
            else:
                summary[region][key] = {"n": 0, "undefined": len(items)}
    return summary


def evaluate(cfg, final=False, survival=False):
    from .plots import evaluation_plots, overlay

    if survival and not final:
        raise ValueError("Survival development estimates are saved by training CV. Final evaluation requires --final-test.")
    rows, splits = load_cohort(cfg)
    root = output(cfg)
    group = "test" if final else "validation"
    path = chosen_checkpoint(cfg) if final else checkpoint_path(cfg)
    device = device_for(cfg)
    model, state = load_checkpoint(path, device)
    verify_checkpoint(state, splits, splits["train"] + splits["validation"], splits["test"] if final else ())
    if not final and set(state["contract"]["training_ids"]) & set(splits[group]):
        raise ValueError("Checkpoint fitted on development evaluation patients")
    bundle = None
    if final:
        exposure = read_json(root / "manifests" / "phase2_historical_exposure.json")
        omitted = set(exposure["excluded_from_sensitivity"])
        if exposure["cohort"] != digest(splits) or len(omitted) != 9 or not omitted <= set(splits["test"]):
            raise ValueError("Historical exposure report does not match the locked cohort")
        artifact = bundle_path(cfg)
        bundle = joblib.load(artifact)
        validate_bundle(bundle, path, cfg)
        if bundle["cohort"] != digest(splits) or set(bundle["dev_ids"]) != eligible_development(rows, splits):
            raise ValueError("Survival bundle does not match the development cohort")
        lock = {"cohort": digest(splits), "segmentation": file_hash(path), "survival": file_hash(artifact),
                "segmentation_config": state["config"], "preprocessing_version": state["preprocessing"],
                "survival_selected": bundle["selected"], "feature_settings": bundle["feature_settings"],
                "feature_schema": bundle["features"], "sensitivity_excluded": sorted(omitted),
                "evaluation": "Retrospective internal validation. Full-volume BraTS regions and fixed survival categories.",
                "evaluation_code": {name: file_hash(ROOT / "src" / name) for name in
                                    ("workflow.py", "data.py", "segmentation.py", "survival.py")}}
        lock_file = root / "final_lock.json"
        if lock_file.exists():
            frozen = read_json(lock_file)
            if frozen != lock:
                unchanged_inputs = {**lock, "evaluation_code": frozen["evaluation_code"]} == frozen
                completed_report = root / "metrics" / "test" / "completed.json"
                if not (unchanged_inputs and completed_report.exists() and matches_frozen_source(frozen["evaluation_code"])):
                    raise ValueError("Final experiment already locked to different artifacts")
            lock = frozen
        else:
            write_json(lock_file, lock)
    dest = root / "metrics" / (group if final else f"{group}_{cfg['model']}")
    completed = dest / "completed.json"
    if final and completed.exists():
        marker = read_json(completed)
        if marker["lock"] != lock or any(file_hash(dest / name) != sha for name, sha in marker["results"].items()):
            raise ValueError("Final evaluation artifacts no longer match their recorded hashes")
        result = read_json(dest / "segmentation_summary.json")
        result["survival"] = read_json(dest / "survival_summary.json")
        result["sensitivity"] = read_json(dest / "historical_exposure_sensitivity.json")
        return result
    seg_rows, surv_rows, failures = [], [], []
    confusion = np.zeros((4, 4), np.int64)
    raw_features = []
    for index, pid in enumerate(splits[group], 1):
        if index == 1 or index % 10 == 0 or index == len(splits[group]):
            print(f"{group} evaluation ({state['config']['model']}): patient {index}/{len(splits[group])}", flush=True)
        row = rows[pid]
        eligible = survival and row["survival_eligible"]
        started = time.perf_counter()
        try:
            paths = patient_paths(row)
            volume, predicted = segment_patient(model, state["config"], paths, device, dest / "masks" / f"{pid}.nii.gz")
            segmentation_seconds = time.perf_counter() - started
            truth = next(array for tag, array, _ in load_aligned(patient_paths(row, True)) if tag == "seg")
            truth = labels(truth, "brats", "internal")
            confusion += np.bincount((4 * truth + predicted).ravel(), minlength=16).reshape(4, 4)
            for region, measures in region_metrics(predicted, truth, geometry(volume.reference)).items():
                seg_rows.append({"patient_id": pid, "grade": row["grade"], "region": region,
                                 "inference_seconds": segmentation_seconds, **measures})
        except (ValueError, OSError, RuntimeError) as exc:
            failures.append({"patient_id": pid, "stage": "segmentation", "reason": str(exc)})
            continue
        if not (dest / "mri_overlay.png").exists():
            try:
                overlay(volume, truth, predicted, dest / "mri_overlay.png")
            except (ValueError, OSError, RuntimeError) as exc:
                failures.append({"patient_id": pid, "stage": "visualization", "reason": str(exc)})
        if eligible:
            try:
                features, flags = extract(volume, predicted, row["age"])
                raw_features.append({"patient_id": pid, **features, "flags": json.dumps(flags)})
                if unusable(flags):
                    failures.append({"patient_id": pid, "stage": "survival", "reason": ", ".join(flags)})
                    continue
                estimates = {name: predict_days(bundle, features, name) for name in bundle["models"]}
                if not all(np.isfinite(num) for num in estimates.values()):
                    raise ValueError("Nonfinite survival estimate")
                surv_rows.append({"patient_id": pid, "age": row["age"], "gtr": row["gtr_eligible"], "actual_days": row["survival_days"],
                                  "predicted_days": estimates[bundle["selected"]], **estimates})
            except (ValueError, OSError, RuntimeError) as exc:
                failures.append({"patient_id": pid, "stage": "survival", "reason": str(exc)})
    frame = pd.DataFrame(seg_rows)
    write_csv(dest / "failures.csv", pd.DataFrame(failures, columns=["patient_id", "stage", "reason"]))
    if frame.empty:
        raise RuntimeError(f"No segmentation results. See {dest / 'failures.csv'}")
    write_csv(dest / "segmentation_per_patient.csv", frame)
    if not final:
        grade_summary = frame.groupby(["grade", "region"]).dice.agg(["size", "mean", "median"]).reset_index()
        write_csv(dest / "validation_dice_by_grade.csv", grade_summary)
        lowest = frame.sort_values(["region", "dice", "patient_id"]).groupby("region").head(5)
        write_csv(dest / "lowest_validation_dice.csv", lowest)
    result = {"cohort": group, "checkpoint_sha256": file_hash(path),
              "mean_inference_seconds": float(frame["inference_seconds"].mean()),
              "n_segmentation": len(splits[group]), "segmentation_successes": len(frame) // 3,
              "segmentation_failures": len(splits[group]) - len(frame) // 3, "regions": summarize_segmentation(frame, cfg["seed"]),
              "class_order": ["background", "necrotic/non-enhancing core", "edema", "enhancing tumor"],
              "class_confusion": confusion.tolist(), "notice": NOTICE}
    write_json(dest / "segmentation_summary.json", result)
    surv = pd.DataFrame(surv_rows)
    if survival:
        n = sum(rows[pid]["survival_eligible"] for pid in splits[group])
        scores = {"selected": bundle["selected"], "eligible": n, "successful": len(surv), "failed": n - len(surv),
                  "eligible_gtr": sum(rows[pid]["gtr_eligible"] for pid in splits[group]), "notice": NOTICE}
        if not surv.empty:
            gtr = surv[surv["gtr"]]
            scores["models"] = {name: survival_metrics(surv["actual_days"], surv[name]) for name in bundle["models"]}
            scores["gtr"] = survival_metrics(gtr["actual_days"], gtr["predicted_days"])
        write_csv(dest / "survival_per_patient.csv", surv)
        write_csv(dest / "predicted_features.csv", pd.DataFrame(raw_features))
        write_json(dest / "survival_summary.json", scores)
        result["survival"] = scores
    evaluation_plots(dest, frame, surv, pd.DataFrame(raw_features))
    if final:
        subset_ids = set(splits["test"]) - omitted
        seg_subset = frame[frame.patient_id.isin(subset_ids)]
        surv_subset = surv[surv.patient_id.isin(subset_ids)] if not surv.empty else surv
        sensitivity = {"excluded": sorted(omitted), "segmentation_eligible": len(subset_ids),
                       "segmentation_successful": len(seg_subset) // 3,
                       "regions": summarize_segmentation(seg_subset, cfg["seed"]),
                       "survival_eligible": sum(rows[pid]["survival_eligible"] for pid in subset_ids),
                       "survival_successful": len(surv_subset),
                       "survival": survival_metrics(surv_subset["actual_days"], surv_subset["predicted_days"])
                       if not surv_subset.empty else {"n": 0},
                       "interpretation": exposure["interpretation"]}
        write_json(dest / "historical_exposure_sensitivity.json", sensitivity)
        result["sensitivity"] = sensitivity
        artifacts = ["segmentation_summary.json", "segmentation_per_patient.csv", "survival_summary.json",
                     "survival_per_patient.csv", "predicted_features.csv", "failures.csv",
                     "historical_exposure_sensitivity.json"]
        write_json(completed, {"lock": lock, "results": {name: file_hash(dest / name) for name in artifacts}})
    return result

