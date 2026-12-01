"""Record Phase 2 cohort provenance without evaluating any patient."""

import os
import random

import torch

from .common import ROOT, config, digest, file_hash, output, read_json, write_csv, write_json
from .data import load_cohort
from .segmentation import training_config


def historical_report(cfg, splits):
    inventory = read_json(output(cfg) / "manifests" / "historical_export_inventory.json")
    masks = set(inventory["patient_ids"])
    dataset = ROOT / cfg["dataset"]
    reconstructed = [pid for grade in ("HGG", "LGG") for pid in os.listdir(dataset / grade)]
    random.Random(42).shuffle(reconstructed)
    train_end = int(len(reconstructed) * .70)
    val_end = train_end + int(len(reconstructed) * .15)
    reconstructed_test = set(reconstructed[val_end:])
    overlap = sorted(masks & set(splits["test"]))
    if len(masks) != 51 or len(overlap) != 9:
        raise ValueError("Legacy mask inventory differs from the prespecified Phase 2 exposure cohort")
    return {"cohort": digest(splits), "legacy_mask_count": len(masks), "excluded_from_sensitivity": overlap,
            "reconstructed_test_matches_export_inventory": reconstructed_test == masks,
            "sensitivity_size": len(splits["test"]) - len(overlap),
            "evidence": {"segmentation_evaluation": "Legacy source evaluates its test loader each epoch and exports masks for that list.",
                         "segmentation_training": "Source joins only its training partition to the optimizer. The saved weights contain no patient list.",
                         "survival": "Legacy survival scripts split rows from exported masks. No saved patient assignments link the fitted artifacts to individual rows.",
                         "hyperparameter_selection": "Test scores were visible during training. Historical human use of those scores is unverified."},
            "interpretation": "Retrospective internal validation. The sensitivity patients cannot be certified historically unseen."}


def audit():
    import pandas as pd

    default = config(ROOT / "configs/default.yaml")
    rows, splits = load_cohort(default)
    root = output(default)
    checks = {}
    for name in ("resnet2d", "proposed_model"):
        cfg = config(ROOT / "configs" / f"{name}.yaml")
        for kind in ("best", "latest"):
            path = root / "checkpoints" / cfg["model"] / f"{kind}.pth"
            state = torch.load(path, map_location="cpu", weights_only=True)
            expected = {"training_ids": sorted(splits["train"]), "validation_ids": sorted(splits["validation"]),
                        "cohort": digest(splits)}
            if state["contract"] != expected or state["config"] != training_config(cfg):
                raise ValueError(f"Checkpoint provenance or configuration mismatch: {path}")
            for key in ("model", "optimizer", "scheduler", "scaler", "history", "stale"):
                if key not in state:
                    raise ValueError(f"Resume state missing {key}: {path}")
            checks[f"{cfg['model']}/{kind}"] = {"epoch": state["epoch"], "sha256": file_hash(path)}
    directory = root / "manifests"
    write_json(directory / "phase2_checkpoint_audit.json", checks)
    write_json(directory / "phase2_historical_exposure.json", historical_report(default, splits))
    records = [{"patient_id": pid, "split": partition, "matched_mri": True,
                **{key: rows[pid][key] for key in ("age", "survival_days", "survival_eligible",
                                                  "survival_reason", "resection", "event", "gtr_eligible")}}
               for partition in ("train", "validation", "test") for pid in splits[partition]]
    frame = pd.DataFrame(records)
    write_csv(directory / "phase2_survival_eligibility.csv", frame)
    summary = {}
    for name, group in [("all", frame), ("development", frame[frame.split != "test"]),
                        ("test", frame[frame.split == "test"])]:
        valid = group[group.survival_eligible]
        summary[name] = {"matched_mri": len(group), "valid_duration": len(valid),
                         "valid_age": int(group.age.notna().sum()), "valid_duration_and_age": int(valid.age.notna().sum()),
                         "recorded_resection": int(group.resection.ne("").sum()), "gtr": int(group.resection.eq("GTR").sum()),
                         "eligible_gtr": int(group.gtr_eligible.sum()), "event_records": int(group.event.fillna("").ne("").sum())}
    write_json(directory / "phase2_survival_counts.json", summary)
    print(summary)


if __name__ == "__main__":
    audit()
