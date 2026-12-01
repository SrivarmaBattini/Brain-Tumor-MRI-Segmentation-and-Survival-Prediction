"""Report the prespecified secondary segmenter without changing frozen results."""

import json

import numpy as np
import pandas as pd
import torch

from .common import config, digest, file_hash, output, read_json, write_csv, write_json
from .data import geometry, load_cohort, load_volume, patient_paths
from .plots import plt, save
from .segmentation import device_for, load_checkpoint, region_metrics, segment_patient
from .workflow import checkpoint_path, summarize_segmentation, verify_checkpoint


def compare(cfg):
    root = output(cfg)
    dest = root / "metrics" / "secondary_segmentation"
    original = root / "metrics" / "test"
    lock = read_json(root / "final_lock.json")
    completed = read_json(original / "completed.json")
    if completed["lock"] != lock or any(file_hash(original / k) != v for k, v in completed["results"].items()):
        raise ValueError("Primary results do not match the completion record")
    selection = read_json(root / "segmentation_selection.json")
    alternate = next(x for x in selection["candidates"] if x["model"] != selection["model"])
    path = checkpoint_path(cfg, alternate["model"])
    sha = file_hash(path)
    if sha != alternate["sha256"] or selection["sha256"] != lock["segmentation"]:
        raise ValueError("The comparison checkpoints do not match the development selection record")
    rows, splits = load_cohort(cfg)
    if digest(splits) != lock["cohort"]:
        raise ValueError("The test cohort differs from the frozen study")
    device = device_for(cfg)
    model, state = load_checkpoint(path, device)
    verify_checkpoint(state, splits, splits["train"] + splits["validation"], splits["test"])
    records, failures = [], []
    for i, pid in enumerate(splits["test"], 1):
        if i == 1 or i % 10 == 0 or i == len(splits["test"]):
            print(f"Secondary segmentation evaluation {i}/{len(splits['test'])}", flush=True)
        try:
            volume, mask = segment_patient(model, state["config"], patient_paths(rows[pid]), device,
                                           dest / "masks" / f"{pid}.nii.gz")
            truth = load_volume(patient_paths(rows[pid], True)).y
            values = region_metrics(mask, truth, geometry(volume.reference))
            records.extend({"patient_id": pid, "region": region, **metrics} for region, metrics in values.items())
        except (ValueError, RuntimeError, OSError) as exc:
            failures.append({"patient_id": pid, "reason": str(exc)})
    frame = pd.DataFrame(records)
    write_csv(dest / "failures.csv", pd.DataFrame(failures, columns=["patient_id", "reason"]))
    if frame.empty:
        raise RuntimeError("Secondary evaluation produced no metrics")
    write_csv(dest / "segmentation_per_patient.csv", frame)
    excluded = set(lock["sensitivity_excluded"])
    subset = frame[~frame.patient_id.isin(excluded)]
    result = {"model": alternate["model"], "sha256": sha, "eligible": len(splits["test"]),
              "successful": frame.patient_id.nunique(), "regions": summarize_segmentation(frame, cfg["seed"]),
              "sensitivity_eligible": len(splits["test"]) - len(excluded),
              "sensitivity_successful": subset.patient_id.nunique(),
              "sensitivity_regions": summarize_segmentation(subset, cfg["seed"]),
              "protocol": "Secondary comparison after the primary lock. No model reselection."}
    write_json(dest / "segmentation_summary.json", result)
    primary = pd.read_csv(original / "segmentation_per_patient.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ("dice", "hd95_mm")):
        regions = ("WT", "TC", "ET")
        positions = np.arange(len(regions))
        for offset, table, name in [(-.2, primary, selection["model"]), (.2, frame, alternate["model"])]:
            means = table.groupby("region")[metric].mean()
            ax.bar(positions + offset, means.reindex(regions), width=.4, label=name)
        ax.set(xticks=positions, xticklabels=regions, ylabel="Mean Dice" if metric == "dice" else "Mean HD95 (mm)")
        ax.legend()
    save(fig, dest / "comparison.png")
    return result


if __name__ == "__main__":
    torch.set_num_threads(4)
    print(json.dumps(compare(config("configs/phase2.yaml")), indent=2))
