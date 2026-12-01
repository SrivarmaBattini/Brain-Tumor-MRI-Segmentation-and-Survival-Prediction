import hashlib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .common import ROOT, digest, output, read_json, write_csv, write_json

MODALITIES = ("flair", "t1", "t1ce", "t2")
REGIONS = {"WT": (1, 2, 3), "TC": (1, 3), "ET": (3,), "edema": (2,), "necrotic": (1,)}
LABELS = {"brats": (0, 1, 2, 4), "internal": (0, 1, 2, 3)}
PREPROCESSING_VERSION = 2
FOREGROUND_MARGIN = 8


def labels(array, source, dest):
    if not np.isin(array, LABELS[source]).all():
        raise ValueError(f"Invalid {source} mask labels")
    result = array.astype(np.uint8, copy=True)
    if source != dest:
        result[result == LABELS[source][-1]] = LABELS[dest][-1]
    return result


def discover(folder, labelled=False):
    folder = Path(folder)
    paths = {}
    for tag in MODALITIES + (("seg",) if labelled else ()):
        matches = [folder / f"{folder.name}_{tag}{ext}" for ext in (".nii", ".nii.gz")]
        matches = [p for p in matches if p.is_file()]
        if len(matches) != 1:
            raise ValueError(f"{folder.name}: expected exactly one {tag} file, got {len(matches)}")
        paths[tag] = matches[0]
    return paths


def geometry(image):
    if len(image.shape) != 3 or not np.isfinite(image.affine).all():
        raise ValueError("Expected finite affine and three-dimensional NIfTI")
    unit = image.header.get_xyzt_units()[0]
    if unit not in {"mm", "meter", "micron"}:
        raise ValueError(f"Unverified spatial units: {unit}")
    affine = image.affine.copy()
    affine[:3] *= {"mm": 1, "meter": 1000, "micron": .001}[unit]
    if abs(np.linalg.det(affine[:3, :3])) < 1e-10:
        raise ValueError("Singular spatial affine")
    return affine


def load_aligned(paths):
    reference = nib.load(paths["flair"])
    affine = geometry(reference)
    for tag, path in paths.items():
        image = reference if tag == "flair" else nib.load(path)
        if image.shape != reference.shape or not np.allclose(geometry(image), affine, atol=1e-4, rtol=0):
            raise ValueError(f"Misaligned {tag}: {path}")
        array = image.get_fdata(dtype=np.float32, caching="unchanged")
        if not np.isfinite(array).all():
            raise ValueError(f"Nonfinite {tag}: {path}")
        yield tag, array, reference


def normalize(array):
    keep = np.isfinite(array) & (array != 0)
    result = np.zeros(array.shape, np.float32)
    if keep.any():
        values = array[keep]
        result[keep] = (values - values.mean(dtype=np.float64)) / (values.std(dtype=np.float64) + 1e-6)
    return result


@dataclass
class Volume:
    x: np.ndarray
    y: np.ndarray | None
    reference: object
    crop: tuple

    def restore(self, cropped):
        result = np.zeros(self.reference.shape, dtype=np.uint8)
        result[self.crop] = cropped
        return result


def load_volume(paths):
    channels = []
    target = None
    for tag, array, reference in load_aligned(paths):
        if tag == "seg":
            target = labels(array, "brats", "internal")
        else:
            foreground = array != 0 if not channels else foreground | (array != 0)
            channels.append(normalize(array))
    if not foreground.any():
        raise ValueError("All MRI modalities are empty")
    indices = np.where(foreground)
    crop = tuple(slice(max(0, int(axis.min()) - FOREGROUND_MARGIN),
                       min(size, int(axis.max()) + 1 + FOREGROUND_MARGIN))
                 for axis, size in zip(indices, foreground.shape))
    return Volume(np.stack([x[crop] for x in channels]), target, reference, crop)


def export_mask(mask, reference, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = reference.header.copy()
    header.set_data_dtype(np.uint8)
    header.set_slope_inter(1, 0)
    nib.save(nib.Nifti1Image(labels(mask, "internal", "brats"), reference.affine, header), path)


def canonical(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def clinical(root, ids):
    mapping = pd.read_csv(root / "name_mapping.csv", dtype=str)
    aliases = defaultdict(set)
    related = defaultdict(set)
    id_lookup = {canonical(pid): pid for pid in ids}
    for row in mapping.to_dict("records"):
        pid = id_lookup.get(canonical(row.get("BraTS_2019_subject_ID")))
        if pid:
            for field, value in row.items():
                if field != "Grade" and pd.notna(value):
                    aliases[canonical(value)].add(pid)
                    related[canonical(value)].add(pid)
    table = pd.read_csv(root / "survival_data.csv", dtype=str)
    table.columns = [canonical(key) for key in table.columns]
    id_column = next(key for key in ("brats19id", "brats2019subjectid", "patientid") if key in table)
    survival_column = next(key for key in ("survivaldays", "survival") if key in table)
    event_column = next((key for key in ("event", "eventobserved", "censored", "censoringstatus") if key in table), None)
    records = defaultdict(list)
    unmatched = []
    for row in table.to_dict("records"):
        key = canonical(row[id_column])
        matches = {id_lookup[key]} if key in id_lookup else aliases[key]
        if len(matches) != 1:
            unmatched.append(str(row[id_column]))
            continue
        pid = next(iter(matches))
        days, age = pd.to_numeric([row[survival_column], row.get("age")], errors="coerce")
        event = str(row.get(event_column, "")).strip().upper() if event_column else ""
        observed = not event_column or event in (
            {"0", "0.0", "FALSE", "NO", "UNCENSORED", "OBSERVED"}
            if event_column in {"censored", "censoringstatus"}
            else {"1", "1.0", "TRUE", "YES", "DEAD", "DECEASED", "OBSERVED"}
        )
        records[pid].append({
            "survival_days": float(days) if np.isfinite(days) and days > 0 and observed else None,
            "age": float(age) if np.isfinite(age) and 0 < age <= 120 else None,
            "resection": str(row.get("resectionstatus", "")).strip().upper() if pd.notna(row.get("resectionstatus")) else "",
            "event": event,
        })
    duplicates = [pid for pid, rows in records.items() if len(rows) != 1]
    return {pid: rows[0] for pid, rows in records.items() if len(rows) == 1}, related, {
        "survival_rows": len(table), "matched_survival_patients": len(records),
        "unmatched_or_ambiguous_rows": unmatched, "duplicate_clinical_ids": duplicates,
        "event_column": event_column,
    }


def audit(cfg):
    root = ROOT / cfg["dataset"]
    dest = output(cfg) / "manifests"
    folders = [(grade, p) for grade in ("HGG", "LGG") for p in sorted((root / grade).iterdir()) if p.is_dir()]
    counts = Counter(p.name for _, p in folders)
    records, related, report = clinical(root, counts)
    excluded = []
    patients = []
    scan_hashes = defaultdict(list)
    for grade, folder in folders:
        pid = folder.name
        try:
            if counts[pid] != 1:
                raise ValueError("Duplicate patient directory")
            paths = discover(folder, True)
            hashes = []
            has_foreground = False
            for tag, array, reference in load_aligned(paths):
                if tag == "seg":
                    labels(array, "brats", "internal")
                else:
                    has_foreground |= bool(np.any(array))
                    hashes.append(hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest())
            if not has_foreground:
                raise ValueError("All MRI modalities are empty")
            scan_hashes[tuple(hashes)].append(pid)
            affine = geometry(reference)
            record = records.get(pid, {})
            days, age = record.get("survival_days"), record.get("age")
            patients.append(dict(patient_id=pid, grade=grade,
                paths={tag: p.relative_to(ROOT).as_posix() for tag, p in paths.items()},
                shape=list(reference.shape), affine_mm=affine.tolist(),
                spacing=nib.affines.voxel_sizes(affine).tolist(), orientation=list(nib.aff2axcodes(affine)),
                image_hashes=hashes,
                files={tag: [p.stat().st_size, p.stat().st_mtime_ns] for tag, p in paths.items()},
                age=age, survival_days=days, event=record.get("event"),
                resection=record.get("resection", ""), survival_eligible=days is not None,
                survival_reason=("eligible" if days is not None else "duplicate clinical rows" if pid in report["duplicate_clinical_ids"] else "missing, censored, or invalid duration"),
                gtr_eligible=days is not None and age is not None and record.get("resection") == "GTR"))
        except (ValueError, OSError, EOFError, nib.filebasedimages.ImageFileError) as exc:
            excluded.append({"patient_id": pid, "grade": grade, "reason": str(exc)})
    linked = set()
    for group in [*related.values(), *scan_hashes.values()]:
        if len(group) > 1:
            linked.update(group)
    for row in patients:
        if row["patient_id"] in linked:
            excluded.append({"patient_id": row["patient_id"], "grade": row["grade"], "reason": "Related identifier or identical MRI series"})
    patients = [row for row in patients if row["patient_id"] not in linked]
    if not patients:
        raise ValueError("No usable patients")
    report.update(found_by_grade=dict(Counter(g for g, _ in folders)),
                  usable_by_grade=dict(Counter(p["grade"] for p in patients)),
                  eligible_survival=sum(p["survival_eligible"] for p in patients),
                  valid_ages=sum(p["age"] is not None for p in patients),
                  resection_status=dict(Counter(p["resection"] or "missing" for p in patients)),
                  gtr_eligible=sum(p["gtr_eligible"] for p in patients), exclusions=excluded)
    write_json(dest / "dataset_audit.json", report)
    write_json(dest / "patients.json", patients)
    frame = pd.DataFrame([{**{k: v for k, v in row.items() if k != "paths"}, **row["paths"]} for row in patients])
    write_csv(dest / "patients.csv", frame)
    write_csv(dest / "survival_eligibility.csv", frame[["patient_id", "grade", "age", "survival_days", "resection", "event", "survival_eligible", "survival_reason", "gtr_eligible"]])
    return report


def patient_paths(row, labelled=False):
    paths = {tag: ROOT / path for tag, path in row["paths"].items() if labelled or tag != "seg"}
    for tag, path in paths.items():
        stat = path.stat()
        if [stat.st_size, stat.st_mtime_ns] != row["files"][tag]:
            raise ValueError(f"Audited {tag} file changed for {row['patient_id']}")
    return paths


def partition(rows, fraction, seed):
    strata = [f"{p['grade']}_{p['survival_eligible']}" for p in rows]
    if min(Counter(strata).values()) < 2 or min(len(rows) * fraction, len(rows) * (1 - fraction)) < len(set(strata)):
        strata = [p["grade"] for p in rows]
    if min(Counter(strata).values()) < 2 or min(len(rows) * fraction, len(rows) * (1 - fraction)) < len(set(strata)):
        strata = None
    return train_test_split(rows, test_size=fraction, random_state=seed, stratify=strata)


def prepare(cfg):
    dest = output(cfg) / "manifests"
    rows = read_json(dest / "patients.json")
    path = dest / "splits.json"
    if path.exists():
        _, split = load_cohort(cfg)
        return split["counts"]
    dev, test = partition(rows, .15, cfg["seed"])
    train, val = partition(dev, .15 / .85, cfg["seed"])
    groups = {"train": train, "validation": val, "test": test}
    counts = {name: {"patients": len(group), "survival": sum(p["survival_eligible"] for p in group),
                     "gtr": sum(p["gtr_eligible"] for p in group)} for name, group in groups.items()}
    if counts["test"]["survival"] < cfg["minimum_survival_test"]:
        raise ValueError(f"Insufficient test survival cohort before split lock: {counts}")
    split = {name: sorted(p["patient_id"] for p in group) for name, group in groups.items()}
    write_json(path, {**split, "counts": counts, "manifest": digest(rows), "seed": cfg["seed"]})
    load_cohort(cfg)
    return counts


def load_cohort(cfg):
    dest = output(cfg) / "manifests"
    rows = read_json(dest / "patients.json")
    splits = read_json(dest / "splits.json")
    ids = [pid for group in ("train", "validation", "test") for pid in splits[group]]
    by_id = {p["patient_id"]: p for p in rows}
    if len(ids) != len(set(ids)) or len(rows) != len(by_id) or set(ids) != set(by_id):
        raise ValueError("Invalid or overlapping cohort partitions")
    if splits["manifest"] != digest(rows) or splits["seed"] != cfg["seed"]:
        raise ValueError("Manifest or seed changed after split lock")
    return by_id, splits

