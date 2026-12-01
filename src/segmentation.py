import itertools
import math
import random
import shutil
import time
import warnings

import nibabel as nib
import numpy as np
import psutil
import torch
from scipy import ndimage as ndi
from torch.utils.data import DataLoader, Dataset

from .common import digest, output, write_json
from .data import PREPROCESSING_VERSION, REGIONS, export_mask, geometry, load_volume, patient_paths
from .models import build, loss

VERSION = 1


def device_for(cfg):
    device = torch.device(cfg["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable for this configuration")
    return device


def training_config(cfg):
    excluded = {"device", "epochs", "output", "dataset", "cache_gib", "radiomics", "bin_width", "minimum_roi",
                "minimum_survival_test", "forest_estimators"}
    return {k: v for k, v in cfg.items() if k not in excluded}


def atomic_checkpoint(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def load_checkpoint(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["version"] != VERSION or state["preprocessing"] != PREPROCESSING_VERSION or state["epoch"] < 1:
        raise ValueError("Unsupported checkpoint version or untrained checkpoint")
    model = build(state["config"]).to(device)
    model.load_state_dict(state["model"])
    return model.eval(), state


def augment(image, mask, params, rng):
    if rng.random() < params["flip"]:
        image, mask = np.flip(image, axis=1), np.flip(mask, axis=0)
    theta = np.deg2rad(rng.uniform(-params["degrees"], params["degrees"]))
    scale = 1 + rng.uniform(-params["scale"], params["scale"])
    matrix = np.eye(mask.ndim)
    matrix[:2, :2] = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]) / scale
    center = (np.array(mask.shape) - 1) / 2
    offset = center - matrix @ center
    image = np.stack([ndi.affine_transform(channel, matrix, offset, order=1) for channel in image])
    mask = ndi.affine_transform(mask, matrix, offset, order=0)
    region = image != 0
    image[region] = (image[region] * (1 + rng.uniform(-params["intensity_scale"], params["intensity_scale"]))
                     + rng.uniform(-params["shift"], params["shift"])
                     + rng.normal(0, params["noise"], region.sum()))
    return image, mask


def cache_patient(cfg, row):
    root = output(cfg) / "cache"
    root.mkdir(exist_ok=True, parents=True)
    paths = patient_paths(row, True)
    key = digest([row["patient_id"], row["files"], PREPROCESSING_VERSION])
    path = root / key
    x_file, y_file = path / "x.npy", path / "y.npy"
    if not y_file.exists() or not x_file.exists():
        volume = load_volume(paths)
        cropped = volume.y[volume.crop]
        omitted = np.count_nonzero(volume.y) - np.count_nonzero(cropped)
        if omitted:
            warnings.warn(f"{row['patient_id']}: {omitted} annotated voxels outside MRI crop; "
                          "full-volume evaluation still scores them", stacklevel=2)
        needed = volume.x.nbytes + cropped.nbytes + 4096
        used = sum(f.stat().st_size for f in root.glob("*/*.npy"))
        if used + needed > cfg["cache_gib"] * 2**30 or shutil.disk_usage(root).free < needed + 2**30:
            raise RuntimeError("Disk cache capacity exceeded")
        path.mkdir(exist_ok=True)
        for file, array in [(x_file, volume.x), (y_file, cropped)]:
            temp = file.with_suffix(".partial")
            with temp.open("wb") as stream:
                np.save(stream, array, allow_pickle=False)
            temp.replace(file)
    return x_file, y_file


def pad_to(array, target):
    diffs = [max(0, n - d) for d, n in zip(array.shape[-len(target):], target)]
    return np.pad(array, [(0, 0)] * (array.ndim - len(target)) + [(0, d) for d in diffs])


class TrainingSamples(Dataset):
    def __init__(self, cfg, rows, seed):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.files = [cache_patient(cfg, row) for row in rows]
        self.samples = cfg["samples_per_patient"]
        self.current = None

    def __len__(self):
        return len(self.files) * self.samples

    def __getitem__(self, index):
        patient, sample = divmod(index, self.samples)
        if self.current != patient:
            self.x, self.y = [np.load(path, mmap_mode="r", allow_pickle=False) for path in self.files[patient]]
            self.current = patient
            self.tumor = np.argwhere(self.y > 0)
            self.enhancing = np.argwhere(self.y == 3)
            self.background_slices = np.flatnonzero(~np.any(self.y > 0, axis=(0, 1)))
        x, y = self.x, self.y
        pool = self.enhancing if sample % 4 == 0 and len(self.enhancing) else self.tumor
        center = pool[self.rng.integers(len(pool))] if sample % 4 != 3 and len(pool) else self.rng.integers(y.shape)
        if self.cfg["model"] == "resnet2d":
            z = center[2]
            if sample % 4 == 3 and self.background_slices.size:
                z = self.rng.choice(self.background_slices)
            x, y = x[..., z], y[..., z]
        else:
            p = self.cfg["patch"]
            starts = np.clip(center - p // 2, 0, np.maximum(0, np.array(y.shape) - p))
            region = tuple(slice(s, s + p) for s in starts)
            x, y = pad_to(x[(slice(None), *region)], (p,) * 3), pad_to(y[region], (p,) * 3)
        x, y = augment(x, y, self.cfg["augmentation"], self.rng)
        return torch.from_numpy(x), torch.from_numpy(y.astype(np.int64))


def collate(batch):
    spatial = tuple(math.ceil(max(x.shape[axis + 1] for x, _ in batch) / 32) * 32
                    for axis in range(2)) if batch[0][0].ndim == 3 else batch[0][1].shape
    return (torch.stack([torch.from_numpy(pad_to(x.numpy(), spatial)) for x, _ in batch]),
            torch.stack([torch.from_numpy(pad_to(y.numpy(), spatial)) for _, y in batch]))


def sliding_starts(length, patch):
    return sorted(set([*range(0, length - patch + 1, patch // 2), length - patch]))


@torch.inference_mode()
def infer(model, volume, cfg, device, validation_loss=False):
    model.eval()
    x = volume.x
    amp = cfg["mixed_precision"] and device.type == "cuda"
    losses = []

    def predict_chunk(image, target=None):
        batch = torch.from_numpy(np.ascontiguousarray(image)).to(device)
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(batch)
            if target is not None:
                truth = torch.from_numpy(np.ascontiguousarray(target, dtype=np.int64)).to(device)
                losses.append(float(loss(logits, truth, cfg)))
        return logits.float().softmax(1).cpu().numpy()

    y = volume.y[volume.crop] if validation_loss else None
    if cfg["model"] == "resnet2d":
        h, w, depth = x.shape[1:]
        padded = (math.ceil(h / 32) * 32, math.ceil(w / 32) * 32)
        crop_mask = np.zeros((h, w, depth), np.uint8)
        for z in range(0, depth, cfg["batch_size"]):
            end = z + cfg["batch_size"]
            batch = pad_to(np.moveaxis(x[..., z:end], -1, 0), padded)
            truth = pad_to(np.moveaxis(y[..., z:end], -1, 0), padded) if y is not None else None
            pred = predict_chunk(batch, truth).argmax(1)[:, :h, :w]
            crop_mask[..., z:end] = np.moveaxis(pred, 0, -1)
    else:
        p = cfg["patch"]
        padded = pad_to(x, (p,) * 3)
        probabilities = np.zeros((4, *padded.shape[1:]), np.float32)
        gaussian = np.exp(-.5 * ((np.arange(p) - (p - 1) / 2) / (p / 8)) ** 2)
        weight = np.maximum(np.einsum("i,j,k->ijk", gaussian, gaussian, gaussian), 1e-4).astype("float32")
        truth = pad_to(y, (p,) * 3) if y is not None else None
        for start in itertools.product(*(sliding_starts(n, p) for n in padded.shape[1:])):
            region = tuple(slice(s, s + p) for s in start)
            key = (slice(None), *region)
            probabilities[key] += predict_chunk(padded[key][None], truth[region][None] if truth is not None else None)[0] * weight
        # The shared per-voxel weight denominator cancels in argmax.
        crop_mask = probabilities.argmax(0)[tuple(slice(0, n) for n in x.shape[1:])]
    result = volume.restore(crop_mask)
    if cfg["min_component_mm3"] > 0:
        components, _ = ndi.label(result > 0)
        sizes = np.bincount(components.ravel()) * abs(np.linalg.det(geometry(volume.reference)[:3, :3]))
        result[(components > 0) & (sizes[components] < cfg["min_component_mm3"])] = 0
    return result, float(np.mean(losses)) if losses else None


def region_metrics(prediction, truth, affine, boundary=True):
    result = {}
    for name in ("WT", "TC", "ET"):
        p, t = np.isin(prediction, REGIONS[name]), np.isin(truth, REGIONS[name])
        tp = np.count_nonzero(p & t)
        npred, ntrue = int(p.sum()), int(t.sum())
        fp, fn = npred - tp, ntrue - tp
        tn = p.size - tp - fp - fn
        row = {"dice": 2 * tp / (npred + ntrue) if npred + ntrue else 1.,
               "iou": tp / (tp + fp + fn) if npred + ntrue else 1.,
               "sensitivity": tp / ntrue if ntrue else None,
               "specificity": tn / (tn + fp) if tn + fp else None,
               "precision": tp / npred if npred else None,
               "hd95_mm": None, "empty": "both" if npred == ntrue == 0 else "prediction" if not npred else "target" if not ntrue else "neither"}
        if boundary and npred and ntrue:
            from scipy.spatial import cKDTree
            surfaces = [nib.affines.apply_affine(affine, np.argwhere(mask & ~ndi.binary_erosion(mask))) for mask in (p, t)]
            directed = [cKDTree(a).query(b)[0] for a, b in (surfaces, surfaces[::-1])]
            row["hd95_mm"] = float(max(np.percentile(d, 95) for d in directed))
        result[name] = row
    return result


def train(cfg, rows, train_ids, val_ids, identity, directory, resume=False):
    if not train_ids or not val_ids or set(train_ids) & set(val_ids):
        raise ValueError("Training and validation IDs must be nonempty and disjoint")
    device = device_for(cfg)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    random.seed(cfg["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    latest, best = directory / "latest.pth", directory / "best.pth"
    contract = {"training_ids": sorted(train_ids), "validation_ids": sorted(val_ids), "cohort": identity}
    if latest.exists() and not resume:
        raise FileExistsError(f"{latest} exists. Use --resume or a new output directory.")
    state = None
    if resume:
        model, state = load_checkpoint(latest, device)
        if state["contract"] != contract or state["config"] != training_config(cfg):
            raise ValueError("Checkpoint does not match configuration and cohort")
    else:
        model = build(cfg, initialize=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=4, factor=.5)
    amp = cfg["mixed_precision"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    history = []
    best_score, stale, first = -1., 0, 1
    if state:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history = state["history"]
        best_score, stale, first = state["best_score"], state["stale"], state["epoch"] + 1
        if history[-1]["improved"] and (not best.exists() or best.stat().st_mtime_ns < latest.stat().st_mtime_ns):
            atomic_checkpoint(best, state)
        write_json(directory / "history.json", history)
    if stale >= cfg["patience"] or first > cfg["epochs"]:
        if not best.exists():
            raise FileNotFoundError(f"Missing validated best checkpoint: {best}")
        return best
    training = TrainingSamples(cfg, [rows[i] for i in train_ids], cfg["seed"])
    updates = 0

    def count_update(*_):
        nonlocal updates
        updates += 1

    optimizer.register_step_post_hook(count_update)
    for epoch in range(first, cfg["epochs"] + 1):
        updates = 0
        start = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(cfg["seed"] + epoch)
        rng = np.random.default_rng(cfg["seed"] + epoch)
        training.rng = rng
        order = np.concatenate([np.arange(i * training.samples, (i + 1) * training.samples)
                                for i in rng.permutation(len(train_ids))])
        loader = DataLoader(training, batch_size=cfg["batch_size"], sampler=order,
                            collate_fn=collate, num_workers=0)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.
        for index, (x, y) in enumerate(loader):
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device.type, enabled=amp):
                value = loss(model(x), y, cfg)
            if not torch.isfinite(value):
                raise FloatingPointError("Nonfinite segmentation training loss")
            group_start = index - index % cfg["accumulate"]
            group_size = min(cfg["accumulate"], len(loader) - group_start)
            scaler.scale(value / group_size).backward()
            if (index + 1) % cfg["accumulate"] == 0 or index + 1 == len(loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            total_loss += float(value.detach())
            if (index + 1) % 250 == 0:
                print(f"Epoch {epoch}, batch {index + 1}/{len(loader)}", flush=True)
        val_start = time.perf_counter()
        scores, val_losses = [], []
        for pid in val_ids:
            volume = load_volume(patient_paths(rows[pid], True))
            prediction, val_loss = infer(model, volume, cfg, device, validation_loss=True)
            measures = region_metrics(prediction, volume.y, geometry(volume.reference), boundary=False)
            scores.append([measures[r]["dice"] for r in ("WT", "TC", "ET")])
            val_losses.append(val_loss)
        score = float(np.mean(scores))
        scheduler.step(score)
        improved = score > best_score
        stale = 0 if improved else stale + 1
        best_score = max(best_score, score)
        record = {"epoch": epoch, "optimizer_updates": updates, "training_batches": len(loader),
                  "batches_per_second": len(loader) / (val_start - start),
                  "train_loss": total_loss / len(loader), "validation_loss": float(np.mean(val_losses)),
                  "dice": score, "region_dice": np.mean(scores, axis=0).tolist(), "seconds": time.perf_counter() - start,
                  "validation_seconds": time.perf_counter() - val_start, "improved": improved,
                  "cpu_rss": psutil.Process().memory_info().rss,
                  "peak_cuda_allocated": torch.cuda.max_memory_allocated() if device.type == "cuda" else 0,
                  "peak_cuda_reserved": torch.cuda.max_memory_reserved() if device.type == "cuda" else 0}
        history.append(record)
        state = {"version": VERSION, "preprocessing": PREPROCESSING_VERSION, "epoch": epoch, "contract": contract,
                 "config": training_config(cfg), "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "best_score": best_score,
                 "stale": stale, "history": history, "parameter_count": sum(p.numel() for p in model.parameters())}
        atomic_checkpoint(latest, state)
        if improved:
            atomic_checkpoint(best, state)
        write_json(directory / "history.json", history)
        print(record, flush=True)
        if stale >= cfg["patience"]:
            break
    if not best.exists():
        raise RuntimeError("No validated checkpoint produced")
    return best


def segment_patient(model, settings, paths, device, destination):
    volume = load_volume(paths)
    mask, _ = infer(model, volume, settings, device)
    export_mask(mask, volume.reference, destination)
    return volume, mask

