"""
project_pipeline.py

Complete pipeline (corrected, memory-safe):
- Dataset: slice-wise loading (BraTSSlices2D_v3)
- ResNet-backed UNet (ResNet18/50)
- Training loop (train/val/test) with streaming metrics:
    - Loss (CE + Dice), pixel accuracy, mean Dice, macro F1 (per-class F1 reported)
- Inference + postprocessing (largest component)
- Survival CSV preprocessing + regressor training

Dependencies: torch, torchvision, numpy, pandas, scikit-learn, nibabel, scipy
"""
import os
import random
import math
import time
import contextlib
from collections import OrderedDict

import numpy as np
import pandas as pd
import nibabel as nib
from scipy import ndimage as ndi
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models

# -------------------------
# Config / Hyperparameters
# -------------------------
# Update these paths if needed
DATA_ROOT = r"E:\Projects\DL Project Varma\data\MICCAI_BraTS_2019_Data_Training"
SURVIVAL_CSV = "survival_data.csv"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IN_MODALITIES = 4          # flair, t1, t1ce, t2
SLICES = 1                 # set to 3 for 2.5D if dataset supports it
N_CLASSES = 4
BACKBONE = "resnet18"      # "resnet18" or "resnet50"
PRETRAINED = True

BATCH_SIZE = 4             # reduced to be safe on typical workstations
EPOCHS = 18
LR = 1e-4
WEIGHT_DECAY = 1e-5
PATIENCE = 6
NUM_WORKERS = 0            # safe on Windows; set >0 on Linux if you have RAM

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

# -------------------------
# Utilities: I/O and masks
# -------------------------
def get_nifti(path_without_ext):
    """Return existing .nii or .nii.gz path"""
    nii = path_without_ext + ".nii"
    nii_gz = path_without_ext + ".nii.gz"
    if os.path.exists(nii):
        return nii
    if os.path.exists(nii_gz):
        return nii_gz
    raise FileNotFoundError(f"Missing file: {nii} / {nii_gz}")

def remap_mask_array(mask: np.ndarray) -> np.ndarray:
    """Map label 4 -> 3 (BraTS convention)"""
    m = mask.copy()
    m[m == 4] = 3
    return m

def keep_largest_component(pred_mask, class_id):
    mask = (pred_mask == class_id).astype(np.uint8)
    labeled, n = ndi.label(mask)
    if n == 0:
        return mask
    sizes = ndi.sum(mask, labeled, range(1, n+1))
    largest_label = np.argmax(sizes) + 1
    return (labeled == largest_label).astype(np.uint8)

def postprocess_prediction(probabilities_np):
    """probabilities_np: (C, H, W) softmaxed"""
    pred = probabilities_np.argmax(axis=0)
    for cls in [1,2,3]:
        largest = keep_largest_component(pred, cls)
        pred[pred == cls] = 0
        pred[largest == 1] = cls
    return pred

def mean_dice_numpy(preds, targets, num_classes=4, smooth=1e-6):
    """
    preds, targets: numpy arrays of shape (N, H, W)
    """
    dices = []
    for c in range(num_classes):
        p = (preds == c).astype(np.uint8)
        t = (targets == c).astype(np.uint8)

        inter = (p & t).sum()
        denom = p.sum() + t.sum()

        dice = (2 * inter + smooth) / (denom + smooth)
        dices.append(dice)

    return float(np.mean(dices)), dices

# -------------------------
# Dataset: slice-wise, memory-safe
# -------------------------
class BraTSSlices2D_v3(Dataset):
    """
    Memory-efficient dataset: constructs slice index, then loads only required 2D slice per __getitem__.
    Expects patient_list entries like "HGG/BraTS19_XXXX" or "BraTS19_XXXX" (it will try both).
    """
    def __init__(self, data_root, patient_list,
                 slices=1,
                 min_tumor_pixels=10,
                 include_hard_neg=0.12,
                 transforms=None):
        self.data_root = data_root
        self.slices = int(slices)
        self.transforms = transforms
        self.min_tumor_pixels = int(min_tumor_pixels)
        self.include_hard_neg = float(include_hard_neg)
        self.slice_index = []

        # resolve folders robustly
        all_folders = []
        for p in patient_list:
            p1 = os.path.join(data_root, p)
            if os.path.isdir(p1):
                all_folders.append(p1)
                continue
            for g in ["HGG", "LGG"]:
                p2 = os.path.join(data_root, g, p)
                if os.path.isdir(p2):
                    all_folders.append(p2)
                    break

        if not all_folders:
            raise RuntimeError("No valid patient folders found.")

        # build slice index using seg header proxy (no full volume materialized)
        for folder in all_folders:
            pid = os.path.basename(folder)
            seg_nii = nib.load(get_nifti(os.path.join(folder, f"{pid}_seg")))
            seg_proxy = seg_nii.dataobj  # lazy proxy
            D = seg_proxy.shape[2]

            pos, neg = [], []
            for sl in range(D):
                mask = np.asarray(seg_proxy[:, :, sl], dtype=np.uint8)
                mask = remap_mask_array(mask)
                if (mask > 0).sum() >= self.min_tumor_pixels:
                    pos.append(sl)
                else:
                    neg.append(sl)

            for sl in pos:
                self.slice_index.append((folder, sl))

            if neg:
                k = max(1, int(len(neg) * self.include_hard_neg))
                for sl in random.sample(neg, min(k, len(neg))):
                    self.slice_index.append((folder, sl))

        if len(self.slice_index) == 0:
            raise RuntimeError("No slices selected. Check data.")
        print(f"[BraTSSlices2D_v3] Total slices: {len(self.slice_index)}")

    def __len__(self):
        return len(self.slice_index)

    def _load_slice(self, folder, pid, sl):
        """Load only the plane 'sl' for each modality (memory-safe)."""
        def load_mod(name, dtype=np.float32):
            nii = nib.load(get_nifti(os.path.join(folder, f"{pid}_{name}")))
            return np.asarray(nii.dataobj[:, :, sl], dtype=dtype)

        flair = load_mod("flair")
        t1 = load_mod("t1")
        t1ce = load_mod("t1ce")
        t2 = load_mod("t2")
        seg = load_mod("seg", dtype=np.uint8)
        seg = remap_mask_array(seg)

        x = np.stack([flair, t1, t1ce, t2], axis=0)
        return x, seg

    def __getitem__(self, idx):
        folder, sl = self.slice_index[idx]
        pid = os.path.basename(folder)

        x, y = self._load_slice(folder, pid, sl)

        # per-channel normalization
        for c in range(x.shape[0]):
            ch = x[c]
            mu = ch.mean()
            std = ch.std()
            if std > 1e-6:
                x[c] = (ch - mu) / std
            else:
                x[c] = ch - mu

        # simple augmentations (kept minimal)
        if self.transforms:
            x, y = self.transforms(x, y)
        else:
            if random.random() < 0.5:
                x = np.flip(x, axis=2).copy()
                y = np.flip(y, axis=1).copy()
            if random.random() < 0.2:
                # small gaussian noise
                x = x + np.random.normal(0, 0.01, size=x.shape)

        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)

# -------------------------
# Model: ResNet-backed UNet
# -------------------------
class ConvRelu(nn.Module):
    def __init__(self, in_ch, out_ch, p=0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        ]
        if p > 0:
            layers.append(nn.Dropout2d(p))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)

class DecoderBlock(nn.Module):
    def __init__(self, up_in_ch, skip_ch, out_ch, p=0.0):
        super().__init__()
        self.up = nn.ConvTranspose2d(up_in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            ConvRelu(out_ch + skip_ch, out_ch, p=p),
            ConvRelu(out_ch, out_ch, p=p)
        )

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)

class ResnetUNet(nn.Module):
    def __init__(self, in_modalities=4, slices=1, n_classes=4, backbone="resnet18", pretrained=True, dropout_p=0.2):
        super().__init__()
        in_ch = in_modalities * slices
        self.adapter = nn.Conv2d(in_ch, 3, kernel_size=1, bias=False)  # map to 3 channels for imagenet encoder

        base = models.resnet18(pretrained=pretrained)
        chs = [64, 64, 128, 256, 512]


        # encoder
        self.enc_conv1 = nn.Sequential(base.conv1, base.bn1, base.relu)  # /2
        self.enc_pool = base.maxpool
        self.enc_layer1 = base.layer1
        self.enc_layer2 = base.layer2
        self.enc_layer3 = base.layer3
        self.enc_layer4 = base.layer4

        # center
        center_ch = chs[4]
        self.center = nn.Sequential(
            ConvRelu(center_ch, center_ch * 2, p=dropout_p),
            ConvRelu(center_ch * 2, center_ch, p=dropout_p)
        )

        # decoder
        self.dec4 = DecoderBlock(chs[4], chs[3], chs[3], dropout_p)
        self.dec3 = DecoderBlock(chs[3], chs[2], chs[2], dropout_p)
        self.dec2 = DecoderBlock(chs[2], chs[1], chs[1], dropout_p)
        self.dec1 = DecoderBlock(chs[1], chs[0], chs[0], dropout_p)

        self.final_conv = nn.Sequential(
            ConvRelu(chs[0], 32, p=dropout_p),
            nn.Conv2d(32, n_classes, kernel_size=1)
        )

    def forward(self, x):
        x = self.adapter(x)
        c1 = self.enc_conv1(x)
        p1 = self.enc_pool(c1)
        c2 = self.enc_layer1(p1)
        c3 = self.enc_layer2(c2)
        c4 = self.enc_layer3(c3)
        c5 = self.enc_layer4(c4)

        b = self.center(c5)

        d4 = self.dec4(b, c4)
        d3 = self.dec3(d4, c3)
        d2 = self.dec2(d3, c2)
        d1 = self.dec1(d2, c1)

        logits = self.final_conv(d1)
        return logits

# -------------------------
# Losses and helper metrics (streaming)
# -------------------------
def dice_loss_from_logits(logits, targets, smooth=1e-6, ignore_empty=True):
    probs = F.softmax(logits, dim=1)
    C = probs.shape[1]
    total = 0.0
    valid = 0
    for c in range(C):
        p = probs[:, c, :, :]
        t = (targets == c).float()
        t_sum = t.sum()
        if ignore_empty and t_sum == 0:
            continue
        inter = (p * t).sum()
        denom = p.sum() + t_sum
        total += 1 - (2 * inter + smooth) / (denom + smooth)
        valid += 1
    if valid == 0:
        return torch.tensor(0.0, device=logits.device, requires_grad=False)
    return total / valid

def safe_f1_from_counts(tp, fp, fn, eps=1e-8):
    tp = np.array(tp, dtype=float)
    fp = np.array(fp, dtype=float)
    fn = np.array(fn, dtype=float)
    prec = tp / (tp + fp + eps)
    rec = tp / (tp + fn + eps)
    f1 = 2 * prec * rec / (prec + rec + eps)
    return f1, prec, rec

def dice_from_counts(tp, fp, fn, eps=1e-8):
    tp = np.array(tp, dtype=float)
    fp = np.array(fp, dtype=float)
    fn = np.array(fn, dtype=float)
    dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    return dice

# -------------------------
# Train/Validation/Test Split (patient-wise)
# -------------------------
def get_patient_list(data_root):
    patients = []
    for g in ["HGG", "LGG"]:
        gp = os.path.join(data_root, g)
        if not os.path.isdir(gp):
            continue
        for pid in os.listdir(gp):
            patients.append(os.path.join(g, pid))
    return patients

def split_patients(patients, seed=SEED):
    random.Random(seed).shuffle(patients)
    n = len(patients)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)
    train = patients[:n_train]
    val = patients[n_train:n_train + n_val]
    test = patients[n_train + n_val:]
    return train, val, test

# -------------------------
# Training loop (streaming metrics)
# -------------------------
def train_segmentation():
    patients = get_patient_list(DATA_ROOT)
    train_p, val_p, test_p = split_patients(patients)
    print(f"Patients: total={len(patients)} train={len(train_p)} val={len(val_p)} test={len(test_p)}")

    train_ds = BraTSSlices2D_v3(DATA_ROOT, train_p, slices=SLICES)
    val_ds = BraTSSlices2D_v3(DATA_ROOT, val_p, slices=SLICES)
    test_ds = BraTSSlices2D_v3(DATA_ROOT, test_p, slices=SLICES)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=max(1, NUM_WORKERS // 2), pin_memory=(DEVICE == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=max(1, NUM_WORKERS // 2), pin_memory=(DEVICE == "cuda"))

    model = ResnetUNet(in_modalities=IN_MODALITIES, slices=SLICES, n_classes=N_CLASSES,
                       backbone=BACKBONE, pretrained=PRETRAINED, dropout_p=0.2)
    model = model.to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)

    ce_loss = nn.CrossEntropyLoss()

    use_amp = (DEVICE == "cuda")
    if use_amp:
        scaler = torch.cuda.amp.GradScaler()
        autocast_ctx = torch.cuda.amp.autocast
    else:
        scaler = None
        autocast_ctx = contextlib.nullcontext

    best_val_score = -1
    patience = 0

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
        train_loss_sum = 0.0
        train_steps = 0

        # streaming counters
        train_tp = [0] * N_CLASSES
        train_fp = [0] * N_CLASSES
        train_fn = [0] * N_CLASSES
        train_correct = 0
        train_total = 0

        for xb, yb in train_loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            optimizer.zero_grad()
            with autocast_ctx():
                logits = model(xb)

                # ensure spatial match
                if logits.shape[-2:] != yb.shape[-2:]:
                    logits = F.interpolate(logits, size=yb.shape[-2:], mode="bilinear", align_corners=False)

                loss = ce_loss(logits, yb) + dice_loss_from_logits(logits, yb)

            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            train_loss_sum += loss.item()
            train_steps += 1

            # predictions and update counts (streaming)
            with torch.no_grad():
                preds = torch.argmax(logits, dim=1)  # on DEVICE
                for c in range(N_CLASSES):
                    p_c = preds.eq(c)
                    t_c = yb.eq(c)
                    tp_val = int((p_c & t_c).sum().item())
                    fp_val = int((p_c & (~t_c)).sum().item())
                    fn_val = int(((~p_c) & t_c).sum().item())
                    train_tp[c] += tp_val
                    train_fp[c] += fp_val
                    train_fn[c] += fn_val

                train_correct += int((preds == yb).sum().item())
                train_total += int(yb.numel())

        # compute epoch metrics (train)
        train_loss_avg = train_loss_sum / max(1, train_steps)
        train_f1_per_class, train_prec, train_rec = safe_f1_from_counts(train_tp, train_fp, train_fn)
        train_f1_macro = float(np.nanmean(train_f1_per_class))
        train_dice_per_class = dice_from_counts(train_tp, train_fp, train_fn)
        train_dice_mean = float(np.nanmean(train_dice_per_class))
        train_acc = float(train_correct / train_total) if train_total > 0 else 0.0

        # validation (streaming)
        model.eval()
        val_loss_sum = 0.0
        val_steps = 0
        val_tp = [0] * N_CLASSES
        val_fp = [0] * N_CLASSES
        val_fn = [0] * N_CLASSES
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(DEVICE); yb = yb.to(DEVICE)
                with autocast_ctx():
                    logits = model(xb)
                    if logits.shape[-2:] != yb.shape[-2:]:
                        logits = F.interpolate(logits, size=yb.shape[-2:], mode="bilinear", align_corners=False)
                    loss = ce_loss(logits, yb) + dice_loss_from_logits(logits, yb)
                val_loss_sum += loss.item()
                val_steps += 1

                preds = torch.argmax(logits, dim=1)
                for c in range(N_CLASSES):
                    p_c = preds.eq(c)
                    t_c = yb.eq(c)
                    val_tp[c] += int((p_c & t_c).sum().item())
                    val_fp[c] += int((p_c & (~t_c)).sum().item())
                    val_fn[c] += int(((~p_c) & t_c).sum().item())
                val_correct += int((preds == yb).sum().item())
                val_total += int(yb.numel())

        val_loss_avg = val_loss_sum / max(1, val_steps)
        val_f1_per_class, val_prec, val_rec = safe_f1_from_counts(val_tp, val_fp, val_fn)
        val_f1_macro = float(np.nanmean(val_f1_per_class))
        val_dice_per_class = dice_from_counts(val_tp, val_fp, val_fn)
        val_dice_mean = float(np.nanmean(val_dice_per_class))
        val_acc = float(val_correct / val_total) if val_total > 0 else 0.0

        # test (streaming evaluation) - quick pass (no loss)
        test_tp = [0] * N_CLASSES
        test_fp = [0] * N_CLASSES
        test_fn = [0] * N_CLASSES
        test_correct = 0
        test_total = 0
        with torch.no_grad():
            for xb, yb in test_loader:
                xb = xb.to(DEVICE); yb = yb.to(DEVICE)
                logits = model(xb)
                if logits.shape[-2:] != yb.shape[-2:]:
                    logits = F.interpolate(logits, size=yb.shape[-2:], mode="bilinear", align_corners=False)
                preds = torch.argmax(logits, dim=1)
                for c in range(N_CLASSES):
                    p_c = preds.eq(c)
                    t_c = yb.eq(c)
                    test_tp[c] += int((p_c & t_c).sum().item())
                    test_fp[c] += int((p_c & (~t_c)).sum().item())
                    test_fn[c] += int(((~p_c) & t_c).sum().item())
                test_correct += int((preds == yb).sum().item())
                test_total += int(yb.numel())

        test_f1_per_class, test_prec, test_rec = safe_f1_from_counts(test_tp, test_fp, test_fn)
        test_f1_macro = float(np.nanmean(test_f1_per_class))
        test_dice_per_class = dice_from_counts(test_tp, test_fp, test_fn)
        test_dice_mean = float(np.nanmean(test_dice_per_class))
        test_acc = float(test_correct / test_total) if test_total > 0 else 0.0

        epoch_time = time.time() - t0
        print(f"Epoch {epoch}/{EPOCHS}  time={epoch_time:.1f}s")
        print(f"  Train  -> Loss {train_loss_avg:.4f}  Acc {train_acc:.4f}  Dice {train_dice_mean:.4f}  F1_macro {train_f1_macro:.4f}")
        print(f"    per-class F1: {np.round(train_f1_per_class, 4).tolist()}")
        print(f"  Val    -> Loss {val_loss_avg:.4f}  Acc {val_acc:.4f}  Dice {val_dice_mean:.4f}  F1_macro {val_f1_macro:.4f}")
        print(f"    per-class F1: {np.round(val_f1_per_class, 4).tolist()}")
        print(f"  Test   -> Acc {test_acc:.4f}  Dice {test_dice_mean:.4f}  F1_macro {test_f1_macro:.4f}")
        print(f"    per-class F1: {np.round(test_f1_per_class, 4).tolist()}")

        # scheduler step on val Dice (we want to maximize)
        scheduler.step(val_dice_mean)
        current_lr = optimizer.param_groups[0]['lr']
        print(f"  Current LR: {current_lr:.2e}")

        # save best
        if val_dice_mean > best_val_score:
            best_val_score = val_dice_mean
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "seg_best.pth"))
            patience = 0
            print("  Best model saved.")
        else:
            patience += 1
            if patience >= PATIENCE:
                print("Early stopping.")
                break

    # Final test using best checkpoint (streaming)
    model.load_state_dict(torch.load(os.path.join(OUTPUT_DIR, "seg_best.pth"), map_location=DEVICE))
    model.eval()
    final_tp = [0] * N_CLASSES
    final_fp = [0] * N_CLASSES
    final_fn = [0] * N_CLASSES
    final_correct = 0
    final_total = 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(DEVICE); yb = yb.to(DEVICE)
            logits = model(xb)
            if logits.shape[-2:] != yb.shape[-2:]:
                logits = F.interpolate(logits, size=yb.shape[-2:], mode="bilinear", align_corners=False)
            preds = torch.argmax(logits, dim=1)
            for c in range(N_CLASSES):
                p_c = preds.eq(c)
                t_c = yb.eq(c)
                final_tp[c] += int((p_c & t_c).sum().item())
                final_fp[c] += int((p_c & (~t_c)).sum().item())
                final_fn[c] += int(((~p_c) & t_c).sum().item())
            final_correct += int((preds == yb).sum().item())
            final_total += int(yb.numel())

    final_f1_per_class, final_prec, final_rec = safe_f1_from_counts(final_tp, final_fp, final_fn)
    final_dice_per_class = dice_from_counts(final_tp, final_fp, final_fn)
    f_acc = float(final_correct / final_total) if final_total > 0 else 0.0
    f_dice = float(np.nanmean(final_dice_per_class))
    f_f1 = float(np.nanmean(final_f1_per_class))
    print("Final Test (best ckpt) -> Acc: %.4f  Dice: %.4f  F1_macro: %.4f" % (f_acc, f_dice, f_f1))

    # Save predictions per patient (memory-safe slice-by-slice)
    save_predictions_per_patient(model, test_p, OUTPUT_DIR, slices=SLICES)

    return os.path.join(OUTPUT_DIR, "seg_best.pth")

# -------------------------
# Save predictions per patient (memory-safe)
# -------------------------
def save_predictions_per_patient(model, patient_list, out_dir, slices=1):
    model.eval()
    out_pred_dir = os.path.join(out_dir, "pred_masks")
    os.makedirs(out_pred_dir, exist_ok=True)
    with torch.no_grad():
        for folder_rel in patient_list:
            folder = os.path.join(DATA_ROOT, folder_rel)
            pid = os.path.basename(folder)
            # load headers as proxies
            flair_nii = nib.load(get_nifti(os.path.join(folder, f"{pid}_flair")))
            t1_nii = nib.load(get_nifti(os.path.join(folder, f"{pid}_t1")))
            t1ce_nii = nib.load(get_nifti(os.path.join(folder, f"{pid}_t1ce")))
            t2_nii = nib.load(get_nifti(os.path.join(folder, f"{pid}_t2")))
            seg_nii = nib.load(get_nifti(os.path.join(folder, f"{pid}_seg")))
            H, W, D = seg_nii.shape
            pred_vol = np.zeros((H, W, D), dtype=np.uint8)

            for sl in range(D):
                # load slice plane from each modality
                flair = np.asarray(flair_nii.dataobj[:, :, sl], dtype=np.float32)
                t1 = np.asarray(t1_nii.dataobj[:, :, sl], dtype=np.float32)
                t1ce = np.asarray(t1ce_nii.dataobj[:, :, sl], dtype=np.float32)
                t2 = np.asarray(t2_nii.dataobj[:, :, sl], dtype=np.float32)
                x = np.stack([flair, t1, t1ce, t2], axis=0)
                # normalize per channel
                for c in range(x.shape[0]):
                    ch = x[c]; m = ch.mean(); s = ch.std()
                    if s > 1e-6:
                        x[c] = (ch - m) / s
                    else:
                        x[c] = ch - m
                xt = torch.tensor(x[np.newaxis], dtype=torch.float32).to(DEVICE)
                logits = model(xt)
                if logits.shape[-2:] != (H, W):
                    logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
                probs = F.softmax(logits, dim=1).cpu().numpy()[0]
                pred = postprocess_prediction(probs)
                pred_vol[:, :, sl] = pred

            out_path = os.path.join(out_pred_dir, f"{pid}_pred.nii.gz")
            nib.save(nib.Nifti1Image(pred_vol.astype(np.uint8), flair_nii.affine), out_path)
            print("Saved prediction:", out_path)

# -------------------------
# Survival regression pipeline
# -------------------------
def build_survival_features(pred_masks_dir, survival_csv):
    df = pd.read_csv(survival_csv)
    df.columns = [c.strip() for c in df.columns]
    # Auto-detect patient ID column
    pid_col = None
    for c in df.columns:
        if c.lower() in ["patientid", "brats19id", "brats_id", "subjectid"]:
            pid_col = c
            break

    if pid_col is None:
        raise RuntimeError(f"No patient ID column found. Columns are: {df.columns}")


    feats = []
    targets = []
    pids = []
    for idx, row in df.iterrows():
        pid = row[pid_col]
        pred_path = os.path.join(pred_masks_dir, f"{pid}_pred.nii.gz")
        if not os.path.exists(pred_path):
            print("Warning: no prediction for", pid)
            continue
        nii = nib.load(pred_path)
        mask = np.asarray(nii.dataobj, dtype=np.uint8)
        unique, counts = np.unique(mask, return_counts=True)
        count_dict = dict(zip(unique.astype(int).tolist(), counts.tolist()))
        wt = sum([count_dict.get(c, 0) for c in [1, 2, 3]])
        tc = sum([count_dict.get(c, 0) for c in [1, 3]])
        et = count_dict.get(3, 0)
        affine = nii.affine
        voxel_vol = abs(np.linalg.det(affine[:3, :3]))
        wt_vol = wt * voxel_vol
        tc_vol = tc * voxel_vol
        et_vol = et * voxel_vol

        age = row.get('Age', np.nan)
        feats.append([wt_vol, tc_vol, et_vol, age])
        targets.append(row.get('SurvivalDays', np.nan))
        pids.append(pid)

    feat_df = pd.DataFrame(feats, index=pids, columns=['WT_vol', 'TC_vol', 'ET_vol', 'Age'])
    target_series = pd.Series(targets, index=pids, name='SurvivalDays')
    valid_idx = target_series.dropna().index
    feat_df = feat_df.loc[valid_idx]
    target_series = target_series.loc[valid_idx]
    feat_df['Age'] = feat_df['Age'].fillna(feat_df['Age'].median())
    for c in ['WT_vol', 'TC_vol', 'ET_vol']:
        feat_df[c] = np.log1p(feat_df[c].values)
    return feat_df, target_series

def train_survival_regressor(pred_masks_dir, survival_csv):
    X, y = build_survival_features(pred_masks_dir, survival_csv)
    if len(X) == 0:
        print("No features found for survival. Exiting.")
        return
    X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.15, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.17647, random_state=SEED)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    model = RandomForestRegressor(n_estimators=200, random_state=SEED)
    model.fit(X_train_s, y_train)
    def eval_split(Xs, ys, name):
        preds = model.predict(Xs)
        mae = mean_absolute_error(ys, preds)
        rmse = math.sqrt(mean_squared_error(ys, preds))
        r2 = r2_score(ys, preds)
        print(f"Survival {name}: MAE={mae:.3f}, RMSE={rmse:.3f}, R2={r2:.3f}")
        return preds
    _ = eval_split(X_train_s, y_train, "Train")
    _ = eval_split(X_val_s, y_val, "Val")
    _ = eval_split(X_test_s, y_test, "Test")

    import joblib
    joblib.dump(model, os.path.join(OUTPUT_DIR, "survival_rf.pkl"))
    joblib.dump(scaler, os.path.join(OUTPUT_DIR, "survival_scaler.pkl"))
    print("Saved survival regressor and scaler.")

# -------------------------
# Entrypoint
# -------------------------
if __name__ == "__main__":
    #best_ckpt = train_segmentation()
    print("Skipping segmentation training (already completed).")

    preds_dir = os.path.join(OUTPUT_DIR, "pred_masks")
    if os.path.isdir(preds_dir) and os.path.exists(SURVIVAL_CSV):
        train_survival_regressor(preds_dir, SURVIVAL_CSV)
    else:
        print("No predicted masks or survival CSV found; skipping survival training.")
