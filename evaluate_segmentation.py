import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from project_pipeline import (
    BraTSSlices2D_v3,
    ResnetUNet,
    get_patient_list,
    split_patients,
    mean_dice_numpy
)

# -------------------------
# CONFIG
# -------------------------
DATA_ROOT = r"E:\Projects\DL Project Varma\data\MICCAI_BraTS_2019_Data_Training"
CHECKPOINT = "outputs/seg_best.pth"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 8
N_CLASSES = 4

# -------------------------
# LOAD DATA
# -------------------------
patients = get_patient_list(DATA_ROOT)
_, _, test_patients = split_patients(patients)

test_ds = BraTSSlices2D_v3(DATA_ROOT, test_patients)
test_loader = torch.utils.data.DataLoader(
    test_ds, batch_size=BATCH_SIZE, shuffle=False
)

# -------------------------
# LOAD MODEL
# -------------------------
model = ResnetUNet(
    in_modalities=4,
    slices=1,
    n_classes=N_CLASSES,
    backbone="resnet18",
    pretrained=False
)

model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# -------------------------
# EVALUATION
# -------------------------
all_preds = []
all_targets = []

with torch.no_grad():
    for x, y in test_loader:
        x = x.to(DEVICE)
        logits = model(x)
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        all_preds.append(preds)
        all_targets.append(y.numpy())

y_pred = np.concatenate(all_preds).flatten()
y_true = np.concatenate(all_targets).flatten()

# -------------------------
# METRICS
# -------------------------
acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)

dice_mean, dice_per_class = mean_dice_numpy(
    y_pred.reshape(-1, 1),
    y_true.reshape(-1, 1),
    num_classes=N_CLASSES
)

# -------------------------
# PRINT RESULTS
# -------------------------
print("\n--- SEGMENTATION PERFORMANCE ---")
print(f"Accuracy        : {acc:.4f}")
print(f"Precision (macro): {prec:.4f}")
print(f"Recall (macro)   : {rec:.4f}")
print(f"F1-score (macro) : {f1:.4f}")
print("\nPer-class F1:")
for i, v in enumerate(f1_per_class):
    print(f"  Class {i}: {v:.4f}")

print("\nPer-class Dice:")
for i, v in enumerate(dice_per_class):
    print(f"  Class {i}: {v:.4f}")

# -------------------------
# CONFUSION MATRIX
# -------------------------
cm = confusion_matrix(y_true, y_pred, labels=[0,1,2,3])
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["BG", "WT", "TC", "ET"]
)

plt.figure(figsize=(6,6))
disp.plot(cmap="Blues", values_format="d")
plt.title("Confusion Matrix (Pixel-wise)")
plt.show()

# -------------------------
# DICE BAR PLOT
# -------------------------
plt.figure(figsize=(6,4))
plt.bar(["BG", "WT", "TC", "ET"], dice_per_class)
plt.ylabel("Dice Score")
plt.title("Dice Score per Class")
plt.ylim(0,1)
plt.grid(axis="y")
plt.show()