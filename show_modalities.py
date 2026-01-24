import os
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

# =========================
# CHANGE THESE PATHS ONLY
# =========================
DATA_ROOT = r"E:\Projects\DL Project Varma\data\MICCAI_BraTS_2019_Data_Training"

# Pick ONE patient (example)
PATIENT_ID = "BraTS19_CBICA_AAB_1"   # change if needed
GRADE = "HGG"                        # HGG or LGG

# =========================
# LOAD NIFTI FILES
# =========================
patient_dir = os.path.join(DATA_ROOT, GRADE, PATIENT_ID)

def load_nii(name):
    path_nii = os.path.join(patient_dir, f"{PATIENT_ID}_{name}.nii")
    path_gz  = path_nii + ".gz"
    if os.path.exists(path_nii):
        return nib.load(path_nii).get_fdata()
    elif os.path.exists(path_gz):
        return nib.load(path_gz).get_fdata()
    else:
        raise FileNotFoundError(f"Missing {name} file")

flair = load_nii("flair")
t1    = load_nii("t1")
t1ce  = load_nii("t1ce")
t2    = load_nii("t2")

# =========================
# SELECT MIDDLE SLICE
# =========================
z = flair.shape[2] // 2

flair_slice = flair[:, :, z]
t1_slice    = t1[:, :, z]
t1ce_slice  = t1ce[:, :, z]
t2_slice    = t2[:, :, z]

# =========================
# PLOT 2×2 GRID
# =========================
plt.figure(figsize=(8, 8))

plt.subplot(2, 2, 1)
plt.imshow(flair_slice, cmap="gray")
plt.title("FLAIR")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(t1_slice, cmap="gray")
plt.title("T1")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(t1ce_slice, cmap="gray")
plt.title("T1ce")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(t2_slice, cmap="gray")
plt.title("T2")
plt.axis("off")

plt.suptitle(f"{PATIENT_ID} — Slice {z}", fontsize=14)
plt.tight_layout()
plt.show()
