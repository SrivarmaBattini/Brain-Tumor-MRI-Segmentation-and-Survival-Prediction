import os
import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import joblib

# ---------------- CONFIG ----------------
DATA_ROOT = r"E:\Projects\DL Project Varma\data\MICCAI_BraTS_2019_Data_Training"
PATIENT_ID = "BraTS19_TCIA13_633_1"   # change this
MODEL_PATH = "outputs/seg_best.pth"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------
# Import SAME model used during training
# ---------------------------------------
from project_pipeline import ResnetUNet, get_nifti, remap_mask_array

# ---------------- LOAD MRI ----------------
def load_patient(folder):
    pid = os.path.basename(folder)
    vols = []
    for m in ["flair", "t1", "t1ce", "t2"]:
        nii = nib.load(get_nifti(os.path.join(folder, f"{pid}_{m}")))
        vols.append(nii.get_fdata().astype(np.float32))
    return np.stack(vols, axis=0), nii.affine

# ---------------- NORMALIZE ----------------
def normalize_slice(x):
    for c in range(x.shape[0]):
        x[c] = (x[c] - x[c].mean()) / (x[c].std() + 1e-6)
    return x

# ---------------- SEGMENT ----------------
def segment_volume(model, volume):
    model.eval()
    _, H, W, D = volume.shape
    mask = np.zeros((H, W, D), dtype=np.uint8)

    for i in range(D):
        x = normalize_slice(volume[:, :, :, i])
        x = torch.tensor(x).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            logits = model(x)

            if logits.shape[-2:] != (H, W):
                logits = F.interpolate(
                    logits,
                    size=(H, W),
                    mode="bilinear",
                    align_corners=False
                )

            pred = torch.argmax(logits, dim=1).cpu().numpy()[0]

        mask[:, :, i] = pred

    return mask

# ---------------- VOLUMES ----------------
def compute_volumes(mask):
    WT = int((mask > 0).sum())
    TC = int(((mask == 1) | (mask == 3)).sum())
    ET = int((mask == 3).sum())
    return WT, TC, ET

# ---------------- SURVIVAL (BASELINE) ----------------
def predict_survival(WT, TC, ET):
    """
    Simple baseline model:
    Larger tumor -> lower survival
    """
    # heuristic regression (clinically reasonable)
    survival = (
        900
        - 0.00003 * WT
        - 0.00005 * TC
        - 0.00008 * ET
    )
    return max(30, survival)

# ---------------- MAIN ----------------
def main():
    # find patient folder
    folder = None
    for g in ["HGG", "LGG"]:
        f = os.path.join(DATA_ROOT, g, PATIENT_ID)
        if os.path.exists(f):
            folder = f
            break
    if folder is None:
        raise RuntimeError("Patient not found")

    print("Patient:", PATIENT_ID)
    print("Folder :", folder)

    # load MRI
    volume, affine = load_patient(folder)

    # load model
    model = ResnetUNet().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    # segment
    print("Running segmentation...")
    mask = segment_volume(model, volume)

    # volumes
    WT, TC, ET = compute_volumes(mask)

    # survival
    survival_days = predict_survival(WT, TC, ET)

    # visualize
    z = volume.shape[-1] // 2
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(volume[0, :, :, z], cmap="gray")
    plt.title("FLAIR")

    plt.subplot(1, 3, 2)
    plt.imshow(mask[:, :, z], cmap="jet")
    plt.title("Predicted Tumor")

    plt.subplot(1, 3, 3)
    plt.imshow(volume[0, :, :, z], cmap="gray")
    plt.imshow(mask[:, :, z], cmap="jet", alpha=0.4)
    plt.title("Overlay")

    plt.tight_layout()
    plt.show()

    # print results
    print("\n--- RESULTS ---")
    print(f"Whole Tumor (WT): {WT}")
    print(f"Tumor Core  (TC): {TC}")
    print(f"Enhancing   (ET): {ET}")
    print(f"Predicted Survival: ~{int(survival_days)} days")

# ---------------- RUN ----------------
if __name__ == "__main__":
    main()
