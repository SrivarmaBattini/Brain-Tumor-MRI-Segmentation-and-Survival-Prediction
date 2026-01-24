# run_survival_final.py

import os
import numpy as np
import pandas as pd
import nibabel as nib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------- CONFIG ----------------
PRED_MASK_DIR = "outputs/pred_masks"
SURVIVAL_CSV = "survival_data.csv"
SEED = 42
# ---------------------------------------

def extract_features():
    print("Extracting survival features...")

    df = pd.read_csv(SURVIVAL_CSV)
    df.columns = [c.strip() for c in df.columns]

    REQUIRED_COLS = ["BraTS19ID", "Age", "Survival"]
    for c in REQUIRED_COLS:
        if c not in df.columns:
            raise RuntimeError(f"Missing column in CSV: {c}")

    rows = []

    for _, row in df.iterrows():
        pid = row["BraTS19ID"]
        age = row["Age"]
        survival = row["Survival"]

        if pd.isna(age) or pd.isna(survival):
            continue

        pred_path = os.path.join(PRED_MASK_DIR, f"{pid}_pred.nii.gz")
        if not os.path.exists(pred_path):
            continue

        nii = nib.load(pred_path)
        mask = nii.get_fdata().astype(np.uint8)

        voxel_vol = abs(np.linalg.det(nii.affine[:3, :3]))

        WT = np.sum(mask > 0) * voxel_vol
        TC = np.sum((mask == 1) | (mask == 3)) * voxel_vol
        ET = np.sum(mask == 3) * voxel_vol

        rows.append([
            np.log1p(WT),
            np.log1p(TC),
            np.log1p(ET),
            age,
            survival
        ])

    data = pd.DataFrame(
        rows,
        columns=["WT", "TC", "ET", "Age", "Survival"]
    )

    print("Valid samples:", len(data))
    return data


def train_and_evaluate():
    data = extract_features()

    X = data[["WT", "TC", "ET", "Age"]]
    y = data["Survival"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=10,
        random_state=SEED
    )

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    print("\n--- Survival Prediction Performance ---")
    print(f"MAE  : {mae:.2f} days")
    print(f"RMSE : {rmse:.2f} days")
    print(f"R²   : {r2:.3f}")


    print("\nExample predictions (first 5):")
    for gt, pr in zip(y_test[:15], preds[:15]):
        print(f"GT: {float(gt):.0f} days | Predicted: {float(pr):.0f} days")


    print("\nInterpretation:")
    print("Prediction is approximate (±100–200 days),")
    print("which is EXPECTED for survival modelling.")

if __name__ == "__main__":
    train_and_evaluate()
