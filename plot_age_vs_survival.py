import os
import pandas as pd
import matplotlib.pyplot as plt

# =====================================================
# CORRECT DATA ROOT (from your screenshot)
# =====================================================
DATA_ROOT = r"E:\Projects\DL Project Varma\data\MICCAI_BraTS_2019_Data_Training"
CSV_PATH = os.path.join(DATA_ROOT, "survival_data.csv")

# =====================================================
# CHECK FILE EXISTS
# =====================================================
if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(f"survival_data.csv not found at: {CSV_PATH}")

# =====================================================
# LOAD CSV
# =====================================================
df = pd.read_csv(CSV_PATH)

print("Columns in CSV:", df.columns.tolist())

# =====================================================
# BASIC CLEANING
# =====================================================
df = df[["Age", "Survival"]].dropna()

# Convert to numeric (safe)
df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
df["Survival"] = pd.to_numeric(df["Survival"], errors="coerce")
df = df.dropna()

# =====================================================
# PLOT AGE vs SURVIVAL
# =====================================================
plt.figure(figsize=(6, 5))
plt.scatter(df["Age"], df["Survival"])
plt.xlabel("Age (years)")
plt.ylabel("Survival Days")
plt.title("Age vs Survival Days (BraTS 2019)")
plt.grid(True)

# =====================================================
# SAVE FOR REPORT
# =====================================================
out_path = "age_vs_survival.png"
plt.savefig(out_path, dpi=300, bbox_inches="tight")
plt.show()

print(f"Plot saved as: {out_path}")
