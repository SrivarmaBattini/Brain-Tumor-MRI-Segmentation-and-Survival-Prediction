# Brain Tumor MRI Segmentation and Survival Prediction

A Python research project that segments brain tumors from four aligned BraTS MRI volumes and estimates overall survival from patient age and tumor measurements.

The project compares a ResNet18 2D U-Net with a residual 3D U-Net. The Streamlit demo uses the selected 2D model and a fitted Ridge regression pipeline. It displays MRI overlays, tumor volumes, and the research survival estimate, and lets you download the predicted mask.

## Setup

Use Python 3.10 and install compatible PyTorch and torchvision builds for your CPU or CUDA setup. From the project folder, run:

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
```

The BraTS dataset and trained model artifacts are stored separately. To run the demo, place the verified artifacts under `outputs/corrected/` with their original folder structure.

## Run the demo

```powershell
python -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Open the local URL printed in the terminal. Upload the **FLAIR, T1, T1ce, and T2** NIfTI files for one patient and enter their age. The scans must already be aligned and BraTS-compatible.

See [Methodology](METHODOLOGY.md) for preprocessing, training, and evaluation details.

This project is for academic research and demonstration. It is unsuitable for clinical use.
