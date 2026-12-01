# Multimodal brain tumor segmentation and survival prediction

This BraTS 2019 research pipeline produces a 3D tumor mask from FLAIR, T1, T1ce and T2 MRI, then combines measurements from that predicted mask and those MRI images with patient age to estimate observed overall survival in days. It tests whether tumor composition, morphology and MRI intensity add predictive signal beyond age and absolute volume. This is an academic research prototype and is unsuitable for individualized clinical prognosis.

## Project layout

- `src/data.py` audits NIfTI and clinical data, locks the patient split and applies shared MRI preprocessing.
- `src/models.py` and `src/segmentation.py` implement a ResNet18 2D U-Net baseline and a residual 3D U-Net.
- `src/survival.py` extracts mask and MRI features, fits and serializes regressors, and calculates survival metrics.
- `src/workflow.py` enforces cohort and checkpoint provenance during out-of-fold inference, feature extraction and final evaluation.
- `configs/` contains experiment parameters and `tests/` contains automated tests. Current artifacts and the compact historical exposure inventory are under `outputs/corrected`.

## Environment and data

The GitHub repository contains source code, configurations, tests and aggregate results. BraTS data, patient-level files and trained checkpoints are stored separately. A fresh clone can run the synthetic smoke test after dependency setup. The demo and frozen-study verification require the original verified artifacts in `outputs/corrected`, or equivalent artifacts produced by completing the training and evaluation workflow. Links to source logs in the results report refer to the local experiment workspace.

The frozen study has completed. Read [Final results](FINAL_RESULTS.md) for measured outcomes and [Methodology](METHODOLOGY.md) for the detailed implementation. From this folder, the read-only audit command verifies the frozen artifacts and regenerates the ablation reporting without retraining.

```text
python -m src.verify_delivery
```

The measured secondary comparison and development explanations can be reproduced separately with `python -m src.final_comparison` and `python -m src.explain --config configs/phase2.yaml`.

Open Windows Terminal and select its PowerShell profile, or open the PowerShell terminal in VS Code. On this laptop, enter the project folder with `Set-Location -LiteralPath 'E:\Sem 5\Deep Learning\Projects\Brain Tumor\DL Project'`. Python 3.10.11, PyTorch 2.6.0+cu124 and torchvision 0.21.0+cu124 were detected locally. Reuse that working CUDA pair. For a fresh compatible environment, install the CPU or CUDA builds from the PyTorch index before the remaining dependencies. ImageNet ResNet18 weights must be cached or downloadable before first baseline training.

```powershell
python -m pip install -r requirements.txt
python -m src.cli inspect-hardware
python -m pytest -q
python -m src.cli smoke-test
```

This workspace has a project-local pytest installation. Set `$env:PYTHONPATH = (Resolve-Path .venv-deps).Path` in a new PowerShell session if using it.

The expected dataset root is `data/MICCAI_BraTS_2019_Data_Training`, with `HGG`, `LGG`, `name_mapping.csv` and `survival_data.csv`. Each patient directory name prefixes its four MRI files and labelled `_seg` file. Both `.nii` and `.nii.gz` are supported. The original dataset is read directly. The audited cohort and locked split already exist locally, so run `audit-data` only in a fresh output directory.

```powershell
python -m src.cli audit-data --config configs/default.yaml
python -m src.cli prepare-data --config configs/default.yaml
$developmentPatient = 'data/MICCAI_BraTS_2019_Data_Training/HGG/BraTS19_2013_10_1'
python -m src.cli profile --config configs/resnet2d.yaml --patient-dir $developmentPatient
python -m src.cli profile --config configs/proposed_model.yaml --patient-dir $developmentPatient
```

## Training and evaluation

Phase 2 resumes the saved checkpoints using a 50-total-epoch budget and patience of 15. From the project root, run the sequential Python runner in one terminal. It logs progress under `outputs/corrected/phase2_training.log` and continues from the last complete epoch after an interruption. Run a single training command or runner at a time.

The training commands below are for an incomplete, unlocked reproduction. In this completed workspace, `run-all` verifies the existing frozen study. Keep the current output directory intact and use a separately configured output directory for new research.

```text
python -m src.phase2_audit
python -u -m src.phase2
```

Once both architecture runs finish, continue through the development stages with the Windows-compatible feature configuration. This runs selection on validation data, three fresh out-of-fold segmentation fits, feature extraction, and survival cross-validation. It uses volumes, composition, shape, intensity and age.

```text
python -m src.cli run-all --config configs/phase2.yaml
python -m src.explain --config configs/phase2.yaml
```

Once the saved development comparison and model selection have been reviewed, the following command freezes the model artifacts and runs the full retrospective test evaluation and its prespecified historical-exposure sensitivity calculation.

```text
python -m src.cli evaluate-end-to-end --config configs/phase2.yaml --final-test
```

Run the segmentation jobs in sequence. A fresh run starts from ImageNet weights for the 2D encoder and a seeded initialization for the 3D model. Add `--resume` to an existing training run. The latest checkpoint can resume at the end of the last complete epoch. A separate best checkpoint is selected by validation WT, TC and ET Dice. The default is 50 total epochs with patience 15. The selection command requires both runs to reach that budget or meet early stopping.

```powershell
python -m src.cli train-segmentation --config configs/resnet2d.yaml
python -m src.cli train-segmentation --config configs/proposed_model.yaml
python -m src.cli evaluate-segmentation --config configs/resnet2d.yaml
python -m src.cli evaluate-segmentation --config configs/proposed_model.yaml
python -m src.cli select-segmentation --config configs/phase2.yaml
python -m src.cli generate-oof --config configs/phase2.yaml --resume
python -m src.cli extract-features --config configs/phase2.yaml
python -m src.cli train-survival --config configs/phase2.yaml
```

Use `generate-oof --resume` to continue interrupted fold training and mask generation. Completed masks are reused only when checkpoint and mask hashes match their provenance. Feature extraction saves one record per patient and resumes from matching records. Final evaluation requires both fitted artifacts and locks them to the held-out split. Development evaluation is the default for segmentation.

## Predict one patient

```powershell
python -m src.cli predict --config configs/phase2.yaml --patient-dir 'path/to/patient' --age 55
```

The patient folder supplies four co-registered MRI volumes in the expected naming convention. Age is optional. The selected segmentation checkpoint and fitted survival bundle must exist. The output includes a NIfTI mask with original geometry and BraTS labels, tumor volumes in cm³, feature flags, and the survival estimate when the mask passes quality checks. Empty or implausible masks produce an explicit abstention.

## Local Streamlit demonstration

In Windows PowerShell, launch the Python app with a loopback-only server.

```text
python -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Open the printed local URL. Upload FLAIR, T1, T1ce and T2 for one aligned, preprocessed patient, enter age in years, and select CPU if CUDA is unavailable. The app provides orthogonal views, mask and overlay, physical measurements, fitted Ridge contributions and downloads. Uploads are staged temporarily. Clear the displayed result when finished.

For backup, preserve source, configurations, manifests, completed outputs, checkpoints and logs in protected storage. Back up the BraTS dataset separately if needed. Cache files can be rebuilt. Keep patient-level outputs and model binaries outside ordinary source control.

## Hardware and limitations

The detected Dell GPU has 6 GiB of VRAM and supports CUDA. The configured cache has a 110 GiB cap across preprocessing versions. One corrected dataset cache is expected to fit in under 48 GiB using the original full volume size as a bound. The initial real-data profiles and experiment status record measured timing and memory. CUDA requests fail explicitly if PyTorch cannot initialize CUDA. If other applications consume the GPU or RAM, inspect the hardware report and rerun the benchmark before reducing batch or patch size.

The dataset has no reliable censoring field and survival training models observed duration. Internal evaluation is retrospective. See [Methodology](METHODOLOGY.md) for implementation and audit notes, and [Final results](FINAL_RESULTS.md) for experiment outcomes and historical exposure.

