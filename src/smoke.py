from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge

from .common import file_hash, output, write_json
from .data import MODALITIES, PREPROCESSING_VERSION, discover, load_volume
from .models import build, loss
from .segmentation import VERSION, atomic_checkpoint, load_checkpoint, segment_patient, training_config
from .survival import FEATURE_SETTINGS, pipeline
from .workflow import bundle_path, checkpoint_path, predict


def synthetic_patient(folder):
    folder.mkdir(parents=True)
    rng = np.random.default_rng(42)
    affine = np.diag([2., 2., 2., 1.])
    for tag in MODALITIES:
        image = np.zeros((24, 24, 24), np.float32)
        image[3:21, 3:21, 3:21] = rng.normal(5, 1, (18, 18, 18))
        file = nib.Nifti1Image(image, affine)
        file.header.set_xyzt_units("mm")
        nib.save(file, folder / f"{folder.name}_{tag}.nii.gz")
    return folder


def smoke(cfg):
    torch.set_num_threads(2)
    torch.manual_seed(cfg["seed"])
    losses = {}
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        patient = synthetic_patient(root / "SYNTHETIC")
        paths = discover(patient)
        volume = load_volume(paths)
        for architecture in ("resnet2d", "residual3d"):
            local = {**cfg, "model": architecture}
            model = build(local)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
            shape = (2, 4, 32, 32) if architecture == "resnet2d" else (1, 4, 16, 16, 16)
            x = torch.randn(shape)
            y = torch.randint(0, 4, (shape[0], *shape[2:]))
            logits = model(x)
            if logits.shape != (shape[0], 4, *shape[2:]):
                raise AssertionError("Unexpected segmentation output shape")
            criterion = loss(logits, y, local)
            criterion.backward()
            optimizer.step()
            if not torch.isfinite(criterion):
                raise AssertionError("Nonfinite smoke loss")
            losses[architecture] = float(criterion.detach())
            checkpoint = root / f"{architecture}.pth"
            atomic_checkpoint(checkpoint, {"version": VERSION, "preprocessing": PREPROCESSING_VERSION,
                "epoch": 1, "config": training_config(local), "model": model.state_dict()})
            restored_model, settings = load_checkpoint(checkpoint, torch.device("cpu"))
            _, mask = segment_patient(restored_model, settings["config"], paths, torch.device("cpu"), root / f"{architecture}.nii.gz")
            assert mask.shape == volume.reference.shape
        integrated = {**cfg, "output": str(root / "integrated")}
        deployed = checkpoint_path(integrated)
        deployed.parent.mkdir(parents=True)
        checkpoint.replace(deployed)
        write_json(output(integrated) / "segmentation_selection.json",
                   {"model": integrated["model"], "sha256": file_hash(deployed)})
        names = ["age", "WT_cm3"]
        synthetic = pd.DataFrame({"age": np.arange(45., 57.), "WT_cm3": np.linspace(.2, 10, 12)})
        estimator = pipeline(Ridge()).fit(synthetic, np.linspace(200., 600., 12))
        artifact = bundle_path(integrated)
        artifact.parent.mkdir(parents=True)
        bundle = {"models": {"smoke": estimator}, "selected": "smoke", "features": {"smoke": names},
                  "segmentation_sha256": file_hash(deployed), "version": 1,
                  "feature_settings": dict(FEATURE_SETTINGS)}
        joblib.dump(bundle, artifact)
        prediction = predict(integrated, patient, 55.)
        assert np.isfinite(prediction["survival_days"])
        assert Path(prediction["segmentation"]).is_file()
    result = {"synthetic_only": True, "forward_backward_losses": losses,
              "mask_shape_without_ground_truth": list(mask.shape), "synthetic_survival_days": prediction["survival_days"],
              "synthetic_survival_category": prediction["survival_category"]}
    write_json(output(cfg) / "smoke_test.json", result)
    return result

