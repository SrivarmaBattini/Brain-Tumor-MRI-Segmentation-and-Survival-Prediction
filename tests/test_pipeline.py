import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from src.common import config
from src.data import discover, load_volume
from src.segmentation import augment, region_metrics
from src.smoke import smoke, synthetic_patient
from src.survival import category, extract, pipeline, predict_days


def test_physical_hd95_composite_masks_and_empty_cases():
    affine = np.diag([2, 3, 4, 1])
    target = np.zeros((7, 7, 7), np.uint8)
    target[2, 2, 2] = 3
    target[1, 2, 2] = 2
    pred = np.zeros_like(target)
    pred[2, 3, 2] = 3
    result = region_metrics(pred, target, affine)
    assert result["ET"]["hd95_mm"] == 3
    assert result["ET"]["dice"] == result["ET"]["iou"] == 0
    same = region_metrics(target, target, affine)
    assert all(r["dice"] == r["iou"] == 1 for r in same.values())
    assert same["WT"]["precision"] == 1
    empty = np.zeros_like(target)
    assert region_metrics(empty, empty, affine)["WT"]["dice"] == 1
    assert region_metrics(empty, target, affine)["ET"]["hd95_mm"] is None


def test_training_augmentation_preserves_label_alignment():
    image = np.zeros((4, 10, 12), np.float32)
    mask = np.zeros((10, 12), np.uint8)
    mask[1:4, 2:6] = 3
    image[:] = mask
    cfg = dict(flip=1, degrees=0, scale=0, noise=0, shift=0, intensity_scale=0)
    changed, target = augment(image, mask, cfg, np.random.default_rng(42))
    assert set(np.unique(target)) == {0, 3}
    np.testing.assert_array_equal(changed[0], target)
    np.testing.assert_array_equal(target, np.flip(mask, axis=0))


def test_features_and_empty_mask(tmp_path):
    volume = load_volume(discover(synthetic_patient(tmp_path / "sample")))
    mask = np.zeros((24, 24, 24), np.uint8)
    mask[5:9, 5:9, 5:9] = 3
    mask[9:13, 5:9, 5:9] = 2
    cfg = config("configs/cpu_smoke.yaml")
    features, flags = extract(volume, mask, 60)
    assert not flags
    assert features["WT_mm3"] == pytest.approx(128 * 8)
    assert features["ET_fraction"] == .5
    assert features["edema_fraction"] == .5
    assert features["surface_mm2"] == pytest.approx(640)
    assert extract(volume, np.zeros_like(mask), 60)[1] == ["empty_tumor_mask"]


def test_fold_preprocessing_and_serialization(tmp_path):
    table = pd.DataFrame({"age": [20., 30., 40., np.nan], "WT_cm3": [2., 3., 4., 2.], "constant": 5})
    trained = pipeline(Ridge()).fit(table, [100, 200, 300, 400])
    assert trained.named_steps["impute"].statistics_[0] == 30
    assert 2 not in trained.named_steps["filter"].keep_
    keys = list(table.columns)
    bundle = {"selected": "test", "features": {"test": keys}, "models": {"test": trained}}
    path = tmp_path / "survival.joblib"
    joblib.dump(bundle, path)
    prediction = predict_days(joblib.load(path), {"constant": 5, "WT_cm3": 2., "age": 30.})
    assert np.isfinite(prediction)
    assert [category(i) for i in [299, 300, 450, 451]] == ["short", "intermediate", "intermediate", "long"]


def test_end_to_end_cpu(tmp_path):
    cfg = {**config("configs/cpu_smoke.yaml"), "output": str(tmp_path)}
    result = smoke(cfg)
    assert result["synthetic_only"]
    assert result["mask_shape_without_ground_truth"] == [24, 24, 24]
    assert (tmp_path / "smoke_test.json").exists()

