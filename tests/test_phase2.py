from src.survival import feature_groups
import pytest


def test_feature_groups_keep_the_frozen_ablation_order():
    core = feature_groups()
    assert list(core) == ["P1", "P2", "P3", "P4", "P5"]
    assert core["P4"][:len(core["P3"])] == core["P3"]
    assert core["P5"][:len(core["P4"])] == core["P4"]


def test_demo_rejects_invalid_age_before_inference(tmp_path):
    from src.demo import infer_demo

    with pytest.raises(ValueError, match="Age"):
        infer_demo(None, {}, 0, tmp_path / "mask.nii.gz")
