import nibabel as nib
import numpy as np
import pytest

from src.data import clinical, discover, labels, load_volume, normalize, partition
from src.smoke import synthetic_patient


def test_nifti_discovery_geometry_and_without_mask(tmp_path):
    folder = synthetic_patient(tmp_path / "Example")
    paths = discover(folder)
    original = nib.load(paths["t1"])
    original_data = original.get_fdata()
    nii = folder / "Example_t1.nii"
    nib.save(original, nii)
    with pytest.raises(ValueError, match="exactly one"):
        discover(folder)
    paths["t1"].unlink()
    first = load_volume(discover(folder))
    second = load_volume(discover(folder))
    assert first.x.shape == (4, 24, 24, 24)
    assert first.x.dtype == np.float32
    np.testing.assert_array_equal(first.x, second.x)
    restored = first.restore(np.ones(first.x.shape[1:], np.uint8))
    assert restored.shape == (24, 24, 24) and restored.sum() == 24 ** 3
    bad = nib.Nifti1Image(original_data, np.diag([3., 2., 2., 1.]), original.header)
    nib.save(bad, nii)
    with pytest.raises(ValueError, match="Misaligned"):
        load_volume(discover(folder))


def test_normalization_and_labels():
    values = normalize(np.array([0, 1, 2, 3, np.nan, np.inf]))
    np.testing.assert_allclose(values[[0, 4, 5]], 0)
    assert abs(values[1:4].mean()) < 1e-7
    assert abs(values[1:4].std() - 1) < 1e-5
    np.testing.assert_array_equal(normalize(np.array([0, 7, 7])), np.zeros(3))
    truth = np.array([0, 1, 2, 4])
    np.testing.assert_array_equal(labels(labels(truth, "brats", "internal"), "internal", "brats"), truth)
    with pytest.raises(ValueError):
        labels(np.array([3]), "brats", "internal")


def test_crop_and_padding_preserve_original_indices(tmp_path):
    from src.segmentation import pad_to

    folder = synthetic_patient(tmp_path / "crop")
    paths = discover(folder)
    for path in paths.values():
        image = nib.load(path)
        padded = np.pad(image.get_fdata(dtype=np.float32), ((9, 3), (3, 9), (9, 9)))
        nib.save(nib.Nifti1Image(padded, image.affine, image.header), path)
    volume = load_volume(paths)
    assert volume.reference.shape == (36, 36, 42)
    assert volume.crop[0].start == 4 and volume.crop[2].start == 4
    cropped = np.zeros(volume.x.shape[1:], dtype=np.uint8)
    cropped[7, 9, 5] = 3
    padded_mask = pad_to(cropped, (40, 40, 48))
    cropped_again = padded_mask[tuple(slice(0, dim) for dim in cropped.shape)]
    restored = volume.restore(cropped_again)
    assert tuple(np.argwhere(restored == 3)[0]) == (11, 9, 9)


def test_alias_and_duplicate_clinical_records(tmp_path):
    (tmp_path / "name_mapping.csv").write_text("Grade,BraTS_2018_subject_ID,BraTS_2019_subject_ID\nHGG,old,PatientA\n")
    (tmp_path / "survival_data.csv").write_text("BraTS19ID,Age,SurvivalDays,ResectionStatus\nold,40,200,GTR\nPatientB,55,10,NA\nPatientB,55,10,NA\nunknown,60,50,NA\n")
    records, _, audit = clinical(tmp_path, ["PatientA", "PatientB"])
    assert records["PatientA"]["survival_days"] == 200
    assert records["PatientA"]["resection"] == "GTR"
    assert "PatientB" not in records
    assert audit["duplicate_clinical_ids"] == ["PatientB"]
    assert audit["unmatched_or_ambiguous_rows"] == ["unknown"]


def test_partition_and_oof():
    from src.workflow import fold_plan, verify_checkpoint
    from src.common import digest

    records = [dict(patient_id=str(i), grade=["HGG", "LGG"][i % 2], survival_eligible=i % 3 == 0) for i in range(100)]
    dev, test = partition(records, .15, 42)
    train, val = partition(dev, .15 / .85, 42)
    parts = {k: [r["patient_id"] for r in v] for k, v in zip(("train", "validation", "test"), (train, val, test))}
    assert sum(map(len, parts.values())) == 100
    assert len(set().union(*parts.values())) == 100
    predicted = []
    for _, train_ids, val_ids, held in fold_plan({r["patient_id"]: r for r in records}, parts, 42):
        state = {"contract": {"cohort": digest(parts), "training_ids": train_ids, "validation_ids": val_ids}}
        verify_checkpoint(state, parts, parts["train"] + parts["validation"], held + parts["test"])
        with pytest.raises(ValueError, match="provenance"):
            verify_checkpoint(state, parts, parts["train"] + parts["validation"], train_ids[:1])
        predicted.extend(held)
    assert sorted(predicted) == sorted(parts["train"] + parts["validation"])


def test_saved_manifest_rejects_overlapping_ids(tmp_path, monkeypatch):
    from src import data
    from src.common import digest, write_json

    monkeypatch.setattr(data, "output", lambda cfg: tmp_path)
    records = [{"patient_id": name} for name in ("a", "b", "c")]
    write_json(tmp_path / "manifests" / "patients.json", records)
    write_json(tmp_path / "manifests" / "splits.json",
               {"train": ["a"], "validation": ["b"], "test": ["b", "c"],
                "seed": 42, "manifest": digest(records)})
    with pytest.raises(ValueError, match="overlapping"):
        data.load_cohort({"seed": 42})

