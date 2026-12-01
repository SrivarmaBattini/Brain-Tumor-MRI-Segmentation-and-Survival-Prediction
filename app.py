"""Local Streamlit interface for the frozen BraTS research pipeline."""

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import nibabel as nib
import numpy as np
import pandas as pd
import streamlit as st

from src.common import ROOT, config
from src.data import MODALITIES
from src.demo import infer_demo, load_frozen


@st.cache_resource
def artifacts(device):
    return load_frozen({**config(ROOT / "configs/phase2.yaml"), "device": device})


def run_upload(uploads, age, device):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        paths = {}
        for modality, upload in zip(MODALITIES, uploads):
            suffix = ".nii.gz" if upload.name.lower().endswith(".nii.gz") else ".nii"
            path = root / (modality + suffix)
            path.write_bytes(upload.getbuffer())
            paths[modality] = path
        destination = root / "segmentation.nii.gz"
        volume, mask, features, prediction = infer_demo(artifacts(device), paths, age, destination)
        image = np.zeros(mask.shape, dtype=np.float32)
        image[volume.crop] = volume.x[0]
        orientation = nib.aff2axcodes(volume.reference.affine)
        return image, mask, features, prediction, destination.read_bytes(), orientation


def main():
    st.set_page_config(page_title="Brain MRI Research", layout="wide", initial_sidebar_state="expanded")
    st.title("Brain MRI Research")
    st.caption("Academic demonstration only. Outputs are unsuitable for clinical diagnosis or individualized prognosis.")
    with st.sidebar:
        st.header("MRI inputs")
        st.caption("Upload four aligned BraTS-compatible NIfTI volumes from the same patient. Files are processed locally.")
        with st.form("inference"):
            uploads = [st.file_uploader(modality, type=["nii", "gz"], key=modality.lower())
                       for modality in ("FLAIR", "T1", "T1ce", "T2")]
            age = st.number_input("Age in years", min_value=1.0, max_value=120.0, value=55.0)
            device = st.selectbox("Inference device", ["cuda", "cpu"])
            submitted = st.form_submit_button("Run analysis", type="primary", width="stretch")
        if "prediction" in st.session_state and st.button("Clear result", width="stretch"):
            del st.session_state.prediction
            st.rerun()
    if submitted:
        st.session_state.pop("prediction", None)
        if any(upload is None or not upload.name.lower().endswith((".nii", ".nii.gz")) for upload in uploads):
            st.error("Provide one .nii or .nii.gz file for each modality.")
        else:
            try:
                with st.spinner("Running full-volume inference"):
                    st.session_state.prediction = run_upload(uploads, age, device)
            except (ValueError, OSError, EOFError, RuntimeError, nib.filebasedimages.ImageFileError) as exc:
                st.error(str(exc))
    if "prediction" not in st.session_state:
        with st.container(border=True):
            st.subheader("Analysis results")
            st.write("Add the four scans and patient age in the sidebar, then select **Run analysis**.")
            st.caption("Results include a slice viewer, tumor measurements, a research survival estimate and downloads.")
        return
    show_results(*st.session_state.prediction)


def show_results(image, mask, features, prediction, nifti, orientation):
    for flag in prediction["quality_flags"]:
        st.warning(flag)
    wt, tc, et, outcome = st.columns(4)
    for column, label, key in [(wt, "Whole tumor", "WT_cm3"), (tc, "Tumor core", "TC_cm3"),
                               (et, "Enhancing tumor", "ET_cm3")]:
        value = features.get(key)
        column.metric(label, f"{value:.1f} cm³" if value is not None and np.isfinite(value) else "Unavailable", border=True)
    days = prediction["survival_days"]
    outcome.metric("Research survival estimate", f"{days:.1f} days" if days is not None else "Withheld", border=True)
    viewer, measurements, survival, exports = st.tabs(["MRI viewer", "Measurements", "Survival estimate", "Downloads"])
    with viewer:
        png = slice_view(image, mask, orientation)
    measured = pd.DataFrame([{"feature": k, "value": v} for k, v in features.items()
                             if k.endswith(("_cm3", "_fraction"))])
    with measurements:
        st.dataframe(measured, hide_index=True, width="stretch",
                     column_config={"feature": "Measurement", "value": st.column_config.NumberColumn("Value", format="%.3f")})
    with survival:
        details, chart = st.columns([1, 2])
        with details:
            st.subheader("Research estimate")
            st.write("Estimate withheld" if days is None else f"**{days:.1f} days** · {prediction['category'].capitalize()}")
            st.caption(f"Frozen estimator · {prediction['estimator']}")
        if prediction.get("ridge_contributions_days"):
            with chart:
                st.bar_chart(pd.Series(prediction["ridge_contributions_days"], name="Days"), horizontal=True)
                st.caption("Contribution in days relative to the fitted intercept.")
    with exports:
        left, right = st.columns(2)
        left.download_button("Download NIfTI mask", nifti, "segmentation.nii.gz", "application/gzip")
        right.download_button("Download measurements", measured.to_csv(index=False), "measurements.csv", "text/csv")
        left.download_button("Download research prediction", json.dumps(prediction, indent=2), "prediction.json", "application/json")
        right.download_button("Download slice figure", png, "overlay.png", "image/png")


def slice_view(image, mask, orientation):
    axes = {"Sagittal": {"L", "R"}, "Coronal": {"A", "P"}, "Axial": {"I", "S"}}
    view, navigation = st.columns([1, 2])
    plane = view.selectbox("Plane", list(reversed(axes)))
    axis = next(i for i, direction in enumerate(orientation) if direction in axes[plane])
    index = navigation.slider("Slice", 0, mask.shape[axis] - 1, mask.shape[axis] // 2, key=plane)
    scan, labels = [np.take(a, index, axis=axis).T for a in (image, mask)]
    colors = ListedColormap(["#EDF6FA", "#C4632B", "#5975AD", "#008575"])
    fig, panels = plt.subplots(1, 3, figsize=(10, 4))
    panels[0].imshow(scan, cmap="gray", origin="lower")
    panels[1].imshow(labels, cmap=colors, vmin=0, vmax=3, origin="lower")
    panels[2].imshow(scan, cmap="gray", origin="lower")
    panels[2].imshow(np.ma.masked_equal(labels, 0), cmap=colors, vmin=0, vmax=3, alpha=.65, origin="lower")
    for panel, name in zip(panels, ("FLAIR", "Tumor mask", "Overlay")):
        panel.set_title(name, color="#17344B")
        panel.axis("off")
    st.pyplot(fig)
    png = io.BytesIO()
    fig.savefig(png, format="png", bbox_inches="tight")
    plt.close(fig)
    st.caption("Blue shows edema, orange shows necrotic and non-enhancing core, and teal shows enhancing tumor.")
    return png.getvalue()


if __name__ == "__main__":
    main()
