import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def training_plots(directory, history):
    table = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(table["epoch"], table["train_loss"], label="Training")
    axes[0].plot(table["epoch"], table["validation_loss"], label="Validation")
    axes[0].set(xlabel="Epoch", ylabel="Dice + cross-entropy")
    axes[0].legend()
    curves = np.array(table["region_dice"].tolist())
    for i, label in enumerate(("WT", "TC", "ET")):
        axes[1].plot(table["epoch"], curves[:, i], label=label)
    axes[1].set(xlabel="Epoch", ylabel="Validation Dice", ylim=(0, 1))
    axes[1].legend()
    save(fig, directory / "training_curves.png")


def compare_segmenters(root, candidates):
    fig, ax = plt.subplots(figsize=(7, 4))
    coords = np.arange(3)
    for i, candidate in enumerate(candidates):
        ax.bar(coords + (i - .5) * .35, candidate["region_dice"], width=.35, label=candidate["model"])
    ax.set(xticks=coords, xticklabels=["WT", "TC", "ET"], ylabel="Validation mean Dice", ylim=(0, 1))
    ax.legend()
    save(fig, root / "plots" / "validation_model_comparison.png")


def overlay(volume, truth, prediction, path):
    coordinates = np.argwhere(truth > 0)
    xyz = np.median(coordinates, axis=0).astype(int) if len(coordinates) else np.array(truth.shape) // 2
    fig, axes = plt.subplots(3, 7, figsize=(16, 7))
    for row, axis in enumerate((2, 1, 0)):
        images = []
        for channel in volume.x:
            restored = np.zeros(truth.shape, dtype=np.float32)
            restored[volume.crop] = channel
            images.append(np.take(restored, xyz[axis], axis=axis).T)
        gt = np.take(truth, xyz[axis], axis=axis).T
        pred = np.take(prediction, xyz[axis], axis=axis).T
        for panel, image in zip(axes[row], [*images, gt, pred, images[0]]):
            panel.imshow(image, cmap="gray" if image is not gt and image is not pred else "viridis", origin="lower")
            panel.set_axis_off()
        axes[row, 6].imshow(np.ma.masked_where(pred == 0, pred), vmin=1, vmax=3, cmap="autumn", alpha=.65, origin="lower")
        axes[row, 0].text(-.08, .5, ("Axial", "Coronal", "Sagittal")[row], transform=axes[row, 0].transAxes,
                          rotation=90, va="center")
    for panel, title in zip(axes[0], ("FLAIR", "T1", "T1ce", "T2", "Ground truth", "Prediction", "Overlay")):
        panel.set_title(title)
    save(fig, path)


def evaluation_plots(destination, segmentation, survival, features):
    fig, ax = plt.subplots()
    names = ["WT", "TC", "ET"]
    ax.boxplot([segmentation.loc[segmentation.region == r, "dice"] for r in names])
    ax.set(xticks=[1, 2, 3], xticklabels=names, ylabel="Patient Dice")
    save(fig, destination / "region_dice.png")
    if not features.empty:
        fig, ax = plt.subplots()
        for name in names:
            ax.hist(features[f"{name}_cm3"], bins=15, alpha=.5, label=name)
        ax.legend()
        ax.set(xlabel="Predicted volume (cm³)", ylabel="Patients")
        save(fig, destination / "volume_distributions.png")
    if survival.empty:
        return
    from .survival import survival_metrics

    a, p = survival["actual_days"], survival["predicted_days"]
    fig, ax = plt.subplots(2, 3, figsize=(13, 8))
    ax[0, 0].scatter(a, p)
    ax[0, 0].plot([a.min(), a.max()], [a.min(), a.max()], color="gray")
    ax[0, 0].set(xlabel="Actual days", ylabel="Predicted days")
    ax[0, 1].scatter(p, a - p)
    ax[0, 1].axhline(0, color="gray")
    ax[0, 1].set(xlabel="Predicted days", ylabel="Residual (days)")
    ax[0, 2].hist(a - p)
    ax[0, 2].set(xlabel="Residual (days)", ylabel="Patients")
    ax[1, 0].scatter(survival["age"], a)
    ax[1, 0].set(xlabel="Age (years)", ylabel="Survival (days)")
    cm = survival_metrics(a, p)["confusion_matrix"]
    ax[1, 1].imshow(cm)
    for i, row in enumerate(cm):
        for j, count in enumerate(row):
            ax[1, 1].text(j, i, count, ha="center", va="center", color="white")
    cats = ["Short", "Mid", "Long"]
    ax[1, 1].set(xticks=range(3), yticks=range(3), xticklabels=cats, yticklabels=cats, xlabel="Predicted", ylabel="Actual")
    candidates = [key for key in survival if key.startswith("P")]
    ax[1, 2].barh(candidates, [(a - survival[key]).abs().mean() for key in candidates])
    ax[1, 2].set(xlabel="Test MAE (days)")
    fig.tight_layout()
    save(fig, destination / "survival_evaluation.png")

