"""Load the frozen artifacts and apply the shared research prediction pipeline."""

import joblib
import pandas as pd
from sklearn.linear_model import Ridge

from .common import file_hash, output, read_json
from .segmentation import device_for, load_checkpoint
from .survival import category
from .workflow import bundle_path, chosen_checkpoint, evaluate_volume, validate_bundle


def load_frozen(cfg):
    lock = read_json(output(cfg) / "final_lock.json")
    checkpoint, artifact = chosen_checkpoint(cfg), bundle_path(cfg)
    if file_hash(checkpoint) != lock["segmentation"] or file_hash(artifact) != lock["survival"]:
        raise ValueError("Saved model artifacts differ from the frozen research study")
    bundle = joblib.load(artifact)
    validate_bundle(bundle, checkpoint, cfg)
    device = device_for(cfg)
    model, state = load_checkpoint(checkpoint, device)
    return model, state["config"], device, bundle, lock


def infer_demo(artifacts, paths, age, destination):
    if not 0 < age <= 120:
        raise ValueError("Age must be between 0 and 120 years")
    model, settings, device, bundle, lock = artifacts
    volume, mask, features, flags, estimates = evaluate_volume(
        model, settings, paths, device, destination, bundle, age)
    days = estimates.get(bundle["selected"])
    if days is not None and days < 0:
        flags.append("Negative estimate. Research prediction withheld.")
        days = None
    result = {"age_years": age, "survival_days": days, "category": category(days) if days is not None else None,
              "estimator": bundle["selected"], "inputs": bundle["features"][bundle["selected"]],
              "checkpoint_sha256": lock["segmentation"], "survival_sha256": lock["survival"], "quality_flags": flags}
    estimator = bundle["models"][bundle["selected"]]
    if days is not None and isinstance(estimator.named_steps["regression"], Ridge):
        steps = estimator.named_steps
        names = steps["impute"].get_feature_names_out(result["inputs"])
        kept = steps["filter"].keep_
        names = names[kept] if kept else ["constant"]
        support = steps["select"].selector_.get_support(indices=True)
        frame = pd.DataFrame([features], columns=result["inputs"])
        transformed = estimator[:-1].transform(frame)[0]
        ridge = steps["regression"]
        result["ridge_intercept_days"] = float(ridge.intercept_)
        result["ridge_contributions_days"] = {
            str(names[index]): float(value * coefficient)
            for index, value, coefficient in zip(support, transformed, ridge.coef_)
        }
    return volume, mask, features, result
