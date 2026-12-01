import argparse
import json
import sys
from pathlib import Path

from .common import config, digest, output, read_json

COMMANDS = {
    "inspect-hardware", "audit-data", "prepare-data", "smoke-test", "profile", "train-segmentation",
    "select-segmentation", "generate-oof", "extract-features", "train-survival", "evaluate-segmentation",
    "evaluate-survival", "evaluate-end-to-end", "predict", "run-all",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description="BraTS 2019 academic research pipeline")
    parser.add_argument("command", choices=sorted(COMMANDS))
    parser.add_argument("--config")
    parser.add_argument("--patient-dir", type=Path)
    parser.add_argument("--age", type=float)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args(argv)
    command = args.command
    cfg = config(args.config or ("configs/cpu_smoke.yaml" if command == "smoke-test" else "configs/default.yaml"))
    if args.final_test and not (command.startswith("evaluate-") or command == "run-all"):
        parser.error("--final-test applies to evaluation or run-all")
    if args.resume and command not in {"train-segmentation", "generate-oof"}:
        parser.error("--resume applies to segmentation training and OOF generation")
    if args.epochs is not None:
        if args.epochs < 1 or command not in {"train-segmentation", "generate-oof"}:
            parser.error("--epochs requires a positive training budget")
        cfg["epochs"] = args.epochs
    if command in {"audit-data", "prepare-data"}:
        from .data import audit, prepare

        if command == "audit-data" and (output(cfg) / "manifests" / "splits.json").exists():
            raise RuntimeError("Dataset audit is locked by the saved cohort. Use a separate output directory for a new audit.")
        return audit(cfg) if command == "audit-data" else prepare(cfg)
    if command in {"inspect-hardware", "profile"}:
        from .hardware import hardware, profile

        if command == "inspect-hardware":
            return hardware(cfg)
        if args.patient_dir is None:
            parser.error("profile requires --patient-dir pointing to a development patient")
        from .data import load_cohort, patient_paths

        rows, splits = load_cohort(cfg)
        pid = args.patient_dir.name
        if pid not in splits["train"] or patient_paths(rows[pid])["flair"].parent.resolve() != args.patient_dir.resolve():
            parser.error("profile requires a patient from the saved training partition")
        return profile(cfg, args.patient_dir)
    if command == "smoke-test":
        from .smoke import smoke

        return smoke(cfg)
    from .data import load_cohort
    from .plots import training_plots
    from .segmentation import train
    from .survival import fit_survival
    from .workflow import (check_training_unlocked, evaluate, feature_table, generate_oof, predict,
                           select_model, verified_feature_table)

    if command == "run-all":
        from .data import audit, prepare

        root = output(cfg)
        if (root / "final_lock.json").exists():
            if args.final_test:
                return evaluate(cfg, final=True, survival=True)
            from .verify_delivery import verify

            return {"status": "Frozen study verified. No training or test inference was restarted.", **verify(cfg)}
        check_training_unlocked(cfg)
        manifests = root / "manifests"
        if not (manifests / "splits.json").exists():
            audit(cfg)
            prepare(cfg)
        rows, splits = load_cohort(cfg)
        for model, batch, samples in [("resnet2d", 2, 16), ("residual3d", 1, 8)]:
            print(f"Checking training checkpoint for {model}", flush=True)
            settings = {**cfg, "model": model, "batch_size": batch, "samples_per_patient": samples}
            directory = root / "checkpoints" / model
            train(settings, rows, splits["train"], splits["validation"], digest(splits), directory,
                  resume=(directory / "latest.pth").exists())
            training_plots(directory, read_json(directory / "history.json"))
        print("Comparing segmentation models on the validation cohort", flush=True)
        select_model(cfg)
        print("Generating out-of-fold development masks", flush=True)
        generate_oof(cfg, resume=True)
        print("Extracting survival features from predicted masks", flush=True)
        feature_table(cfg)
        table, segmentation = verified_feature_table(cfg, rows, splits)
        print("Fitting and comparing survival models with development cross-validation", flush=True)
        bundle = fit_survival(cfg, table, digest(splits), segmentation)
        if args.final_test:
            return evaluate(cfg, final=True, survival=True)
        return {"selected": bundle["selected"], "development_patients": len(bundle["fit_ids"])}
    if command == "predict":
        if args.patient_dir is None:
            parser.error("predict requires --patient-dir")
        return predict(cfg, args.patient_dir, args.age)
    if command == "train-segmentation":
        check_training_unlocked(cfg)
        rows, splits = load_cohort(cfg)
        directory = output(cfg) / "checkpoints" / cfg["model"]
        path = train(cfg, rows, splits["train"], splits["validation"], digest(splits), directory, args.resume)
        training_plots(directory, read_json(directory / "history.json"))
        return {"checkpoint": str(path)}
    if command == "select-segmentation":
        return select_model(cfg)
    if command == "generate-oof":
        generate_oof(cfg, args.resume)
        return {"oof_masks": str(output(cfg) / "oof_masks")}
    if command == "extract-features":
        table = feature_table(cfg)
        return {"patients": len(table), "abstentions": int(table["abstain"].sum())}
    if command == "train-survival":
        check_training_unlocked(cfg)
        rows, splits = load_cohort(cfg)
        table, segmentation = verified_feature_table(cfg, rows, splits)
        bundle = fit_survival(cfg, table, digest(splits), segmentation)
        return {"selected": bundle["selected"], "development_patients": len(bundle["fit_ids"])}
    return evaluate(cfg, final=args.final_test, survival=args.final_test or command != "evaluate-segmentation")


if __name__ == "__main__":
    try:
        print(json.dumps(main(), indent=2, allow_nan=False))
    except (OSError, ValueError, RuntimeError, ImportError, KeyboardInterrupt) as exc:
        print(f"Pipeline stopped: {exc or 'interrupted; resume from the last complete epoch'}", file=sys.stderr)
        sys.exit(1)

