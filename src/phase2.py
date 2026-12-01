"""Resume both Phase 2 development runs in order."""

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import sys

from .cli import main
from .common import ROOT, config, output


class TrainingLog:
    """Write progress to both the terminal and an append-only local log."""

    def __init__(self, terminal, file):
        self.terminal = terminal
        self.file = file

    def write(self, message):
        self.file.write(message)
        self.file.flush()
        return self.terminal.write(message)

    def flush(self):
        self.file.flush()
        self.terminal.flush()


@contextmanager
def training_lock(directory):
    import msvcrt

    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "phase2.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("A Phase 2 training runner already owns this workspace") from exc
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def run(epochs):
    import torch

    torch.set_num_threads(4)
    root = output(config(ROOT / "configs/default.yaml"))
    with training_lock(root):
        for name in ("resnet2d", "proposed_model"):
            path = str(ROOT / "configs" / f"{name}.yaml")
            print(f"Phase 2: resuming {name} through epoch {epochs}", flush=True)
            print(main(["train-segmentation", "--config", path, "--resume", "--epochs", str(epochs)]), flush=True)
        for name in ("resnet2d", "proposed_model"):
            path = str(ROOT / "configs" / f"{name}.yaml")
            main(["evaluate-segmentation", "--config", path])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    directory = output(config(ROOT / "configs/default.yaml"))
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "phase2_training.log").open("a", encoding="utf-8") as log:
        with redirect_stdout(TrainingLog(sys.stdout, log)), redirect_stderr(TrainingLog(sys.stderr, log)):
            try:
                run(args.epochs)
            except (Exception, KeyboardInterrupt):
                import traceback

                traceback.print_exc()
                raise SystemExit(1)
