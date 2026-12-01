import os
import platform
import shutil
import subprocess
import time

import psutil
import torch
import torchvision

from .common import ROOT, output, write_json
from .data import discover, load_volume
from .models import build, loss
from .segmentation import collate, device_for, infer, pad_to


def hardware(cfg):
    memory = psutil.virtual_memory()
    processor = platform.processor()
    if os.name == "nt":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            processor = winreg.QueryValueEx(key, "ProcessorNameString")[0]
    try:
        query = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free",
                                "--format=csv,noheader"], capture_output=True, text=True, check=True, timeout=15)
        gpu = query.stdout.strip()
        driver_report = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=15).stdout.splitlines()[:10]
    except (OSError, subprocess.SubprocessError) as exc:
        gpu, driver_report = str(exc), []
    cuda = torch.cuda.is_available()
    result = {"cpu": processor, "logical_cpus": psutil.cpu_count(), "ram_bytes": memory.total,
              "available_ram_bytes": memory.available, "free_disk_bytes": shutil.disk_usage(ROOT).free,
              "python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
              "nvidia_smi": gpu, "driver_report": driver_report, "torch_cuda_runtime": torch.version.cuda,
              "cuda_available": cuda,
              "cuda_tensor_check": float((torch.ones(1, device="cuda") + 1).item()) if cuda else None}
    write_json(output(cfg).parent / "hardware_report.json", result)
    return result


def profile(cfg, folder):
    device = device_for(cfg)
    start = time.perf_counter()
    volume = load_volume(discover(folder, True))
    preprocessing_seconds = time.perf_counter() - start
    model = build(cfg, initialize=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
    if cfg["model"] == "residual3d":
        p = cfg["patch"]
        region = tuple(slice(max(0, n // 2 - p // 2), n // 2 + p // 2) for n in volume.x.shape[1:])
        x = torch.from_numpy(pad_to(volume.x[(slice(None), *region)], (p,) * 3))[None]
        y = torch.from_numpy(pad_to(volume.y[volume.crop][region], (p,) * 3)).long()[None]
    else:
        z = volume.x.shape[-1] // 2
        x, y = collate([(torch.from_numpy(volume.x[..., z]), torch.from_numpy(volume.y[volume.crop][..., z]).long())] * cfg["batch_size"])
    x, y = x.to(device), y.to(device)
    amp = cfg["mixed_precision"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    timings = []
    for _ in range(4):
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            value = loss(model(x), y, cfg)
        scaler.scale(value).backward()
        scaler.step(optimizer)
        scaler.update()
        if device.type == "cuda":
            torch.cuda.synchronize()
        timings.append(time.perf_counter() - start)
    train_allocated = torch.cuda.max_memory_allocated() if amp or device.type == "cuda" else 0
    train_reserved = torch.cuda.max_memory_reserved() if device.type == "cuda" else 0
    start = time.perf_counter()
    result, _ = infer(model, volume, cfg, device)
    inference_seconds = time.perf_counter() - start
    start = time.perf_counter()
    _, validation_loss = infer(model, volume, cfg, device, validation_loss=True)
    report = {"model": cfg["model"], "sample_shape": list(x.shape), "parameter_count": sum(p.numel() for p in model.parameters()),
              "training_seconds_per_batch": sum(timings[1:]) / 3, "train_peak_allocated_bytes": train_allocated,
              "train_peak_reserved_bytes": train_reserved, "inference_seconds": inference_seconds,
              "preprocessing_seconds": preprocessing_seconds,
              "validation_seconds": time.perf_counter() - start, "validation_loss": validation_loss,
              "sample_cache_bytes": volume.x.nbytes + volume.y[volume.crop].nbytes,
              "uncropped_cache_upper_bound_335_bytes": int(335 * result.size * 17),
              "rss_bytes": psutil.Process().memory_info().rss, "profile_only": True,
              "output_shape": list(result.shape), "finite_training_loss": bool(torch.isfinite(value))}
    write_json(output(cfg) / f"profile_{cfg['model']}.json", report)
    return report

