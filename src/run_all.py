"""
Run the whole project end to end, unattended:
    EDA -> Custom CNN -> Transfer learning -> evaluation -> YOLOv8 -> report

Usage (from the project root, inside the .venv):
    python -m src.run_all                 # full run
    python -m src.run_all --gpu-setup     # first install CUDA PyTorch if an NVIDIA GPU exists
    python -m src.run_all --quick         # 5-minute dry run
    python -m src.run_all --from yolo     # resume from a step (eda, cnn, tl, evaluate, yolo, report)

Progress is written to logs/pipeline.log (full output) and logs/status.json
(current step), so a long run can be checked from anywhere. While it runs,
Windows is asked not to go to sleep (the request ends when the script exits).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime

from src import config

LOG_DIR = config.PROJECT_ROOT / "logs"
LOG_FILE = LOG_DIR / "pipeline.log"
STATUS_FILE = LOG_DIR / "status.json"
CUDA_INDEXES = ["cu130", "cu128", "cu126"]   # newest first


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str) -> None:
    line = f"[{_now()}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def write_status(**kw) -> None:
    status = {}
    if STATUS_FILE.exists():
        try:
            status = json.loads(STATUS_FILE.read_text())
        except json.JSONDecodeError:
            status = {}
    status.update(kw, updated=_now())
    STATUS_FILE.write_text(json.dumps(status, indent=2))


def keep_awake(on: bool) -> None:
    """Ask Windows not to sleep while training (no effect on other OSes)."""
    if sys.platform != "win32":
        return
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0)
    ctypes.windll.kernel32.SetThreadExecutionState(flags)


def run(cmd: list, name: str) -> int:
    """Run a command, streaming its output to the console and the log file."""
    log(f"$ {' '.join(cmd)}")
    with open(LOG_FILE, "a", encoding="utf-8", errors="replace") as f:
        proc = subprocess.Popen(cmd, cwd=config.PROJECT_ROOT, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace", bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line)
            f.write(line)
            f.flush()
        return proc.wait()


def cuda_available() -> bool:
    out = subprocess.run([sys.executable, "-c",
                          "import torch; print(torch.cuda.is_available())"],
                         capture_output=True, text=True)
    return out.stdout.strip().endswith("True")


def gpu_setup() -> None:
    """Install a CUDA build of PyTorch when an NVIDIA GPU is present."""
    if not shutil.which("nvidia-smi"):
        log("No NVIDIA GPU found (nvidia-smi missing); YOLO will train on the CPU.")
        return
    run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
         "--format=csv"], "nvidia-smi")
    if cuda_available():
        log("PyTorch already has CUDA support.")
        return
    for idx in CUDA_INDEXES:
        log(f"Installing CUDA PyTorch from the {idx} index ...")
        rc = run([sys.executable, "-m", "pip", "install", "--upgrade",
                  "--force-reinstall", "--no-deps", "torch", "torchvision",
                  "--index-url", f"https://download.pytorch.org/whl/{idx}",
                  "--timeout", "120", "--retries", "10"], "pip")
        if rc == 0 and cuda_available():
            log(f"CUDA PyTorch installed ({idx}). YOLO will train on the GPU.")
            return
        log(f"{idx}: not usable (pip exit {rc}).")
    log("Could not enable CUDA; restoring the CPU build of PyTorch.")
    run([sys.executable, "-m", "pip", "install", "--force-reinstall", "--no-deps",
         "torch", "torchvision", "--timeout", "120", "--retries", "10"], "pip")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--gpu-setup", action="store_true")
    parser.add_argument("--from", dest="start", default="eda",
                        choices=["eda", "cnn", "tl", "evaluate", "yolo", "report"])
    args = parser.parse_args()

    LOG_DIR.mkdir(exist_ok=True)
    py = sys.executable
    cls_extra = ["--epochs-scale", "0.05", "--max-per-split", "64"] if args.quick else []
    yolo_extra = (["--epochs", "1", "--fraction", "0.05", "--imgsz", "320",
                   "--batch", "8", "--workers", "0"] if args.quick
                  else ["--epochs", str(config.YOLO_EPOCHS), "--workers", "2"])
    steps = [
        ("eda", "EDA", [py, "-m", "src.eda"]),
        ("cnn", "Custom CNN", [py, "-m", "src.train_classifier", "--model",
                               "custom_cnn", *cls_extra]),
        ("tl", "Transfer learning", [py, "-m", "src.train_classifier", "--model",
                                     config.DEFAULT_TL_BACKBONE, *cls_extra]),
        ("evaluate", "Evaluate & compare", [py, "-m", "src.evaluate"]),
        ("yolo", "YOLOv8", [py, "-m", "src.yolo_detection", "--step", "all",
                            *yolo_extra]),
        ("report", "Comparison report", [py, "-m", "src.report"]),
    ]
    keys = [s[0] for s in steps]
    steps = steps[keys.index(args.start):]

    keep_awake(True)
    t_all = time.time()
    write_status(state="running", started=_now(), step=None, failed=None,
                 completed=[], quick=args.quick)
    log(f"=== Pipeline start (quick={args.quick}) ===")
    try:
        if args.gpu_setup:
            write_status(step="gpu-setup")
            gpu_setup()
        done = []
        for key, name, cmd in steps:
            write_status(step=name, step_started=_now())
            log(f"===== {name} =====")
            t0 = time.time()
            rc = run(cmd, name)
            mins = (time.time() - t0) / 60
            if rc != 0:
                log(f"FAILED: {name} (exit {rc}) after {mins:.1f} min")
                write_status(state="failed", failed=name)
                return rc
            done.append(f"{name} ({mins:.1f} min)")
            log(f"Finished {name} in {mins:.1f} min")
            write_status(completed=done)
        total = (time.time() - t_all) / 60
        log(f"=== All steps finished in {total:.1f} min ===")
        write_status(state="finished", step=None, total_minutes=round(total, 1))
        return 0
    finally:
        keep_awake(False)


if __name__ == "__main__":
    sys.exit(main())
