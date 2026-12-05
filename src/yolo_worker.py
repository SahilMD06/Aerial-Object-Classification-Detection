"""
YOLOv8 worker process used by the Streamlit app.

Why a separate process: TensorFlow and PyTorch each bundle their own copy of
LLVM. On some platforms, loading both into one Python process aborts with
"LLVM ERROR: inconsistency in registered CommandLine options". Running YOLO
(PyTorch) in its own process keeps the app stable whichever mode is used.

Protocol (binary, over stdin/stdout): every message is a 4-byte big-endian
length followed by a pickled payload.
    request : (image_bytes, conf, iou, imgsz)
    response: ("ok", annotated_rgb_ndarray, [(label, conf, [x1, y1, x2, y2])])
              or ("error", message)

``YoloClient`` (parent side) starts the worker with
``python -m src.yolo_worker <weights>`` and restarts it if it dies.
This module must never import TensorFlow.
"""

from __future__ import annotations

import io
import os
import pickle
import struct
import subprocess
import sys
import threading
from pathlib import Path
from typing import BinaryIO, List, Tuple

import numpy as np

_HEADER = struct.Struct(">I")


def _send(stream: BinaryIO, obj) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(_HEADER.pack(len(data)) + data)
    stream.flush()


def _recv(stream: BinaryIO):
    header = stream.read(_HEADER.size)
    if len(header) < _HEADER.size:
        raise EOFError("worker stream closed")
    (size,) = _HEADER.unpack(header)
    return pickle.loads(stream.read(size))


# --------------------------------------------------------------------------
# Child side
# --------------------------------------------------------------------------
def _predict(model, image_bytes: bytes, conf: float, iou: float, imgsz: int):
    from PIL import Image

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    r = model.predict(img, conf=conf, iou=iou, imgsz=imgsz, verbose=False)[0]
    annotated = np.ascontiguousarray(r.plot()[:, :, ::-1])   # BGR -> RGB
    dets = [(r.names[int(c)], float(s), [float(v) for v in b])
            for c, s, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(),
                               r.boxes.xyxy.tolist())]
    return annotated, dets


def serve(weights: str) -> None:
    """Load the model, then answer requests until stdin closes."""
    # Keep the real stdout for the protocol; send any library prints to stderr
    proto_out = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    proto_in = sys.stdin.buffer

    from ultralytics import YOLO

    model = YOLO(weights)
    _send(proto_out, ("ready",))
    while True:
        try:
            request = _recv(proto_in)
        except EOFError:
            break
        try:
            annotated, dets = _predict(model, *request)
            _send(proto_out, ("ok", annotated, dets))
        except Exception as exc:  # noqa: BLE001 — report, keep serving
            _send(proto_out, ("error", f"{type(exc).__name__}: {exc}"))


# --------------------------------------------------------------------------
# Parent side
# --------------------------------------------------------------------------
class YoloClient:
    """Starts ``src.yolo_worker`` as a subprocess and talks to it."""

    def __init__(self, weights: Path, project_root: Path):
        self.weights = str(weights)
        self.project_root = str(project_root)
        self._lock = threading.Lock()
        self._proc = None
        self._start()

    def _start(self) -> None:
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "src.yolo_worker", self.weights],
            cwd=self.project_root, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=None)
        status = _recv(self._proc.stdout)
        if status[0] != "ready":
            raise RuntimeError(f"YOLO worker failed to start: {status}")

    def predict(self, image_bytes: bytes, conf: float, iou: float, imgsz: int
                ) -> Tuple[np.ndarray, List[Tuple[str, float, List[float]]]]:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._start()                       # restart a dead worker
            try:
                _send(self._proc.stdin, (image_bytes, conf, iou, imgsz))
                reply = _recv(self._proc.stdout)
            except (EOFError, BrokenPipeError, OSError) as exc:
                self._proc = None
                raise RuntimeError(f"YOLO worker crashed: {exc}") from exc
        if reply[0] == "error":
            raise RuntimeError(reply[1])
        return reply[1], reply[2]

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.stdin.close()
            self._proc.wait(timeout=10)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m src.yolo_worker <weights.pt>")
    serve(sys.argv[1])
