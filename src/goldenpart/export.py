"""ONNX export and int8 quantisation."""

from __future__ import annotations

import inspect
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from .model import Inspector
from .parts import SIZE


class _Images(CalibrationDataReader):
    def __init__(self, images: np.ndarray):
        self.rows = iter([{"image": x[None, None]} for x in images])

    def get_next(self):
        return next(self.rows, None)


class OnnxInspector:
    """Single-threaded session."""

    def __init__(self, path: Path, threads: int = 1):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    def maps(self, images: np.ndarray) -> np.ndarray:
        return np.concatenate([self.session.run(None, {"image": x[None, None]})[0][:, 0] for x in images])

    def latency(self, n: int = 300) -> dict[str, float]:
        x = np.random.default_rng(0).random((1, 1, SIZE, SIZE), dtype=np.float32)
        times = []
        for _ in range(n):
            t0 = time.perf_counter()
            self.session.run(None, {"image": x})
            times.append(1000 * (time.perf_counter() - t0))
        return {"p50_ms": float(np.percentile(times[20:], 50)), "p95_ms": float(np.percentile(times[20:], 95))}


def to_onnx(model: Inspector, path: Path) -> Path:
    # The newer exporter needs onnxscript, so use the old one where it can be chosen.
    classic = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    names = {"input_names": ["image"], "output_names": ["heatmap"]}
    torch.onnx.export(model, torch.zeros(1, 1, SIZE, SIZE), str(path), opset_version=17, **names, **classic)
    return path


def to_int8(fp32: Path, path: Path, calibration: np.ndarray) -> Path:
    """Quantise the convolutions. The last upsampling layer stays in float, int8 is too coarse there."""
    prepared = path.with_suffix(".prep.onnx")
    quant_pre_process(str(fp32), str(prepared), skip_symbolic_shape=True)
    head = [n.name for n in onnx.load(str(prepared)).graph.node if n.op_type == "ConvTranspose"]
    quantize_static(
        str(prepared),
        str(path),
        _Images(calibration),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        nodes_to_exclude=head,
        op_types_to_quantize=["Conv"],
    )
    prepared.unlink()
    return path
