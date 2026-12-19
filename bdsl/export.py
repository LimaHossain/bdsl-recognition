"""Export the trained model to ONNX and compare PyTorch vs ONNX Runtime speed (shows it is light enough for ordinary laptops)."""
import time

import numpy as np
import torch

from .analysis import load_ckpt


def export_onnx(ckpt, out, runs=300):
    import onnxruntime as ort
    model, ck = load_ckpt(ckpt)
    T = ck["cfg"]["t_out"]
    x = torch.randn(1, T, ck["in_dim"])
    torch.onnx.export(model, x, out, input_names=["clip"], output_names=["logits"], opset_version=17,
                      dynamic_axes={"clip": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False)
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        diff = float(np.abs(model(x).numpy() - sess.run(None, {"clip": x.numpy()})[0]).max())
    torch.set_num_threads(1)

    def bench(fn):
        ts = []
        for i in range(runs + 20):
            t0 = time.perf_counter()
            fn()
            if i >= 20:
                ts.append((time.perf_counter() - t0) * 1000)
        return float(np.median(ts))
    with torch.no_grad():
        t_torch = bench(lambda: model(x))
    t_onnx = bench(lambda: sess.run(None, {"clip": x.numpy()}))
    mb = __import__("os").path.getsize(out) / 1e6
    print(f"ONNX saved: {out}  ({mb:.2f} MB)   max output difference vs PyTorch: {diff:.1e}")
    print(f"CPU latency per clip (1 thread):  PyTorch {t_torch:.2f} ms   ONNX Runtime {t_onnx:.2f} ms")
    return dict(size_mb=mb, max_diff=diff, torch_ms=t_torch, onnx_ms=t_onnx)
