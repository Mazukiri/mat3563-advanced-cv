"""Xuất DepthNet sang ONNX (đầu vào RGB [1,3,192,640] trong [0,1], đầu ra disparity sigmoid [1,1,192,640]) để chạy trên điện thoại
(ONNX Runtime Mobile, hoặc chuyển tiếp sang CoreML/TFLite). Kiểm tra sai khác với PyTorch và đo tốc độ CPU.
    .venv/bin/python code/export_onnx.py --weights runs/mobile_full/final_weights.pt --out mobile_full.onnx
"""
import argparse, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from md2 import DepthNet, W, H


class Wrap(torch.nn.Module):
    def __init__(self, net): super().__init__(); self.net = net
    def forward(self, x): return self.net(x)[0]


ap = argparse.ArgumentParser(); ap.add_argument("--weights", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
ck = torch.load(a.weights, map_location="cpu"); net = DepthNet(ck["args"]["enc"]).eval(); net.load_state_dict(ck["depth"]); m = Wrap(net).eval()
x = torch.rand(1, 3, H, W)
torch.onnx.export(m, (x,), a.out, input_names=["image"], output_names=["disp"], opset_version=17, dynamo=False)
print("params:", sum(p.numel() for p in net.parameters()) / 1e6, "M; file:", os.path.getsize(a.out) / 2**20, "MB")
try:
    import onnxruntime as ort
    s = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"]); y = s.run(None, {"image": x.numpy()})[0]
    with torch.no_grad(): ref = m(x).numpy()
    print("max |onnx - torch| =", float(np.abs(y - ref).max()))
    t = time.time(); [s.run(None, {"image": x.numpy()}) for _ in range(20)]; print(f"CPU onnxruntime: {(time.time() - t) / 20 * 1000:.1f} ms/ảnh")
except ImportError:
    print("chưa cài onnxruntime: bỏ qua bước kiểm tra")
