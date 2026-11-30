"""Tạo runs/<run>/final_weights.pt (chỉ DepthNet + PoseNet + args, bỏ optimizer) cho mọi run đã DONE."""
import glob, os, torch
for done in glob.glob("/workspace/mat3563/runs/*/DONE"):
    d = os.path.dirname(done); dst = f"{d}/final_weights.pt"
    if os.path.exists(dst): continue
    ck = torch.load(f"{d}/last.pt", map_location="cpu")
    torch.save({"depth": ck["depth"], "pose": ck["pose"], "args": ck["args"], "epoch": ck["epoch"]}, dst + ".tmp"); os.replace(dst + ".tmp", dst)
    print("stripped", d, os.path.getsize(dst) // 2**20, "MB")
