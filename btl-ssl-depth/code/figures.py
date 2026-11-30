"""Hình cho báo cáo (lưu vào figures/):
  qualitative.png  : 4 ảnh Eigen test × [RGB, GT LiDAR, base_r18, full2_r18 (hoặc full_r18), mobile_full, DA-V2-L]
  worst_base.png   : 6 ảnh base_r18 sai nhất (AbsRel từng ảnh) — RGB, dự đoán, bản đồ sai số tương đối tại điểm LiDAR
  masks.png        : 4 khung train — RGB, mask vòng 1 (mọi xe/người), mask vòng 2 (chỉ vật mâu thuẫn)
  per_image.json   : AbsRel từng ảnh của mỗi mô hình (để phân tích lỗi)
"""
import json, os, sys
import numpy as np, torch, torch.nn.functional as F, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
import eval_kitti as E
from md2 import DepthNet, disp_to_depth
from precompute import needed

R = E.R; OUT = f"{R}/figures"; os.makedirs(OUT, exist_ok=True); dev = "cuda"
items = E.test_items(); gts = E.load_gt(); cache = {}


def rgb(k):
    d, i, s = items[k]; cam = "image_02" if s == "l" else "image_03"
    if (d, cam) not in cache: cache[(d, cam)] = np.load(f"{R}/data/kitti_640/{d}/{cam}.npy", mmap_mode="r")
    return np.array(cache[(d, cam)][i])


def load(run):
    ck = torch.load(f"{R}/runs/{run}/final_weights.pt", map_location=dev); n = DepthNet(ck["args"]["enc"]).to(dev).eval(); n.load_state_dict(ck["depth"]); return n


def pred_disp(net, k):
    x = torch.from_numpy(rgb(k)).permute(2, 0, 1)[None].float().to(dev) / 255
    with torch.no_grad(): return net(x)[0][0, 0].float().cpu().numpy()


def per_image_absrel(net, k):
    gt = gts[k]; h, w = gt.shape; d = pred_disp(net, k)
    _, dep = disp_to_depth(torch.from_numpy(cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR))); dep = dep.numpy()
    m = (gt > 1e-3) & (gt < 80); crop = np.zeros_like(m); crop[int(0.40810811 * h):int(0.99189189 * h), int(0.03594771 * w):int(0.96405229 * w)] = 1; m &= crop.astype(bool)
    p = dep * np.median(gt[m]) / np.median(dep[m]); p = np.clip(p, 1e-3, 80)
    err = np.zeros_like(gt); err[m] = np.abs(p[m] - gt[m]) / gt[m]
    return float(err[m].mean()), err


runs = [r for r in ["base_r18", "full2_r18" if os.path.exists(f"{R}/runs/full2_r18/DONE") else "full_r18", "mobile_full"]]
nets = {r: load(r) for r in runs}
per = {r: [per_image_absrel(n, k)[0] for k in range(len(items))] for r, n in nets.items()}
json.dump(per, open(f"{OUT}/per_image.json", "w"))

# DA-V2-L cho hình định tính
from transformers import AutoModelForDepthEstimation
dav2 = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Large-hf").to(dev).eval()
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(dev); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(dev)
def dav2_disp(k):
    x = torch.from_numpy(cv2.resize(rgb(k), (1246, 378), interpolation=cv2.INTER_CUBIC)).permute(2, 0, 1)[None].float().to(dev) / 255
    with torch.no_grad(): y = dav2(pixel_values=(x - mean) / std).predicted_depth.float()
    return cv2.resize(y[0].cpu().numpy(), (640, 192), interpolation=cv2.INTER_AREA)

def show_disp(ax, d, title):
    lo, hi = np.percentile(d, 5), np.percentile(d, 95); ax.imshow(np.clip((d - lo) / (hi - lo + 1e-6), 0, 1), cmap="magma"); ax.set_title(title, fontsize=8); ax.axis("off")

def show_gt(ax, k):
    gt = gts[k]; ax.imshow(cv2.resize(rgb(k), (gt.shape[1], gt.shape[0])) // 3); y, x = np.nonzero(gt)
    ax.scatter(x, y, c=1 / gt[y, x], s=0.3, cmap="magma"); ax.set_title("GT LiDAR (thưa)", fontsize=8); ax.axis("off")

# 1) định tính: chọn 4 ảnh có AbsRel base ở các mức khác nhau
order = np.argsort(per["base_r18"]); pick = [order[int(q * (len(order) - 1))] for q in (0.2, 0.5, 0.8, 0.95)]
cols = 2 + len(runs) + 1; fig, axs = plt.subplots(len(pick), cols, figsize=(3.2 * cols, 1.25 * len(pick)))
for r_, k in enumerate(pick):
    axs[r_, 0].imshow(rgb(k)); axs[r_, 0].set_title(f"ảnh #{k}", fontsize=8); axs[r_, 0].axis("off"); show_gt(axs[r_, 1], k)
    for c, (rn, n) in enumerate(nets.items()): show_disp(axs[r_, 2 + c], pred_disp(n, k), f"{rn}  AbsRel {per[rn][k]:.3f}")
    show_disp(axs[r_, -1], dav2_disp(k), "DA-V2-L (zero-shot)")
plt.tight_layout(); plt.savefig(f"{OUT}/qualitative.png", dpi=140); plt.close()

# 2) ảnh base_r18 sai nhất
worst = np.argsort(per["base_r18"])[::-1][:6]; fig, axs = plt.subplots(6, 3, figsize=(13, 9.5))
for r_, k in enumerate(worst):
    _, err = per_image_absrel(nets["base_r18"], k); h, w = err.shape
    axs[r_, 0].imshow(rgb(k)); axs[r_, 0].set_title(f"#{k} {items[k][0].split('/')[1]} f{items[k][1]}", fontsize=8)
    show_disp(axs[r_, 1], pred_disp(nets["base_r18"], k), f"base_r18 AbsRel {per['base_r18'][k]:.3f}")
    axs[r_, 2].imshow(cv2.resize(rgb(k), (w, h)) // 3); y, x = np.nonzero(err); sc = axs[r_, 2].scatter(x, y, c=np.clip(err[y, x], 0, 0.5), s=0.5, cmap="inferno", vmin=0, vmax=0.5)
    axs[r_, 2].set_title("sai số tương đối tại điểm LiDAR (0→0.5)", fontsize=8)
    for a in axs[r_]: a.axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/worst_base.png", dpi=130); plt.close()

# 3) mask vòng 1 vs vòng 2
jobs = needed(); rng = np.random.default_rng(3); shown = 0; fig, axs = plt.subplots(4, 3, figsize=(13, 6.2))
while shown < 4:
    (d, cam), idx = jobs[rng.integers(len(jobs))]; i = int(rng.choice(sorted(idx)))
    m1 = np.unpackbits(np.load(f"{R}/data/masks_640/{d}/{cam}.npy", mmap_mode="r")[i], axis=-1)[:, :640].astype(bool)
    m2 = np.unpackbits(np.load(f"{R}/data/moving_640/{d}/{cam}.npy", mmap_mode="r")[i], axis=-1)[:, :640].astype(bool)
    if m1.sum() < 3000 or not m2.any(): continue
    im = np.array(np.load(f"{R}/data/kitti_640/{d}/{cam}.npy", mmap_mode="r")[i])
    for c, (m, t) in enumerate([(None, f"{d.split('/')[1]} f{i}"), (m1, "vòng 1: che mọi xe/người"), (m2, "vòng 2: chỉ vật mâu thuẫn")]):
        v = im.copy()
        if m is not None: v[m] = (0.4 * v[m] + 0.6 * np.array([255, 0, 0])).astype(np.uint8)
        axs[shown, c].imshow(v); axs[shown, c].set_title(t, fontsize=8); axs[shown, c].axis("off")
    shown += 1
plt.tight_layout(); plt.savefig(f"{OUT}/masks.png", dpi=130); plt.close()
print("đã lưu hình vào", OUT, "| runs:", runs)
