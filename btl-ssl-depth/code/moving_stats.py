"""Khảo sát phân bố thống kê từng vật (trên ~400 khung ngẫu nhiên) để chọn ngưỡng cho precompute_moving.py một cách có căn cứ."""
import os, sys, random
import numpy as np, cv2, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from md2 import DepthNet, PoseNet, Projector, photometric, pose_matrix, disp_to_depth, K_NORM, W, H
from precompute import needed
R = "/workspace/mat3563"; dev = "cuda"
ck = torch.load(f"{R}/runs/base_r18/final_weights.pt", map_location=dev)
depth = DepthNet("resnet18").to(dev).eval(); depth.load_state_dict(ck["depth"]); pose = PoseNet().to(dev).eval(); pose.load_state_dict(ck["pose"])
K = torch.tensor(K_NORM).clone(); K[0] *= W; K[1] *= H; K = K.to(dev); invK = torch.linalg.inv(K)
jobs = needed(); rng = random.Random(0); rows = []
for _ in range(400):
    (d, cam), idx = rng.choice(jobs); i = rng.choice(sorted(idx))
    img = np.load(f"{R}/data/kitti_640/{d}/{cam}.npy", mmap_mode="r")
    if not 1 <= i <= len(img) - 2: continue
    m = np.unpackbits(np.load(f"{R}/data/masks_640/{d}/{cam}.npy", mmap_mode="r")[i], axis=-1)[:, :W].astype(bool)
    if not m.any(): continue
    t = np.load(f"{R}/data/teacher_640/{d}/{cam}.npy", mmap_mode="r")[i].astype(np.float32)
    x = torch.from_numpy(np.array(img[i - 1:i + 2])).to(dev).permute(0, 3, 1, 2).float()[None] / 255
    prev, tgt, nxt = x[:, 0], x[:, 1], x[:, 2]; proj = Projector(1, H, W).to(dev)
    with torch.no_grad():
        disp = depth(tgt)[0].float(); _, dep = disp_to_depth(disp); a1, t1 = pose(prev, tgt); a2, t2 = pose(tgt, nxt)
        Tp, Tn = pose_matrix(a1, t1, True), pose_matrix(a2, t2, False)
        res = torch.cat([photometric(F.grid_sample(s, proj(dep, K[None], invK[None], T), padding_mode="border", align_corners=True), tgt) for s, T in ((prev, Tp), (nxt, Tn))], 1).min(1).values[0].cpu().numpy()
        idn = torch.cat([photometric(prev, tgt), photometric(nxt, tgt)], 1).min(1).values[0].cpu().numpy()
    sd = disp[0, 0].cpu().numpy(); bg = ~m
    s_, c_ = np.linalg.lstsq(np.stack([sd[bg], np.ones(bg.sum())], 1), t[bg], rcond=None)[0]
    inc = np.abs(np.log(np.clip(s_ * sd + c_, 1e-4, None) / np.clip(t, 1e-4, None)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    # nền "có vân" để so công bằng: pixel nền có gradient ảnh lớn như vật
    g = cv2.Laplacian(cv2.cvtColor(np.array(img[i]), cv2.COLOR_RGB2GRAY), cv2.CV_32F); tex = np.abs(g) > np.percentile(np.abs(g), 60)
    rb_med, rb_tex90 = np.median(res[bg]), np.percentile(res[bg & tex], 90) if (bg & tex).any() else np.median(res[bg])
    ib = np.median(idn[bg])
    for c in range(1, n):
        if st[c, cv2.CC_STAT_AREA] < 40: continue
        o = lab == c
        rows.append((res[o].mean() / rb_med, res[o].mean() / rb_tex90, np.median(inc[o]), np.median(idn[o]) / max(ib, 1e-6), np.median(inc[bg])))
r = np.array(rows); q = [10, 25, 50, 75, 90, 95]
print("số vật:", len(r))
for k, name in enumerate(["res/median_nền", "res/p90_nền_có_vân", "inc_vật (|log| student vs teacher)", "identity_vật/identity_nền", "inc_nền (tham chiếu)"]):
    print(f"{name:40s}", " ".join(f"p{p}={np.percentile(r[:, k], p):.2f}" for p in q))
