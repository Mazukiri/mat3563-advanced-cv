"""Mục "tối ưu GPU cho phép warp và hàm loss" của đề tài: đo thời gian MỘT bước train (forward + loss + backward + Adam) trên
dữ liệu tổng hợp (loại trừ DataLoader) cho các biến thể:
  base      : như md2.py (warp từng ảnh nguồn, SSIM 5 lần avg_pool)
  batched   : warp + photometric cho CẢ HAI ảnh nguồn trong một lần gọi (ghép theo batch)
  fusedssim : SSIM gom 5 thống kê (x, y, x², y², xy) vào MỘT lần avg_pool
  both      : batched + fusedssim
  compile   : both + torch.compile (DepthNet/PoseNet/loss)
Kiểm tra tính đúng: loss của mọi biến thể phải trùng với base (sai khác chỉ do làm tròn).
    HIP_VISIBLE_DEVICES=k python bench_step.py
"""
import time, json, sys, os
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from md2 import DepthNet, PoseNet, Projector, pose_matrix, disp_to_depth, smooth_loss, ssim, K_NORM, W, H

dev = "cuda"; B = int(os.environ.get("BENCH_B", 12)); torch.manual_seed(0)


def ssim_fused(x, y):
    C1, C2 = 0.01 ** 2, 0.03 ** 2; c = x.shape[1]
    x, y = F.pad(x, (1, 1, 1, 1), mode="reflect"), F.pad(y, (1, 1, 1, 1), mode="reflect")
    m = F.avg_pool2d(torch.cat([x, y, x * x, y * y, x * y], 1), 3, 1)
    mx, my, sxx, syy, sxy = m.split(c, 1); sx = sxx - mx ** 2; sy = syy - my ** 2; sxy = sxy - mx * my
    n = (2 * mx * my + C1) * (2 * sxy + C2); d = (mx ** 2 + my ** 2 + C1) * (sx + sy + C2)
    return ((1 - n / d) / 2).clamp(0, 1)


def make_loss(batched, fused):
    ss = ssim_fused if fused else ssim
    photo = lambda p, t: 0.85 * ss(p, t).mean(1, keepdim=True) + 0.15 * (p - t).abs().mean(1, keepdim=True)
    proj1, proj2 = Projector(B, H, W).to(dev), Projector(2 * B, H, W).to(dev)
    K = torch.tensor(K_NORM).clone(); K[0] *= W; K[1] *= H; K = K.to(dev); invK = torch.linalg.inv(K)
    K1, iK1, K2, iK2 = K.expand(B, -1, -1), invK.expand(B, -1, -1), K.expand(2 * B, -1, -1), invK.expand(2 * B, -1, -1)

    def loss_fn(disps, prev, tgt, nxt, T_p, T_n):
        ident = torch.cat([photo(prev, tgt), photo(nxt, tgt)], 1); loss = 0.0
        for s, disp in disps.items():
            disp = disp.float(); _, dep = disp_to_depth(F.interpolate(disp, (H, W), mode="bilinear", align_corners=False))
            if batched:
                g = proj2(dep.repeat(2, 1, 1, 1), K2, iK2, torch.cat([T_p, T_n]))
                ph = photo(F.grid_sample(torch.cat([prev, nxt]), g, padding_mode="border", align_corners=True), tgt.repeat(2, 1, 1, 1))
                reps = torch.cat(ph.chunk(2), 1)
            else:
                reps = torch.cat([photo(F.grid_sample(src, proj1(dep, K1, iK1, T), padding_mode="border", align_corners=True), tgt)
                                  for src, T in ((prev, T_p), (nxt, T_n))], 1)
            per = torch.cat([ident, reps], 1).min(1, keepdim=True).values
            nd = disp / (disp.mean((2, 3), keepdim=True) + 1e-7)
            loss = loss + per.mean() + 1e-3 * smooth_loss(nd, F.interpolate(tgt, disp.shape[-2:], mode="area")) / (2 ** s)
        return loss / len(disps)
    return loss_fn


def bench(name, batched, fused, compile_=False, iters=40, warm=10):
    torch.manual_seed(0); depth, pose = DepthNet().to(dev), PoseNet().to(dev)
    opt = torch.optim.Adam(list(depth.parameters()) + list(pose.parameters()), 1e-4); lf = make_loss(batched, fused)
    if compile_: depth, pose, lf = torch.compile(depth), torch.compile(pose), torch.compile(lf)
    g = torch.Generator(device=dev).manual_seed(1); imgs = torch.rand(B, 3, 3, H, W, device=dev, generator=g)
    prev, tgt, nxt = imgs[:, 0], imgs[:, 1], imgs[:, 2]; first = None
    for it in range(warm + iters):
        if it == warm: torch.cuda.synchronize(); t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            disps = depth(tgt); a1, t1 = pose(prev, tgt); a2, t2 = pose(tgt, nxt)
        loss = lf(disps, prev, tgt, nxt, pose_matrix(a1.float(), t1.float(), True), pose_matrix(a2.float(), t2.float(), False))
        if first is None: first = float(loss)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    torch.cuda.synchronize(); dt = (time.time() - t0) / iters
    return dict(variant=name, ms_per_step=round(dt * 1000, 1), loss_step0=round(first, 6))


res = [bench("base", False, False), bench("batched", True, False), bench("fusedssim", False, True), bench("both", True, True)]
try: res.append(bench("compile", True, True, compile_=True, warm=15))
except Exception as e: res.append(dict(variant="compile", error=str(e)[:200]))
base = res[0]["ms_per_step"]
for r in res:
    if "ms_per_step" in r: r["speedup"] = round(base / r["ms_per_step"], 3)
print(json.dumps(res, indent=1)); json.dump(res, open(os.environ.get("BENCH_OUT", "/workspace/mat3563/logs") + f"/bench_step_{torch.cuda.get_device_name(0).replace(' ', '_')}.json", "w"), indent=1)
