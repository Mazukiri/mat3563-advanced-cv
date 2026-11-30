"""Đánh giá trên Eigen test (697 ảnh) như Monodepth2: GT thưa từ LiDAR chiếu lên camera trái, crop Garg, cắt 80 m,
median scaling (mô hình tự giám sát đơn ảnh không có tỉ lệ tuyệt đối).

    python eval_kitti.py --export_gt                     # tạo data/gt_eigen.npz (1 lần)
    python eval_kitti.py --run base_r18 [--ckpt last.pt]  # đánh giá một run -> runs/<run>/eval_eigen.json
    python eval_kitti.py --dav2 Large                     # Depth Anything V2 (ra disparity tương đối -> căn scale+shift theo GT)
"""
import argparse, json, os
import numpy as np, torch, torch.nn.functional as F, cv2

R = "/workspace/mat3563"; RAW = f"{R}/data/kitti_raw"
MIN_D, MAX_D = 1e-3, 80.0


def read_calib(p):
    d = {}
    for l in open(p):
        if ":" not in l: continue
        k, v = l.split(":", 1)
        try: d[k] = np.array([float(x) for x in v.split()])
        except ValueError: pass
    return d


def velo_depth_map(calib_dir, velo_file, cam=2):
    c2c = read_calib(f"{calib_dir}/calib_cam_to_cam.txt"); v2c = read_calib(f"{calib_dir}/calib_velo_to_cam.txt")
    velo2cam = np.vstack([np.hstack([v2c["R"].reshape(3, 3), v2c["T"][:, None]]), [0, 0, 0, 1.0]])
    h, w = c2c[f"S_rect_0{cam}"][::-1].astype(int)
    Rr = np.eye(4); Rr[:3, :3] = c2c["R_rect_00"].reshape(3, 3)
    P = c2c[f"P_rect_0{cam}"].reshape(3, 4) @ Rr @ velo2cam
    velo = np.fromfile(velo_file, np.float32).reshape(-1, 4); velo = velo[velo[:, 0] >= 0].astype(np.float64); velo[:, 3] = 1
    p = (P @ velo.T).T; p[:, :2] /= p[:, 2:3]; z = velo[:, 0]
    x, y = np.round(p[:, 0]).astype(int) - 1, np.round(p[:, 1]).astype(int) - 1
    ok = (x >= 0) & (y >= 0) & (x < w) & (y < h); x, y, z = x[ok], y[ok], z[ok]
    D = np.zeros((h, w)); order = np.argsort(-z); D[y[order], x[order]] = z[order]   # trùng pixel: giữ điểm gần nhất
    D[D < 0] = 0
    return D


def test_items():
    return [(l.split()[0], int(l.split()[1]), l.split()[2]) for l in open(f"{R}/splits/eigen/test_files.txt")]


def export_gt():
    gts = []
    for d, i, s in test_items():
        cam = 2 if s == "l" else 3
        gts.append(velo_depth_map(f"{RAW}/{d.split('/')[0]}", f"{RAW}/{d}/velodyne_points/data/{i:010d}.bin", cam).astype(np.float32))
    np.savez_compressed(f"{R}/data/gt_eigen.npz", *gts); print("GT:", len(gts))


def load_gt():
    z = np.load(f"{R}/data/gt_eigen.npz"); return [z[f"arr_{k}"] for k in range(len(z.files))]


def metrics(gt, pred):
    th = np.maximum(gt / pred, pred / gt)
    return dict(abs_rel=np.mean(np.abs(gt - pred) / gt), sq_rel=np.mean((gt - pred) ** 2 / gt), rmse=np.sqrt(np.mean((gt - pred) ** 2)),
                rmse_log=np.sqrt(np.mean((np.log(gt) - np.log(pred)) ** 2)), a1=(th < 1.25).mean(), a2=(th < 1.25 ** 2).mean(), a3=(th < 1.25 ** 3).mean())


def evaluate(pred_fn, align="median"):
    """pred_fn(k, h, w) -> (depth hoặc disparity tương đối) ở kích thước GT. align: median | scale_shift_disp."""
    gts = load_gt(); rows, ratios = [], []
    for k, gt in enumerate(gts):
        h, w = gt.shape; pred = pred_fn(k, h, w)
        m = (gt > MIN_D) & (gt < MAX_D)
        crop = np.zeros_like(m); crop[int(0.40810811 * h):int(0.99189189 * h), int(0.03594771 * w):int(0.96405229 * w)] = 1
        m &= crop.astype(bool); g = gt[m]; p = pred[m]
        if align == "median":
            r = np.median(g) / np.median(p); ratios.append(r); p = p * r
        elif align == "none":
            pass
        else:  # disparity tương đối: tìm s,t sao cho s*p+t ≈ 1/g (bình phương tối thiểu), rồi đổi sang depth
            A = np.stack([p, np.ones_like(p)], 1); s, t = np.linalg.lstsq(A, 1 / g, rcond=None)[0]
            p = 1 / np.clip(s * p + t, 1 / MAX_D, 1 / MIN_D)
        rows.append(metrics(g, np.clip(p, MIN_D, MAX_D)))
    out = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    if ratios: out["scale_ratio_med"] = float(np.median(ratios)); out["scale_ratio_std_over_med"] = float(np.std(ratios / np.median(ratios)))
    return out


def eval_run(run, ckpt="last.pt", align="median"):
    import sys; sys.path.insert(0, os.path.dirname(__file__)); from md2 import DepthNet, disp_to_depth
    ck = torch.load(f"{R}/runs/{run}/{ckpt}", map_location="cuda"); net = DepthNet(ck["args"]["enc"]).cuda().eval(); net.load_state_dict(ck["depth"])
    items = test_items(); cache = {}
    def pred_fn(k, h, w):
        d, i, s = items[k]; cam = "image_02" if s == "l" else "image_03"
        if (d, cam) not in cache: cache[(d, cam)] = np.load(f"{R}/data/kitti_640/{d}/{cam}.npy", mmap_mode="r")
        x = torch.from_numpy(np.ascontiguousarray(cache[(d, cam)][i])).permute(2, 0, 1)[None].float().cuda() / 255
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): disp = net(x)[0].float()
        _, depth = disp_to_depth(F.interpolate(disp, (h, w), mode="bilinear", align_corners=False))
        d = depth[0, 0].cpu().numpy()
        return d if align == "median" else 1 / d                       # giao thức DA-V2: đưa disparity, căn scale+shift theo GT
    res = evaluate(pred_fn, align=align); res.update(run=run, ckpt=ckpt, align=align)
    tag = "" if align == "median" else "ssd_"
    json.dump(res, open(f"{R}/runs/{run}/eval_eigen_{tag}{ckpt.replace('.pt', '')}.json", "w"), indent=1); print(json.dumps(res, indent=1))


def ground_scale(depth, K, cam_h=1.65, iters=200, thr=0.05, seed=0):
    """Tỉ lệ mét từ độ cao camera: chiếu ngược vùng mặt đường (đáy-giữa ảnh) ra 3D bằng độ sâu (chưa có tỉ lệ),
    fit mặt phẳng bằng RANSAC, độ cao ước lượng = khoảng cách từ tâm camera tới mặt phẳng; scale = cam_h / độ cao đó."""
    h, w = depth.shape; ys, xs = np.mgrid[int(0.7 * h):h, int(0.3 * w):int(0.7 * w)]
    z = depth[ys, xs].ravel(); x = (xs.ravel() - K[0, 2]) / K[0, 0] * z; y = (ys.ravel() - K[1, 2]) / K[1, 1] * z
    P = np.stack([x, y, z], 1); rng = np.random.default_rng(seed); best, best_n = None, -1; zmed = np.median(z)
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]; n = np.cross(b - a, c - a); nn = np.linalg.norm(n)
        if nn < 1e-9: continue
        n = n / nn
        if abs(n[1]) < 0.8: continue                      # mặt đường gần nằm ngang: pháp tuyến gần trục y của camera
        d = -n @ a; inl = np.abs(P @ n + d) < thr * zmed
        if inl.sum() > best_n: best_n, best = inl.sum(), inl
    if best is None: return np.nan
    Q = P[best]; c0 = Q.mean(0); n = np.linalg.svd(Q - c0, full_matrices=False)[2][-1]   # full_matrices=False: tránh U kích thước N×N          # tinh chỉnh bằng SVD trên inlier
    return cam_h / abs(n @ c0)


def eval_run_metric(run, ckpt="last.pt", cam_h=1.65):
    """Như eval_run nhưng thay median scaling (dùng GT) bằng tỉ lệ từ độ cao camera (không dùng GT) => độ sâu mét thật."""
    import sys; sys.path.insert(0, os.path.dirname(__file__)); from md2 import DepthNet, disp_to_depth, K_NORM, W, H
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(f"{R}/runs/{run}/{ckpt}", map_location=dev); net = DepthNet(ck["args"]["enc"]).to(dev).eval(); net.load_state_dict(ck["depth"])
    K = K_NORM[:3, :3].copy(); K[0] *= W; K[1] *= H
    items = test_items(); cache = {}; scales = []
    def pred_fn(k, h, w):
        d, i, s = items[k]; cam = "image_02" if s == "l" else "image_03"
        if (d, cam) not in cache: cache[(d, cam)] = np.load(f"{R}/data/kitti_640/{d}/{cam}.npy", mmap_mode="r")
        x = torch.from_numpy(np.array(cache[(d, cam)][i])).permute(2, 0, 1)[None].float().to(dev) / 255
        with torch.no_grad(): disp = net(x)[0].float()
        _, d640 = disp_to_depth(disp); sc = ground_scale(d640[0, 0].cpu().numpy(), K, cam_h); scales.append(sc)
        _, depth = disp_to_depth(F.interpolate(disp, (h, w), mode="bilinear", align_corners=False))
        return depth[0, 0].cpu().numpy() * (sc if np.isfinite(sc) else np.nanmedian(scales))
    res = evaluate(pred_fn, align="none"); res.update(run=run, ckpt=ckpt, align=f"độ cao camera {cam_h} m (không dùng GT)",
                                                       scale_med=float(np.nanmedian(scales)), scale_nan=int(np.isnan(scales).sum()))
    json.dump(res, open(f"{R}/runs/{run}/eval_eigen_metric_{ckpt.replace('.pt', '')}.json", "w"), indent=1); print(json.dumps(res, indent=1))


def eval_dav2(size):
    from transformers import AutoModelForDepthEstimation
    net = AutoModelForDepthEstimation.from_pretrained(f"depth-anything/Depth-Anything-V2-{size}-hf", torch_dtype=torch.float32).cuda().eval()
    items = test_items(); mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda(); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
    def pred_fn(k, h, w):
        d, i, s = items[k]; cam = "image_02" if s == "l" else "image_03"
        im = cv2.cvtColor(cv2.imread(f"{RAW}/{d}/{cam}/data/{i:010d}.png"), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(cv2.resize(im, (1246, 378), interpolation=cv2.INTER_CUBIC)).permute(2, 0, 1)[None].float().cuda() / 255
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): out = net(pixel_values=(x - mean) / std).predicted_depth
        return F.interpolate(out.float()[:, None], (h, w), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    res = evaluate(pred_fn, align="scale_shift_disp"); res.update(model=f"DA-V2-{size}", align="scale+shift trên disparity theo GT (mỗi ảnh)")
    os.makedirs(f"{R}/runs/dav2_{size}", exist_ok=True); json.dump(res, open(f"{R}/runs/dav2_{size}/eval_eigen.json", "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--export_gt", action="store_true"); ap.add_argument("--run"); ap.add_argument("--ckpt", default="last.pt")
    ap.add_argument("--dav2"); ap.add_argument("--metric", action="store_true"); ap.add_argument("--align", default="median"); ap.add_argument("--root"); a = ap.parse_args()
    if a.root: R = a.root; RAW = f"{R}/data/kitti_raw"
    if a.export_gt: export_gt()
    if a.run and a.metric: eval_run_metric(a.run, a.ckpt)
    elif a.run: eval_run(a.run, a.ckpt, a.align)
    if a.dav2: eval_dav2(a.dav2)
