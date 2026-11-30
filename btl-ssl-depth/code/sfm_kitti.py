"""Phương pháp (c): tái tạo đa ảnh cổ điển (SfM, COLMAP qua pycolmap) trên các drive của Eigen test, đánh giá độ sâu
của các điểm 3D thưa với LiDAR; mô hình học sâu được chấm TRÊN CÙNG các pixel đó để so sòng phẳng.
- Intrinsics cố định từ calib (P_rect_02), camera PINHOLE, ghép cặp tuần tự (overlap 10), SIFT trên CPU.
- Chỉ SfM thưa: dense MVS (PatchMatch) của COLMAP cần CUDA, MI250 là ROCm => không chạy được.
- SfM không có tỉ lệ tuyệt đối => mọi phương pháp đều median-scaling theo từng ảnh trên tập điểm chung.
    python sfm_kitti.py --drives 4 --models base_r18 full2_r18
"""
import argparse, collections, json, os, shutil, sys, time
import numpy as np, torch, torch.nn.functional as F, pycolmap
sys.path.insert(0, os.path.dirname(__file__))
import eval_kitti as E

R = E.R; RAW = E.RAW; OUT = f"{R}/sfm"


def cam_from_world(img):
    c = img.cam_from_world; return c() if callable(c) else c


def run_sfm(drive, frames, K):
    ws = f"{OUT}/{os.path.basename(drive)}"; shutil.rmtree(ws, ignore_errors=True); os.makedirs(ws)
    db = f"{ws}/db.db"; imdir = f"{RAW}/{drive}/image_02/data"; names = [f"{i:010d}.png" for i in frames]
    ro = pycolmap.ImageReaderOptions(); ro.camera_model = "PINHOLE"; ro.camera_params = ",".join(f"{v:.6f}" for v in K)
    t0 = time.time()
    pycolmap.extract_features(db, imdir, image_names=names, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=ro, device=pycolmap.Device.cpu)
    mo = pycolmap.SequentialPairingOptions(); mo.overlap = 10
    pycolmap.match_sequential(db, pairing_options=mo, device=pycolmap.Device.cpu)
    op = pycolmap.IncrementalPipelineOptions()
    for k in ("ba_refine_focal_length", "ba_refine_principal_point", "ba_refine_extra_params"):
        if hasattr(op, k): setattr(op, k, False)
    recs = pycolmap.incremental_mapping(db, imdir, ws, options=op)
    rec = max(recs.values(), key=lambda r: r.num_reg_images()) if recs else None
    return rec, time.time() - t0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--drives", type=int, default=4); ap.add_argument("--models", nargs="+", default=["base_r18"])
    ap.add_argument("--max_frames", type=int, default=250); a = ap.parse_args()
    items = E.test_items(); gts = E.load_gt(); by_drive = collections.defaultdict(list)
    for k, (d, i, s) in enumerate(items):
        if s == "l": by_drive[d].append((i, k))
    drives = sorted(by_drive, key=lambda d: -len(by_drive[d]))[:a.drives]
    from md2 import DepthNet, disp_to_depth
    nets = {}
    for m in a.models:
        ck = torch.load(f"{R}/runs/{m}/final_weights.pt", map_location="cuda"); n = DepthNet(ck["args"]["enc"]).cuda().eval(); n.load_state_dict(ck["depth"]); nets[m] = n
    per = {m: [] for m in ["SfM"] + a.models}; info = []
    for d in drives:
        c2c = E.read_calib(f"{RAW}/{d.split('/')[0]}/calib_cam_to_cam.txt"); P = c2c["P_rect_02"].reshape(3, 4); K = [P[0, 0], P[1, 1], P[0, 2], P[1, 2]]
        tests = sorted(by_drive[d]); lo, hi = max(0, tests[0][0] - 5), tests[-1][0] + 5
        stride = max(1, int(np.ceil((hi - lo + 1) / a.max_frames))); frames = sorted(set(range(lo, hi + 1, stride)) | {i for i, _ in tests})
        rec, sec = run_sfm(d, frames, K)
        reg = {img.name: img for img in rec.images.values()} if rec else {}
        info.append(dict(drive=d, frames=len(frames), registered=len(reg), points=rec.num_points3D() if rec else 0, sec=round(sec), test_frames=len(tests)))
        print(json.dumps(info[-1]), flush=True)
        for i, k in tests:
            img = reg.get(f"{i:010d}.png")
            if img is None: continue
            gt = gts[k]; h, w = gt.shape; T = cam_from_world(img)
            uv, z = [], []
            for p2 in img.points2D:
                if not p2.has_point3D(): continue
                X = T * rec.points3D[p2.point3D_id].xyz
                if X[2] <= 0: continue
                uv.append(p2.xy); z.append(X[2])
            if len(z) < 20: continue
            uv = np.array(uv); z = np.array(z); x = np.round(uv[:, 0]).astype(int); y = np.round(uv[:, 1]).astype(int)
            g = np.zeros(len(z))
            for dy in (0, -1, 1):                                   # LiDAR thưa: lấy điểm LiDAR trong lân cận 3×3
                for dx in (0, -1, 1):
                    yy, xx = np.clip(y + dy, 0, h - 1), np.clip(x + dx, 0, w - 1); v = gt[yy, xx]; g = np.where((g == 0) & (v > 0), v, g)
            ok = (g > 1e-3) & (g < 80) & (y >= int(0.40810811 * h)) & (y < int(0.99189189 * h)) & (x >= int(0.03594771 * w)) & (x < int(0.96405229 * w))
            if ok.sum() < 10: continue
            preds = {"SfM": z[ok]}
            rgb = np.load(f"{R}/data/kitti_640/{d}/image_02.npy", mmap_mode="r")[i]
            xt = torch.from_numpy(np.array(rgb)).permute(2, 0, 1)[None].float().cuda() / 255
            for m, net in nets.items():
                with torch.no_grad(): disp = net(xt)[0].float()
                _, dep = disp_to_depth(F.interpolate(disp, (h, w), mode="bilinear", align_corners=False)); dep = dep[0, 0].cpu().numpy()
                preds[m] = dep[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)][ok]
            for m, p in preds.items():
                p = p * np.median(g[ok]) / np.median(p); per[m].append(E.metrics(g[ok], np.clip(p, E.MIN_D, E.MAX_D)) | {"n": int(ok.sum())})
    res = {"drives": info, "note": "SfM thưa (pycolmap, SIFT CPU, intrinsics cố định); median scaling theo ảnh trên tập điểm SfM khớp được với LiDAR (lân cận 3×3)"}
    for m, rows in per.items():
        if rows: res[m] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]} | {"images": len(rows)}
    json.dump(res, open(f"{OUT}/sfm_eval.json", "w"), indent=1); print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
