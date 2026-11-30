"""Cải tiến 1, bản sửa: chỉ che VẬT MÂU THUẪN thay vì mọi xe/người.

Vòng 1 (motion_r18) che mọi pixel thuộc lớp phương tiện/người => mạng không bao giờ học độ sâu của ô tô (kể cả xe đỗ)
=> AbsRel tệ đi 0.115 -> 0.138. Bản này dùng mô hình nền base_r18 đã train để xét TỪNG vật (thành phần liên thông của mask YOLO):
  (1) sai số tái dựng: trung bình min-reprojection trong vật > RES_K × phân vị 90 của nền CÓ VÂN (so với trung vị nền thì
      mặt đường/trời trơn làm mọi vật có vân trông "sai số cao": 61% vật bị gắn cờ ở lần thử đầu)  => vật chuyển động độc lập
      (ngược chiều / cắt ngang), cảnh ba ảnh không giải thích được bằng chuyển động camera;
  (2) mâu thuẫn với teacher: trung vị |log(disp_student_căn_theo_nền / disp_DA-V2)| trong vật > INC_T  => thường là vật đi
      cùng tốc độ với camera: photometric loss bằng ~0 khi đoán vật ở xa vô cực ("lỗ đen" kinh điển của Monodepth2),
      tiêu chí (1) không bắt được, nhưng teacher đơn ảnh thì không bị.
Vật thoả (1) hoặc (2) mới bị che. Lưu data/moving_640/<drive>/<cam>.npy (packbits [N,192,80]); thống kê in ra để ghi báo cáo.
"""
import argparse, json, os, sys, time
import numpy as np, cv2, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from md2 import DepthNet, PoseNet, Projector, photometric, pose_matrix, disp_to_depth, K_NORM, W, H
from precompute import needed

R = "/workspace/mat3563"; RES_K, INC_T, MIN_AREA = 1.0, 0.5, 40   # chọn từ moving_stats.py: mỗi tiêu chí gắn cờ ~12–13% số vật


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", default="base_r18"); ap.add_argument("--weights", default=""); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--splits", nargs="+", default=None); ap.add_argument("--root", default=""); a = ap.parse_args()
    global R
    if a.root: R = a.root
    import precompute as P
    if a.root: P.R = a.root
    if a.splits: P.SPLITS[:] = a.splits
    dev = "cuda"; ck = torch.load(a.weights or f"{R}/runs/{a.run}/final_weights.pt", map_location=dev)
    depth = DepthNet(ck["args"]["enc"]).to(dev).eval(); depth.load_state_dict(ck["depth"]); pose = PoseNet().to(dev).eval(); pose.load_state_dict(ck["pose"])
    K = torch.tensor(K_NORM).clone(); K[0] *= W; K[1] *= H; K = K.to(dev); invK = torch.linalg.inv(K)
    stats = {"objects": 0, "flag_res": 0, "flag_inc": 0, "flagged": 0, "dyn_px": 0, "moving_px": 0}
    for (d, cam), idx in P.needed()[a.shard::a.nshard]:
        dst = f"{R}/data/moving_640/{d}/{cam}.npy"
        if os.path.exists(dst): continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        img = np.load(f"{R}/data/kitti_640/{d}/{cam}.npy", mmap_mode="r"); dyn = np.load(f"{R}/data/masks_640/{d}/{cam}.npy", mmap_mode="r")
        tea = np.load(f"{R}/data/teacher_640/{d}/{cam}.npy", mmap_mode="r"); out = np.zeros(dyn.shape, np.uint8); idx = sorted(idx); t0 = time.time()
        for k in range(0, len(idx), a.batch):
            ch = [i for i in idx[k:k + a.batch] if 1 <= i <= len(img) - 2]
            if not ch: continue
            x = torch.from_numpy(np.stack([img[i - 1:i + 2] for i in ch])).to(dev).permute(0, 1, 4, 2, 3).float() / 255
            prev, tgt, nxt = x[:, 0], x[:, 1], x[:, 2]; B = len(ch); proj = Projector(B, H, W).to(dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                disp = depth(tgt)[0]; ap_, tp_ = pose(prev, tgt); an_, tn_ = pose(tgt, nxt)
            disp = disp.float(); _, dep = disp_to_depth(disp)
            Tp = pose_matrix(ap_.float(), tp_.float(), True); Tn = pose_matrix(an_.float(), tn_.float(), False)
            Kb, iKb = K.expand(B, -1, -1), invK.expand(B, -1, -1)
            with torch.no_grad():
                res = torch.cat([photometric(F.grid_sample(s, proj(dep, Kb, iKb, T), padding_mode="border", align_corners=True), tgt)
                                 for s, T in ((prev, Tp), (nxt, Tn))], 1).min(1).values.cpu().numpy()
            sd = disp[:, 0].cpu().numpy()
            for b, i in enumerate(ch):
                m = np.unpackbits(dyn[i], axis=-1)[:, :W].astype(bool); stats["dyn_px"] += int(m.sum())
                if not m.any(): continue
                t = tea[i].astype(np.float32); bg = (~m) & (t > 1e-3)
                A = np.stack([sd[b][bg], np.ones(bg.sum())], 1); s_, c_ = np.linalg.lstsq(A, t[bg], rcond=None)[0]   # căn student theo teacher trên nền tĩnh
                inc = np.abs(np.log(np.clip(s_ * sd[b] + c_, 1e-4, None) / np.clip(t, 1e-4, None)))
                gl = np.abs(cv2.Laplacian(cv2.cvtColor(np.array(img[i]), cv2.COLOR_RGB2GRAY), cv2.CV_32F)); tex = (gl > np.percentile(gl, 60)) & ~m
                rb = np.percentile(res[b][tex], 90) if tex.any() else np.median(res[b][~m])
                n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
                mv = np.zeros_like(m)
                for c in range(1, n):
                    if st[c, cv2.CC_STAT_AREA] < MIN_AREA: continue
                    o = lab == c; stats["objects"] += 1
                    f1 = res[b][o].mean() > RES_K * rb; f2 = np.median(inc[o]) > INC_T
                    stats["flag_res"] += int(f1); stats["flag_inc"] += int(f2)
                    if f1 or f2: mv |= o; stats["flagged"] += 1
                stats["moving_px"] += int(mv.sum()); out[i] = np.packbits(mv, axis=-1)
        np.save(dst + ".tmp.npy", out); os.replace(dst + ".tmp.npy", dst)
        print(time.strftime("%T"), d, cam, len(idx), f"{len(idx) / (time.time() - t0):.0f} img/s", json.dumps(stats), flush=True)
    os.makedirs(f"{R}/logs", exist_ok=True); json.dump(stats, open(f"{R}/logs/moving_stats_{a.shard}.json", "w")); print("DONE shard", a.shard, json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
