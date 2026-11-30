"""Biến video tự quay (Hà Nội) thành dữ liệu cùng định dạng KITTI đã xử lý, để md2.py fine-tune được ngay.

    python code/prep_video.py --videos /đường/dẫn/*.mp4 --root <gốc dự án> --name hanoi --fps 10

Mỗi video -> data/kitti_640/hanoi/<tên video>/image_02.npy (uint8 [N,192,640,3]) và splits/hanoi/{train,val}_files.txt.
- Lấy mẫu về --fps khung/giây (video 30 fps thì camera dịch quá ít giữa 2 khung liền nhau ⇒ tín hiệu yếu).
- Cắt về tỉ lệ 10:3 như KITTI (giữ dải giữa-dưới), resize 640×192.
- **Lọc đoạn đứng yên** (đề tài: "lọc đoạn đứng yên"): bỏ khung mà sai khác trung bình với khung trước/sau quá nhỏ —
  camera đứng yên vi phạm giả định của học tự giám sát (không có thị sai ⇒ không học được độ sâu).
- Chia train/val theo VIDEO (không theo khung) để val không lẫn cảnh của train.
Intrinsics: điện thoại không có calib ⇒ ước lượng từ góc nhìn ngang (--hfov, độ; camera chính điện thoại ~65–75°):
    fx_norm = 0.5 / tan(hfov/2);  fy_norm = fx_norm * 640/192   (in ra để truyền cho md2.py --fx_norm/--fy_norm)
"""
import argparse, glob, math, os, random
import cv2, numpy as np

W, H = 640, 192


def crop(f):
    h, w = f.shape[:2]; th = int(round(w * H / W))
    if th >= h: return f
    y0 = int((h - th) * 0.6); return f[y0:y0 + th]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--videos", nargs="+", required=True); ap.add_argument("--root", required=True)
    ap.add_argument("--name", default="hanoi"); ap.add_argument("--fps", type=float, default=10); ap.add_argument("--static_thr", type=float, default=2.0)
    ap.add_argument("--val_frac", type=float, default=0.15); ap.add_argument("--hfov", type=float, default=70.0); a = ap.parse_args()
    vids = sorted(v for p in a.videos for v in glob.glob(p)); random.Random(0).shuffle(vids)
    n_val = max(1, int(round(len(vids) * a.val_frac))) if len(vids) > 1 else 0
    os.makedirs(f"{a.root}/splits/{a.name}", exist_ok=True); lines = {"train": [], "val": []}
    for k, v in enumerate(vids):
        cap = cv2.VideoCapture(v); src_fps = cap.get(cv2.CAP_PROP_FPS) or 30; step = max(1, int(round(src_fps / a.fps)))
        frames, i = [], 0
        while True:
            ok, f = cap.read()
            if not ok: break
            if i % step == 0: frames.append(cv2.cvtColor(cv2.resize(crop(f), (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
            i += 1
        cap.release()
        if len(frames) < 3: continue
        arr = np.stack(frames); name = os.path.splitext(os.path.basename(v))[0].replace(" ", "_")
        d = f"{a.name}/{name}"; os.makedirs(f"{a.root}/data/kitti_640/{d}", exist_ok=True); np.save(f"{a.root}/data/kitti_640/{d}/image_02.npy", arr)
        g = arr.astype(np.float32).mean(-1); diff = np.abs(g[1:] - g[:-1]).mean((1, 2))      # sai khác giữa khung liên tiếp
        keep = [j for j in range(1, len(arr) - 1) if min(diff[j - 1], diff[j]) > a.static_thr]
        split = "val" if k < n_val else "train"; lines[split] += [f"{d} {j} l\n" for j in keep]
        print(f"{v}: {len(arr)} khung ({src_fps:.0f}→{src_fps / step:.1f} fps), giữ {len(keep)} sau khi lọc đứng yên -> {split}")
    for s in lines: open(f"{a.root}/splits/{a.name}/{s}_files.txt", "w").writelines(lines[s])
    fx = 0.5 / math.tan(math.radians(a.hfov) / 2); fy = fx * W / H
    print(f"train {len(lines['train'])} / val {len(lines['val'])} mẫu.  Intrinsics ước lượng: --fx_norm {fx:.3f} --fy_norm {fy:.3f}")


if __name__ == "__main__":
    main()
