"""Tiền xử lý KITTI raw cho huấn luyện tự giám sát.

Với mỗi drive đã giải nén: resize toàn bộ ảnh image_02 / image_03 về 640x192 (INTER_AREA) và lưu thành một
mảng uint8 [N, 192, 640, 3] (RGB) dạng .npy, để DataLoader đọc bằng memmap thay vì giải mã PNG mỗi bước
(đo ngày 25/10: nạp PIL chỉ ~10 ảnh/s/nhân, là nút cổ chai).

Chạy lặp: drive nào có file logs/done/<drive>_sync.zip.done mà chưa có .npy thì xử lý.
    python prep_kitti.py --watch      # chạy đến khi đủ mọi drive trong splits/needed_drives.txt
"""
import argparse, os, sys, time, glob
from concurrent.futures import ProcessPoolExecutor
import numpy as np, cv2

R = "/workspace/mat3563"
RAW, OUT = f"{R}/data/kitti_raw", f"{R}/data/kitti_640"
W, H = 640, 192


def load_resize(p):
    im = cv2.imread(p, cv2.IMREAD_COLOR)
    return cv2.cvtColor(cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def prep_drive(drive):  # drive = "2011_09_26/2011_09_26_drive_0001_sync"
    out_dir = f"{OUT}/{drive}"; os.makedirs(out_dir, exist_ok=True)
    for cam in ("image_02", "image_03"):
        dst = f"{out_dir}/{cam}.npy"
        if os.path.exists(dst): continue
        files = sorted(glob.glob(f"{RAW}/{drive}/{cam}/data/*.png"))
        idx = [int(os.path.basename(f)[:-4]) for f in files]
        assert idx == list(range(len(idx))), f"frame không liên tục: {drive}/{cam}"
        arr = np.lib.format.open_memmap(dst + ".tmp.npy", mode="w+", dtype=np.uint8, shape=(len(files), H, W, 3))
        for i, f in enumerate(files): arr[i] = load_resize(f)
        arr.flush(); del arr
        os.replace(dst + ".tmp.npy", dst)
    return drive


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--watch", action="store_true"); ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    cv2.setNumThreads(1)
    need = [l.strip() for l in open(f"{R}/splits/needed_drives.txt") if l.strip()]
    done = set()
    with ProcessPoolExecutor(a.workers) as ex:
        while True:
            ready = [d for d in need if d not in done
                     and os.path.exists(f"{R}/logs/done/{os.path.basename(d)}.zip.done")
                     and os.path.exists(f"{R}/logs/done/{d.split('/')[0]}_calib.zip.done")]
            for d in ex.map(prep_drive, ready):
                done.add(d); print(time.strftime("%T"), "prep ok", d, f"({len(done)}/{len(need)})", flush=True)
            if len(done) == len(need) or not a.watch: break
            time.sleep(30)
    print("PREP DONE", len(done), "/", len(need), flush=True)


if __name__ == "__main__":
    main()
