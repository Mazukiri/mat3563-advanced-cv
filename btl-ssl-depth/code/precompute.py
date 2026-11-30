"""Tính trước cho các khung đích của eigen_zhou (train + val):
  --teacher : disparity tương đối của Depth Anything V2-Large (ảnh gốc resize 1246×378, bội 14) -> 640×192 float16
              lưu data/teacher_640/<drive>/<cam>.npy, shape [N,192,640] (khung không cần thì = 0).
  --masks   : mask phương tiện/người (YOLO11m-seg, COCO person/bicycle/car/motorcycle/bus/truck) trên ảnh 640×192,
              lưu data/masks_640/<drive>/<cam>.npy, packbits theo trục ngang -> [N,192,80] uint8. Chạy CPU vì
              torchvision trong image ROCm này không có NMS cho GPU.
Chia việc: --shard k --nshard n (theo danh sách (drive,cam)). Ghi file .tmp rồi đổi tên => chạy lại an toàn.
"""
import argparse, os, glob, time
from collections import defaultdict
import numpy as np, cv2

R = "/workspace/mat3563"; RAW = f"{R}/data/kitti_raw"
DYN = [0, 1, 2, 3, 5, 7]


SPLITS = ["eigen_zhou/train_files.txt", "eigen_zhou/val_files.txt"]


def needed():
    need = defaultdict(set)
    for f in SPLITS:
        for l in open(f"{R}/splits/{f}"):
            d, i, s = l.split(); need[(d, "image_02" if s == "l" else "image_03")].add(int(i))
    return sorted(need.items())


def run_teacher(jobs):
    import torch, torch.nn.functional as F
    from transformers import AutoModelForDepthEstimation
    net = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Large-hf").cuda().eval()
    # bf16 khi GPU hỗ trợ thật (MI250, Ampere+); ngược lại (vd. GTX 1650) chạy fp32: DINOv2 trong DA-V2 TRÀN SỐ ở fp16 => toàn NaN (đã gặp)
    dt = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float32
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda(); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
    for (d, cam), idx in jobs:
        dst = f"{R}/data/teacher_640/{d}/{cam}.npy"
        if os.path.exists(dst): continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        n = len(np.load(f"{R}/data/kitti_640/{d}/{cam}.npy", mmap_mode="r")); out = np.zeros((n, 192, 640), np.float16)
        idx = sorted(idx); t0 = time.time()
        tb = int(os.environ.get("TEACHER_BATCH", 8))            # GPU 4 GB: đặt TEACHER_BATCH=1
        for k in range(0, len(idx), tb):
            chunk = idx[k:k + tb]
            def src(i):
                p = f"{RAW}/{d}/{cam}/data/{i:010d}.png"
                return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) if os.path.exists(p) else np.array(np.load(f"{R}/data/kitti_640/{d}/{cam}.npy", mmap_mode="r")[i])
            ims = [cv2.resize(src(i), (1246, 378), interpolation=cv2.INTER_CUBIC) for i in chunk]
            x = torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2).float().cuda() / 255
            with torch.no_grad(), torch.autocast("cuda", dtype=dt, enabled=dt != torch.float32):
                y = net(pixel_values=(x - mean) / std).predicted_depth.float()
            if not torch.isfinite(y).all(): raise RuntimeError(f"teacher ra NaN/inf ở {d} {cam} {chunk}")
            y = F.interpolate(y[:, None], (192, 640), mode="area")[:, 0]
            y = y / y.flatten(1).amax(1).clamp_min(1e-6)[:, None, None]       # chuẩn hoá về [0,1] mỗi ảnh (loss SSI không phụ thuộc tỉ lệ)
            out[chunk] = y.cpu().numpy().astype(np.float16)
        np.save(dst + ".tmp.npy", out); os.replace(dst + ".tmp.npy", dst)
        print(time.strftime("%T"), "teacher", d, cam, len(idx), f"{len(idx) / (time.time() - t0):.1f} img/s", flush=True)


def run_masks(jobs):
    import torch; torch.set_num_threads(4)
    from ultralytics import YOLO
    model = YOLO(f"{R}/weights/yolo11m-seg.pt" if os.path.exists(f"{R}/weights/yolo11m-seg.pt") else "yolo11m-seg.pt")
    for (d, cam), idx in jobs:
        dst = f"{R}/data/masks_640/{d}/{cam}.npy"
        if os.path.exists(dst): continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        arr = np.load(f"{R}/data/kitti_640/{d}/{cam}.npy", mmap_mode="r"); out = np.zeros((len(arr), 192, 80), np.uint8); t0 = time.time()
        for i in sorted(idx):
            r = model.predict(cv2.cvtColor(np.ascontiguousarray(arr[i]), cv2.COLOR_RGB2BGR), imgsz=640, conf=0.3, classes=DYN,
                              retina_masks=True, device=os.environ.get("YOLO_DEVICE", "cpu"), verbose=False)[0]
            m = np.zeros((192, 640), bool)
            if r.masks is not None:
                mm = r.masks.data.cpu().numpy() > 0.5
                if mm.shape[-2:] != (192, 640): mm = np.stack([cv2.resize(x.astype(np.uint8), (640, 192), interpolation=cv2.INTER_NEAREST) > 0 for x in mm])
                m = mm.any(0)
            out[i] = np.packbits(m, axis=-1)
        np.save(dst + ".tmp.npy", out); os.replace(dst + ".tmp.npy", dst)
        print(time.strftime("%T"), "masks", d, cam, len(idx), f"{len(idx) / (time.time() - t0):.1f} img/s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--teacher", action="store_true"); ap.add_argument("--masks", action="store_true")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--splits", nargs="+", default=SPLITS); ap.add_argument("--root", default=""); ap.add_argument("--yolo", default="")
    a = ap.parse_args(); SPLITS[:] = a.splits
    if a.root: R = a.root; RAW = f"{R}/data/kitti_raw"
    jobs = needed()[a.shard::a.nshard]
    if a.teacher: run_teacher(jobs)
    if a.masks: run_masks(jobs)
    print("DONE shard", a.shard, flush=True)
