"""Demo: video -> bản đồ độ sâu + khoảng cách (mét) tới từng phương tiện/người.
    .venv/bin/python code/demo_video.py --video hanoi.mp4 --weights runs/full_r18/final_weights.pt --cam_h 1.2 --out demo.mp4
Tỉ lệ mét lấy từ độ cao camera so với mặt đường (--cam_h, mét; KITTI = 1.65; điện thoại gắn xe máy ~1.0–1.3),
làm mượt theo thời gian bằng EMA. Khoảng cách mỗi đối tượng = trung vị độ sâu trong mask YOLO-seg (nửa dưới của mask).
Video đầu vào nên có tỉ lệ ngang ~3.3:1 như KITTI; video 16:9 sẽ bị cắt bớt trên/dưới (giữ dải giữa-dưới) trước khi resize.
"""
import argparse, os, sys
import cv2, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from md2 import DepthNet, disp_to_depth, K_NORM, W, H
from eval_kitti import ground_scale

DYN = {0: "nguoi", 1: "xe dap", 2: "o to", 3: "xe may", 5: "bus", 7: "xe tai"}


def crop_to_kitti_aspect(f):
    h, w = f.shape[:2]; th = int(round(w * H / W))
    if th >= h: return f
    y0 = int((h - th) * 0.6)                 # lệch xuống dưới: giữ mặt đường, bỏ bớt trời
    return f[y0:y0 + th]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--video", required=True); ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default="demo.mp4"); ap.add_argument("--cam_h", type=float, default=1.65); ap.add_argument("--max_frames", type=int, default=0)
    ap.add_argument("--no_det", action="store_true"); a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.weights, map_location=dev); net = DepthNet(ck["args"]["enc"]).to(dev).eval(); net.load_state_dict(ck["depth"])
    yolo = None
    if not a.no_det:
        from ultralytics import YOLO; yolo = YOLO("yolo11m-seg.pt")
    K = K_NORM[:3, :3].copy(); K[0] *= W; K[1] *= H
    cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS) or 30; vw = None; scale = None; n = 0
    while True:
        ok, f = cap.read()
        if not ok or (a.max_frames and n >= a.max_frames): break
        f = cv2.resize(crop_to_kitti_aspect(f), (W, H), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].float().to(dev) / 255
        with torch.no_grad(): disp = net(x)[0].float()
        _, dep = disp_to_depth(disp); dep = dep[0, 0].cpu().numpy()
        s = ground_scale(dep, K, a.cam_h)
        if np.isfinite(s): scale = s if scale is None else 0.9 * scale + 0.1 * s
        dm = dep * (scale or 1.0)
        vis = cv2.applyColorMap(np.clip(255 * (1 / dm - 1 / 80) / (1 / 2 - 1 / 80), 0, 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
        out = f.copy()
        if yolo is not None:
            r = yolo.predict(f, imgsz=640, conf=0.35, classes=list(DYN), retina_masks=True, verbose=False)[0]
            if r.masks is not None:
                for m, b, c in zip(r.masks.data.cpu().numpy() > 0.5, r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
                    if m.shape != dm.shape: m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
                    ys = np.where(m.any(1))[0]
                    if len(ys) == 0: continue
                    lower = m.copy(); lower[: ys[len(ys) // 2]] = False
                    dist = float(np.median(dm[lower])) if lower.any() else float(np.median(dm[m]))
                    x1, y1, x2, y2 = b.astype(int); cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 1)
                    cv2.putText(out, f"{DYN[c]} {dist:.1f}m" if scale else f"{DYN[c]}", (x1, max(9, y1 - 2)), 0, 0.35, (0, 255, 0), 1)
        frame = np.concatenate([out, vis], 0)
        cv2.putText(frame, f"scale {scale:.2f}" if scale else "scale ?", (4, 2 * H - 6), 0, 0.4, (255, 255, 255), 1)
        if vw is None: vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame.shape[1], frame.shape[0]))
        vw.write(frame); n += 1
    cap.release(); vw and vw.release(); print("đã ghi", a.out, n, "khung")


if __name__ == "__main__":
    main()
