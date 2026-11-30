"""Monodepth2 tự cài đặt (Godard et al., ICCV 2019) + các cải tiến của đề tài MAT3563.

Thành phần:
  - DepthNet: encoder (ResNet18/50 hoặc MobileNetV3-L, pretrained ImageNet) + decoder U-Net kiểu Monodepth2, disp sigmoid ở 4 scale.
  - PoseNet: ResNet18 nhận 2 ảnh ghép kênh (6 kênh), trả axis-angle + translation (×0.01).
  - Loss: photometric 0.85·SSIM + 0.15·L1, lấy min qua các ảnh nguồn (per-pixel minimum reprojection),
    auto-mask (so với reprojection không warp), smoothness có trọng số theo cạnh (1e-3 / 2^scale).
  - Cải tiến (bật bằng cờ):
      --motion_mask  : bỏ các pixel thuộc phương tiện/người (YOLO-seg) khỏi photometric loss.
      --distill W    : thêm loss scale-shift-invariant giữa disp của học sinh và disp tương đối của Depth Anything V2 (teacher).
  - Ablation: --no_automask, --avg_reproj.
Huấn luyện bf16 autocast, Adam 1e-4, 20 epoch, giảm lr ×0.1 ở epoch 15, batch 12, 640×192 (giống bài báo).
"""
import argparse, json, math, os, random, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision

R = "/workspace/mat3563"
W, H = 640, 192
MIN_DEPTH, MAX_DEPTH = 0.1, 100.0
K_NORM = np.array([[0.58, 0, 0.5, 0], [0, 1.92, 0.5, 0], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)  # intrinsics KITTI chuẩn hoá (Monodepth2)
DYN_CLASSES = [0, 1, 2, 3, 5, 7]  # COCO: person, bicycle, car, motorcycle, bus, truck


# ---------------------------------------------------------------- dữ liệu
class KITTITriplets(torch.utils.data.Dataset):
    """Trả (I[-1], I[0], I[+1]) uint8 [3,H,W] cùng camera, + mask động & disp teacher của frame giữa (nếu dùng)."""
    def __init__(self, split_file, use_mask=False, use_teacher=False, mask_dir="masks_640"):
        self.items = []
        for l in open(split_file):
            d, i, s = l.split(); self.items.append((d, int(i), "image_02" if s == "l" else "image_03"))
        self.use_mask, self.use_teacher, self.cache, self.mask_dir = use_mask, use_teacher, {}, mask_dir

    def _arr(self, d, cam, kind):
        k = (d, cam, kind)
        if k not in self.cache:
            p = {"img": f"{R}/data/kitti_640/{d}/{cam}.npy", "mask": f"{R}/data/{self.mask_dir}/{d}/{cam}.npy",
                 "teacher": f"{R}/data/teacher_640/{d}/{cam}.npy"}[kind]
            self.cache[k] = np.load(p, mmap_mode="r")
        return self.cache[k]

    def __len__(self): return len(self.items)

    def __getitem__(self, n):
        d, i, cam = self.items[n]; a = self._arr(d, cam, "img")
        i = min(max(i, 1), len(a) - 2)                      # split chuẩn đã tránh biên; giữ an toàn
        out = {"imgs": torch.from_numpy(np.ascontiguousarray(a[i - 1:i + 2])).permute(0, 3, 1, 2)}  # [3,3,H,W]
        if self.use_mask:
            m = self._arr(d, cam, "mask"); out["dyn"] = torch.from_numpy(np.unpackbits(m[i], axis=-1)[:, :W].astype(np.bool_))
        if self.use_teacher:
            t = self._arr(d, cam, "teacher"); out["teacher"] = torch.from_numpy(t[i].astype(np.float32))
        return out


def gpu_color_aug(x, p=0.5):
    """x: [B,F,3,H,W] trong [0,1]. Như Monodepth2: với xác suất p, jitter brightness/contrast/saturation (±0.2) và hue (±0.1);
    MỘT bộ tham số cho cả F khung của cùng mẫu (để photometric loss không bị lệch màu giữa các khung)."""
    B = x.shape[0]; dev = x.device
    r = lambda lo, hi: torch.empty(B, 1, 1, 1, 1, device=dev).uniform_(lo, hi)
    on = (torch.rand(B, 1, 1, 1, 1, device=dev) < p).float()
    y = x * r(0.8, 1.2)
    m = y.mean(dim=(2, 3, 4), keepdim=True); y = (y - m) * r(0.8, 1.2) + m
    g = 0.299 * y[:, :, 0:1] + 0.587 * y[:, :, 1:2] + 0.114 * y[:, :, 2:3]; y = (y - g) * r(0.8, 1.2) + g
    th = r(-0.1, 0.1) * 2 * math.pi
    T = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], device=dev)
    yiq = torch.einsum("ij,bfjhw->bfihw", T, y); c, s = torch.cos(th), torch.sin(th)
    i2 = yiq[:, :, 1:2] * c - yiq[:, :, 2:3] * s; q2 = yiq[:, :, 1:2] * s + yiq[:, :, 2:3] * c
    y = torch.einsum("ij,bfjhw->bfihw", torch.linalg.inv(T), torch.cat([yiq[:, :, :1], i2, q2], 2)).clamp(0, 1)
    return on * y + (1 - on) * x


# ---------------------------------------------------------------- mô hình
class Encoder(nn.Module):
    """Trả 5 mức đặc trưng stride 2,4,8,16,32."""
    def __init__(self, name="resnet18", in_ch=3):
        super().__init__(); self.name = name
        if name.startswith("resnet"):
            fn = {"resnet18": torchvision.models.resnet18, "resnet50": torchvision.models.resnet50}[name]
            m = fn(weights="IMAGENET1K_V1")
            if in_ch != 3:  # PoseNet: nhân bản trọng số conv1 rồi chia đều (giống Monodepth2)
                w = m.conv1.weight.data; m.conv1 = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
                m.conv1.weight.data = torch.cat([w] * (in_ch // 3), 1) / (in_ch // 3)
            self.m = m
            self.ch = [64, 64, 128, 256, 512] if name == "resnet18" else [64, 256, 512, 1024, 2048]
        else:  # mobilenet_v3_large: gom output cuối cùng tại mỗi stride
            feats = torchvision.models.mobilenet_v3_large(weights="IMAGENET1K_V2").features
            self.feats = feats; self.taps, self.ch = [], []
            x = torch.zeros(1, 3, 64, 64); prev = 64
            for k, layer in enumerate(feats):
                x = layer(x)
                if x.shape[-1] < prev: self.taps.append(k); self.ch.append(x.shape[1]); prev = x.shape[-1]
                else:
                    if self.taps: self.taps[-1] = k; self.ch[-1] = x.shape[1]
            assert len(self.taps) == 5, self.taps

    def forward(self, x):
        x = (x - 0.45) / 0.225
        if self.name.startswith("resnet"):
            m = self.m; f = [m.relu(m.bn1(m.conv1(x)))]
            f.append(m.layer1(m.maxpool(f[-1]))); f.append(m.layer2(f[-1])); f.append(m.layer3(f[-1])); f.append(m.layer4(f[-1]))
            return f
        out = []
        for k, layer in enumerate(self.feats):
            x = layer(x)
            if k in self.taps: out.append(x)
        return out


class ConvBlock(nn.Sequential):
    def __init__(self, i, o): super().__init__(nn.ReflectionPad2d(1), nn.Conv2d(i, o, 3), nn.ELU(inplace=True))


class DepthDecoder(nn.Module):
    def __init__(self, enc_ch, scales=(0, 1, 2, 3)):
        super().__init__(); dec = [16, 32, 64, 128, 256]; self.scales = scales
        self.up0 = nn.ModuleList(); self.up1 = nn.ModuleList(); self.disp = nn.ModuleDict()
        for i in range(4, -1, -1):
            cin = enc_ch[-1] if i == 4 else dec[i + 1]
            self.up0.append(ConvBlock(cin, dec[i]))
            self.up1.append(ConvBlock(dec[i] + (enc_ch[i - 1] if i > 0 else 0), dec[i]))
        for s in scales: self.disp[str(s)] = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(dec[s], 1, 3))

    def forward(self, f):
        out, x = {}, f[-1]
        for n, i in enumerate(range(4, -1, -1)):
            x = F.interpolate(self.up0[n](x), scale_factor=2, mode="nearest")
            if i > 0: x = torch.cat([x, f[i - 1]], 1)
            x = self.up1[n](x)
            if i in self.scales: out[i] = torch.sigmoid(self.disp[str(i)](x))
        return out


class DepthNet(nn.Module):
    def __init__(self, enc="resnet18"):
        super().__init__(); self.enc = Encoder(enc); self.dec = DepthDecoder(self.enc.ch)
    def forward(self, x): return self.dec(self.enc(x))


class PoseNet(nn.Module):
    def __init__(self):
        super().__init__(); self.enc = Encoder("resnet18", in_ch=6)
        self.dec = nn.Sequential(nn.Conv2d(512, 256, 1), nn.ReLU(True), nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(True),
                                 nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(True), nn.Conv2d(256, 6, 1))
    def forward(self, a, b):
        out = 0.01 * self.dec(self.enc(torch.cat([a, b], 1))[-1]).mean((2, 3))
        return out[:, :3], out[:, 3:]


# ---------------------------------------------------------------- hình học
def disp_to_depth(disp):
    lo, hi = 1 / MAX_DEPTH, 1 / MIN_DEPTH; sd = lo + (hi - lo) * disp
    return sd, 1 / sd


def rot_from_axisangle(v):
    ang = v.norm(dim=1, keepdim=True).clamp_min(1e-7); ax = v / ang
    c, s = torch.cos(ang), torch.sin(ang); C = 1 - c
    x, y, z = ax[:, 0:1], ax[:, 1:2], ax[:, 2:3]
    R = torch.stack([torch.cat([x * x * C + c, x * y * C - z * s, z * x * C + y * s], 1),
                     torch.cat([x * y * C + z * s, y * y * C + c, y * z * C - x * s], 1),
                     torch.cat([z * x * C - y * s, y * z * C + x * s, z * z * C + c], 1)], 1)
    M = torch.eye(4, device=v.device).repeat(v.shape[0], 1, 1); M[:, :3, :3] = R
    return M


def pose_matrix(axisangle, t, invert=False):
    Rm = rot_from_axisangle(axisangle); T = torch.eye(4, device=t.device).repeat(t.shape[0], 1, 1)
    if invert: Rm = Rm.transpose(1, 2); t = -t
    T[:, :3, 3] = t
    return Rm @ T if invert else T @ Rm


class Projector(nn.Module):
    def __init__(self, B, h, w):
        super().__init__()
        ys, xs = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
        pix = torch.stack([xs.flatten(), ys.flatten(), torch.ones(h * w)], 0)
        self.register_buffer("pix", pix.unsqueeze(0)); self.h, self.w = h, w

    def forward(self, depth, K, invK, T):
        B = depth.shape[0]
        cam = (invK[:, :3, :3] @ self.pix.expand(B, -1, -1)) * depth.view(B, 1, -1)
        cam = torch.cat([cam, torch.ones(B, 1, cam.shape[-1], device=cam.device)], 1)
        p = (K @ T)[:, :3] @ cam
        xy = p[:, :2] / (p[:, 2:3] + 1e-7)
        x = xy[:, 0] / (self.w - 1) * 2 - 1; y = xy[:, 1] / (self.h - 1) * 2 - 1
        return torch.stack([x, y], -1).view(B, self.h, self.w, 2)


def ssim(x, y):
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    x, y = F.pad(x, (1, 1, 1, 1), mode="reflect"), F.pad(y, (1, 1, 1, 1), mode="reflect")
    mx, my = F.avg_pool2d(x, 3, 1), F.avg_pool2d(y, 3, 1)
    sx = F.avg_pool2d(x * x, 3, 1) - mx ** 2; sy = F.avg_pool2d(y * y, 3, 1) - my ** 2; sxy = F.avg_pool2d(x * y, 3, 1) - mx * my
    n = (2 * mx * my + C1) * (2 * sxy + C2); d = (mx ** 2 + my ** 2 + C1) * (sx + sy + C2)
    return ((1 - n / d) / 2).clamp(0, 1)


def photometric(pred, tgt):
    return 0.85 * ssim(pred, tgt).mean(1, keepdim=True) + 0.15 * (pred - tgt).abs().mean(1, keepdim=True)


def smooth_loss(disp, img):
    gx = (disp[..., :-1] - disp[..., 1:]).abs(); gy = (disp[..., :-1, :] - disp[..., 1:, :]).abs()
    ix = (img[..., :-1] - img[..., 1:]).abs().mean(1, keepdim=True); iy = (img[..., :-1, :] - img[..., 1:, :]).abs().mean(1, keepdim=True)
    return (gx * torch.exp(-ix)).mean() + (gy * torch.exp(-iy)).mean()


def ssi_loss(pred, target, mask=None):
    """Scale-shift-invariant L1 (MiDaS): chuẩn hoá mỗi ảnh bằng median và độ lệch tuyệt đối trung bình."""
    def norm(x):
        x = x.flatten(1); med = x.median(1, keepdim=True).values; s = (x - med).abs().mean(1, keepdim=True).clamp_min(1e-6)
        return (x - med) / s
    return (norm(pred) - norm(target)).abs().mean()


# ---------------------------------------------------------------- huấn luyện
def train(a):
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda"); out = f"{R}/runs/{a.name}"; os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(f"{out}/args.json", "w"), indent=1)
    ds = KITTITriplets(f"{R}/splits/{a.split}", a.motion_mask, a.distill > 0, a.mask_dir)
    dl = torch.utils.data.DataLoader(ds, a.batch, shuffle=True, num_workers=a.workers, pin_memory=True, drop_last=True,
                                     persistent_workers=True, prefetch_factor=4)
    depth, pose = DepthNet(a.enc).to(dev), PoseNet().to(dev)
    opt = torch.optim.Adam(list(depth.parameters()) + list(pose.parameters()), a.lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, a.step, 0.1)
    K = torch.tensor(K_NORM).clone()
    if a.fx_norm: K[0, 0], K[1, 1] = a.fx_norm, a.fy_norm      # camera khác KITTI (vd. điện thoại: xem prep_video.py)
    K[0] *= W; K[1] *= H; K = K.to(dev).expand(a.batch, -1, -1); invK = torch.linalg.inv(K)
    proj = Projector(a.batch, H, W).to(dev)
    start = 0
    if a.init and not os.path.exists(f"{out}/last.pt"):       # fine-tune từ một mô hình đã train (vd. KITTI -> Hà Nội)
        ck = torch.load(a.init, map_location=dev); depth.load_state_dict(ck["depth"]); pose.load_state_dict(ck["pose"]); print("khởi tạo từ", a.init, flush=True)
    if os.path.exists(f"{out}/last.pt"):
        ck = torch.load(f"{out}/last.pt", map_location=dev); depth.load_state_dict(ck["depth"]); pose.load_state_dict(ck["pose"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); start = ck["epoch"] + 1; print("resume từ epoch", start, flush=True)
    log = open(f"{out}/train_log.jsonl", "a"); step = start * len(dl); t0 = time.time()
    for ep in range(start, a.epochs):
        depth.train(); pose.train()
        for b in dl:
            imgs = b["imgs"].to(dev, non_blocking=True).float() / 255.0          # [B,3(frame),3,H,W]
            flip = torch.rand(imgs.shape[0], device=dev) < 0.5
            imgs = torch.where(flip[:, None, None, None, None], imgs.flip(-1), imgs)
            prev, tgt, nxt = imgs[:, 0], imgs[:, 1], imgs[:, 2]
            aug = gpu_color_aug(imgs).unbind(1)                                  # ảnh vào mạng: có jitter; loss dùng ảnh gốc
            dyn = teacher = None
            if a.motion_mask: dyn = torch.where(flip[:, None, None], b["dyn"].to(dev).flip(-1), b["dyn"].to(dev)).unsqueeze(1)
            if a.distill > 0: teacher = torch.where(flip[:, None, None], b["teacher"].to(dev).flip(-1), b["teacher"].to(dev)).unsqueeze(1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                disps = depth(aug[1])
                aa_p, t_p = pose(aug[0], aug[1]); aa_n, t_n = pose(aug[1], aug[2])
            T_p = pose_matrix(aa_p.float(), t_p.float(), invert=True); T_n = pose_matrix(aa_n.float(), t_n.float(), invert=False)
            ident = torch.cat([photometric(prev, tgt), photometric(nxt, tgt)], 1)
            ident = ident + torch.randn_like(ident) * 1e-5
            if a.avg_reproj: ident = ident.mean(1, keepdim=True)
            keep = (~dyn).float() if dyn is not None else None
            loss = 0.0; logs = {}
            for s, disp in disps.items():
                disp = disp.float(); _, dep = disp_to_depth(F.interpolate(disp, (H, W), mode="bilinear", align_corners=False))
                reps = torch.cat([photometric(F.grid_sample(src, proj(dep, K, invK, T), padding_mode="border", align_corners=True), tgt)
                                  for src, T in ((prev, T_p), (nxt, T_n))], 1)
                if a.avg_reproj: reps = reps.mean(1, keepdim=True)                 # ablation: trung bình thay cho min
                cand = reps if a.no_automask else torch.cat([ident, reps], 1)       # auto-mask = cho phép "identity" thắng
                per_pix = cand.min(1, keepdim=True).values
                l_photo = per_pix.mean() if keep is None else (per_pix * keep).sum() / keep.sum().clamp_min(1.0)
                nd = disp / (disp.mean((2, 3), keepdim=True) + 1e-7)
                loss = loss + l_photo + 1e-3 * smooth_loss(nd, F.interpolate(tgt, disp.shape[-2:], mode="area")) / (2 ** s)
                logs[f"photo{s}"] = l_photo.detach()
            loss = loss / len(disps)
            if teacher is not None:
                l_d = ssi_loss(F.interpolate(disps[0].float(), (H, W), mode="bilinear", align_corners=False), teacher)
                loss = loss + a.distill * l_d; logs["distill"] = l_d.detach()
            if not torch.isfinite(loss): raise RuntimeError(f"loss = {float(loss)} ở bước {step} (kiểm tra teacher/mask đầu vào)")
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1
            if a.max_steps and step >= a.max_steps:
                torch.cuda.synchronize(); dt = time.time() - t0
                print(f"SMOKE {step} bước, {dt / step:.3f} s/bước, loss {float(loss):.4f}, " + ", ".join(f"{k}={float(v):.4f}" for k, v in logs.items()), flush=True); return
            if step % 200 == 0:
                logs = {k: round(float(v), 5) for k, v in logs.items()}
                logs.update(step=step, epoch=ep, loss=float(loss), lr=opt.param_groups[0]["lr"], sec=round(time.time() - t0, 1))
                log.write(json.dumps(logs) + "\n"); log.flush()
        sched.step()
        ck = {"depth": depth.state_dict(), "pose": pose.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep, "args": vars(a)}
        torch.save(ck, f"{out}/last.tmp"); os.replace(f"{out}/last.tmp", f"{out}/last.pt")
        torch.save({"depth": depth.state_dict(), "pose": pose.state_dict(), "args": vars(a)}, f"{out}/epoch{ep:02d}.pt") if (ep + 1) % 5 == 0 else None
        print(time.strftime("%T"), f"epoch {ep} xong, loss {float(loss):.4f}, {time.time() - t0:.0f}s", flush=True)
    open(f"{out}/DONE", "w").write(time.strftime("%F %T"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--enc", default="resnet18")
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--step", type=int, default=15)
    ap.add_argument("--batch", type=int, default=12); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=10); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_automask", action="store_true"); ap.add_argument("--avg_reproj", action="store_true")
    ap.add_argument("--split", default="eigen_zhou/train_files.txt"); ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--fx_norm", type=float, default=0.0); ap.add_argument("--fy_norm", type=float, default=0.0)
    ap.add_argument("--init", default=""); ap.add_argument("--root", default="")
    ap.add_argument("--mask_dir", default="masks_640")   # masks_640 = mọi xe/người (vòng 1); moving_640 = chỉ vật mâu thuẫn (vòng 2)
    ap.add_argument("--motion_mask", action="store_true"); ap.add_argument("--distill", type=float, default=0.0)
    args = ap.parse_args()
    if args.root: R = args.root
    train(args)
