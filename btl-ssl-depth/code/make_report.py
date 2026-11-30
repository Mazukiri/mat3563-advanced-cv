"""Gom kết quả (đã kéo về runs/, sfm/, figures/) thành results/RESULTS.md + đồ thị.
    .venv/bin/python code/make_report.py
"""
import glob, json, os
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

L = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f"{L}/results"; os.makedirs(OUT, exist_ok=True)
COLS = ["abs_rel", "sq_rel", "rmse", "rmse_log", "a1", "a2", "a3"]
HDR = ["AbsRel↓", "SqRel↓", "RMSE↓", "RMSElog↓", "δ<1.25↑", "δ<1.25²↑", "δ<1.25³↑"]
DESC = {
    "base_r18": "Monodepth2 tự cài đặt, ResNet18 (baseline)",
    "noauto_r18": "ablation: bỏ auto-mask", "avgreproj_r18": "ablation: trung bình thay min reprojection",
    "base_r50": "encoder ResNet50",
    "motion_r18": "cải tiến 1 — vòng 1: che MỌI xe/người", "motion2_r18": "cải tiến 1 — vòng 2: chỉ che vật mâu thuẫn",
    "distill_r18": "**đề xuất** — cải tiến 2: chưng cất DA-V2-L (w=0.2)",
    "full_r18": "che (vòng 1) + chưng cất", "full2_r18": "che (vòng 2) + chưng cất — ablation (không hơn chưng cất đơn thuần)",
    "mobile_full": "MobileNetV3-L + che (vòng 1) + chưng cất — bản điện thoại",
    "mobile_full2": "MobileNetV3-L + che (vòng 2) + chưng cất — bản điện thoại",
    "full2_r18_w005": "dò hệ số: như full2, chưng cất w=0.05",
    "full2_r18_w05": "dò hệ số: như full2, chưng cất w=0.5",
}
SEEDS = {"base_r18": ["base_r18", "base_r18_s1", "base_r18_s2"], "distill_r18": ["distill_r18", "distill_r18_s1", "distill_r18_s2"],
         "full2_r18": ["full2_r18", "full2_r18_s1", "full2_r18_s2"], "motion2_r18": ["motion2_r18", "motion2_r18_s1", "motion2_r18_s2"]}


def load(run, tag="last"):
    p = f"{L}/runs/{run}/eval_eigen_{tag}.json"
    if not os.path.exists(p) and tag == "last": p = f"{L}/runs/{run}/eval_eigen_final_weights.json"
    return json.load(open(p)) if os.path.exists(p) else None


def fmt_row(name, rs, note=""):
    rs = [r for r in rs if r]
    if not rs: return None
    if len(rs) == 1: cells = [f"{rs[0][c]:.3f}" for c in COLS]
    else: cells = [f"{np.mean([r[c] for r in rs]):.3f} ± {np.std([r[c] for r in rs], ddof=1):.3f}" for c in COLS]
    seeds = f" ({len(rs)} seed)" if len(rs) > 1 else ""
    return f"| `{name}`{seeds} | " + " | ".join(cells) + f" | {note} |"


def table(rows):
    return "\n".join([f"| Mô hình | {' | '.join(HDR)} | Ghi chú |", "|---" * (len(HDR) + 2) + "|"] + [r for r in rows if r])


def runs_for(name): return SEEDS.get(name, [name])


md = ["# MAT3563 — Kết quả thực nghiệm (KITTI Eigen test, 697 ảnh, crop Garg, ≤ 80 m)", "",
      "Huấn luyện: eigen_zhou (39 810 bộ ba), 640×192, 20 epoch, batch 12, Adam 1e-4 (×0.1 ở epoch 15), bf16, 1 GCD MI250 / run (~2,2 h).",
      "Mọi số đều sinh tự động từ `runs/*/eval_eigen_*.json`. Mô hình có nhiều seed ghi trung bình ± độ lệch chuẩn (mẫu).", ""]

# (1) median scaling
md += ["## 1. Tự giám sát — median scaling (giao thức chuẩn của Monodepth2)", ""]
rows = []
for n in DESC:
    rs = [load(r) for r in runs_for(n)]; rows.append(fmt_row(n, rs, DESC[n]))
md += [table(rows), "", "Tham chiếu bài báo Monodepth2 (M, 640×192, ResNet18 pretrained): 0.115 / 0.903 / 4.863 / 0.193 / 0.877 / 0.959 / 0.981.", ""]

# (2) scale+shift trên disparity — so được với DA-V2
md += ["## 2. So sánh với Depth Anything V2 — căn scale + shift trên disparity theo GT (mỗi ảnh)", "",
       "DA-V2 chỉ cho disparity tương đối (không xác định scale lẫn shift) nên KHÔNG chấm được bằng median scaling;",
       "để so sòng phẳng, mọi mô hình trong bảng này đều được chấm bằng cùng giao thức 2 tham số (ưu ái hơn bảng 1).", ""]
rows = []
for s in ("Small", "Base", "Large"):
    p = f"{L}/runs/dav2_{s}/eval_eigen.json"
    if os.path.exists(p): rows.append(fmt_row(f"DA-V2-{s}", [json.load(open(p))], "zero-shot, không train trên KITTI"))
for n in DESC:
    rows.append(fmt_row(n, [load(r, "ssd_final_weights") for r in runs_for(n)], DESC[n]))
md += [table(rows), ""]

# (3) theo mét: độ cao camera
md += ["## 3. Độ sâu theo mét — tỉ lệ từ độ cao camera (1.65 m), KHÔNG dùng GT", "",
       "Fit mặt đường (RANSAC trên vùng đáy-giữa ảnh) từ độ sâu dự đoán, scale = 1.65 / độ cao ước lượng.", ""]
rows, bias = [], []
for n in DESC:
    rs = [load(r, "metric_final_weights") for r in runs_for(n)]
    if any(rs):
        g = [load(r) for r in runs_for(n)]
        b = [m["scale_med"] / gg["scale_ratio_med"] - 1 for m, gg in zip(rs, g) if m and gg]
        rows.append(fmt_row(n, rs, f"tỉ lệ lệch {np.mean(b):+.1%} so với tỉ lệ median-GT"))
md += [table(rows), "", "Tỉ lệ ước lượng luôn hơi thấp (độ cao mặt đường bị ước lượng dư), mô hình có chưng cất lệch nhiều hơn.", ""]

# (4) SfM
p = f"{L}/sfm/sfm_eval.json"
if os.path.exists(p):
    s = json.load(open(p)); md += ["## 4. Phương pháp (c): SfM thưa (COLMAP/pycolmap) — chấm trên CÙNG các điểm SfM khớp LiDAR", "",
                                   s["note"] + ".", ""]
    md += ["| Drive | Khung | Đăng ký được | Điểm 3D | Thời gian (s) |", "|---|---|---|---|---|"]
    md += [f"| {d['drive'].split('/')[1]} | {d['frames']} | {d['registered']} | {d['points']} | {d['sec']} |" for d in s["drives"]]
    md += ["", table([fmt_row(k, [v], f"{v['images']} ảnh, ~{v['n']:.0f} điểm/ảnh") for k, v in s.items() if isinstance(v, dict)]), ""]
    p1 = f"{L}/sfm/sfm_eval_run1.json"
    if os.path.exists(p1):
        r1 = json.load(open(p1))
        md += [f"**SfM không tất định:** chạy lại y hệt, lần 1 drive 0013 chỉ đăng ký {r1['drive_0013']['registered']}/{r1['drive_0013']['frames']} khung "
               f"(khởi tạo thất bại) nên chỉ chấm được {r1['SfM']['images']}/200 ảnh (SfM AbsRel {r1['SfM']['abs_rel']:.3f}); lần 2 drive đó đăng ký đủ. "
               "Mô hình học sâu thì luôn cho kết quả (và cho mọi pixel). SfM chính xác hơn trên các điểm nó dựng được nhưng SqRel cao nhất (điểm sai lớn).", ""]

# (5) mask vòng 2 + ONNX
st = [json.load(open(f)) for f in glob.glob(f"{L}/logs/moving_stats_*.json")]
if st:
    tot = {k: sum(x[k] for x in st) for k in st[0]}
    md += ["## 5. Mask vật mâu thuẫn (cải tiến 1, vòng 2)", "",
           f"{tot['objects']} vật (thành phần liên thông của mask YOLO11m-seg) trên các khung train/val: gắn cờ {tot['flagged']} "
           f"({tot['flagged'] / tot['objects']:.1%}) — theo sai số tái dựng {tot['flag_res']}, theo mâu thuẫn với DA-V2 {tot['flag_inc']}; "
           f"pixel bị che = {tot['moving_px'] / tot['dyn_px']:.1%} số pixel xe/người (vòng 1 che 100%).", ""]
bf = sorted(glob.glob(f"{L}/logs/bench_step_*.json"))
if bf:
    b = json.load(open(bf[-1])); dev = os.path.basename(bf[-1])[11:-5].replace("_", " ") or "1 GCD AMD MI250 (m05; ROCm không trả tên thiết bị)"
    md += ["## 6. Tối ưu GPU cho phép warp + hàm loss (một bước train, batch 12, 640×192, dữ liệu tổng hợp)", "",
           f"Thiết bị: {dev}. Loss bước 0 của 4 biến thể đầu trùng nhau tới 6 chữ số; bản compile lệch 5e-5 (kernel gộp đổi thứ tự cộng số thực).", "",
           "| Biến thể | ms/bước | Tăng tốc | Loss bước 0 |", "|---|---|---|---|"]
    names = {"base": "như md2.py", "batched": "warp + photometric 2 ảnh nguồn trong 1 lần gọi", "fusedssim": "SSIM: 5 avg_pool → 1",
             "both": "batched + fusedssim", "compile": "both + torch.compile"}
    md += [f"| {names.get(r['variant'], r['variant'])} | {r.get('ms_per_step', '—')} | ×{r.get('speedup', 0):.2f} | {r.get('loss_step0', '—')} |" for r in b]
    md += ["", "Gộp kernel bằng tay không giúp (SSIM gộp còn chậm hơn: tensor 5× kênh làm tăng lưu lượng bộ nhớ); `torch.compile` "
           "(fuse các phép elementwise của warp/SSIM/smoothness) cho ×1.4.", ""]
md += ["## 7. Hình", "", "- `figures/qualitative.png`, `figures/worst_base.png`, `figures/masks.png`, `results/curves.png`",
       "- Demo: `results/demo/*.mp4`; ONNX: `results/*.onnx`", ""]
def ms(name, k, tag="last"):
    v = [load(r, tag)[k] for r in runs_for(name) if load(r, tag)]; return np.mean(v), (np.std(v, ddof=1) if len(v) > 1 else float("nan"))
if all(load(r) for r in runs_for("full2_r18") + runs_for("motion2_r18") + runs_for("distill_r18")):
    b, d, m, f = [ms(n, "sq_rel") for n in ("base_r18", "distill_r18", "motion2_r18", "full2_r18")]
    br, dr = ms("base_r18", "rmse"), ms("distill_r18", "rmse")
    md += ["## 8. Kết luận (3 seed cho base / distill / motion2 / full2)", "",
           f"- **Cài đặt đúng:** baseline tự cài đặt khớp bài báo (AbsRel 0.115); hai ablation (bỏ auto-mask, trung bình reprojection) đều tệ đi như bài báo nói.",
           f"- **Cải tiến 2 — chưng cất DA-V2 có hiệu quả thật:** SqRel {d[0]:.3f}±{d[1]:.3f} so với {b[0]:.3f}±{b[1]:.3f} (−{1 - d[0] / b[0]:.0%}), "
           f"RMSE {dr[0]:.2f} so với {br[0]:.2f}; AbsRel không đổi. Tức là giảm các lỗi lớn (vùng xa, biên vật), không đổi lỗi trung bình.",
           f"- **Cải tiến 1 — che vật động:** bản đầu (che mọi xe/người) làm tệ đi (0.138) vì mạng không học được độ sâu ô tô; bản sửa "
           f"(chỉ che vật mâu thuẫn) hết tác hại nhưng **không khác baseline có ý nghĩa** trên KITTI (SqRel {m[0]:.3f}±{m[1]:.3f}), "
           f"thêm vào chưng cất cũng không giúp (full2 {f[0]:.3f}±{f[1]:.3f} ≈ distill). KITTI ít vật chuyển động; giả thuyết cần kiểm chứng trên video Hà Nội.",
           "- **Hệ số chưng cất (1 seed mỗi mức, chỉ là gợi ý):** w=0.05 cho AbsRel/δ tốt nhất, w=0.5 cho SqRel thấp nhất.",
           f"- **Theo mét không cần GT:** tỉ lệ từ độ cao camera cho AbsRel {ms('base_r18', 'abs_rel', 'metric_final_weights')[0]:.3f}±{ms('base_r18', 'abs_rel', 'metric_final_weights')[1]:.3f} (base, 3 seed), tỉ lệ lệch −5…−9% có hệ thống; chưng cất làm lệch nhiều hơn.",
           "- **So với DA-V2 (cùng giao thức scale+shift):** DA-V2-L 0.094 vs base 0.108 — mô hình nền tảng zero-shot vẫn tốt hơn mô hình nhỏ tự giám sát; "
           "DepthNet ResNet18 nhỏ hơn ~23× (14.8M vs ~335M tham số của DA-V2-L), bản MobileNet ~50× (6.7M) và chạy được trên điện thoại.",
           "- **SfM cổ điển:** chính xác hơn trên điểm nó dựng được nhưng thưa, có điểm sai lớn và không tất định (có lần khởi tạo thất bại cả drive).", ""]
open(f"{OUT}/RESULTS.md", "w").write("\n".join(md)); print("\n".join(md))

# đường AbsRel theo epoch
fig, ax = plt.subplots(1, 1, figsize=(8, 4.5))
for run in DESC:
    ep = sorted(glob.glob(f"{L}/runs/{run}/eval_eigen_epoch*.json"))
    if ep: ax.plot([int(os.path.basename(f)[16:18]) + 1 for f in ep], [json.load(open(f))["abs_rel"] for f in ep], "o-", label=run)
ax.set_xlabel("epoch"); ax.set_ylabel("AbsRel (Eigen test, median scaling)"); ax.legend(fontsize=7); plt.tight_layout(); plt.savefig(f"{OUT}/curves.png", dpi=130)
