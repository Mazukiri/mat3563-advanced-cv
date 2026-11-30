# MAT3563 — Ước lượng độ sâu & chuyển động camera tự giám sát (giao thông Hà Nội)

Đề tài bài tập lớn môn *Một số vấn đề chọn lọc về thị giác máy tính* (MAT3563, HK1 2026–2027), đăng ký ở dòng 7 của sheet lớp.
Toàn bộ huấn luyện chạy trên Moreh m05 (MI250, container `ducmai-lab`) đêm 03→04/11/2026 và chiều 04/11; mọi thứ cần để
làm tiếp **không cần m05** đã được kéo về thư mục này.

## Thư mục
| | |
|---|---|
| `code/` | mã nguồn (xem bảng dưới) |
| `runs/<run>/` | mỗi run: `final_weights.pt` (DepthNet + PoseNet, không optimizer), `args.json`, `train_log.jsonl`, `eval_eigen_*.json` |
| `data/kitti_640/` | KITTI raw (60 drive của eigen_zhou + Eigen test) đã resize 640×192, `image_0{2,3}.npy` uint8 [N,192,640,3] |
| `data/{masks_640,moving_640,teacher_640}/` | mask YOLO11m-seg (mọi xe/người), mask "vật mâu thuẫn" (vòng 2), disparity DA-V2-L |
| `data/gt_eigen.npz` | GT LiDAR thưa của 697 ảnh Eigen test (để chấm điểm mà không cần KITTI raw) |
| `splits/` | eigen_zhou (train/val), eigen (test) — lấy từ repo Monodepth2 |
| `results/` | `RESULTS.md` (mọi bảng số), `curves.png`, `demo/*.mp4`, `*.onnx` |
| `figures/` | hình cho báo cáo |
| `sfm/` | kết quả phương pháp (c) SfM |
| `logs/` | log toàn bộ quá trình trên m05 |
| `.venv/` | môi trường local (PyTorch CUDA cho GTX 1650): `uv venv` + torch/torchvision cu126, ultralytics, transformers, onnx… |

## Mã nguồn
| File | Việc |
|---|---|
| `md2.py` | Monodepth2 tự cài đặt + cải tiến (`--motion_mask --mask_dir`, `--distill`), ablation (`--no_automask`, `--avg_reproj`), `--enc resnet18/resnet50/mobilenet_v3_large`, `--init` (fine-tune), `--fx_norm/--fy_norm` (camera khác KITTI), `--root` (chạy ngoài m05) |
| `eval_kitti.py` | chấm Eigen: `--run X --ckpt final_weights.pt` (median), `--align scale_shift_disp` (giao thức DA-V2), `--metric` (tỉ lệ từ độ cao camera), `--dav2 Large`, `--root .` |
| `precompute.py` | teacher DA-V2-L + mask YOLO cho khung train |
| `precompute_moving.py`, `moving_stats.py` | mask vật mâu thuẫn (vòng 2) và khảo sát ngưỡng |
| `sfm_kitti.py` | phương pháp (c): SfM thưa pycolmap, chấm cùng điểm với mô hình học |
| `figures.py`, `make_report.py` | hình + `results/RESULTS.md` |
| `bench_step.py` | đo tối ưu GPU cho warp/loss (batched warp, SSIM gộp, torch.compile) |
| `prep_video.py` | video tự quay → định dạng giống KITTI (lọc đoạn đứng yên, chia train/val theo video, ước lượng intrinsics) |
| `demo_video.py` | video → bản đồ độ sâu + khoảng cách mét tới từng xe/người |
| `export_onnx.py` | xuất ONNX cho điện thoại, kiểm sai khác + tốc độ |
| `run_all.sh`, `launch.sh`, `finalize.sh`, `fetch_one.sh`, `prep_kitti.py` | điều phối trên m05 (tham khảo) |

## Chạy lại ở máy nhà
```bash
cd ~/dev/learning/mat3563-ssl-depth
.venv/bin/python code/make_report.py                                           # bảng + đồ thị
.venv/bin/python code/eval_kitti.py --root . --run full2_r18 --ckpt final_weights.pt   # chấm lại 1 mô hình
.venv/bin/python code/demo_video.py --video X.mp4 --weights runs/full2_r18/final_weights.pt --cam_h 1.2 --out demo.mp4
```
Fine-tune trên video Hà Nội (GTX 1650 chạy được với batch 4; Colab/Kaggle nhanh hơn):
```bash
.venv/bin/python code/prep_video.py --videos 'hanoi/*.mp4' --root . --name hanoi --fps 10 --hfov 70   # in ra --fx_norm/--fy_norm
.venv/bin/python code/md2.py --root . --name hanoi_ft --split hanoi/train_files.txt --init runs/full2_r18/final_weights.pt \
    --fx_norm <..> --fy_norm <..> --epochs 10 --step 8 --lr 5e-5 --batch 4 --workers 4
```
Muốn dùng hai cải tiến (`--motion_mask --mask_dir moving_640 --distill 0.2`) cho video mới thì tính trước 3 thứ (đã chạy thử trọn luồng trên GTX 1650):
```bash
S="hanoi/train_files.txt hanoi/val_files.txt"
YOLO_DEVICE=0 .venv/bin/python code/precompute.py --root . --splits $S --masks             # YOLO11m-seg, ~30–45 ảnh/s trên GTX 1650
TEACHER_BATCH=1 .venv/bin/python code/precompute.py --root . --splits $S --teacher         # DA-V2-L, ~0.6 ảnh/s trên GTX 1650 (fp32)
.venv/bin/python code/precompute_moving.py --root . --splits $S --batch 4 --weights runs/base_r18/final_weights.pt
```
Lưu ý: GPU không có bf16 thật (GTX 1650) thì teacher chạy fp32 — chạy fp16 thì DINOv2 tràn số và ra toàn NaN (đã gặp, code giờ báo lỗi ngay).
`md2.py` cũng dừng ngay nếu loss không hữu hạn.
