# BTL Giữa kỳ MAT3563 — Nhóm 7: Ước lượng độ sâu & chuyển động camera tự giám sát

## 1. Thông tin thành viên và phân công
- **Nhóm số:** 7 (đăng ký tại dòng 7 trên bảng đăng ký đề tài lớp MAT3563 HK1 2026–2027)
- **Thành viên (trưởng nhóm — thực hiện cá nhân):** Mai Hoàng Đức — MSV: `22001565` — Lớp: K67A3 KHMT&TT, Trường ĐHKHTN, ĐHQGHN.
- **Phần việc thực hiện (100%):**
  - Cài đặt độc lập Monodepth2 (`code/md2.py`) hỗ trợ đa kiến trúc encoder (`ResNet18`, `ResNet50`, `MobileNetV3-Large`) và các biến thể ablation (`--no_automask`, `--avg_reproj`).
  - Xây dựng hai cải tiến: (1) che vùng đối tượng động (YOLO11m-seg vòng 1 và lọc vật mâu thuẫn vòng 2) và (2) chưng cất tri thức từ mô hình nền tảng Depth Anything V2-Large (`--distill`).
  - Cài đặt và đánh giá phương pháp đối sánh hình học cổ điển SfM thưa (`pycolmap`, `code/sfm_kitti.py`) và mô hình zero-shot Depth Anything V2 (Small/Base/Large).
  - Huấn luyện đa seed, đánh giá toàn diện trên KITTI Eigen test (697 ảnh) theo 3 giao thức (median scaling, scale+shift disparity, metric từ độ cao camera), tối ưu hóa GPU (`torch.compile`) và xuất ONNX cho thiết bị di động.
  - Tổng hợp báo cáo PDF, slide trình chiếu và kịch bản demo video.

## 2. Hướng dẫn tải dữ liệu và liên kết
- **KITTI Raw Data (Eigen Zhou split):**
  - Nguồn chính thức: https://www.cvlibs.net/datasets/kitti/raw_data.php
  - Tập chia chuẩn (`eigen_zhou` train/val: 39.810 bộ ba ảnh; `eigen` test: 697 ảnh) nằm sẵn trong thư mục `splits/` (theo repo Monodepth2: https://github.com/nianticlabs/monodepth2).
  - Toàn bộ ảnh được resize về `640×192` và lưu dạng mảng `.npy` tại `data/kitti_640/`.
- **Mô hình nền tảng & trọng số pretrained:**
  - Depth Anything V2 (Small/Base/Large): https://huggingface.co/depth-anything/Depth-Anything-V2-Large-hf
  - YOLO11m-seg (Ultralytics): tải tự động qua `ultralytics` (`yolo11m-seg.pt`).

## 3. Tổ chức thư mục và kịch bản thực nghiệm
```text
mat3563-ssl-depth/
├── code/
│   ├── md2.py                # Huấn luyện Monodepth2 + motion mask + DA-V2 distillation
│   ├── eval_kitti.py         # Đánh giá Eigen test (median / scale+shift / metric / DA-V2)
│   ├── precompute.py         # Tiền xử lý mask YOLO11m-seg và teacher disparity DA-V2-L
│   ├── precompute_moving.py  # Tạo mask vật mâu thuẫn (vòng 2)
│   ├── sfm_kitti.py          # Phương pháp đối sánh SfM thưa (pycolmap)
│   ├── bench_step.py         # Benchmark tối ưu hóa GPU (batched warp, fused SSIM, torch.compile)
│   ├── demo_video.py         # Suy luận độ sâu + khoảng cách mét trên video
│   ├── export_onnx.py        # Xuất mô hình ONNX và kiểm sai khác
│   └── make_report.py        # Tổng hợp bảng số liệu RESULTS.md và đường cong huấn luyện
├── splits/                   # Danh sách eigen_zhou train/val và eigen test
├── runs/<run_name>/          # Trọng số final_weights.pt, log train_log.jsonl, kết quả eval
├── results/                  # RESULTS.md, curves.png, *.onnx, demo/*.mp4
├── figures/                  # Hình ảnh minh họa định tính (qualitative.png, worst_base.png, masks.png)
├── MaiHoangDuc_7_report.pdf
├── MaiHoangDuc_7_presentation.pdf
└── MaiHoangDuc_7_readme.md
```

### Kịch bản chạy lại chính
```bash
# 1. Tổng hợp bảng kết quả & đồ thị
python code/make_report.py

# 2. Đánh giá 1 mô hình trên KITTI Eigen test
python code/eval_kitti.py --root . --run distill_r18 --ckpt final_weights.pt

# 3. Đánh giá theo giao thức độ sâu tuyệt đối (camera height = 1.65m)
python code/eval_kitti.py --root . --run base_r18 --ckpt final_weights.pt --metric

# 4. Chạy demo video ước lượng độ sâu + khoảng cách mét
python code/demo_video.py --video input.mp4 --weights runs/full2_r18/final_weights.pt --cam_h 1.2 --out demo.mp4
```

## 4. Liên kết mã nguồn GitHub (Public)
- Repository: https://github.com/Mazukiri/mat3563-advanced-cv
- Thư mục BTL Nhóm 7: https://github.com/Mazukiri/mat3563-advanced-cv/tree/main/btl-ssl-depth
