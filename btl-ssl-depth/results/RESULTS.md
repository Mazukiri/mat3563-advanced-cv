# MAT3563 — Kết quả thực nghiệm (KITTI Eigen test, 697 ảnh, crop Garg, ≤ 80 m)

Huấn luyện: eigen_zhou (39 810 bộ ba), 640×192, 20 epoch, batch 12, Adam 1e-4 (×0.1 ở epoch 15), bf16, 1 GCD MI250 / run (~2,2 h).
Mọi số đều sinh tự động từ `runs/*/eval_eigen_*.json`. Mô hình có nhiều seed ghi trung bình ± độ lệch chuẩn (mẫu).

## 1. Tự giám sát — median scaling (giao thức chuẩn của Monodepth2)

| Mô hình | AbsRel↓ | SqRel↓ | RMSE↓ | RMSElog↓ | δ<1.25↑ | δ<1.25²↑ | δ<1.25³↑ | Ghi chú |
|---|---|---|---|---|---|---|---|---|
| `base_r18` (3 seed) | 0.115 ± 0.000 | 0.915 ± 0.028 | 4.826 ± 0.022 | 0.192 ± 0.000 | 0.878 ± 0.001 | 0.960 ± 0.000 | 0.981 ± 0.000 | Monodepth2 tự cài đặt, ResNet18 (baseline) |
| `noauto_r18` | 0.120 | 1.138 | 5.132 | 0.197 | 0.876 | 0.957 | 0.979 | ablation: bỏ auto-mask |
| `avgreproj_r18` | 0.118 | 0.898 | 4.919 | 0.199 | 0.867 | 0.956 | 0.979 | ablation: trung bình thay min reprojection |
| `base_r50` | 0.108 | 0.828 | 4.675 | 0.187 | 0.887 | 0.962 | 0.982 | encoder ResNet50 |
| `motion_r18` | 0.138 | 1.103 | 5.027 | 0.202 | 0.838 | 0.947 | 0.979 | cải tiến 1 — vòng 1: che MỌI xe/người |
| `motion2_r18` (3 seed) | 0.115 ± 0.001 | 0.907 ± 0.031 | 4.814 ± 0.052 | 0.191 ± 0.002 | 0.878 ± 0.002 | 0.960 ± 0.001 | 0.981 ± 0.000 | cải tiến 1 — vòng 2: chỉ che vật mâu thuẫn |
| `distill_r18` (3 seed) | 0.116 ± 0.001 | 0.836 ± 0.025 | 4.674 ± 0.045 | 0.185 ± 0.001 | 0.873 ± 0.001 | 0.963 ± 0.000 | 0.984 ± 0.000 | **đề xuất** — cải tiến 2: chưng cất DA-V2-L (w=0.2) |
| `full_r18` | 0.115 | 0.801 | 4.680 | 0.185 | 0.870 | 0.963 | 0.985 | che (vòng 1) + chưng cất |
| `full2_r18` (3 seed) | 0.115 ± 0.001 | 0.843 ± 0.025 | 4.673 ± 0.038 | 0.185 ± 0.001 | 0.873 ± 0.001 | 0.963 ± 0.001 | 0.984 ± 0.000 | che (vòng 2) + chưng cất — ablation (không hơn chưng cất đơn thuần) |
| `mobile_full` | 0.116 | 0.850 | 4.703 | 0.186 | 0.871 | 0.963 | 0.984 | MobileNetV3-L + che (vòng 1) + chưng cất — bản điện thoại |
| `mobile_full2` | 0.117 | 0.878 | 4.714 | 0.187 | 0.870 | 0.963 | 0.984 | MobileNetV3-L + che (vòng 2) + chưng cất — bản điện thoại |
| `full2_r18_w005` | 0.112 | 0.824 | 4.632 | 0.183 | 0.881 | 0.964 | 0.984 | dò hệ số: như full2, chưng cất w=0.05 |
| `full2_r18_w05` | 0.116 | 0.815 | 4.694 | 0.186 | 0.869 | 0.962 | 0.984 | dò hệ số: như full2, chưng cất w=0.5 |

Tham chiếu bài báo Monodepth2 (M, 640×192, ResNet18 pretrained): 0.115 / 0.903 / 4.863 / 0.193 / 0.877 / 0.959 / 0.981.

## 2. So sánh với Depth Anything V2 — căn scale + shift trên disparity theo GT (mỗi ảnh)

DA-V2 chỉ cho disparity tương đối (không xác định scale lẫn shift) nên KHÔNG chấm được bằng median scaling;
để so sòng phẳng, mọi mô hình trong bảng này đều được chấm bằng cùng giao thức 2 tham số (ưu ái hơn bảng 1).

| Mô hình | AbsRel↓ | SqRel↓ | RMSE↓ | RMSElog↓ | δ<1.25↑ | δ<1.25²↑ | δ<1.25³↑ | Ghi chú |
|---|---|---|---|---|---|---|---|---|
| `DA-V2-Small` | 0.099 | 0.786 | 4.494 | 0.171 | 0.902 | 0.968 | 0.985 | zero-shot, không train trên KITTI |
| `DA-V2-Base` | 0.098 | 0.778 | 4.428 | 0.170 | 0.907 | 0.970 | 0.985 | zero-shot, không train trên KITTI |
| `DA-V2-Large` | 0.094 | 0.736 | 4.336 | 0.167 | 0.913 | 0.971 | 0.985 | zero-shot, không train trên KITTI |
| `base_r18` (3 seed) | 0.108 ± 0.000 | 0.819 ± 0.005 | 4.952 ± 0.015 | 0.189 ± 0.000 | 0.878 ± 0.001 | 0.957 ± 0.000 | 0.981 ± 0.000 | Monodepth2 tự cài đặt, ResNet18 (baseline) |
| `noauto_r18` | 0.110 | 0.901 | 5.092 | 0.192 | 0.875 | 0.956 | 0.980 | ablation: bỏ auto-mask |
| `avgreproj_r18` | 0.113 | 0.885 | 5.178 | 0.198 | 0.868 | 0.952 | 0.979 | ablation: trung bình thay min reprojection |
| `base_r50` | 0.104 | 0.797 | 4.877 | 0.185 | 0.885 | 0.960 | 0.982 | encoder ResNet50 |
| `motion_r18` | 0.129 | 0.980 | 5.125 | 0.198 | 0.839 | 0.946 | 0.980 | cải tiến 1 — vòng 1: che MỌI xe/người |
| `motion2_r18` (3 seed) | 0.108 ± 0.001 | 0.821 ± 0.007 | 4.932 ± 0.027 | 0.188 ± 0.001 | 0.878 ± 0.003 | 0.958 ± 0.001 | 0.982 ± 0.000 | cải tiến 1 — vòng 2: chỉ che vật mâu thuẫn |
| `distill_r18` (3 seed) | 0.111 ± 0.001 | 0.868 ± 0.013 | 4.856 ± 0.018 | 0.183 ± 0.000 | 0.876 ± 0.001 | 0.962 ± 0.000 | 0.984 ± 0.000 | **đề xuất** — cải tiến 2: chưng cất DA-V2-L (w=0.2) |
| `full_r18` | 0.110 | 0.838 | 4.815 | 0.182 | 0.877 | 0.963 | 0.984 | che (vòng 1) + chưng cất |
| `full2_r18` (3 seed) | 0.110 ± 0.000 | 0.872 ± 0.021 | 4.853 ± 0.032 | 0.183 ± 0.001 | 0.877 ± 0.000 | 0.963 ± 0.000 | 0.984 ± 0.000 | che (vòng 2) + chưng cất — ablation (không hơn chưng cất đơn thuần) |
| `mobile_full` | 0.112 | 0.884 | 4.868 | 0.184 | 0.876 | 0.962 | 0.984 | MobileNetV3-L + che (vòng 1) + chưng cất — bản điện thoại |
| `mobile_full2` | 0.112 | 0.902 | 4.902 | 0.185 | 0.874 | 0.962 | 0.984 | MobileNetV3-L + che (vòng 2) + chưng cất — bản điện thoại |
| `full2_r18_w005` | 0.107 | 0.809 | 4.755 | 0.181 | 0.882 | 0.963 | 0.984 | dò hệ số: như full2, chưng cất w=0.05 |
| `full2_r18_w05` | 0.111 | 0.840 | 4.852 | 0.184 | 0.874 | 0.962 | 0.984 | dò hệ số: như full2, chưng cất w=0.5 |

## 3. Độ sâu theo mét — tỉ lệ từ độ cao camera (1.65 m), KHÔNG dùng GT

Fit mặt đường (RANSAC trên vùng đáy-giữa ảnh) từ độ sâu dự đoán, scale = 1.65 / độ cao ước lượng.

| Mô hình | AbsRel↓ | SqRel↓ | RMSE↓ | RMSElog↓ | δ<1.25↑ | δ<1.25²↑ | δ<1.25³↑ | Ghi chú |
|---|---|---|---|---|---|---|---|---|
| `base_r18` (3 seed) | 0.131 ± 0.002 | 1.010 ± 0.058 | 5.058 ± 0.031 | 0.212 ± 0.002 | 0.839 ± 0.003 | 0.947 ± 0.002 | 0.975 ± 0.001 | tỉ lệ lệch -5.2% so với tỉ lệ median-GT |
| `base_r50` | 0.127 | 0.925 | 4.935 | 0.209 | 0.844 | 0.948 | 0.976 | tỉ lệ lệch -4.9% so với tỉ lệ median-GT |
| `motion_r18` | 0.149 | 1.166 | 5.155 | 0.216 | 0.818 | 0.937 | 0.974 | tỉ lệ lệch -2.9% so với tỉ lệ median-GT |
| `motion2_r18` (3 seed) | 0.134 ± 0.002 | 1.076 ± 0.061 | 5.061 ± 0.023 | 0.213 ± 0.001 | 0.839 ± 0.001 | 0.944 ± 0.000 | 0.973 ± 0.001 | tỉ lệ lệch -5.0% so với tỉ lệ median-GT |
| `distill_r18` (3 seed) | 0.151 ± 0.002 | 1.020 ± 0.085 | 5.155 ± 0.034 | 0.220 ± 0.001 | 0.808 ± 0.004 | 0.946 ± 0.001 | 0.979 ± 0.002 | tỉ lệ lệch -8.3% so với tỉ lệ median-GT |
| `full_r18` | 0.156 | 1.085 | 5.338 | 0.226 | 0.790 | 0.945 | 0.979 | tỉ lệ lệch -8.7% so với tỉ lệ median-GT |
| `full2_r18` (3 seed) | 0.150 ± 0.001 | 0.983 ± 0.020 | 5.148 ± 0.022 | 0.219 ± 0.001 | 0.807 ± 0.003 | 0.948 ± 0.001 | 0.980 ± 0.000 | tỉ lệ lệch -8.2% so với tỉ lệ median-GT |
| `mobile_full` | 0.151 | 0.996 | 5.219 | 0.222 | 0.799 | 0.947 | 0.980 | tỉ lệ lệch -8.5% so với tỉ lệ median-GT |
| `mobile_full2` | 0.151 | 1.013 | 5.167 | 0.220 | 0.804 | 0.949 | 0.981 | tỉ lệ lệch -8.1% so với tỉ lệ median-GT |
| `full2_r18_w005` | 0.139 | 1.027 | 5.000 | 0.209 | 0.836 | 0.951 | 0.979 | tỉ lệ lệch -6.7% so với tỉ lệ median-GT |
| `full2_r18_w05` | 0.148 | 0.959 | 5.155 | 0.219 | 0.808 | 0.947 | 0.981 | tỉ lệ lệch -7.3% so với tỉ lệ median-GT |

Tỉ lệ ước lượng luôn hơi thấp (độ cao mặt đường bị ước lượng dư), mô hình có chưng cất lệch nhiều hơn.

## 4. Phương pháp (c): SfM thưa (COLMAP/pycolmap) — chấm trên CÙNG các điểm SfM khớp LiDAR

SfM thưa (pycolmap, SIFT CPU, intrinsics cố định); median scaling theo ảnh trên tập điểm SfM khớp được với LiDAR (lân cận 3×3).

| Drive | Khung | Đăng ký được | Điểm 3D | Thời gian (s) |
|---|---|---|---|---|
| 2011_09_26_drive_0002_sync | 81 | 77 | 26865 | 43 |
| 2011_09_26_drive_0009_sync | 197 | 197 | 35530 | 99 |
| 2011_09_26_drive_0013_sync | 146 | 144 | 34335 | 87 |
| 2011_09_26_drive_0020_sync | 90 | 86 | 9124 | 70 |
| 2011_09_26_drive_0023_sync | 256 | 256 | 55405 | 154 |
| 2011_09_26_drive_0027_sync | 188 | 188 | 21841 | 81 |
| 2011_09_26_drive_0029_sync | 207 | 207 | 26889 | 216 |
| 2011_09_26_drive_0036_sync | 202 | 201 | 23921 | 106 |

| Mô hình | AbsRel↓ | SqRel↓ | RMSE↓ | RMSElog↓ | δ<1.25↑ | δ<1.25²↑ | δ<1.25³↑ | Ghi chú |
|---|---|---|---|---|---|---|---|---|
| `SfM` | 0.068 | 1.170 | 3.876 | 0.148 | 0.951 | 0.975 | 0.985 | 200 ảnh, ~392 điểm/ảnh |
| `base_r18` | 0.101 | 0.836 | 4.743 | 0.151 | 0.889 | 0.975 | 0.992 | 200 ảnh, ~392 điểm/ảnh |
| `distill_r18` | 0.109 | 0.797 | 4.726 | 0.153 | 0.881 | 0.978 | 0.994 | 200 ảnh, ~392 điểm/ảnh |
| `full_r18` | 0.107 | 0.776 | 4.727 | 0.152 | 0.880 | 0.978 | 0.994 | 200 ảnh, ~392 điểm/ảnh |
| `motion2_r18` | 0.099 | 0.842 | 4.723 | 0.148 | 0.895 | 0.975 | 0.992 | 200 ảnh, ~392 điểm/ảnh |
| `full2_r18` | 0.106 | 0.770 | 4.669 | 0.151 | 0.883 | 0.978 | 0.994 | 200 ảnh, ~392 điểm/ảnh |
| `mobile_full` | 0.109 | 0.842 | 4.881 | 0.155 | 0.877 | 0.977 | 0.993 | 200 ảnh, ~392 điểm/ảnh |
| `base_r50` | 0.095 | 0.763 | 4.593 | 0.144 | 0.897 | 0.980 | 0.993 | 200 ảnh, ~392 điểm/ảnh |

**SfM không tất định:** chạy lại y hệt, lần 1 drive 0013 chỉ đăng ký 2/146 khung (khởi tạo thất bại) nên chỉ chấm được 175/200 ảnh (SfM AbsRel 0.071); lần 2 drive đó đăng ký đủ. Mô hình học sâu thì luôn cho kết quả (và cho mọi pixel). SfM chính xác hơn trên các điểm nó dựng được nhưng SqRel cao nhất (điểm sai lớn).

## 5. Mask vật mâu thuẫn (cải tiến 1, vòng 2)

97088 vật (thành phần liên thông của mask YOLO11m-seg) trên các khung train/val: gắn cờ 14352 (14.8%) — theo sai số tái dựng 7820, theo mâu thuẫn với DA-V2 7352; pixel bị che = 8.0% số pixel xe/người (vòng 1 che 100%).

## 6. Tối ưu GPU cho phép warp + hàm loss (một bước train, batch 12, 640×192, dữ liệu tổng hợp)

Thiết bị: 1 GCD AMD MI250 (m05; ROCm không trả tên thiết bị). Loss bước 0 của 4 biến thể đầu trùng nhau tới 6 chữ số; bản compile lệch 5e-5 (kernel gộp đổi thứ tự cộng số thực).

| Biến thể | ms/bước | Tăng tốc | Loss bước 0 |
|---|---|---|---|
| như md2.py | 112.9 | ×1.00 | 0.387601 |
| warp + photometric 2 ảnh nguồn trong 1 lần gọi | 112.1 | ×1.01 | 0.387601 |
| SSIM: 5 avg_pool → 1 | 123.5 | ×0.91 | 0.387601 |
| batched + fusedssim | 122.4 | ×0.92 | 0.387601 |
| both + torch.compile | 79.8 | ×1.42 | 0.387549 |

Gộp kernel bằng tay không giúp (SSIM gộp còn chậm hơn: tensor 5× kênh làm tăng lưu lượng bộ nhớ); `torch.compile` (fuse các phép elementwise của warp/SSIM/smoothness) cho ×1.4.

## 7. Hình

- `figures/qualitative.png`, `figures/worst_base.png`, `figures/masks.png`, `results/curves.png`
- Demo: `results/demo/*.mp4`; ONNX: `results/*.onnx`

## 8. Kết luận (3 seed cho base / distill / motion2 / full2)

- **Cài đặt đúng:** baseline tự cài đặt khớp bài báo (AbsRel 0.115); hai ablation (bỏ auto-mask, trung bình reprojection) đều tệ đi như bài báo nói.
- **Cải tiến 2 — chưng cất DA-V2 có hiệu quả thật:** SqRel 0.836±0.025 so với 0.915±0.028 (−9%), RMSE 4.67 so với 4.83; AbsRel không đổi. Tức là giảm các lỗi lớn (vùng xa, biên vật), không đổi lỗi trung bình.
- **Cải tiến 1 — che vật động:** bản đầu (che mọi xe/người) làm tệ đi (0.138) vì mạng không học được độ sâu ô tô; bản sửa (chỉ che vật mâu thuẫn) hết tác hại nhưng **không khác baseline có ý nghĩa** trên KITTI (SqRel 0.907±0.031), thêm vào chưng cất cũng không giúp (full2 0.843±0.025 ≈ distill). KITTI ít vật chuyển động; giả thuyết cần kiểm chứng trên video Hà Nội.
- **Hệ số chưng cất (1 seed mỗi mức, chỉ là gợi ý):** w=0.05 cho AbsRel/δ tốt nhất, w=0.5 cho SqRel thấp nhất.
- **Theo mét không cần GT:** tỉ lệ từ độ cao camera cho AbsRel 0.131±0.002 (base, 3 seed), tỉ lệ lệch −5…−9% có hệ thống; chưng cất làm lệch nhiều hơn.
- **So với DA-V2 (cùng giao thức scale+shift):** DA-V2-L 0.094 vs base 0.108 — mô hình nền tảng zero-shot vẫn tốt hơn mô hình nhỏ tự giám sát; DepthNet ResNet18 nhỏ hơn ~23× (14.8M vs ~335M tham số của DA-V2-L), bản MobileNet ~50× (6.7M) và chạy được trên điện thoại.
- **SfM cổ điển:** chính xác hơn trên điểm nó dựng được nhưng thưa, có điểm sai lớn và không tất định (có lần khởi tạo thất bại cả drive).
