#!/usr/bin/env bash
# Điều phối toàn bộ đêm huấn luyện trên m05 (container ducmai-lab, 8 GCD). Chạy lại được: bước nào xong thì bỏ qua.
#   docker exec -d ducmai-lab bash -lc "/workspace/mat3563/code/run_all.sh >> /workspace/mat3563/logs/run_all.log 2>&1"
set -uo pipefail
source /workspace/mat3563/code/env.sh
cd $R/code
log() { echo "$(date '+%F %T') | $*"; }

all_prepped() {  # $1 = file danh sách drive (chỉ tên drive)
  while read -r d; do
    [ -f "$R/data/kitti_640/${d:0:10}/$d/image_02.npy" ] && [ -f "$R/data/kitti_640/${d:0:10}/$d/image_03.npy" ] || return 1
  done < "$1"
}

train() {  # $1 = GCD, $2 = tên run, còn lại = cờ
  local g=$1 n=$2; shift 2
  [ -f "$R/runs/$n/DONE" ] && { log "bỏ qua $n (đã xong)"; return; }
  mkdir -p $R/runs/$n
  log "GCD$g bắt đầu $n $*"
  ( for try in 1 2 3; do          # crash giữa chừng -> chạy lại, md2.py tự resume từ last.pt
      HIP_VISIBLE_DEVICES=$g $PY md2.py --name $n --workers 8 "$@" >> $R/runs/$n/stdout.log 2>&1
      log "GCD$g kết thúc $n lần $try (exit $?)"
      [ -f "$R/runs/$n/DONE" ] && break; sleep 30
    done
    [ -f "$R/runs/$n/DONE" ] || exit 0
    until [ -f $R/data/gt_eigen.npz ]; do sleep 60; done
    for c in $(cd $R/runs/$n && ls epoch*.pt) last.pt; do
      HIP_VISIBLE_DEVICES=$g $PY eval_kitti.py --run $n --ckpt $c >> $R/runs/$n/eval.log 2>&1
    done
    log "đã đánh giá $n" ) &
}

log "chờ 32 drive train được tiền xử lý"
until all_prepped $R/splits/train_drives.txt; do sleep 60; done
log "drive train sẵn sàng"

# 1) bốn run không cần dữ liệu phụ: chạy ngay
train 0 base_r18
train 1 noauto_r18      --no_automask
train 2 avgreproj_r18   --avg_reproj
train 3 base_r50        --enc resnet50

# 2) tính trước teacher (GCD4–7) và mask (CPU) song song
log "tính teacher DA-V2-L (4 GCD) + mask YOLO11m-seg (16 tiến trình CPU)"
pids=()
for k in 0 1 2 3; do HIP_VISIBLE_DEVICES=$((k + 4)) $PY precompute.py --teacher --shard $k --nshard 4 >> $R/logs/teacher_$k.log 2>&1 & pids+=($!); done
for k in $(seq 0 15); do OMP_NUM_THREADS=4 $PY precompute.py --masks --shard $k --nshard 16 >> $R/logs/masks_$k.log 2>&1 & pids+=($!); done
wait "${pids[@]}"
log "teacher + mask xong: $(grep -l 'DONE shard' $R/logs/teacher_*.log | wc -l)/4 teacher, $(grep -l 'DONE shard' $R/logs/masks_*.log | wc -l)/16 mask"

# 3) bốn run dùng mask / teacher
train 4 motion_r18      --motion_mask
train 5 distill_r18     --distill 0.2
train 6 full_r18        --motion_mask --distill 0.2
train 7 mobile_full     --enc mobilenet_v3_large --motion_mask --distill 0.2

# 4) đánh giá Depth Anything V2 (phương pháp b) khi drive test đã có
log "chờ 28 drive test"
until all_prepped $R/splits/test_drives.txt; do sleep 60; done
[ -f $R/data/gt_eigen.npz ] || { $PY eval_kitti.py --export_gt >> $R/logs/gt.log 2>&1 && log "đã tạo GT Eigen"; }
for s in Small Base Large; do
  [ -f $R/runs/dav2_$s/eval_eigen.json ] || { HIP_VISIBLE_DEVICES=0 $PY eval_kitti.py --dav2 $s >> $R/logs/dav2_$s.log 2>&1 && log "đã đánh giá DA-V2-$s"; }
done

wait
log "TẤT CẢ XONG"
