#!/usr/bin/env bash
set -euo pipefail
cd ~/CS543-Project/runs/paper-100
root=$PWD
source env/bin/activate
cd upstream
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
for method in checkerboard-mod4; do
  out="$root/$method"
  mkdir -p "$out"
  args=()
  if [[ "$method" == checkerboard-mod4 ]]; then
    args+=(--initialize "$root/checkerboard-mod4/init.pth")
  fi
  torchrun --standalone --nproc_per_node=1 main.py --model vit_tiny --warmup_epochs 17 --epochs 100 --batch_size 64 --lr 2e-3 --update_freq 8 --use_amp true --data_path "$root/data" --data_set CIFAR100 --output_dir "$out" --num_workers 12 --save_ckpt_freq 1 --save_ckpt_num 2 "${args[@]}" 2>&1 | tee -a "$out/console.log"
done
