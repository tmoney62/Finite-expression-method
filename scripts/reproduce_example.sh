#!/usr/bin/env bash
# Minimal single-GPU reproduction helper (Poisson, dim=10, shortened for smoke testing).
# For full paper results, use epoch=1000 and run 6 independent trials per dimension.
set -euo pipefail

EXAMPLE="${1:-poisson}"
DIM="${2:-10}"
GPU="${3:-0}"
EPOCH="${4:-1000}"

case "$EXAMPLE" in
  poisson)
    cd "$(dirname "$0")/../fex/Poisson"
    python controller_poisson.py \
      --epoch "$EPOCH" --bs 10 --greedy 0.1 --gpu "$GPU" \
      --ckpt "reproduce_dim${DIM}" --tree depth2_sub --random_step 3 \
      --lr 0.002 --dim "$DIM" --base 200000 --left -1 --right 1 \
      --domainbs 5000 --bdbs 1000
    ;;
  schrodinger)
    cd "$(dirname "$0")/../fex/Schrodinger"
    python controller_cubic_sh_firstdeflation_thenintegral.py \
      --epoch "$EPOCH" --bs 10 --greedy 0.1 --gpu "$GPU" \
      --ckpt "reproduce_dim${DIM}" --tree depth2_sub --random_step 3 \
      --lr 0.002 --dim "$DIM" --base 200000 --left -1 --right 1 \
      --domainbs 2000 --intbs 10000
    ;;
  conservation)
    cd "$(dirname "$0")/../fex/Conservationlaw"
    python controller_conservative.py \
      --epoch "$EPOCH" --bs 10 --greedy 0.1 --gpu "$GPU" \
      --ckpt "reproduce_dim${DIM}" --tree depth2_sub --random_step 3 \
      --lr 0.002 --dim "$DIM" --base 200000 --left -1 --right 1 \
      --domainbs 20000 --bdbs 4000
    ;;
  nn-poisson)
    cd "$(dirname "$0")/../nn/Poisson"
    python train.py \
      --gpu-id "$GPU" --trainbs 5000 --bdbs 1000 --optim adam --lr 0.001 \
      --iters 15000 --dim "$DIM" --checkpoint "reproduce_dim${DIM}" \
      --weight 100 --left -1 --right 1
    ;;
  *)
    echo "Usage: $0 {poisson|schrodinger|conservation|nn-poisson} [dim] [gpu] [epoch]"
    exit 1
    ;;
esac
