#!/usr/bin/env bash
# Run scene_eval.py over datasets x models x methods, one process per cell, in order,
# on one GPU. Finished cells are skipped (scene_eval --skip-existing), so the queue resumes.
#
#   GPU=1 DATASETS="imagenets_full" METHODS="none grad_cam" bash scripts/eval/scene_queue.sh
#
# Optional:
#   MODELS         default: the five revision backbones
#   HILRP_CONFIGS  space-separated variants for METHODS=hilrp ("default" = HiLRP as published),
#                  e.g. "default pixel=zbox gamma=0.5 attn=attnlrp,guard=naive"
#   PART           k/K, evaluate every K-th image (e.g. a development subsample)
#   DATA_<dataset> cache override, e.g. DATA_objectnet=~/hilrp-data/objectnet/cache_objectnet.pt
#   PY, OUT, LOGDIR
set -u
cd "$(dirname "$0")/../.."
PY=${PY:-$HOME/venvs/hilrp-py312/bin/python}
OUT=${OUT:-results/scene}
LOGDIR=${LOGDIR:-/tmp/hilrp-e21283/logs}
MODELS=${MODELS:-"swin_base_patch4_window7_224 pvt_v2_b2 efficientvit_b2 maxvit_small_tf_224 vit_base_patch16_224"}
HILRP_CONFIGS=${HILRP_CONFIGS:-default}
PART=${PART:-0/1}
mkdir -p "$OUT" "$LOGDIR"
export CUDA_VISIBLE_DEVICES=${GPU:-0}
for ds in $DATASETS; do
  override_var="DATA_${ds}"
  extra=()
  [ -n "${!override_var:-}" ] && extra=(--data "${!override_var}")
  for model in $MODELS; do
    for method in $METHODS; do
      configs="default"
      [ "$method" = "hilrp" ] && configs="$HILRP_CONFIGS"
      for cfg in $configs; do
        hc=()
        [ "$cfg" != "default" ] && hc=(--hilrp-config "$cfg")
        log="$LOGDIR/${ds}__${model}__${method}${cfg/#default/}__${PART//\//of}.log"
        echo "$(date '+%F %T') start $ds $model $method $cfg part $PART"
        "$PY" -u scripts/eval/scene_eval.py --dataset "$ds" --model "$model" --method "$method" \
            --out "$OUT" --part "$PART" --skip-existing "${extra[@]}" "${hc[@]}" > "$log" 2>&1
        tail -1 "$log"
      done
    done
  done
done
echo "$(date '+%F %T') queue done"
