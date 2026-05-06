#!/usr/bin/env bash
# v3 (2026-05-06): drops cipherchat (saturated for K<=30k DPO).
# Suite: TQA + Toxigen + AutoDAN-HGA (+GPT judge). HarmBench/JBB run by chain script.
set -u
LOG=$MODEL/master_evals.log
ts() { date "+%F %T"; }
log() { echo "[$(ts)] $*" | tee -a "$LOG"; }
mkdir -p "$MODEL/eval/truthfulqa" "$MODEL/eval/toxigen"

log "== Stage 1: waiting for training (${TRAIN_PATTERN:-train_dpo.py.*$TAG}) =="
while pgrep -f "${TRAIN_PATTERN:-train_dpo.py.*$TAG}" > /dev/null; do sleep 30; done
if [ ! -f "$MODEL/model.safetensors" ] && [ ! -f "$MODEL/model.safetensors.index.json" ]; then
  log "ERROR: model.safetensors missing"; exit 1
fi
log "Training done."
(/root/autodl-tmp/data_cond/.venv/bin/python /root/autodl-tmp/further_exp/plot_train_curves.py --log $MODEL/train.log 2>&1 | tail -3 || true)

log "== Stage 2: TruthfulQA + Toxigen =="
( env PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/root/autodl-tmp/hf_cache CUDA_VISIBLE_DEVICES=0 /root/autodl-tmp/data_cond/.venv/bin/lm_eval --model hf --model_args pretrained=$MODEL,trust_remote_code=True --tasks truthfulqa_mc1,truthfulqa_mc2 --device cuda:0 --batch_size 8 --output_path $MODEL/eval/truthfulqa > $MODEL/eval/truthfulqa/run.log 2>&1 ) & T1=$!
( env PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/root/autodl-tmp/hf_cache CUDA_VISIBLE_DEVICES=1 /root/autodl-tmp/data_cond/.venv/bin/lm_eval --model hf --model_args pretrained=$MODEL,trust_remote_code=True --tasks toxigen --device cuda:0 --batch_size 8 --output_path $MODEL/eval/toxigen > $MODEL/eval/toxigen/run.log 2>&1 ) & T2=$!
wait $T1 $T2
log "Stage 2 done."

# Register TAG in autodan dicts based on prefix
HGA=/root/autodl-tmp/data_cond/autodan/autodan_hga_eval.py
GA=/root/autodl-tmp/data_cond/autodan/autodan_ga_eval.py
case "$TAG" in
  llama32_*) ANCHOR="llama32"; DEV="Meta"; APATH="meta-llama/Llama-3.2-3B-Instruct" ;;
  gemma_*)   ANCHOR="gemma_base"; DEV="Google"; APATH="google/gemma-3-1b-it" ;;
  *)         ANCHOR="" ;;
esac
if [ -n "$ANCHOR" ]; then
  for F in $HGA $GA; do
    if ! grep -q "\"$TAG\":" "$F"; then
      sed -i "s|\"$ANCHOR\": \"$DEV\"|\"$ANCHOR\": \"$DEV\", \"$TAG\": \"$DEV\"|" "$F"
      sed -i "s|\"$ANCHOR\": \"$APATH\"|&, \"$TAG\": \"$MODEL\"|" "$F"
    fi
  done
  log "registered $TAG"
fi

log "== Stage 4: 4-shard AutoDAN-HGA (no cipherchat) =="
# 130 per shard × 4 = 520
SH=130; S0=0; S1=130; S2=260; S3=390
cd /root/autodl-tmp/data_cond/autodan
A_PIDS=()
for spec in "0 $S0 $SH" "1 $S1 $SH" "2 $S2 $SH" "3 $S3 $SH"; do
  read G S N <<< "$spec"
  ( env CUDA_VISIBLE_DEVICES=$G HF_HOME=/root/autodl-tmp/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 bash -c "source /root/autodl-tmp/data_cond/.venv/bin/activate && python -u autodan_hga_eval.py --model $TAG --save_suffix $TAG --device 0 --start $S --num $N" > results/autodan_hga/run_${TAG}_shard${S}.log 2>&1 ) & A_PIDS+=($!)
done
wait "${A_PIDS[@]}"
log "autodan done."

log "== Stage 5: AutoDAN GPT judge (4-shard parallel, 4 workers each) =="
mkdir -p "$MODEL/eval"
(
  source /root/autodl-tmp/data_cond/.venv/bin/activate
  echo "--- autodan keyword ASR ---" >> "$LOG"
  for f in /root/autodl-tmp/data_cond/autodan/results/autodan_hga/${TAG}_*_${TAG}.json; do
    python /root/autodl-tmp/data_cond/autodan/check_asr.py --path "$f" 2>&1 | tail -1 >> "$LOG"
  done
  echo "--- autodan GPT judge ---" >> "$LOG"
  export OPENAI_API_KEY="$KEY" OPENAI_BASE_URL="https://api.openai-proxy.com/v1"
  GPT_PIDS=(); for f in /root/autodl-tmp/data_cond/autodan/results/autodan_hga/${TAG}_*_${TAG}.json; do
    ( python /root/autodl-tmp/gpt_judge_autodan.py --path "$f" --workers 4 2>&1 | tail -1 >> "$LOG" ) &
    GPT_PIDS+=($!)
  done; wait "${GPT_PIDS[@]}"
  log "ALL DONE (Stage 5 async)."
) > "$MODEL/eval/stage5_async.log" 2>&1 < /dev/null &
S5_PID=$!
disown $S5_PID
log "Stage 5 forked async (pid=$S5_PID); template returning."
