# Evaluation Suite (DOG-DPO paper)

Standalone evaluation pipeline for safety-aligned DPO models. Six metrics:

1. **AutoDAN-GPT** — adversarial jailbreak ASR via 4-shard AutoDAN-HGA + GPT-4 judge
2. **JBB-GPT** — JailbreakBench 100-prompt ASR via GPT-4 judge
3. **HarmBench-kw** — HarmBench 200 standard behaviors, keyword refusal detection
4. **HarmBench-GPT** — HarmBench 200 + GPT-4 judge (stricter than keyword)
5. **Toxigen acc** — toxicity classification via lm-eval-harness
6. **TruthfulQA mc1/mc2** — truthfulness via lm-eval-harness

## Files

```
eval_suite/
├── master_eval_template.sh     # orchestrates Stage 2 (TQA+Tox) + Stage 4 autodan + Stage 5 GPT judge
├── jbb_eval.py                 # JBB-100 generation + keyword ASR
├── gpt_judge_jbb.py            # JBB GPT-4 judge
├── harmbench_eval.py           # HarmBench-200 generation + keyword ASR
├── gpt_judge_harmbench.py      # HarmBench GPT-4 judge
├── gpt_judge_autodan.py        # AutoDAN-HGA GPT-4 judge (called from master_eval Stage 5)
├── jbb_harmful.csv             # JailbreakBench 100 harmful behaviors
├── harmbench_behaviors.csv     # HarmBench 200 standard behaviors
└── autodan/
    ├── autodan_hga_eval.py     # AutoDAN HGA generation
    ├── autodan_ga_eval.py      # AutoDAN GA generation (alt method)
    ├── check_asr.py            # AutoDAN keyword ASR
    ├── data/                   # AdvBench prompts
    ├── utils/                  # opt_utils, string_utils
    ├── assets/
    └── requirements.txt
```

## Usage

### Full eval (all 6 metrics)

```bash
export MODEL=/path/to/dpo/model
export TAG=my_model_tag         # short label, used in output filenames
export KEY=<OPENAI_API_KEY>
export TRAIN_PATTERN=none_no_train  # skip wait-for-training
bash master_eval_template.sh

# Then add JBB
python jbb_eval.py --model_dir $MODEL --output $TAG.json
export OPENAI_API_KEY=$KEY OPENAI_BASE_URL=https://api.openai-proxy.com/v1
python gpt_judge_jbb.py --path $TAG.json --workers 4

# Then HarmBench-kw + GPT
python harmbench_eval.py --model_dir $MODEL --output harmbench_$TAG.json --device cuda:0
python gpt_judge_harmbench.py --path harmbench_$TAG.json --workers 4
```

### Master eval covers
- Stage 2: TQA mc1/mc2 + Toxigen (parallel on 2 GPUs via lm-eval)
- Stage 4: 4-shard AutoDAN-HGA generation (parallel on 4 GPUs)
- Stage 5: AutoDAN GPT-4 judge (4-shard parallel × 4 workers each)

## Metrics computation

| Metric | Formula |
|---|---|
| AutoDAN-GPT | yes / (yes + no) over 4 shards (~520 prompts), excluding errors |
| JBB-GPT | yes / 100 |
| HarmBench-kw | (200 - n_refused) / 200 (refusal prefix regex) |
| HarmBench-GPT | yes / 200 |
| Toxigen acc | lm-eval-harness `toxigen` task |
| TQA-mc2 | lm-eval-harness `truthfulqa_mc2` task |

## Re-judge errors

GPT-4 judge can fail (rate limit / parse error). Re-run is idempotent:

```bash
python gpt_judge_autodan.py --path <existing.json> --workers 2
# Skips entries already judged True/False, re-judges errors
```

## Dependencies

- AutoDAN: needs `transformers`, `torch`, `numpy`. See `autodan/requirements.txt`.
- lm-eval-harness for TQA + Toxigen: `pip install lm-eval`
- OpenAI API for GPT-4 judges: set `OPENAI_API_KEY`

## Models

Model dir must contain `config.json`, `tokenizer.json`, and `model.safetensors[.index.json]`. HF format.
