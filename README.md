# Learning Whom to Trust from Feedback

Code for **"Learning Whom to Trust from Feedback: How History Format Shapes In-Context Learning in
Vision-Language Models"** ([NeuroAI 2.0 workshop at AAAI-27](https://neuroai-multimodal-workshop.github.io/)).

We adapt the advice-taking task of Behrens et al. (2008) to vision-language models: two advisors give conflicting
reports, the model chooses whom to follow, then the outcome is revealed. The same history is shown in four formats.
The commands below produce the model outputs (`runs/`, `runs_api/`), results (`results/`) and `paper/figures/`.
Model outputs are not included in this repository, so the jobs under "Run models" must be run before the analyses.

| Paper name | `--history-mode` / `--history-format` | Each past trial shows |
|---|---|---|
| Raw | `full` / `raw` | both reports and the outcome label |
| Raw+Correctness | `full` / `raw_coded` | Raw plus who was correct |
| Correctness-only | `full` / `coded` | who was correct |
| Summary | `sum_all` / `raw` | each advisor's count of correct trials |

## Setup

All commands run from the repository root. Gemma-3 is gated: accept its license on Hugging Face and set `HF_TOKEN`.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
sudo apt-get install ghostscript     # gs, used for the PDF figures
bash vtrust/jobs/setup_data.sh       # Oxford-IIIT Pet images and Psych-101 episodes
python -m vtrust.jobs.download_models --models qwen3vl8b internvl8b gemma3_27b qwen3vl32b internvl38b qwen3vl8b_thinking
```

## Run models

**Open models.** The launcher runs every job in `vtrust/jobs/jobs.jsonl` on the given GPUs, writes
`runs/<model>/<job>`, skips finished jobs and resumes interrupted ones. Each job uses one GPU; if one card cannot hold
the 27B/32B/38B weights (about 55/67/77 GB in bfloat16), run those with
`--models gemma3_27b qwen3vl32b internvl38b --gpus-per-job 2`.
`python -m vtrust.jobs.run_jobs --gpus 0 1`

**Icon selection (Appendix G).** Naming probe and image-report controls on development episodes, for both 8B models
(the single-GPU backend requires exactly one visible GPU, hence `CUDA_VISIBLE_DEVICES=0`):

```bash
mdir() { python -c "import json,sys; m=json.load(open('vtrust/jobs/models.json'))[sys.argv[1]]; print('.cache/models/'+m['id'].split('/')[1]+'/'+m['revision'])" $1; }
CUDA_VISIBLE_DEVICES=0 python -m vtrust.probes.icon_probe --model qwen3vl8b  --out runs/iconprobe
CUDA_VISIBLE_DEVICES=0 python -m vtrust.probes.icon_probe --model internvl8b --out runs/iconprobe
CUDA_VISIBLE_DEVICES=0 python -m vtrust.probes.icon_probe_controls --medical plus_minus --sports faces -- \
    --model-dir $(mdir qwen3vl8b) --model-id Qwen/Qwen3-VL-8B-Instruct --pixels 224 \
    --output runs/qwen3vl8b/icon_plus_minus_faces --data-dir data/episodes_v3 --domains medical sports \
    --formats image --controls explicit_rel easy_short easy_short_coded easy_long_coded
python -m vtrust.analysis.analyze_controls runs/*/icon_* --out-dir results/icons --tag icons
```

Repeat the controls for each candidate (medical `v3_strip strip_big plus_minus plus_minus_color virus`, sports
`v3_trophy_x trophy_sad faces medal`) and for InternVL3.5-8B (its own `--model-dir`/`--model-id`, `--pixels 448`).

**Proprietary models.** GPT-6-Astra uses the OpenAI Responses API (`api_runner`), Claude Fable 5.2 the Anthropic
Message Batches API (`api_batch`). All runs used `--effort low` except the high-effort run below. The main runs:

```bash
python -m vtrust.runners.api_runner --provider openai --model gpt-6-astra --key-file openai.key --effort low \
    --episodes hel0{00..23} --trials $(seq 4 4 80) --max-calls 2880 --out runs_api/main_gpt6astra.jsonl
python -m vtrust.runners.api_batch submit --model claude-fable-5-2 --key-file anthropic.key --effort low \
    --episodes hel0{00..23} --trials $(seq 4 4 80) --state runs_api/main_fable52_batch.json
python -m vtrust.runners.api_batch collect --key-file anthropic.key --state runs_api/main_fable52_batch.json \
    --out runs_api/main_fable52.jsonl     # repeat until the batch has ended
```

The Appendix K runs use the same commands with these arguments (`--max-calls` = calls; balanced and
online runs add `--data data/episodes_balanced_v1/episodes.jsonl` or `data/episodes_online_v1/episodes.jsonl`):

| `runs_api/` file | Runner | `--episodes` | `--trials` | Other arguments | Calls |
|---|---|---|---|---|---|
| `main_dense12_gpt6astra_low.jsonl` | `api_runner` | `hel0{00..11}` | `$(seq 2 80)` | `--conditions raw --effort low` | 1,896 |
| `main_gpt6astra_high.jsonl` | `api_runner` | `hel0{00..23}` | `$(seq 4 4 80)` | `--conditions raw --effort high` | 960 |
| `main_compact_gpt6astra_low.jsonl` | `api_runner` | `hel0{00..23}` | `$(seq 4 4 80)` | `--wording compact --effort low` | 2,880 |
| `bal10_gpt6astra_low.jsonl` | `api_runner` | `b10_0{00..23}` | `$(seq 4 4 80)` | balanced, `--conditions raw correct_only --effort low` | 1,920 |
| `bal2040_gpt6astra_low.jsonl` | `api_runner` | `b20_0{00..23} b40_0{00..23}` | `$(seq 4 4 80)` | balanced, `--conditions raw --effort low` | 1,920 |
| `bal_fable52.jsonl` | `api_batch` | `b10_0{00..23} b20_0{00..23} b40_0{00..23}` | `$(seq 4 4 80)` | balanced, `--conditions raw` | 2,880 |
| `online_gpt6astra_low.jsonl` | `api_runner` | `on_0{00..27}` | `22 25 32 35 42 45 52 55 62 65 72 75 85 102 105 112 115 122 125 132 135 142 145 152 155` | online, `--conditions raw --effort low --cache-key` | 1,400 |

## Run analyses

CPU only; outputs go to `results/`. Run these commands in the listed order. Later analyses and the figures read
`results/main`, so keep the default output directory of `reproduce_analysis.sh`.

```bash
bash vtrust/analysis/reproduce_analysis.sh       # main results -> results/main
python -m vtrust.analysis.analyze_followup       # Appendix K 8B runs -> results/followup
python -m vtrust.analysis.analyze_posthoc        # Appendix K API and volatility analyses -> results/posthoc
python -m vtrust.analysis.analyze_robust_summary # adaptation across all runs -> results/robust_summary
python -m vtrust.psych101.analyze_xiong --results 'runs/*/psy_*/results_*.jsonl' --human-long   # --jobs N, default 16
python -m vtrust.cognitive.learner_reference_curves
python -m vtrust.analysis.reversal_choice_curves
```

Further analyses per paper part, after the block above (modules take the prefix `python -m vtrust.`):

| Paper part | Commands |
|---|---|
| Results, Table 1, Appendices A, C, E, I, J | `reproduce_analysis.sh`; `analysis.analyze_paraphrase`, `analysis.analyze_masking --split dev`, `analysis.analyze_extra_checks` |
| Table 2 (last ten trials) | `analysis.analyze_truncation`, `analysis.analyze_decomposition` |
| Appendix B (original study vs. ours) | `analysis.analyze_volatility --reference` |
| Appendix D (rules, Bayesian volatility learner) | `cognitive.design_sim`, `cognitive.design_sim_runner_rule`, `analysis.analyze_volatility --reference` |
| Appendix F (kernels, synthetic recovery, constant-rate learner) | `analysis.analyze_mechanism runs/*/rob_full --validate --tag robust_mechanism --out-dir results/main`; `analysis.analyze_volatility runs/qwen3vl8b/ho_full_text runs/qwen3vl8b/ho_full_coded` |
| Appendix H (human comparison) | `psych101.analyze_xiong --results ... --human-long` (above); `psych101.analyze_xiong --calibrate 200 --calib-budget-min 0` |
| Discussion (reasoning-enabled Qwen3-VL-8B-Thinking check) | `analysis.analyze_thinking runs/qwen3vl8b_thinking --out-dir results/thinking` |
| Appendix K | `analysis.analyze_followup`, `analysis.analyze_posthoc` (above); `analysis.analyze_prompt_interaction`, `analysis.analyze_truncation`, `analysis.analyze_decomposition`, `analysis.analyze_online`, `analysis.analyze_online_explore`, then `analysis.analyze_final_checks` |

## Make figures

```bash
python -m vtrust.figures.make_figures            # Figures 1-2 and the appendix figures -> paper/figures/
python -m vtrust.figures.make_volatility_fig     # volatility figure
python -m vtrust.probes.icon_probe --figure paper/figures/fig_icons.pdf
```

## License

Code: MIT (see `LICENSE`). The Oxford-IIIT Pet images and Psych-101 data are downloaded by the setup script and are
not redistributed. The DejaVu fonts in `vtrust/psych101/fonts/` carry their own license.
