# Learning Whom to Trust from Feedback

Code for **"Learning Whom to Trust from Feedback: How History Format Shapes In-Context Learning in
Vision-Language Models"** ([NeuroAI 2.0 workshop at AAAI-27](https://neuroai-multimodal-workshop.github.io/)).

Paper: coming soon

This release contains the episode generators and seeds, the generated episode files, the prompts, the runners and
the analysis code. Model outputs and analysis results are not included; they are produced by running the jobs
and scripts below.

We adapt the advice-taking task of Behrens et al. (2008) to vision-language models (VLMs). On every trial two
advisors give conflicting reports, the model chooses whom to follow, and the true outcome is then revealed. The
same history is shown in four formats:

| Paper name | `--history-mode` / `--history-format` | Each past trial shows |
|---|---|---|
| Raw | `full` / `raw` | both reports and the outcome label |
| Raw+Correctness | `full` / `raw_coded` | Raw plus who was correct |
| Correctness-only | `full` / `coded` | who was correct |
| Summary | `sum_all` / `raw` | each advisor's count of correct trials |

## Layout

```
data/                       generated episode sets (main, pilot, robustness, balanced, online-volatility) and the
                            Oxford-IIIT Pet selection manifests; the setup script adds the Psych-101 episodes
vtrust/                     Python package (run modules from the repository root with `python -m vtrust.<...>`)
  paths.py                  shared locations of data/, runs/, runs_api/ and results/
  episodes/                 episode generators and the Oxford-IIIT Pet image selection
  task/                     cover stories, icons and prompt wording (scenarios.py); change-point history
                            controller (controller.py)
  runners/                  main runner (run_volatile.py), control and reasoning-mode runners, model backend,
                            proprietary-model runners (OpenAI Responses API, Anthropic Message Batches)
  probes/                   prompt-wording, history-layout, masking and icon probes (wrap the main runner)
  cognitive/                count rules, change-point rule, Bayesian volatility learner, delta rule, rule simulations
  analysis/                 analyses and reproduce_analysis.sh (main analyses from model outputs, CPU only)
  figures/                  paper figures
  psych101/                 changing-bandit comparison with human data (Psych-101, Xiong et al. 2023)
  jobs/                     model registry, model download, data setup, job list and launcher
tests/                      unit tests
```

Model outputs go to `runs/<model>/<job>` (open models) and `runs_api/` (proprietary models), analysis outputs to
`results/` and figures to `paper/figures/`. None of these are included.

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
bash vtrust/jobs/setup_data.sh     # Oxford-IIIT Pet and Psych-101 downloads, episode checks
python -m vtrust.jobs.download_models --models qwen3vl8b internvl8b gemma3_27b qwen3vl32b internvl38b qwen3vl8b_thinking
```

All commands run from the repository root. `vtrust/jobs/models.json` pins the Hugging Face revision of every
model. Gemma-3 is gated and needs an HF token with the license accepted.

## Running the models

`vtrust/jobs/jobs.jsonl` lists every open-model run used in the paper except the icon-selection probes of Appendix G
(below). The launcher assigns jobs to the given GPUs, resumes interrupted jobs, writes to `runs/<model>/<job>` and
exits with a nonzero status if any job failed:

```bash
python -m vtrust.jobs.run_jobs --gpus 0 1 --tier 1    # core held-out runs first
python -m vtrust.jobs.run_jobs --gpus 0 1             # all jobs
```

**Icon selection (Appendix G; development episodes, Qwen3-VL-8B and InternVL3.5-8B only).** The single-image naming
probe draws every icon variant and asks for each answer word under both answer orders:

```bash
python -m vtrust.probes.icon_probe --model qwen3vl8b  --out runs/iconprobe
python -m vtrust.probes.icon_probe --model internvl8b --out runs/iconprobe
```

The image-report controls are rerun once per candidate pair with `icon_probe_controls`, which swaps in the variants
and then runs `run_controls` unchanged. Medical variants: `v3_strip` (original), `strip_big`, `plus_minus`
(selected), `plus_minus_color`, `virus`; sports variants: `v3_trophy_x` (original), `trophy_sad`, `faces` (selected),
`medal`. The four controls are described accuracy (`explicit_rel`), a short easy Raw history (`easy_short`) and short
and long easy Correctness-only histories (`easy_short_coded`, `easy_long_coded`). For example (InternVL3.5-8B uses
`--pixels 448` and its own checkpoint):

```bash
python -m vtrust.probes.icon_probe_controls --medical plus_minus --sports faces -- \
    --model-dir .cache/models/Qwen3-VL-8B-Instruct/<revision> --model-id Qwen/Qwen3-VL-8B-Instruct \
    --output runs/qwen3vl8b/icon_plus_minus_faces --data-dir data/episodes_v3 --pixels 224 \
    --domains medical sports --formats image --controls explicit_rel easy_short easy_short_coded easy_long_coded
```

**Proprietary models.** GPT-6-Astra is queried with `vtrust.runners.api_runner` and Claude Fable 5.2 with
`vtrust.runners.api_batch` (Message Batches API), using your own key file (`--key-file`). These calls cost API
credit. The runner stops after `--max-calls` calls (default 200), so set it to the size of the run. Without
`--effort`, the runner uses the lowest reasoning effort the API accepts and records it (`low` for all paper runs).
The main analysis (`analyze_api_behavior`) reads exactly `runs_api/main_gpt6astra.jsonl` and
`runs_api/main_fable52.jsonl`: held-out pairs `hel000`-`hel023` with both counterbalanced copies, trials 4, 8, ..., 80
and the three formats Raw, Correctness-only and Summary (2,880 calls each):

```bash
python -m vtrust.runners.api_runner --provider openai --model gpt-6-astra --key-file KEY \
    --episodes hel0{00..23} --trials $(seq 4 4 80) --max-calls 2880 --out runs_api/main_gpt6astra.jsonl
python -m vtrust.runners.api_batch submit --model claude-fable-5-2 --key-file KEY \
    --episodes hel0{00..23} --trials $(seq 4 4 80) --state runs_api/main_fable52_batch.json
python -m vtrust.runners.api_batch collect --key-file KEY --state runs_api/main_fable52_batch.json \
    --out runs_api/main_fable52.jsonl     # repeat until the batch has ended
```

The post-review runs (Appendix K) add the following files; arguments not listed are as in the main GPT-6-Astra
command (`--provider openai --model gpt-6-astra --key-file KEY`), and `--max-calls` equals the number of calls.

| File | Episodes (`--data`, `--episodes`) | Trials | Other arguments | Calls |
|---|---|---|---|---|
| `main_dense12_gpt6astra_low.jsonl` | main set, `hel0{00..11}` | `$(seq 2 80)` | `--conditions raw --effort low` | 1,896 |
| `main_gpt6astra_high.jsonl` | main set, `hel0{00..23}` | `$(seq 4 4 80)` | `--conditions raw --effort high` | 960 |
| `main_compact_gpt6astra_low.jsonl` | main set, `hel0{00..23}` | `$(seq 4 4 80)` | `--wording compact --effort low` | 2,880 |
| `bal10_gpt6astra_low.jsonl` | `data/episodes_balanced_v1/episodes.jsonl`, `b10_0{00..23}` | `$(seq 4 4 80)` | `--conditions raw correct_only --effort low` | 1,920 |
| `bal2040_gpt6astra_low.jsonl` | `data/episodes_balanced_v1/episodes.jsonl`, `b20_0{00..23} b40_0{00..23}` | `$(seq 4 4 80)` | `--conditions raw --effort low` | 1,920 |
| `bal_fable52.jsonl` (`api_batch`, Claude Fable 5.2) | `data/episodes_balanced_v1/episodes.jsonl`, `b10_0{00..23} b20_0{00..23} b40_0{00..23}` | `$(seq 4 4 80)` | `--conditions raw` | 2,880 |
| `online_gpt6astra_low.jsonl` | `data/episodes_online_v1/episodes.jsonl`, `on_0{00..27}` | `22 25 32 35 42 45 52 55 62 65 72 75 85 102 105 112 115 122 125 132 135 142 145 152 155` | `--conditions raw --effort low --cache-key` | 1,400 |

The main set is `data/episodes_v3/episodes.jsonl` (the default `--data`). The online-volatility reserve pairs
`on_r000` and `on_r001` were used only for a pilot and are never analysed.

## Analyses

```bash
bash vtrust/analysis/reproduce_analysis.sh        # main analyses -> results/main
python -m pytest -q                               # unit tests
```

The paper figures need a few further analyses. Their default paths match the commands below:

```bash
python -m vtrust.cognitive.learner_reference_curves       # results/main/learner_reference.json
python -m vtrust.analysis.reversal_choice_curves          # results/main/reversal_choice_curves.json
python -m vtrust.analysis.analyze_robust_summary          # results/robust_summary/ (Figure 1 adaptation panel)
python -m vtrust.psych101.analyze_xiong --results 'runs/*/psy_*/results_*.jsonl' --human-long
                                                          # results/psych101/analysis.json (human figure)
python -m vtrust.analysis.analyze_posthoc                 # results/posthoc/ (volatility figure)
python -m vtrust.figures.make_figures                     # Figure 1 and the other figures -> paper/figures/
python -m vtrust.figures.make_volatility_fig              # volatility figure
python -m vtrust.probes.icon_probe --figure paper/figures/fig_icons.pdf   # icon figure (no model needed)
```

`analyze_robust_summary` and `analyze_posthoc` also read the robustness, post-review and API runs. To redraw only
Figure 1, use `python -m vtrust.figures.make_teaser`.

Each analysis module documents its inputs, outputs and usage in its header. Analyses of the post-review
experiments (`analyze_followup`, `analyze_posthoc`, `analyze_online` and others) are post hoc.

## Where each part of the paper comes from

Paths are relative to `vtrust/`. Run settings for every open-model run are in `jobs/jobs.jsonl`.

| Paper part | Runs | Analyses and figures |
|---|---|---|
| Episodes (Appendix B) | `episodes/generate_episodes.py`, `generate_robust.py`, `generate_balanced.py`, `generate_online.py` | |
| Main results (Results; Appendices C, E, F) | `runners/run_volatile.py` | `analysis/reproduce_analysis.sh` (`analyze_main.py`, `analyze_mechanism.py`, `analyze_controls.py`, `analyze_adaptation.py`), `analysis/analyze_cogmodels.py`; figures: `figures/make_teaser.py`, `make_figures.py`, `figure_*.py` (prerequisites: `cognitive/learner_reference_curves.py`, `analysis/reversal_choice_curves.py`, `analysis/analyze_robust_summary.py`) |
| Control conditions and icons (Appendices C, G) | `runners/run_controls.py`, `probes/icon_probe.py`, `probes/icon_probe_controls.py` | `analysis/analyze_controls.py` |
| Rule simulations and Bayesian volatility learner (Appendix D) | none (no VLM) | `cognitive/design_sim.py`, `design_sim_runner_rule.py`, `cogmodels.py`, `learner_reference_curves.py`, `analysis/analyze_volatility.py --reference` |
| Human comparison (Appendix H) | `psych101/run_xiong.py` | `psych101/analyze_xiong.py` (`--results ... --human-long`), `figures/figure_dynamics.py` (protocol: `psych101/PROTOCOL.md`) |
| Robustness, prompt wording and masking (Appendix I) | `probes/paraphrase_probe.py`, `probes/masking_probe.py` | `analysis/analyze_robust_summary.py`, `analyze_paraphrase.py`, `analyze_masking.py`, `analyze_extra_checks.py` |
| Readouts, reasoning mode and proprietary models (Appendix J) | `runners/run_thinking.py`, `runners/api_runner.py`, `runners/api_batch.py` | `analysis/analyze_thinking.py`, `analyze_readout_sensitivity.py`, `analyze_api_behavior.py` |
| Post-review experiments (Table 2; Appendix K) | `runners/run_volatile.py`, `probes/layout_probe.py`, `probes/paraphrase_probe.py`, `runners/api_runner.py`, `runners/api_batch.py` | `analysis/analyze_followup.py`, `analyze_truncation.py`, `analyze_decomposition.py`, `analyze_prompt_interaction.py`, `analyze_posthoc.py`, `analyze_online.py`, `analyze_online_explore.py`, `analyze_final_checks.py`; `figures/make_volatility_fig.py` |

The main proprietary-model runs are `runs_api/main_gpt6astra.jsonl` and `runs_api/main_fable52.jsonl`; the other
`runs_api/` files are the post-review runs listed under Running the models.

## Citation

```bibtex
@inproceedings{whomtotrust2027,
  title     = {Learning Whom to Trust from Feedback: How History Format Shapes In-Context Learning in Vision-Language Models},
  booktitle = {Proceedings of the NeuroAI 2.0 Workshop at AAAI-27},
  year      = {2027}
}
```

## Licenses

Code: MIT License (see `LICENSE`). Oxford-IIIT Pet images and Psych-101 data are downloaded by the setup script and are not
redistributed here. DejaVu fonts in `vtrust/psych101/fonts/` carry their own license.
