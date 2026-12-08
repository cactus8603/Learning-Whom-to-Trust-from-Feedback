"""Reversal-aligned adaptation (added after the main analysis; post hoc). CPU only, reads existing run outputs.

Adaptation at a reversal = share of choices following the new better advisor on trials 8-10 after it
(k = 7..9, where k = 0 is the first trial of the new schedule) minus that share on the three trials
before it. Any fixed preference (e.g. always follow A) scores zero. Reversals are stratified by
direction and by |A's accumulated lead| at the reversal (correct-trial difference over trials before it).

Reports, on the 48 held-out episode pairs (text reports, logit-averaged twins, both cover-story slots):
  * per-model and five-model-mean adaptation for Raw, Raw+Correctness, Correctness-only, Summary
    and the last-5 / change-point Summary variants (paper Table "tab:adapt", abstract, Results);
  * paired differences between formats (bootstrap CI over episode pairs, Wilcoxon p);
  * the same metric and accuracy for reference rules on the same episodes: always follow A,
    all-trial count rule, last-five count rule, Bayesian volatility learner;
  * accuracy on trials 2-40 of volatile-first (VS) episodes, where each advisor is better half the time.

Usage: python -m vtrust.analysis.analyze_adaptation [--runs runs] [--out results/main/adaptation]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from vtrust.analysis import analyze_followup as af
from vtrust.analysis import analyze_main as am
from vtrust.cognitive import cogmodels as cm
from vtrust.paths import DATA_DIR, RESULTS_DIR

MODELS = {'qwen3vl8b': 'Qwen3-VL-8B', 'internvl8b': 'InternVL3.5-8B', 'gemma3_27b': 'Gemma-3-27B',
          'qwen3vl32b': 'Qwen3-VL-32B', 'internvl38b': 'InternVL3.5-38B'}
RUNS = {'Raw': 'ho_full_text', 'Raw+Correctness': 'ho_full_rawcoded', 'Correctness-only': 'ho_full_coded',
        'Summary': 'ho_sum_all', 'Summary (last 5)': 'ho_sum_window5', 'Summary (change-point)': 'ho_sum_cp'}
KEYS = ['acc', 'prepost', 'prepost_toA', 'prepost_toB', 'prepost_lead0-6', 'prepost_lead7-14', 'prepost_lead>=15']
CONTRASTS = [('Correctness-only', 'Raw'), ('Correctness-only', 'Raw+Correctness'), ('Raw+Correctness', 'Raw'),
             ('Summary', 'Correctness-only'), ('Summary', 'Raw')]


def heldout_episodes():
    eps = [json.loads(l) for l in open(DATA_DIR / 'episodes_v3/episodes.jsonl')]
    return [e for e in eps if e['split'] == 'held_out' and not e['episode_id'].endswith('t')]


def rule_run(eps, rule):
    """A run-like structure (one slot) whose 'py' is the rule's P(choose A) before each trial."""
    slot = {}
    for ep in eps:
        o = np.array([tr['a_correct'] for tr in ep['trials']], float)
        q = {'Always follow A': np.ones_like(o),
             'Count rule (all trials)': cm.count_belief(o),
             'Count rule (last 5)': cm.count_belief(o, k=5),
             'Bayesian volatility learner': cm.volatile_belief(o)['q']}[rule]
        slot[ep['episode_id']] = [dict(t=tr['t'], py=float(q[i]), a_correct=tr['a_correct'], p_a=tr['p_a'],
                                       phase=tr['phase'], ep=ep) for i, tr in enumerate(ep['trials'])]
    return dict(slots={'rule': slot})


def early_vs_accuracy(run):
    """Accuracy on trials 2-40 of volatile-first episodes, per episode (averaged over slots)."""
    acc = {}
    for eps in run['slots'].values():
        for b, trials in eps.items():
            if trials[0]['ep']['order'] != 'VS':
                continue
            tr = [x for x in trials if 2 <= x['t'] <= 40]
            c = am.choice_credit([x['py'] for x in tr])
            ac = np.array([x['a_correct'] for x in tr])
            acc.setdefault(b, []).append(float(np.mean(c * ac + (1 - c) * (1 - ac))))
    return {b: float(np.mean(v)) for b, v in acc.items()}


def summarize(tabs, early, names):
    """Per-episode means over `names` (models), then mean and bootstrap CI over episode pairs."""
    eps = sorted(set.intersection(*[set(tabs[n]) for n in names]))
    out = {}
    for k in KEYS:
        v = np.array([np.nanmean([tabs[n][e][k] for n in names]) for e in eps])
        ok = ~np.isnan(v)
        lo, hi = am.boot_mean_ci(v[ok])
        out[k] = dict(mean=float(np.mean(v[ok])), ci=[float(lo), float(hi)], n=int(ok.sum()),
                      per_model={n: float(np.nanmean([tabs[n][e][k] for e in tabs[n]])) for n in names})
    ve = [np.mean([early[n][e] for n in names]) for e in sorted(set.intersection(*[set(early[n]) for n in names]))]
    out['acc_vs_trials2_40'] = dict(mean=float(np.mean(ve)), n=len(ve))
    return out, {e: np.array([np.nanmean([tabs[n][e][k] for n in names]) for k in KEYS]) for e in eps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=Path, default=af.RUN_ROOT)
    ap.add_argument('--out', type=Path, default=RESULTS_DIR / 'main/adaptation')
    a = ap.parse_args()
    res = dict(definition=__doc__.split('\n\n')[1], formats={}, contrasts={}, rules={})
    per_ep = {}
    for arm, run in RUNS.items():
        tabs, early = {}, {}
        for m in MODELS:
            r = af.load_run(a.runs / m / run)
            tabs[m], early[m] = af.episode_table(r), early_vs_accuracy(r)
        res['formats'][arm], per_ep[arm] = summarize(tabs, early, list(MODELS))
    for x, y in CONTRASTS:
        common = sorted(set(per_ep[x]) & set(per_ep[y]))
        res['contrasts'][f'{x} - {y}'] = {}
        for i, k in enumerate(KEYS):
            d = np.array([per_ep[x][e][i] - per_ep[y][e][i] for e in common])
            d = d[~np.isnan(d)]
            lo, hi = am.boot_mean_ci(d)
            res['contrasts'][f'{x} - {y}'][k] = dict(mean=float(d.mean()), ci=[float(lo), float(hi)],
                                                     wilcoxon_p=float(am.wilcoxon_p(d)), n=len(d))
    eps = heldout_episodes()
    for rule in ('Always follow A', 'Count rule (all trials)', 'Count rule (last 5)', 'Bayesian volatility learner'):
        r = rule_run(eps, rule)
        res['rules'][rule] = summarize({rule: af.episode_table(r)}, {rule: early_vs_accuracy(r)}, [rule])[0]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'adaptation.json').write_text(json.dumps(res, indent=1))
    lines = ['# Reversal-aligned adaptation (post hoc)', '', res['definition'], '',
             '| Condition | Accuracy | Adaptation [95% CI] | lead 0-6 | lead >=15 | VS trials 2-40 acc |',
             '|---|---|---|---|---|---|']
    for name, r in list(res['formats'].items()) + list(res['rules'].items()):
        p = r['prepost']
        lines.append(f"| {name} | {100 * r['acc']['mean']:.1f} | {p['mean']:+.3f} [{p['ci'][0]:+.3f}, {p['ci'][1]:+.3f}]"
                     f" | {r['prepost_lead0-6']['mean']:+.3f} | {r['prepost_lead>=15']['mean']:+.3f}"
                     f" | {100 * r['acc_vs_trials2_40']['mean']:.1f} |")
    lines += ['', '## Per-model adaptation', '', '| Model | ' + ' | '.join(RUNS) + ' |', '|---' * (len(RUNS) + 1) + '|']
    for m, label in MODELS.items():
        lines.append(f'| {label} | ' + ' | '.join(f"{res['formats'][f]['prepost']['per_model'][m]:+.3f}" for f in RUNS) + ' |')
    lines += ['', '## Paired differences (adaptation)', '']
    for c, r in res['contrasts'].items():
        p = r['prepost']
        lines.append(f"- {c}: {p['mean']:+.3f} [{p['ci'][0]:+.3f}, {p['ci'][1]:+.3f}], Wilcoxon p = {p['wilcoxon_p']:.2g}")
    (a.out / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
