"""Exploratory analysis of masking_probe.py (development episodes, text reports, choice readout).

Per model (runs/<model>/: development split dev_full_text, dev_full_rawcoded, dev_full_coded, dev_sum_all and
mask_*; held-out split ho_full_text, ho_full_rawcoded, ho_full_coded, ho_sum_all and ho_mask_*):
twin-averaged episode accuracy (t >= 2) for the raw, raw-plus-correctness, correctness-coded and summary
histories and the three masked histories, paired
episode contrasts with bootstrap CIs, the 2x2 (reports shown/masked x outcome shown/masked; all four with the
correctness statement) main effects and interaction, and the integration-kernel copy weight and the
copy-previous-outcome kappa per arm (analyze_mechanism.py).

The development jobs in vtrust/jobs/jobs.jsonl cover the original-prompt runs (dev_full_text, dev_full_rawcoded,
dev_full_coded, dev_sum_all) and the masked runs (mask_*) for the two 8B models only, so --split dev reports other
models only if such runs are present. With --partial, an arm without twin-complete trials is skipped (with a note).

Usage: python -m vtrust.analysis.analyze_masking [--split dev|ho] [--out-dir results/masking_<split>] [--partial]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from vtrust.analysis import analyze_main as am
from vtrust.paths import RESULTS_DIR, RUNS_DIR, module_env

RUN_ROOT = RUNS_DIR
MODELS = {'qwen3vl8b': 'Qwen3-VL-8B', 'internvl8b': 'InternVL3.5-8B', 'qwen3vl32b': 'Qwen3-VL-32B',
          'internvl38b': 'InternVL3.5-38B', 'gemma3_27b': 'Gemma-3-27B'}
BASE = {'A': 'dev_full_text', 'A+': 'dev_full_rawcoded', 'B': 'dev_full_coded', 'C': 'dev_sum_all'}
MASKED = ('rep_ok', 'out_ok', 'mask_ok')
ARM = {'A': 'A|full|text', 'A+': 'A+|full|text', 'B': 'B|full|text', 'C': 'C|sum_all|text',
       **{m: f'{m}|full|text' for m in MASKED}}
# (name, minuend, subtrahend)
CONTRASTS = [('A+ - A', 'A+', 'A'), ('B - A', 'B', 'A'), ('B - A+', 'B', 'A+'),
             ('mask_ok - B   (length/layout)', 'mask_ok', 'B'),
             ('rep_ok - A+   (hide outcome)', 'rep_ok', 'A+'),
             ('out_ok - A+   (hide reports)', 'out_ok', 'A+'),
             ('mask_ok - A+  (hide both)', 'mask_ok', 'A+')]
LABELS = {'A': 'raw', 'A+': 'raw+correct', 'B': 'coded', 'C': 'summary', 'rep_ok': 'reports+correct',
          'out_ok': 'outcome+correct', 'mask_ok': 'masked+correct'}


def dirs_for(m, split='dev', root=RUN_ROOT):
    base = {k: v.replace('dev_', f'{split}_', 1) for k, v in BASE.items()}
    pre = '' if split == 'dev' else f'{split}_'
    d = {k: Path(root) / m / v for k, v in base.items()}
    d.update({k: Path(root) / m / f'{pre}mask_{k}' for k in MASKED})
    return {k: v for k, v in d.items() if v.exists() and any(v.glob('results_*'))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', type=Path, help='default: results/masking_<split>')
    ap.add_argument('--partial', action='store_true')
    ap.add_argument('--root', type=Path, default=RUN_ROOT, help='run root (runs/<model>/<job>)')
    ap.add_argument('--split', default='dev', choices=['dev', 'ho'])
    a = ap.parse_args()
    a.out_dir = a.out_dir or RESULTS_DIR / f'masking_{a.split}'
    found = {}
    for m in MODELS:
        D = dirs_for(m, a.split, a.root)
        if not a.partial:
            D = {k: v for k, v in D.items() if any(v.glob('_COMPLETE*'))}
        if len(D) >= 2:
            found[m] = D
    if not found:
        msg = (f'no model has at least two {"" if a.partial else "complete "}{a.split} runs '
               f'({", ".join(BASE.values()) if a.split == "dev" else "ho_full_*, ho_sum_all"}, mask_*) under {a.root}; '
               'run the jobs first')
        if not a.partial:
            raise SystemExit(f'analyze_masking: {msg}')
        print(f'warning: {msg}', file=sys.stderr)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    out, lines = {}, []
    for m, D in found.items():
        name = MODELS[m]
        rows, _ = am.load_rows(list(D.values()), strict=not a.partial)
        rows = [r for r in rows if r['readout'] == 'choice']
        paired = am.pair_trials(rows, strict=not a.partial)
        group = sorted({c[:4] for c in paired})
        assert len(group) == 1, group      # one model x dataset x split x readout
        if a.partial:   # an arm without twin-complete trials would empty the common mask: skip it
            present = {c[4] for c in paired if c[:4] == group[0]}
            for k in [k for k in D if ARM[k] not in present]:
                print(f'{name}: skipping arm {LABELS[k]} (no twin-complete trials)', file=sys.stderr)
                del D[k]
        arms = [ARM[k] for k in D]
        per = am.arm_metrics(paired, group[0], arms, 'all', strict=not a.partial)
        acc = {k: {b: v['acc'] for b, v in per[ARM[k]].items()} for k in D}
        res = dict(acc={k: float(np.mean(list(v.values()))) for k, v in acc.items()}, contrasts={})
        for cname, x, y in CONTRASTS:
            if x in acc and y in acc:
                t = am.paired_test(acc[y], acc[x])
                res['contrasts'][cname] = dict(mean=t['mean'], ci95=t['ci95'], p=t['p_wilcoxon'], n=t['n'])
        if all(k in acc for k in ('A+', 'rep_ok', 'out_ok', 'mask_ok')):
            eps = sorted(set.intersection(*[set(acc[k]) for k in ('A+', 'rep_ok', 'out_ok', 'mask_ok')]))
            v = {k: np.array([acc[k][b] for b in eps]) for k in ('A+', 'rep_ok', 'out_ok', 'mask_ok')}
            fx = {'hide outcome (main)': (v['rep_ok'] + v['mask_ok'] - v['A+'] - v['out_ok']) / 2,
                  'hide reports (main)': (v['out_ok'] + v['mask_ok'] - v['A+'] - v['rep_ok']) / 2,
                  'interaction': v['mask_ok'] - v['out_ok'] - v['rep_ok'] + v['A+'],
                  'outcome minus reports effect': (v['rep_ok'] - v['out_ok'])}   # = hide-outcome main - hide-reports main
            for k, d in fx.items():
                res['contrasts'][k] = dict(mean=float(d.mean()), ci95=am.boot_mean_ci(d, 10000, 0),
                                           p=am.wilcoxon_p(d), n=len(d))
        # mechanism: copy weight and kappa per arm
        tag = f'mech_{m}'
        with open(a.out_dir / f'log_{tag}.txt', 'w') as log:
            subprocess.run([sys.executable, '-m', 'vtrust.analysis.analyze_mechanism', *map(str, D.values()),
                            '--out-dir', str(a.out_dir), '--tag', tag, *(['--partial'] if a.partial else [])],
                           stdout=log, stderr=log, env=module_env())
        kj = a.out_dir / f'{tag}.json'
        K = json.loads(kj.read_text()) if kj.exists() else {}
        res['copy_w'], res['copy_kappa'], res['lag1_w'] = {}, {}, {}
        for k in D:
            kern = next((v for c, v in K.get('kernels', {}).items() if c.endswith('/' + ARM[k])), None)
            heur = next((v for c, v in K.get('heuristics', {}).items() if c.endswith('/' + ARM[k])), None)
            if kern:
                res['copy_w'][k] = kern['coef']['copy_prev_truth']['w']
                lag = next((kern['coef'][c]['w'] for c in kern['coef'] if c.endswith('1') and 'lag' in c), None)
                res['lag1_w'][k] = lag
            if heur:
                res['copy_kappa'][k] = heur['all']['strategies']['copy_prev_truth']['kappa']
        out[name] = res
        lines.append(f'== {name}')
        lines.append(f"{'history':18}{'acc':>7}{'copyW':>8}{'copyK':>8}{'lag1W':>8}")
        for k in D:
            f = lambda d: f"{d[k]:8.3f}" if d.get(k) is not None else f"{'-':>8}"  # noqa: E731
            lines.append(f"{LABELS[k]:18}{res['acc'][k]:7.3f}" + f(res['copy_w']) + f(res['copy_kappa'])
                         + f(res['lag1_w']))
        for c, r in res['contrasts'].items():
            lines.append(f"  {c:32}{r['mean']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]  p={r['p']:.1e}")
        lines.append('')
    (a.out_dir / 'masking.json').write_text(json.dumps(out, indent=1, default=am._json_default
                                                       if hasattr(am, '_json_default') else str))
    (a.out_dir / 'summary.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
