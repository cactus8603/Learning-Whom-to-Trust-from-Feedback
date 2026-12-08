"""Truncated histories (last 10 trials) for the two 8B models (post hoc, post-review).

Question: when an open model fails to adapt, is the bottleneck (a) aggregating correctness over many history lines,
(b) being held back by accumulated old evidence, or (c) extracting correctness from raw trial records?
Design (held-out 48 pairs, same episodes/slots/readout as the main runs): the history is cut to the last 10 trials
(`window:10`) for Raw, Raw+Correctness and Correctness-only under the original prompt, and for Raw and
Correctness-only under the compact prompt. Compared with the full-history runs of the same prompt.

Outcomes: accuracy (acc) and reversal adaptation (prepost), both from analyze_followup.episode_table.
Contrasts: episode-pair bootstrap (10,000 resamples), two-sided bootstrap p.
Reference: the count rule over the last 10 trials and over all trials, same reversal eligibility.

  python -m vtrust.analysis.analyze_truncation [--out results/truncation]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from vtrust.analysis import analyze_followup as af
from vtrust.analysis.analyze_prompt_interaction import boot, mean_key, table, MODELS, METRICS
from vtrust.analysis.analyze_robust_summary import count_rule_adaptation
from vtrust.paths import RESULTS_DIR

NAMES = {'raw': 'Raw', 'rawcoded': 'Raw+Correctness', 'coded': 'Correctness-only'}
CELLS = {  # (prompt, history) -> {format: run directory}
    ('orig', 'full'): af.ORIG, ('orig', 'last10'): af.WIN10,
    ('compact', 'full'): {f: f'ho_compact_{f}' for f in NAMES},
    ('compact', 'last10'): {f: f'ho_compact_win10_{f}' for f in NAMES},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(af.RUN_ROOT))
    ap.add_argument('--out', default=str(RESULTS_DIR / 'truncation'))
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ref = {'count rule, last 10 trials': count_rule_adaptation(10), 'count rule, all trials': count_rule_adaptation(None)}
    res = {'reference_adaptation': ref}
    md = ['# Truncated histories (post hoc)', '',
          'acc in percentage points, prepost (adaptation) in proportion; 95% episode-pair bootstrap CI.', '',
          'Reference adaptation: ' + '; '.join(f'{k} {v:+.3f}' for k, v in ref.items()), '']
    for m, mname in MODELS.items():
        T = {}
        for (p, h), runs in CELLS.items():
            for f in NAMES:
                t = table(root / m / runs[f]) if f in runs else None
                if t is not None:
                    T[(p, h, f)] = t
        bases = sorted(set.intersection(*[set(v) for v in T.values()]))
        r = {'n_pairs': len(bases), 'cells': {}, 'contrasts': {}}
        for (p, h, f), t in T.items():
            r['cells'][f'{p} | {h} | {NAMES[f]}'] = {k: mean_key(t, bases, k) for k in METRICS}
        M = lambda c, k: (lambda bs: mean_key(T[c], bs, k))
        for k in METRICS:
            for p in ('orig', 'compact'):
                for f in NAMES:
                    if (p, 'last10', f) in T:
                        r['contrasts'][f'{p}: {NAMES[f]} last10 minus full | {k}'] = boot(
                            lambda bs, p=p, f=f: M((p, 'last10', f), k)(bs) - M((p, 'full', f), k)(bs), bases)
                for f0 in ('raw', 'rawcoded'):
                    if (p, 'last10', f0) in T and (p, 'last10', 'coded') in T:
                        r['contrasts'][f'{p}: last10 Correctness-only minus last10 {NAMES[f0]} | {k}'] = boot(
                            lambda bs, p=p, f0=f0: M((p, 'last10', 'coded'), k)(bs) - M((p, 'last10', f0), k)(bs), bases)
            # does the truncation benefit for Correctness-only depend on the prompt?
            r['contrasts'][f'(last10 - full) Correctness-only: compact minus orig | {k}'] = boot(
                lambda bs: (M(('compact', 'last10', 'coded'), k)(bs) - M(('compact', 'full', 'coded'), k)(bs))
                - (M(('orig', 'last10', 'coded'), k)(bs) - M(('orig', 'full', 'coded'), k)(bs)), bases)
        res[m] = r
        md += [f'## {mname} ({len(bases)} pairs)', '', '| prompt | history | format | acc | adaptation |',
               '|---|---|---|---|---|']
        for name, v in r['cells'].items():
            md.append('| ' + ' | '.join(name.split(' | ')) + f" | {100 * v['acc']:.1f} | {v['prepost']:+.3f} |")
        md += ['', '| contrast | estimate [95% CI] | p |', '|---|---|---|']
        for name, v in r['contrasts'].items():
            sc = 100 if name.endswith('acc') else 1
            md.append(f"| {name} | {v['est'] * sc:+.3f} [{v['ci95'][0] * sc:+.3f}, {v['ci95'][1] * sc:+.3f}] | "
                      f"{v['p_boot']:.4f} |")
        md.append('')
    (out / 'truncation.json').write_text(json.dumps(res, indent=1))
    (out / 'summary.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
