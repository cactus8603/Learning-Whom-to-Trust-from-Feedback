"""Post hoc: where switching is lost over the last ten trials, and how closely count-given models follow the
count rule. CPU only; reuses existing runs (runs/<model>/<job>).

(1) Decomposition, two 8B models, original prompt, main held-out pairs. Adaptation for
    Summary over the last 10 trials > last-10 Correctness-only > last-10 Raw+Correctness > last-10 Raw,
    plus full-history Correctness-only. Adjacent differences use a paired episode-pair bootstrap.
(2) Count-window agreement, five open models: adaptation of Summary over the last 5/10/20/all trials minus
    the count rule over the same window, paired by episode pair. Equivalence margin +-0.10 (chosen post hoc,
    stated as such): a window counts as equivalent when the 90% CI lies inside the margin.

  python -m vtrust.analysis.analyze_decomposition [--out results/decomposition]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from vtrust.analysis import analyze_adaptation as aa
from vtrust.analysis import analyze_followup as af
from vtrust.cognitive import cogmodels as cm
from vtrust.analysis.analyze_prompt_interaction import mean_key
from vtrust.paths import RESULTS_DIR, ROOT

NB = 10000
MARGIN = 0.10


def tab(path):
    path = ROOT / path
    if not list(path.glob('_COMPLETE*')):
        raise FileNotFoundError(path)
    return af.episode_table(af.load_run(path))


def rule_tab(K):
    slot = {}
    for ep in aa.heldout_episodes():
        o = np.array([tr['a_correct'] for tr in ep['trials']], float)
        q = cm.count_belief(o, K)
        slot[ep['episode_id']] = [dict(t=tr['t'], py=float(q[i]), a_correct=tr['a_correct'], p_a=tr['p_a'],
                                       phase=tr['phase'], ep=ep) for i, tr in enumerate(ep['trials'])]
    return af.episode_table({'slots': {'rule': slot}})


def boot_diff(A, B, bases, seed=0):
    """mean_A - mean_B over common pairs, paired bootstrap: estimate, 95% and 90% CIs, two-sided p."""
    f = lambda bs: mean_key(A, bs, 'prepost') - mean_key(B, bs, 'prepost')
    est = f(bases)
    rng = np.random.default_rng(seed)
    bs = np.array([f(list(rng.choice(bases, len(bases)))) for _ in range(NB)])
    bs = bs[np.isfinite(bs)]
    q = lambda a: float(np.quantile(bs, a))
    return dict(est=float(est), ci95=[q(.025), q(.975)], ci90=[q(.05), q(.95)],
                p_boot=float(min(1.0, 2 * min(np.mean(bs <= 0), np.mean(bs >= 0)))), n_pairs=len(bases))


def common(*tables):
    return sorted(set.intersection(*[{b for b in t if np.isfinite(t[b]['prepost'])} for t in tables]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(RESULTS_DIR / 'decomposition'))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    res = {'decomposition': {}, 'count_window': {}, 'margin': MARGIN}
    md = ['# Last-ten decomposition and count-window agreement (post hoc)', '',
          'Adaptation (standard window) in proportions; paired episode-pair bootstrap, 10,000 resamples.', '']

    # (1) decomposition
    for m in ('qwen3vl8b', 'internvl8b'):
        T = {'Summary last10': tab(f'runs/{m}/ho_sum_window10'),
             'Correctness-only last10': tab(f"runs/{m}/{af.WIN10['coded']}"),
             'Raw+Correctness last10': tab(f"runs/{m}/{af.WIN10['rawcoded']}"),
             'Raw last10': tab(f"runs/{m}/{af.WIN10['raw']}"),
             'Correctness-only full': tab(f"runs/{m}/{af.ORIG['coded']}")}
        bases = common(*T.values())
        cells = {k: mean_key(t, bases, 'prepost') for k, t in T.items()}
        pairs = [('Summary last10', 'Correctness-only last10'),
                 ('Correctness-only last10', 'Raw+Correctness last10'),
                 ('Raw+Correctness last10', 'Raw last10'),
                 ('Correctness-only last10', 'Correctness-only full')]
        con = {f'{a} minus {b}': boot_diff(T[a], T[b], bases) for a, b in pairs}
        res['decomposition'][aa.MODELS[m]] = dict(n_pairs=len(bases), cells=cells, contrasts=con)
        md += [f'## {aa.MODELS[m]} ({len(bases)} pairs)', '', '| cell | adaptation |', '|---|---|']
        md += [f'| {k} | {v:+.3f} |' for k, v in cells.items()]
        md += ['', '| contrast | estimate [95% CI] | p |', '|---|---|---|']
        md += [f"| {k} | {v['est']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | {v['p_boot']:.4f} |"
               for k, v in con.items()]
        md.append('')

    # (2) count-window agreement
    windows = {'last 5': ('ho_sum_window5', 5), 'last 10': ('ho_sum_window10', 10),
               'last 20': ('ho_sum_window20', 20), 'all trials': ('ho_sum_all', None)}
    md += ['## Summary minus count rule over the same window (five models)', '',
           f'Equivalent: 90% CI inside +-{MARGIN:.2f} (margin chosen post hoc).', '',
           '| model | window | model | rule | difference [95% CI] | 90% CI | equivalent |', '|---|---|---|---|---|---|---|']
    for wname, (run, K) in windows.items():
        R = rule_tab(K)
        for m, mname in aa.MODELS.items():
            T = tab(f'runs/{m}/{run}')
            bases = common(T, R)
            d = boot_diff(T, R, bases)
            d.update(model=mean_key(T, bases, 'prepost'), rule=mean_key(R, bases, 'prepost'),
                     equivalent=bool(-MARGIN < d['ci90'][0] and d['ci90'][1] < MARGIN))
            res['count_window'][f'{mname} | {wname}'] = d
            md.append(f"| {mname} | {wname} | {d['model']:+.3f} | {d['rule']:+.3f} | {d['est']:+.3f} "
                      f"[{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] | [{d['ci90'][0]:+.3f}, {d['ci90'][1]:+.3f}] | "
                      f"{'yes' if d['equivalent'] else 'no'} |")
    (out / 'decomposition.json').write_text(json.dumps(res, indent=1))
    (out / 'summary.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
