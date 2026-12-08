"""Online-volatility experiment (post hoc, post-review): adjustment to an unannounced change in volatility.

Implements the analysis written on 2026-12-08, before the run (the same day the episodes were generated and
before any calls):
  primary   - effective change-point hazard per order (SF, FS) x period (1, 2) on local trials 21-80, full-history
              beliefs, readout refitted per candidate and per bootstrap draw (analyze_posthoc.hazard_fit), 5,000
              base resamples within order, synchronized across the two periods (same seed, same bases).
              D_up = h(SF,2) - h(SF,1); D_down = h(FS,1) - h(FS,2); D_post = h(SF,2) - h(FS,2).
              Supported iff all three estimates > 0 and all three 95% lower bounds > 0.
  mixture   - fixed vs changing mixture weight of h=.02 and h=.10 beliefs; train on within-order index % 3 == 0,
              held-out gain per base; pass iff mean gain > 0 and >= 13/18 wins.
  secondary - delta-rule alpha and last-K window per cell; local windows 21-40 / 41-80; trial 85 descriptive;
              lead covariate sensitivity. Reference systems (Bayesian volatility learner, last-5 rule) on the same
              episodes and trials.

  python -m vtrust.analysis.analyze_online [--run runs_api/online_gpt6astra_low.jsonl] [--n-boot 5000]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from vtrust.analysis import analyze_posthoc as ap
from vtrust.analysis import analyze_mechanism as mech
from vtrust.cognitive import cogmodels as cm
from vtrust.paths import DATA_DIR, RESULTS_DIR, ROOT

P = 80
VALID = ('exact', 'final_line')
H_LO, H_HI = .02, .10


def load(run):
    eps = {}
    for line in open(DATA_DIR / 'episodes_online_v1/episodes.jsonl'):
        e = json.loads(line)
        eps[e['episode_id']] = e
    by = defaultdict(dict)
    n_inv = defaultdict(int)
    for line in open(ROOT / run):
        r = json.loads(line)
        if r['condition'] != 'raw':
            continue
        base = r['episode_id'].removesuffix('t')
        if eps[base].get('reserve_pilot'):
            continue
        ok = r['parse'] in VALID and r['y'] is not None
        by[(base, r['t'])][r['episode_id'].endswith('t')] = r['y'] if ok else None
    y = {}
    for (b, t), d in by.items():
        if len(d) == 2 and None not in d.values():
            y[(b, t)] = (d[False] + d[True]) / 2
        else:
            n_inv[(eps[b]['order'], 1 + (t - 1) // P)] += 1
    return {b: e for b, e in eps.items() if not b.endswith('t') and not e.get('reserve_pilot')}, y, dict(n_inv)


def cell_rows(eps, y, order, period, lo=21, hi=80, extra=None):
    rows = []
    for b, e in sorted(eps.items()):
        if e['order'] != order:
            continue
        o = np.array([tr['a_correct'] for tr in e['trials']], float)
        ticks = np.array(sorted(t for (bb, t) in y if bb == b and lo <= (t - 1) % P + 1 <= hi
                                and 1 + (t - 1) // P == period), int)
        if extra is not None:
            ticks = ticks[np.isin(ticks, extra)]
        if not len(ticks):
            continue
        q = {h: cm.changepoint_belief(o, h) for h in ap.HS}
        rows.append((b, ticks, np.array([y[(b, t)] for t in ticks]), o, q))
    return rows


def reference_y(eps, ticks_by_base, system):
    y = {}
    for b, e in eps.items():
        o = np.array([tr['a_correct'] for tr in e['trials']], float)
        q = cm.volatile_belief(o)['q'] if system == 'learner' else cm.count_belief(o, k=5)
        for t in ticks_by_base.get(b, ()):
            y[(b, t)] = float(q[t - 1])
    return y


def primary(eps, y, n_boot, seed=1600):
    fits, boots = {}, {}
    for oi, order in enumerate(('SF', 'FS')):
        for period in (1, 2):
            f = ap.hazard_fit(cell_rows(eps, y, order, period), n_boot=n_boot, seed=seed + oi, return_boot=True)
            boots[(order, period)] = f.pop('_boot')
            fits[f'{order} period {period}'] = f
    B = boots
    con = {'D_up = h(SF,2) - h(SF,1)': (B[('SF', 2)] - B[('SF', 1)], fits['SF period 2']['best_h'] - fits['SF period 1']['best_h']),
           'D_down = h(FS,1) - h(FS,2)': (B[('FS', 1)] - B[('FS', 2)], fits['FS period 1']['best_h'] - fits['FS period 2']['best_h']),
           'D_post = h(SF,2) - h(FS,2)': (B[('SF', 2)] - B[('FS', 2)], fits['SF period 2']['best_h'] - fits['FS period 2']['best_h'])}
    out = {k: dict(est=float(est), ci95=[float(np.quantile(v, .025)), float(np.quantile(v, .975))])
           for k, (v, est) in con.items()}
    supported = all(v['est'] > 0 and v['ci95'][0] > 0 for v in out.values())
    return dict(cells=fits, contrasts=out, supported=bool(supported))


def mixture(eps, y):
    W = np.round(np.arange(11) / 10, 1)
    gains = []
    for order in ('SF', 'FS'):
        rows = {p: cell_rows(eps, y, order, p) for p in (1, 2)}
        bases = sorted({r[0] for r in rows[1]} & {r[0] for r in rows[2]})
        train = {b for i, b in enumerate(bases) if i % 3 == 0}
        X = {}   # (period, w) -> per-row design
        for p in (1, 2):
            for w in W:
                X[(p, w)] = {r[0]: (np.column_stack([np.ones(len(r[1])), (1 - w) * r[4][H_LO][r[1] - 1]
                                                     + w * r[4][H_HI][r[1] - 1] - .5]),
                                    np.clip(r[2], 1e-6, 1 - 1e-6)) for r in rows[p]}
        fitted, train_nll = {}, {}
        for p in (1, 2):
            for w in W:
                Xt = np.vstack([X[(p, w)][b][0] for b in train])
                yt = np.concatenate([X[(p, w)][b][1] for b in train])
                fitted[(p, w)] = mech.fit_soft_logistic(Xt, yt)
                train_nll[(p, w)] = float(ap._soft_nll(Xt, yt, fitted[(p, w)]).sum())
        w_fixed = W[int(np.argmin([train_nll[(1, w)] + train_nll[(2, w)] for w in W]))]
        w_change = {p: W[int(np.argmin([train_nll[(p, w)] for w in W]))] for p in (1, 2)}
        for b in bases:
            if b in train:
                continue
            loss = lambda p, w: float(ap._soft_nll(*X[(p, w)][b], fitted[(p, w)]).sum())
            fixed = loss(1, w_fixed) + loss(2, w_fixed)
            change = loss(1, w_change[1]) + loss(2, w_change[2])
            gains.append(dict(base=b, order=order, gain=fixed - change, w_fixed=float(w_fixed),
                              w_change=[float(w_change[1]), float(w_change[2])]))
    g = np.array([x['gain'] for x in gains])
    wins = int((g > 1e-9).sum())
    return dict(n_heldout=len(g), mean_gain=float(g.mean()), wins=wins,
                passed=bool(g.mean() > 0 and wins >= 13), per_base=gains)


def secondary(eps, y, n_boot):
    out = {}
    for fam in ('delta-rule alpha', 'window K'):
        out[fam] = {}
        for order in ('SF', 'FS'):
            for p in (1, 2):
                f, _ = ap.family_fit(cell_rows(eps, y, order, p), fam, n_boot=n_boot, seed=1700)
                out[fam][f'{order} period {p}'] = f
    out['hazard by local window'] = {}
    for lo, hi in ((21, 40), (41, 80)):
        for order in ('SF', 'FS'):
            for p in (1, 2):
                f = ap.hazard_fit(cell_rows(eps, y, order, p, lo, hi), n_boot=min(n_boot, 1000), seed=1800)
                out['hazard by local window'][f'{order} period {p} local {lo}-{hi}'] = dict(best_h=f['best_h'], boot_ci=f['boot_ci'])
    # trial 85: share following the currently better advisor, by order
    t85 = {}
    for order in ('SF', 'FS'):
        v = []
        for b, e in eps.items():
            if e['order'] == order and (b, 85) in y:
                pa = e['trials'][84]['p_a']
                v.append(y[(b, 85)] if pa > .5 else 1 - y[(b, 85)])
        t85[order] = dict(n=len(v), follow_better=float(np.mean(v)) if v else None)
    out['trial 85 follow-better share'] = t85
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--run', default='runs_api/online_gpt6astra_low.jsonl')
    a.add_argument('--n-boot', type=int, default=5000)
    a.add_argument('--out', type=Path, default=RESULTS_DIR / 'online')
    args = a.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    eps, y, n_inv = load(args.run)
    res = {'n_bases': len(eps), 'n_base_trials': len(y), 'excluded_base_trials': {f'{k[0]} period {k[1]}': v for k, v in n_inv.items()}}
    res['primary'] = primary(eps, y, args.n_boot)
    res['mixture_check'] = mixture(eps, y)
    res['secondary'] = secondary(eps, y, min(args.n_boot, 1000))
    ticks = defaultdict(list)
    for (b, t) in y:
        ticks[b].append(t)
    res['references'] = {}
    for system in ('learner', 'last5'):
        ry = reference_y(eps, ticks, system)
        res['references'][system] = primary(eps, ry, 500)
    (args.out / 'online.json').write_text(json.dumps(res, indent=1, default=float))
    pr = res['primary']
    lines = ['# Online volatility (post hoc)', '',
             f"bases {res['n_bases']}, base-trials {res['n_base_trials']}, excluded {res['excluded_base_trials']}", '',
             '| cell | h | 95% CI |', '|---|---|---|']
    lines += [f"| {k} | {v['best_h']} | {v['boot_ci']} |" for k, v in pr['cells'].items()]
    lines += ['', '| contrast | estimate | 95% CI |', '|---|---|---|']
    lines += [f"| {k} | {v['est']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] |" for k, v in pr['contrasts'].items()]
    mc = res['mixture_check']
    lines += ['', f"**Primary rule supported: {pr['supported']}**", '',
              f"Mixture check: mean held-out gain {mc['mean_gain']:+.3f}, wins {mc['wins']}/{mc['n_heldout']}, passed {mc['passed']}", '',
              '## Secondary', '```', json.dumps(res['secondary'], indent=1, default=float), '```', '',
              '## References on the same trials (500 draws)']
    for s, r in res['references'].items():
        lines.append(f"- {s}: " + ', '.join(f"{k} {v['best_h']}" for k, v in r['cells'].items())
                     + f"; supported {r['supported']}")
    (args.out / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
