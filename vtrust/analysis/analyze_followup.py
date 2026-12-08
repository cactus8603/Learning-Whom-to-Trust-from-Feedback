"""Analysis of the post-review runs of the two 8B models (written 2026-12-06, before any of their results was seen).

Runs (all held-out, text reports, choice readout): balanced schedules (bal_*), the original prompt (shared with the
main analysis: ho_full_text, ho_full_rawcoded, ho_full_coded, ho_sum_all), the compact prompt (ho_compact_*), compact
history lines only (ho_compact_lines_*), compact-prompt masking (ho_compact_c_*), outcome-first lines (*_of), the no-quota robustness
set (rob_full, rob_orig_rawcoded, rob_orig_coded, rob_sum_all, rob_mask_*), the last 10 trials (ho_window10,
ho_win10_*, ho_compact_win10_*) and the split compact prompt (ho_compact_header_lines_*, ho_compact_lines_question_*).
Test labels: balanced (balanced schedules), compact_mask (compact-prompt masking), compact_lines (compact history lines
only), outcome_first (outcome-first lines), robust (robustness set).

Reuses analyze_main's loaders (twin-averaged logits, logit-averaged scoring) and analyze_mechanism's soft
logistic fit. Each run directory is analysed on its own (history_class labels of new formats are not used).

Per episode (pet and scenario slots averaged, as in the main analysis):
  acc          accuracy (t >= 2), logit-averaged scoring
  prepost      reversal-aligned change: share following the new better advisor on k = 7..9 after a reversal
               (k = 0 is the first trial with the new schedule) minus the share on the 3 trials before it;
               averaged over reversals; also split by direction (toA / toB) and by the old better advisor's
               accumulated lead at the reversal (|lead| 0-6, 7-14, >= 15 correct trials).
Per run (pooled kernel regression, soft targets): intercept, 15 correctness lags, copy_prev_truth (repeat
weight, as in the paper), label_prior, a_listed_first, plus repeat_last_word: +1 if A's current report equals
the last answer word written in the previous history line, -1 otherwise. It is fitted only for formats whose
lines end with a report (REPORT_LAST); elsewhere it equals copy_prev_truth or is absent and is left out.

  python -m vtrust.analysis.analyze_followup --validate                 # reproduce main-table numbers (Qwen3-VL-8B)
  python -m vtrust.analysis.analyze_followup --out results/followup    # all runs listed in FOLLOWUP_RUNS that are complete
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from vtrust.analysis import analyze_main as am
from vtrust.analysis import analyze_mechanism as mech
from vtrust.paths import RESULTS_DIR, ROOT, RUNS_DIR

RUN_ROOT = RUNS_DIR   # runs/<model>/<job>, as written by vtrust/jobs/run_jobs.py

K = 15
LEAD_BINS = ((0, 6), (7, 14), (15, 99))
MODELS = ('qwen3vl8b', 'internvl8b')
FMTS = ('raw', 'rawcoded', 'coded', 'sumall')
# Original-prompt runs by history format. These configurations are also part of the main analysis, so they
# exist once in vtrust/jobs/jobs.jsonl under the main-analysis names.
ORIG = {'raw': 'ho_full_text', 'rawcoded': 'ho_full_rawcoded', 'coded': 'ho_full_coded', 'sumall': 'ho_sum_all'}
ROB = {'raw': 'rob_full', 'rawcoded': 'rob_orig_rawcoded', 'coded': 'rob_orig_coded', 'sumall': 'rob_sum_all'}
WIN10 = {'raw': 'ho_window10', 'rawcoded': 'ho_win10_rawcoded', 'coded': 'ho_win10_coded'}
# Runs that exist only for the post-review analyses (8B models; tier 5 in vtrust/jobs/jobs.jsonl)
POST_REVIEW = tuple([f'bal_{f}' for f in FMTS] + [f'ho_compact_c_{f}' for f in ('rep_ok', 'out_ok', 'mask_ok')]
                    + [f'ho_compact_{f}' for f in FMTS] + [f'ho_compact_lines_{f}' for f in FMTS]
                    + ['ho_orig_raw_of', 'ho_orig_raw_coded_of', 'ho_compact_raw_of', ROB['rawcoded'], ROB['coded']]
                    + [f'rob_mask_{f}' for f in ('rep_ok', 'out_ok', 'mask_ok')]
                    + [WIN10['coded'], WIN10['rawcoded'], 'ho_compact_win10_coded', 'ho_compact_win10_raw']
                    + [f'ho_{w}_{f}' for w in ('compact_header_lines', 'compact_lines_question') for f in FMTS])
FOLLOWUP_RUNS = tuple(sorted(set(POST_REVIEW) | set(ORIG.values()) | set(ROB.values()) | set(WIN10.values())))

# Which answer word ends each previous-trial line (None: the line has no answer word).
OUTCOME_LAST = {'raw', 'raw_coded', 'c_raw_coded', 'c_out_ok', 'out_ok'}
REPORT_LAST = {'raw_of', 'raw_coded_of', 'c_rep_ok', 'rep_ok'}


def last_word_bit(fmt, prev):
    if fmt in OUTCOME_LAST:
        return prev['truth_bit']
    if fmt in REPORT_LAST:   # second-listed report
        return prev['b_report_bit'] if prev['a_listed_first'] else prev['a_report_bit']
    return None


# ----------------------------------------------------------------------------- loading

def load_run(run_dir):
    rows = [r for r in am.load_rows([Path(run_dir)], strict=False)[0] if r.get('readout', 'choice') == 'choice']
    if not rows:
        return None
    hm = rows[0].get('history_mode') or 'full'
    hf = rows[0].get('history_format') or 'raw'
    paired = am.pair_trials(rows, strict=False)
    per_slot = {}
    for cell, eps in paired.items():
        slot = cell[5]
        per_slot.setdefault(slot, {}).update(eps)
    fmt = 'sum' if hm.startswith('sum') else hf
    return dict(fmt=fmt, history_mode=hm, history_format=hf, slots=per_slot)


# ----------------------------------------------------------------------------- episode metrics

def follow_new_better(x, new_a_better):
    c = am.choice_credit([x['py']])[0]
    return c if new_a_better else 1 - c


def reversal_items(trials):
    """[(direction, lead_abs, pre, post)] for each reversal with full pre and post windows."""
    ep = trials[0]['ep']
    by_t = {x['t']: x for x in trials}
    s = np.array([2 * x['a_correct'] - 1 for x in ep['trials']], float)
    out = []
    revs = am.true_reversals(ep)
    for i, r in enumerate(revs):
        new_a = ep['trials'][r - 1]['p_a'] > 0.5
        pre_t, post_t = range(r - 3, r), range(r + 7, r + 10)
        if not all(t in by_t and t >= 2 for t in pre_t) or not all(t in by_t for t in post_t):
            continue
        # Both windows must lie within the two schedules that meet at r (matters only for the robustness set,
        # whose dwell times are 6-16; main and balanced episodes always have >= 10 trials between reversals).
        if (i + 1 < len(revs) and revs[i + 1] < r + 10) or (i > 0 and revs[i - 1] > r - 3):
            continue
        lead = s[:r - 1].sum()   # A's accumulated lead before the reversal (stratified by its absolute value)
        pre = np.mean([follow_new_better(by_t[t], new_a) for t in pre_t])
        post = np.mean([follow_new_better(by_t[t], new_a) for t in post_t])
        out.append(('toA' if new_a else 'toB', abs(lead), pre, post))
    return out


def lead_bin(v):
    for lo, hi in LEAD_BINS:
        if lo <= v <= hi:
            return f'{lo}-{hi}' if hi < 99 else f'>={lo}'
    return 'na'


def episode_table(run):
    """{base: dict(acc, prepost, prepost_toA, prepost_toB, prepost_lead<bin>...)} averaged over slots."""
    acc = defaultdict(list)
    items = defaultdict(list)
    for slot, eps in run['slots'].items():
        for b, trials in eps.items():
            m = am.episode_metrics(trials)
            if m:
                acc[b].append(m['acc'])
            items[b].append(reversal_items(trials))
    out = {}
    for b in acc:
        d = dict(acc=float(np.mean(acc[b])), block_length=None)
        ep = next(iter(run['slots'].values()))[b][0]['ep']
        d['block_length'] = ep.get('block_length')
        d['order'] = ep.get('order')
        slots = items[b]
        def avg(sel):
            vals = [np.mean([post - pre for (dr, ld, pre, post) in its if sel(dr, ld)])
                    for its in slots if any(sel(dr, ld) for (dr, ld, _, _) in its)]
            return float(np.mean(vals)) if vals else float('nan')
        d['prepost'] = avg(lambda dr, ld: True)
        d['prepost_toA'] = avg(lambda dr, ld: dr == 'toA')
        d['prepost_toB'] = avg(lambda dr, ld: dr == 'toB')
        for lo, hi in LEAD_BINS:
            d[f'prepost_lead{lead_bin(lo)}'] = avg(lambda dr, ld, lo=lo, hi=hi: lo <= ld <= hi)
        out[b] = d
    return out


# ----------------------------------------------------------------------------- kernel

def kernel_design_ext(trials, fmt):
    X, Y, names = mech.kernel_design(trials, K)
    if not len(X):
        return X, Y, names
    tr = trials[0]['ep']['trials']
    extra = []
    for x in trials:
        t = x['t']
        if t < 2:
            continue
        lw = last_word_bit(fmt, tr[t - 2])
        extra.append(0.0 if lw is None else (1.0 if tr[t - 1]['a_report_bit'] == lw else -1.0))
    return np.column_stack([X, extra]), Y, names + ['repeat_last_word']


def kernel_fit(run, n_boot=500, seed=0, episodes=None):
    blocks = defaultdict(lambda: ([], []))
    names = None
    for slot, eps in run['slots'].items():
        for b, trials in eps.items():
            if episodes is not None and b not in episodes:
                continue
            X, Y, names = kernel_design_ext(trials, run['fmt'])
            if len(X):
                blocks[b][0].append(X)
                blocks[b][1].append(Y)
    keys = sorted(blocks)
    bl = [(np.vstack(blocks[k][0]), np.concatenate(blocks[k][1])) for k in keys]
    X, Y = np.vstack([b[0] for b in bl]), np.concatenate([b[1] for b in bl])
    if run['fmt'] not in REPORT_LAST:   # last word is the outcome (identical to copy_prev_truth) or absent: drop it
        X, names = X[:, :-1], names[:-1]
        bl = [(b[0][:, :-1], b[1]) for b in bl]
    w = mech.fit_soft_logistic(X, Y)
    rng = np.random.default_rng(seed)
    B = []
    for _ in range(n_boot):
        j = rng.integers(0, len(bl), len(bl))
        B.append(mech.fit_soft_logistic(np.vstack([bl[i][0] for i in j]), np.concatenate([bl[i][1] for i in j])))
    lo, hi = np.quantile(np.array(B), [.025, .975], axis=0)
    return {n: dict(w=float(w[i]), ci95=[float(lo[i]), float(hi[i])]) for i, n in enumerate(names)}


# ----------------------------------------------------------------------------- stats

def ci(v, n_boot=10000, seed=0):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if not len(v):
        return dict(mean=None, ci95=[None, None], n=0)
    m = float(v.mean())
    lo, hi = am.boot_mean_ci(v, n_boot=n_boot, seed=seed)
    return dict(mean=float(m), ci95=[float(lo), float(hi)], n=int(len(v)))


def paired(t1, t2, key, keep=None):
    common = sorted(b for b in set(t1) & set(t2) if (keep is None or keep(t1[b]))
                    and np.isfinite(t1[b][key]) and np.isfinite(t2[b][key]))
    d = np.array([t1[b][key] - t2[b][key] for b in common])
    out = ci(d)
    out['p_wilcoxon'] = float(am.wilcoxon_p(d)) if len(d) else None
    return out


def mann_whitney_greater(x, y):
    from scipy.stats import mannwhitneyu
    x, y = [v for v in x if np.isfinite(v)], [v for v in y if np.isfinite(v)]
    return float(mannwhitneyu(x, y, alternative='greater').pvalue) if x and y else None


# ----------------------------------------------------------------------------- main analyses

def _rel(path):
    """Path relative to the repository root when possible, so outputs carry no machine-specific prefix."""
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return Path(path).name


def summarize_run(path, n_boot_kernel=500, kernel_by=None):
    run = load_run(path)
    if run is None:
        return None, None
    tab = episode_table(run)
    s = dict(path=_rel(path), fmt=run['fmt'], n_episodes=len(tab))
    for key in ('acc', 'prepost', 'prepost_toA', 'prepost_toB') + tuple(f'prepost_lead{lead_bin(lo)}'
                                                                     for lo, _ in LEAD_BINS):
        s[key] = ci([d[key] for d in tab.values()])
    if kernel_by is None:
        s['kernel'] = kernel_fit(run, n_boot=n_boot_kernel)
    else:
        s['kernel'] = {g: kernel_fit(run, n_boot=n_boot_kernel, episodes={b for b, d in tab.items() if kernel_by(d) == g})
                       for g in sorted({kernel_by(d) for d in tab.values()})}
    return s, tab


def fmtci(c, scale=100, d=1):
    if c is None or c.get('mean') is None:
        return 'n/a'
    return f"{c['mean'] * scale:.{d}f} [{c['ci95'][0] * scale:.{d}f}, {c['ci95'][1] * scale:.{d}f}]"


def validate():
    root = RUN_ROOT / 'qwen3vl8b'
    print('Validation on runs/qwen3vl8b (paper: acc Raw 48.6, Raw+Corr 51.7, Corr-only 61.9, Summary 62.1;'
          ' repeat weight Raw+Corr 0.44 held-out)')
    for name in ('ho_full_text', 'ho_full_rawcoded', 'ho_full_coded', 'ho_sum_all'):
        s, _ = summarize_run(root / name, n_boot_kernel=50)
        k = s['kernel']
        print(f"  {name:18s} acc {fmtci(s['acc'])}  prepost toB {fmtci(s['prepost_toB'], 1, 3)}"
              f"  lead0-6 {fmtci(s['prepost_lead0-6'], 1, 3)}  lead>=15 {fmtci(s['prepost_lead>=15'], 1, 3)}"
              f"  repeat {k['copy_prev_truth']['w']:.2f}"
              + (f"  last_word {k['repeat_last_word']['w']:.2f}" if 'repeat_last_word' in k else ''))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--validate', action='store_true')
    ap.add_argument('--root', default=str(RUN_ROOT))
    ap.add_argument('--out', default=str(RESULTS_DIR / 'followup'))
    ap.add_argument('--n-boot-kernel', type=int, default=500)
    a = ap.parse_args()
    if a.validate:
        validate()
        return
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res, tabs = {}, {}
    for m in MODELS:
        for name in FOLLOWUP_RUNS:
            d = root / m / name
            if not d.is_dir() or not list(d.glob('_COMPLETE_*')):
                continue
            kb = (lambda e: e['block_length']) if d.name.startswith('bal_') else None
            s, t = summarize_run(d, a.n_boot_kernel, kernel_by=kb)
            if s:
                res[f'{m}/{d.name}'], tabs[f'{m}/{d.name}'] = s, t
    tests = {}
    def have(*ks):
        return all(k in tabs for k in ks)
    for m in MODELS:
        # balanced schedules: P1 coded - raw at L=10; P2 coded L40 > L10; P3 prepost coded - raw (all L)
        if have(f'{m}/bal_coded', f'{m}/bal_raw'):
            c, r = tabs[f'{m}/bal_coded'], tabs[f'{m}/bal_raw']
            tests[f'{m}/balanced_P1_coded-raw_L10'] = paired(c, r, 'acc', keep=lambda e: e['block_length'] == 10)
            tests[f'{m}/balanced_P2_coded_L40>L10'] = dict(p_mannwhitney=mann_whitney_greater(
                [e['acc'] for e in c.values() if e['block_length'] == 40],
                [e['acc'] for e in c.values() if e['block_length'] == 10]))
            tests[f'{m}/balanced_P3_prepost_coded-raw'] = paired(c, r, 'prepost')
            for L in (10, 20, 40):
                for f in ('raw', 'rawcoded', 'coded', 'sumall'):
                    if f'{m}/bal_{f}' in tabs:
                        tests[f'{m}/balanced_acc_{f}_L{L}'] = ci([e['acc'] for e in tabs[f'{m}/bal_{f}'].values()
                                                           if e['block_length'] == L])
        # compact_lines (primary layout contrast): Summary - Raw with compact history lines
        if have(f'{m}/ho_compact_lines_sumall', f'{m}/ho_compact_lines_raw'):
            tests[f'{m}/compact_lines_sum-raw'] = paired(tabs[f'{m}/ho_compact_lines_sumall'], tabs[f'{m}/ho_compact_lines_raw'], 'acc')
        for pre, runs in (('ho_orig', ORIG), ('ho_compact', {f: f'ho_compact_{f}' for f in FMTS})):
            if have(f"{m}/{runs['sumall']}", f"{m}/{runs['raw']}"):
                tests[f'{m}/{pre}_sum-raw'] = paired(tabs[f"{m}/{runs['sumall']}"], tabs[f"{m}/{runs['raw']}"], 'acc')
        # compact_mask (compact-prompt masking) vs compact raw_coded and coded
        for f in ('c_rep_ok', 'c_out_ok', 'c_mask_ok'):
            if have(f'{m}/ho_compact_{f}', f'{m}/ho_compact_rawcoded'):
                tests[f'{m}/compact_mask_{f}-rawcoded'] = paired(tabs[f'{m}/ho_compact_{f}'], tabs[f'{m}/ho_compact_rawcoded'], 'acc')
        if have(f'{m}/ho_compact_c_mask_ok', f'{m}/ho_compact_coded'):
            tests[f'{m}/compact_mask_mask_ok-coded'] = paired(tabs[f'{m}/ho_compact_c_mask_ok'], tabs[f'{m}/ho_compact_coded'], 'acc')
        # outcome_first: outcome-first vs same-wording raw
        for w, f, label, base in (('orig', 'raw_of', 'ho_orig_raw', ORIG['raw']),
                                  ('orig', 'raw_coded_of', 'ho_orig_rawcoded', ORIG['rawcoded']),
                                  ('compact', 'raw_of', 'ho_compact_raw', 'ho_compact_raw')):
            if have(f'{m}/ho_{w}_{f}', f'{m}/{base}'):
                tests[f'{m}/outcome_first_{w}_{f}-{label}'] = paired(tabs[f'{m}/ho_{w}_{f}'], tabs[f'{m}/{base}'], 'acc')
        # robust (no-quota robustness set): Correctness-only - Raw (pre-specified); masking vs Raw+Correctness
        if have(f"{m}/{ROB['coded']}", f"{m}/{ROB['raw']}"):
            tests[f'{m}/robust_coded-raw'] = paired(tabs[f"{m}/{ROB['coded']}"], tabs[f"{m}/{ROB['raw']}"], 'acc')
        for f in ('rep_ok', 'out_ok', 'mask_ok'):
            if have(f'{m}/rob_mask_{f}', f"{m}/{ROB['rawcoded']}"):
                tests[f'{m}/robust_mask_{f}-rawcoded'] = paired(tabs[f'{m}/rob_mask_{f}'], tabs[f"{m}/{ROB['rawcoded']}"], 'acc')
    # Holm within each pre-specified family (across the two models)
    fams = {'balanced_P1': [], 'balanced_P2': [], 'balanced_P3': [], 'compact_lines_sum-raw': [], 'robust_coded-raw': []}
    for k, v in tests.items():
        for f in fams:
            if f in k:
                p = v.get('p_wilcoxon', v.get('p_mannwhitney'))
                if p is not None:
                    fams[f].append((k, p))
    for f, lst in fams.items():
        if lst:
            for (k, _), ph in zip(lst, am.holm([p for _, p in lst])):
                tests[k]['p_holm'] = float(ph)
    (out / 'followup.json').write_text(json.dumps(dict(runs=res, tests=tests), indent=1, default=float))
    lines = ['# Post-review results (analyze_followup.py)', '', '| run | n | acc | prepost | toB | lead 0-6 | lead >=15 | repeat | last word |',
             '|---|---|---|---|---|---|---|---|---|']
    for k, s in res.items():
        kk = s['kernel']
        if 'copy_prev_truth' not in kk:   # balanced runs: kernel per block length; show L=10
            kk = kk.get(10) or next(iter(kk.values()))
        lines.append(f"| {k} | {s['n_episodes']} | {fmtci(s['acc'])} | {fmtci(s['prepost'], 1, 3)} | "
                     f"{fmtci(s['prepost_toB'], 1, 3)} | {fmtci(s['prepost_lead0-6'], 1, 3)} | "
                     f"{fmtci(s['prepost_lead>=15'], 1, 3)} | {kk['copy_prev_truth']['w']:.2f} | "
                     f"{kk['repeat_last_word']['w']:.2f} |" if 'repeat_last_word' in kk else
                     f"| {k} | {s['n_episodes']} | {fmtci(s['acc'])} | {fmtci(s['prepost'], 1, 3)} | "
                     f"{fmtci(s['prepost_toB'], 1, 3)} | {fmtci(s['prepost_lead0-6'], 1, 3)} | "
                     f"{fmtci(s['prepost_lead>=15'], 1, 3)} | {kk['copy_prev_truth']['w']:.2f} | – |")
    lines += ['', '## Tests', '']
    for k, v in tests.items():
        lines.append(f'- {k}: ' + json.dumps(v, default=float))
    (out / 'followup.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
