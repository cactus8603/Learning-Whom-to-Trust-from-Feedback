"""Post hoc analyses added after the main analysis (exploratory; CPU only, reads existing run outputs).

lead_vs_order
    Lead vs. phase order. In the main episodes A's accumulated lead at a reversal is confounded with phase order.
    The robustness set (no outcome quotas, irregular dwell 6-16) has leads from 0 to 32 at reversals that occur
    at varied times, so adaptation is regressed on |A's lead| there. Only reversals whose pre (3 trials) and
    post (trials 8-10) windows lie inside the two schedules that meet at the reversal are used.
window_sensitivity
    Window sensitivity of adaptation on the main held-out episodes: post windows k = 1-3, 4-6, 7-9 after the
    reversal (k = 0 is the first trial of the new schedule) and pre windows of 3 or 5 trials.
api_adaptation
    Proprietary models on the adaptation measure. API runs sample every fourth trial, so adaptation is computed
    on the sampled trials in a wider window (pre: 5 trials before the reversal; post: k = 4-9), and the open
    models, rules and learner are scored on exactly the same trials, episodes and cover-story slot.
repeat_vs_adaptation
    Repeat weight vs. adaptation across the five open models and four history formats (descriptive).
implied_hazard
    Implied hazard rate: a fixed-hazard Bayesian change-point observer (cogmodels.changepoint_belief) with a
    logistic readout is fitted to each system's choices over a grid of hazard rates h; the best h is a descriptive
    index of how changeable the system behaves as if the world were (true rate: 4 reversals / 80 trials = .05).
    Episode-pair bootstrap of the argmin (readout refitted per h on all data), parameter recovery on synthetic
    observers, and a repeat on the robustness set.
recent_vs_older
    Recent vs. older evidence: logistic regression of P(choose A) on the signed correctness of the last five
    trials and on A's accumulated lead before them (log-odds per trial).
api_balanced
    GPT-6-Astra on balanced schedules (block length 10; always-A = 50%), every fourth trial, compared with the two
    8B open models, the rules and the learner on exactly the same trials and cover-story slot.
api_effort
    GPT-6-Astra reasoning effort: Raw on the API subset at effort 'high' vs. the original 'low' (same trials).
hazard_by_block
    Implied hazard rate across balanced block lengths 10/20/40 (true rates 7/80, 3/80, 1/80): GPT-6-Astra (Raw,
    every fourth trial), the two 8B open models (Raw and Correctness-only) and the learner on the same trials.
api_dense
    GPT-6-Astra Raw sampled on every trial (12 episode pairs): adaptation with the standard windows (pre 3,
    trials 8-10), compared with the five open models and the learner on the same episodes and slot.
hazard_by_block_families
    Robustness of hazard_by_block (post hoc, after hazard_by_block): (a) the same schedule-sensitivity
    test with two other belief families (delta rule, learning rate alpha; last-K window count, K); (b) direct
    bootstrap tests of the parameter difference between block lengths; (c) 6-fold cross-validated (by episode
    pair) prediction: block-length-specific vs. one shared parameter, and family vs. family.
reasoning_vs_uncertainty
    Hidden / visible reasoning of the proprietary models vs. the Bayesian volatility learner's uncertainty
    (entropy of its predicted P(A correct)), with the learner's volatility estimate, trial and phase as covariates.

Usage: python -m vtrust.analysis.analyze_posthoc [--out results/posthoc] [--only SECTION ...]
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from vtrust.analysis import analyze_adaptation as aa
from vtrust.analysis import analyze_followup as af
from vtrust.analysis import analyze_main as am
from vtrust.analysis import analyze_mechanism as mech
from vtrust.cognitive import cogmodels as cm
from vtrust.paths import DATA_DIR, RESULTS_DIR, RUNS_API_DIR

MODELS = aa.MODELS
FMT4 = {'Raw': 'ho_full_text', 'Raw+Correctness': 'ho_full_rawcoded', 'Correctness-only': 'ho_full_coded',
        'Summary': 'ho_sum_all'}
RULES = ('Always follow A', 'Count rule (all trials)', 'Count rule (last 5)', 'Bayesian volatility learner')
rng0 = 0


# ----------------------------------------------------------------------------- generic reversal items

def credit_series(run):
    """{(base, slot): (ep, {t: P(choose A) credit})} from a loaded run (twin-averaged)."""
    out = {}
    for slot, eps in run['slots'].items():
        for b, trials in eps.items():
            out[(b, slot)] = (trials[0]['ep'], {x['t']: float(am.choice_credit([x['py']])[0]) for x in trials})
    return out


def items(series, pre_n=3, post_k=(7, 8, 9), clean=True, allowed_t=None):
    """Per (base, reversal): dict(dir, lead, adapt) averaged over slots; windows may be partially sampled."""
    acc = defaultdict(list)
    for (b, slot), (ep, c) in series.items():
        s = np.array([2 * tr['a_correct'] - 1 for tr in ep['trials']], float)
        revs = am.true_reversals(ep)
        for i, r in enumerate(revs):
            if clean and ((i + 1 < len(revs) and revs[i + 1] <= r + max(post_k)) or
                          (i > 0 and revs[i - 1] > r - pre_n)):
                continue
            new_a = ep['trials'][r - 1]['p_a'] > 0.5
            f = (lambda v: v) if new_a else (lambda v: 1 - v)
            pre = [f(c[t]) for t in range(r - pre_n, r) if t >= 2 and t in c and (allowed_t is None or t in allowed_t)]
            post = [f(c[t]) for t in (r + k for k in post_k) if t in c and (allowed_t is None or t in allowed_t)]
            if not pre or not post:
                continue
            acc[(b, r)].append((('toA' if new_a else 'toB'), abs(s[:r - 1].sum()), np.mean(post) - np.mean(pre)))
    return {k: dict(dir=v[0][0], lead=v[0][1], adapt=float(np.mean([x[2] for x in v]))) for k, v in acc.items()}


def pooled(item_sets):
    """Average adaptation per (base, reversal) over several models/item sets (keys present in all)."""
    keys = sorted(set.intersection(*[set(d) for d in item_sets]))
    return {k: dict(item_sets[0][k], adapt=float(np.mean([d[k]['adapt'] for d in item_sets]))) for k in keys}


def boot_by_episode(it, stat, n=10000, seed=0):
    eps = sorted({k[0] for k in it})
    by = defaultdict(list)
    for k, v in it.items():
        by[k[0]].append(v)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        smp = [x for e in rng.choice(eps, len(eps)) for x in by[e]]
        vals.append(stat(smp))
    vals = np.array(vals)
    vals = vals[~np.isnan(vals)]
    return [float(np.quantile(vals, .025)), float(np.quantile(vals, .975))]


def slope(xs):
    """OLS slope of adaptation on |lead| (per 10 correct trials), with a direction covariate."""
    if len(xs) < 5:
        return float('nan')
    y = np.array([x['adapt'] for x in xs])
    X = np.column_stack([np.ones(len(xs)), [x['lead'] / 10 for x in xs], [x['dir'] == 'toA' for x in xs]])
    if np.linalg.matrix_rank(X) < 3:
        X = X[:, :2]
    return float(np.linalg.lstsq(X, y, rcond=None)[0][1])


def mean_adapt(xs):
    return float(np.mean([x['adapt'] for x in xs])) if xs else float('nan')


def describe(it):
    v = list(it.values())
    lo = [x for x in v if x['lead'] <= 6]
    hi = [x for x in v if x['lead'] >= 15]
    return dict(n_reversals=len(v), n_episodes=len({k[0] for k in it}),
                mean=mean_adapt(v), mean_ci=boot_by_episode(it, mean_adapt),
                slope_per10=slope(v), slope_ci=boot_by_episode(it, slope),
                lead_le6=mean_adapt(lo), n_le6=len(lo), lead_ge15=mean_adapt(hi), n_ge15=len(hi))


def rule_series(eps, rule):
    r = aa.rule_run(eps, rule)
    return credit_series(dict(slots=r['slots']))


# ----------------------------------------------------------------------------- lead_vs_order

def lead_vs_order(runs):
    E = [json.loads(l) for l in open(DATA_DIR / 'episodes_robust_v3/episodes.jsonl')]
    E = [e for e in E if e['split'] == 'held_out' and not e['episode_id'].endswith('t')]
    res = {}
    cond8 = {'Raw': af.ROB['raw'], 'Raw+Correctness': af.ROB['rawcoded'], 'Correctness-only': af.ROB['coded'],
             'Summary': af.ROB['sumall']}
    for name, run in cond8.items():
        per = [items(credit_series(af.load_run(runs / m / run))) for m in ('qwen3vl8b', 'internvl8b')
               if (runs / m / run).exists()]
        if len(per) == 2:
            res[f'{name} (two 8B models)'] = describe(pooled(per))
    for name, run in (('Raw', 'rob_full'), ('Summary', 'rob_sum_all')):
        per = [items(credit_series(af.load_run(runs / m / run))) for m in MODELS]
        res[f'{name} (five models)'] = describe(pooled(per))
    for rule in RULES:
        res[rule] = describe(items(rule_series(E, rule)))
    return res


# ----------------------------------------------------------------------------- window_sensitivity

def window_sensitivity(runs):
    E = aa.heldout_episodes()
    windows = [(3, (1, 2, 3)), (3, (4, 5, 6)), (3, (7, 8, 9)), (5, (7, 8, 9)), (5, (4, 5, 6))]
    series = {f: {m: credit_series(af.load_run(runs / m / run)) for m in MODELS} for f, run in FMT4.items()}
    rules = {r: rule_series(E, r) for r in RULES}
    res = {}
    for pre_n, post in windows:
        key = f'pre {pre_n}, post k={post[0]}-{post[-1]}'
        row = {}
        for f in FMT4:
            it = pooled([items(series[f][m], pre_n, post) for m in MODELS])
            row[f] = dict(mean=mean_adapt(list(it.values())), ci=boot_by_episode(it, mean_adapt, n=2000))
        for r in RULES:
            row[r] = dict(mean=mean_adapt(list(items(rules[r], pre_n, post).values())))
        order = sorted(FMT4, key=lambda f: -row[f]['mean'])
        row['_order'] = order
        res[key] = row
    return res


# ----------------------------------------------------------------------------- api_adaptation

def api_series(path, condition):
    rows = [json.loads(l) for l in open(path)]
    rows = [r for r in rows if r['condition'] == condition and r.get('y') is not None]
    eps = {e['episode_id']: e for e in (json.loads(l) for l in open(DATA_DIR / 'episodes_v3/episodes.jsonl'))}
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        base = r['episode_id'][:-1] if r['episode_id'].endswith('t') else r['episode_id']
        acc[(base, r['domain_slot'])][r['t']].append(float(r['y']))
    out = {}
    for (b, slot), d in acc.items():
        out[(b, slot)] = (eps[b], {t: float(am.choice_credit([np.mean(v)])[0]) for t, v in d.items()})
    return out


def api_adaptation(runs):
    api = {'GPT-6-Astra': RUNS_API_DIR / 'main_gpt6astra.jsonl', 'Claude Fable 5.2': RUNS_API_DIR / 'main_fable52.jsonl'}
    cmap = {'Raw': 'raw', 'Correctness-only': 'correct_only', 'Summary': 'summary'}
    pre_n, post = 5, (4, 5, 6, 7, 8, 9)
    ref = api_series(api['GPT-6-Astra'], 'raw')
    keys = set(ref)                                       # (base, slot) in the API subset
    T = {t for (_, c) in ref.values() for t in c}
    E = sorted({k[0] for k in keys})
    allE = {e['episode_id']: e for e in aa.heldout_episodes()}
    res = {}
    for f, cond in cmap.items():
        row = {}
        for name, p in api.items():
            it = items(api_series(p, cond), pre_n, post, allowed_t=T)
            row[name] = dict(mean=mean_adapt(list(it.values())), ci=boot_by_episode(it, mean_adapt, n=2000), n=len(it))
        per = []
        for m in MODELS:
            s = {k: v for k, v in credit_series(af.load_run(runs / m / FMT4[f])).items() if k in keys}
            per.append(items(s, pre_n, post, allowed_t=T))
        it = pooled(per)
        row['Open models (mean of five)'] = dict(mean=mean_adapt(list(it.values())), ci=boot_by_episode(it, mean_adapt, n=2000), n=len(it))
        res[f] = row
    eps = [allE[b] for b in E]
    res['rules'] = {r: mean_adapt(list(items(rule_series(eps, r), pre_n, post, allowed_t=T).values())) for r in RULES}
    res['subset'] = dict(n_episode_pairs=len(E), slots=sorted({k[1] for k in keys}), sampled_t=sorted(T))
    return res


# ----------------------------------------------------------------------------- repeat_vs_adaptation

def repeat_vs_adaptation():
    ad = json.loads((RESULTS_DIR / 'main/adaptation/adaptation.json').read_text())['formats']
    arm = {'Raw': 'A|full|text', 'Raw+Correctness': 'A+|full|text', 'Correctness-only': 'B|full|text',
           'Summary': 'C|sum_all|text'}
    pts = []
    for m in MODELS:
        k = json.loads((RESULTS_DIR / f'main/mech_{m}.json').read_text())['kernels']
        for f, a in arm.items():
            kk = next(x for x in k if x.endswith('/' + a))
            pts.append(dict(model=m, format=f, repeat=k[kk]['coef']['copy_prev_truth']['w'],
                            adapt=ad[f]['prepost']['per_model'][m]))
    x, y = np.array([p['repeat'] for p in pts]), np.array([p['adapt'] for p in pts])
    rank = lambda v: np.argsort(np.argsort(v))
    within = []
    for f in arm:   # across models within a format
        q = [p for p in pts if p['format'] == f]
        within.append(dict(format=f, spearman=float(np.corrcoef(rank([p['repeat'] for p in q]),
                                                                  rank([p['adapt'] for p in q]))[0, 1])))
    return dict(points=pts, spearman_all=float(np.corrcoef(rank(x), rank(y))[0, 1]), within_format=within)


# ----------------------------------------------------------------------------- implied_hazard / recent_vs_older helpers

HS = [0.0, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.075, 0.1, 0.15, 0.2, 0.3]
_QC = {}


def _q(ep):
    k = (ep['episode_id'], len(ep['trials']), ep.get('order'))
    if k not in _QC:
        o = np.array([tr['a_correct'] for tr in ep['trials']], float)
        _QC[k] = (o, {h: cm.changepoint_belief(o, h) for h in HS})
    return _QC[k]


def _rows(series):
    """[(base, ts, y, o, qdict)] with y = P(choose A) (soft), trials t >= 2."""
    out = []
    for (b, slot), (ep, c) in series.items():
        ts = np.array([t for t in sorted(c) if t >= 2])
        if not len(ts):
            continue
        o, Q = _q(ep)
        out.append((b, ts, np.array([c[t] for t in ts]), o, Q))
    return out


def _soft_nll(X, y, w):
    p = np.clip(1 / (1 + np.exp(-(X @ w))), 1e-9, 1 - 1e-9)
    y = np.clip(y, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _wfit(X, y, wr, w0, iters=25):
    """Weighted soft-target logistic regression (row weights wr), warm-started at w0; same ridge as
    analyze_mechanism.fit_soft_logistic."""
    w = w0.copy()
    R = 1e-4 * np.eye(X.shape[1])
    R[0, 0] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w)))
        g = X.T @ (wr * (p - y)) + R @ w
        H = (X * (wr * p * (1 - p))[:, None]).T @ X + R + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


def hazard_fit(rows, n_boot=2000, seed=0, return_boot=False):
    """Fixed-hazard change-point observer + logistic readout, hazard on the grid HS.
    CI: episode-pair bootstrap in which the readout (intercept, sensitivity) is refitted at every hazard in every
    bootstrap sample (boot_ci_fixed_readout: the readout refitted only once on the full data, for comparison)."""
    bases = sorted({r[0] for r in rows})
    bi = {b: i for i, b in enumerate(bases)}
    ridx = np.concatenate([np.full(len(r[1]), bi[r[0]]) for r in rows])
    y = np.clip(np.concatenate([r[2] for r in rows]), 1e-6, 1 - 1e-6)
    per = np.zeros((len(HS), len(bases)))
    Xs, Ws = [], []
    for j, h in enumerate(HS):
        X = np.concatenate([np.column_stack([np.ones(len(r[1])), r[4][h][r[1] - 1] - 0.5]) for r in rows])
        w = mech.fit_soft_logistic(X, y)
        per[j] = np.bincount(ridx, _soft_nll(X, y, w), minlength=len(bases))
        Xs.append(X)
        Ws.append(w)
    tot = per.sum(1)
    best = HS[int(np.argmin(tot))]
    rng = np.random.default_rng(seed)
    bs, bs_fixed = [], []
    for _ in range(n_boot):
        c = np.bincount(rng.integers(0, len(bases), len(bases)), minlength=len(bases)).astype(float)
        bs_fixed.append(HS[int(np.argmin(per @ c))])
        wr = c[ridx]
        nll = [float(wr @ _soft_nll(X, y, _wfit(X, y, wr, w0))) for X, w0 in zip(Xs, Ws)]
        bs.append(HS[int(np.argmin(nll))])
    q = lambda v: [float(np.quantile(v, .025)), float(np.quantile(v, .975))]
    out = dict(best_h=best, boot_ci=q(bs), boot_ci_fixed_readout=q(bs_fixed),
               share_boot_h0=float(np.mean(np.array(bs) == 0)),
               dnll={str(h): float(tot[j] - tot.min()) for j, h in enumerate(HS)},
               dnll_range=float(tot.max() - tot.min()), n_trials=int(len(y)), n_pairs=len(bases))
    if return_boot:
        out['_boot'] = np.array(bs)
    return out


def recent_older(rows, n_boot=1000, seed=0):
    def design(r):
        s = 2 * r[3] - 1
        cs = np.concatenate([[0.0], np.cumsum(s)])
        t = r[1]
        rec = cs[t - 1] - cs[np.maximum(0, t - 6)]
        old = cs[np.maximum(0, t - 6)]
        return np.column_stack([np.ones(len(t)), rec, old])
    D = [(r[0], design(r), r[2]) for r in rows]
    fit = lambda dd: mech.fit_soft_logistic(np.vstack([d[1] for d in dd]), np.concatenate([d[2] for d in dd]))
    w = fit(D)
    bases = sorted({d[0] for d in D})
    by = defaultdict(list)
    for d in D:
        by[d[0]].append(d)
    rng = np.random.default_rng(seed)
    B = np.array([fit([d for b in rng.choice(bases, len(bases)) for d in by[b]]) for _ in range(n_boot)])
    ci = lambda v: [float(np.quantile(v, .025)), float(np.quantile(v, .975))]
    return dict(w_recent=float(w[1]), w_recent_ci=ci(B[:, 1]), w_older=float(w[2]), w_older_ci=ci(B[:, 2]),
                older_over_recent=float(w[2] / w[1]) if w[1] else float('nan'))


def _soft_api(path, cond):
    """Like api_series but keeps the twin-averaged P(choose A) instead of choice credit."""
    rows = [json.loads(l) for l in open(path)]
    rows = [r for r in rows if r['condition'] == cond and r.get('y') is not None]
    eps = {e['episode_id']: e for e in (json.loads(l) for l in open(DATA_DIR / 'episodes_v3/episodes.jsonl'))}
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        base = r['episode_id'][:-1] if r['episode_id'].endswith('t') else r['episode_id']
        acc[(base, r['domain_slot'])][r['t']].append(float(r['y']))
    return {k: (eps[k[0]], {t: float(np.mean(v)) for t, v in d.items()}) for k, d in acc.items()}


def soft_series(run):
    out = {}
    for slot, eps in run['slots'].items():
        for b, trials in eps.items():
            out[(b, slot)] = (trials[0]['ep'], {x['t']: float(x['py']) for x in trials})
    return out


def rule_soft(eps, rule):
    r = aa.rule_run(eps, rule)
    return {(b, 'rule'): (trs[0]['ep'], {x['t']: x['py'] for x in trs}) for b, trs in r['slots']['rule'].items()}


API = {'GPT-6-Astra': RUNS_API_DIR / 'main_gpt6astra.jsonl', 'Claude Fable 5.2': RUNS_API_DIR / 'main_fable52.jsonl'}
API_COND = {'Raw': 'raw', 'Correctness-only': 'correct_only', 'Summary': 'summary'}


def implied_hazard_and_recent(runs):
    res5, res6 = {}, {}
    for f, run in FMT4.items():
        for m in MODELS:
            rows = _rows(soft_series(af.load_run(runs / m / run)))
            res5[f'{f} | {MODELS[m]}'] = hazard_fit(rows)
            res6[f'{f} | {MODELS[m]}'] = recent_older(rows)
    for name, p in API.items():
        for f, c in API_COND.items():
            rows = _rows(_soft_api(p, c))
            res5[f'{f} | {name}'] = hazard_fit(rows)
            res6[f'{f} | {name}'] = recent_older(rows)
    E = aa.heldout_episodes()
    for rule in ('Count rule (all trials)', 'Count rule (last 5)', 'Bayesian volatility learner'):
        rows = _rows(rule_soft(E, rule))
        res5[rule] = hazard_fit(rows)
        res6[rule] = recent_older(rows)
    # robustness set (no quotas, irregular dwell): open models only
    R = [json.loads(l) for l in open(DATA_DIR / 'episodes_robust_v3/episodes.jsonl')]
    R = [e for e in R if e['split'] == 'held_out' and not e['episode_id'].endswith('t')]
    rob = {}
    for f, run in (('Raw', 'rob_full'), ('Summary', 'rob_sum_all')):
        for m in MODELS:
            rob[f'{f} | {MODELS[m]}'] = hazard_fit(_rows(soft_series(af.load_run(runs / m / run))))
    for f, run in (('Raw+Correctness', af.ROB['rawcoded']), ('Correctness-only', af.ROB['coded'])):
        for m in ('qwen3vl8b', 'internvl8b'):
            d = runs / m / run
            if list(d.glob('_COMPLETE_*')):
                rob[f'{f} | {MODELS[m]}'] = hazard_fit(_rows(soft_series(af.load_run(d))))
    for rule in ('Count rule (all trials)', 'Count rule (last 5)', 'Bayesian volatility learner'):
        rob[rule] = hazard_fit(_rows(rule_soft(R, rule)))
    rob['_true_rate'] = float(np.mean([len([x for x in e['reversals'] if x > 1]) for e in R]) / 80)
    return res5, res6, rob


def implied_hazard_recovery(n_sim=40, seed=1):
    """Synthetic change-point observers with known h; binary choices from a logistic readout."""
    E = aa.heldout_episodes()
    rng = np.random.default_rng(seed)
    out = {}
    for design, every in (('open-model design (48 pairs, all trials)', 1), ('API design (24 pairs, every 4th trial)', 4)):
        eps = E if every == 1 else E[:24]
        for h in (0.0, 0.01, 0.02, 0.05, 0.1):
            for beta in (4.0, 12.0):
                got = []
                for _ in range(n_sim):
                    series = {}
                    for ep in eps:
                        o, Q = _q(ep)
                        q = cm.changepoint_belief(o, h) if h not in Q else Q[h]
                        p = 1 / (1 + np.exp(-beta * (q - 0.5)))
                        series[(ep['episode_id'], 's')] = (ep, {t: float(rng.random() < p[t - 1])
                                                                for t in range(2, 81) if t % every == 0 or every == 1})
                    got.append(hazard_fit(_rows(series), n_boot=1)['best_h'])
                out[f'{design} | true h={h} | beta={beta}'] = dict(median=float(np.median(got)),
                                                                     q10=float(np.quantile(got, .1)),
                                                                     q90=float(np.quantile(got, .9)))
    return out


# ----------------------------------------------------------------------------- reasoning_vs_uncertainty

def reasoning_vs_uncertainty():
    eps = {e['episode_id']: e for e in (json.loads(l) for l in open(DATA_DIR / 'episodes_v3/episodes.jsonl'))}
    cache = {}

    def learner(eid):
        if eid not in cache:
            o = np.array([tr['a_correct'] for tr in eps[eid]['trials']], float)
            cache[eid] = cm.volatile_belief(o)
        return cache[eid]
    flags = {'GPT-6-Astra': lambda r: (r['usage'].get('output_tokens_details') or {}).get('reasoning_tokens', 0) > 0,
             'Claude Fable 5.2': lambda r: r.get('parse') != 'exact'}
    res = {}
    for name, p in API.items():
        rows = [json.loads(l) for l in open(p)]
        for f, c in (('Raw', 'raw'), ('Correctness-only', 'correct_only')):
            R = [r for r in rows if r['condition'] == c and r.get('y') is not None]
            y, X, g, acc = [], [], [], []
            for r in R:
                B = learner(r['episode_id'])
                t = r['t']
                q, v = B['q'][t - 1], B['v'][t - 1]
                ent = -(q * np.log2(q) + (1 - q) * np.log2(1 - q))
                y.append(float(flags[name](r)))
                X.append([ent, v, t / 80, float(r['phase'] != 'stable')])
                g.append(r['episode_id'].rstrip('t'))
                acc.append(float(r['correct']))
            y, X, acc, G = np.array(y), np.array(X), np.array(acc), np.array(g)
            Z = (X - X.mean(0)) / X.std(0)
            A = np.column_stack([np.ones(len(y)), Z])
            w = mech.fit_soft_logistic(A, y)
            U = sorted(set(g))
            idx = {u: np.where(G == u)[0] for u in U}
            rng = np.random.default_rng(0)
            boots = []
            for _ in range(2000):
                ii = np.concatenate([idx[u] for u in rng.choice(U, len(U))])
                boots.append(mech.fit_soft_logistic(A[ii], y[ii]))
            boots = np.array(boots)
            qs = np.quantile(X[:, 0], [.25, .5, .75])
            qb = np.digitize(X[:, 0], qs)
            strata = []
            for k in range(4):
                m = qb == k
                strata.append(dict(reasoning_rate=float(y[m].mean()),
                                   acc_with=float(acc[m & (y == 1)].mean()) if (m & (y == 1)).sum() else float('nan'),
                                   n_with=int((m & (y == 1)).sum()),
                                   acc_without=float(acc[m & (y == 0)].mean()) if (m & (y == 0)).sum() else float('nan'),
                                   n_without=int((m & (y == 0)).sum())))
            names = ['entropy', 'volatility', 'trial', 'volatile phase']
            res[f'{name} | {f}'] = dict(
                n=len(y), reasoning_rate=float(y.mean()),
                coef_z={n: dict(w=float(w[i + 1]), ci=[float(np.quantile(boots[:, i + 1], .025)),
                                                       float(np.quantile(boots[:, i + 1], .975))])
                        for i, n in enumerate(names)},
                by_entropy_quartile=strata)
    return res


# ----------------------------------------------------------------------------- api_balanced

def api_balanced(runs):
    path = RUNS_API_DIR / 'bal10_gpt6astra_low.jsonl'
    eps = {e['episode_id']: e for e in (json.loads(l) for l in open(DATA_DIR / 'episodes_balanced_v1/episodes.jsonl'))}

    def api(cond):
        acc = defaultdict(lambda: defaultdict(list))
        for r in (json.loads(l) for l in open(path)):
            if r['condition'] == cond and r.get('y') is not None:
                b = r['episode_id'][:-1] if r['episode_id'].endswith('t') else r['episode_id']
                acc[(b, r['domain_slot'])][r['t']].append(float(r['y']))
        return {k: (eps[k[0]], {t: float(np.mean(v)) for t, v in d.items()}) for k, d in acc.items()}
    ref = api('raw')
    keys, T = set(ref), {t for (_, c) in ref.values() for t in c}
    bases = sorted({k[0] for k in keys})

    def accuracy(series):
        per = defaultdict(list)
        for (b, slot), (ep, c) in series.items():
            ts = [t for t in c if t >= 2 and t in T]
            cr = am.choice_credit([c[t] for t in ts])
            ac = np.array([ep['trials'][t - 1]['a_correct'] for t in ts])
            per[b].append(float(np.mean(cr * ac + (1 - cr) * (1 - ac))))
        v = np.array([np.mean(per[b]) for b in sorted(per)])
        lo, hi = am.boot_mean_ci(v)
        return dict(mean=float(v.mean()), ci=[float(lo), float(hi)], n=len(v))

    def adapt(series):
        it = items({k: (ep, {t: float(am.choice_credit([x])[0]) for t, x in c.items()}) for k, (ep, c) in series.items()},
                   5, (4, 5, 6, 7, 8, 9), allowed_t=T)
        return dict(mean=mean_adapt(list(it.values())), ci=boot_by_episode(it, mean_adapt, n=2000), n=len(it))
    res = {}
    for f, cond, run in (('Raw', 'raw', 'bal_raw'), ('Correctness-only', 'correct_only', 'bal_coded')):
        s = api(cond)
        row = {'GPT-6-Astra (low)': dict(accuracy=accuracy(s), adaptation=adapt(s), hazard=hazard_fit(_rows(s)))}
        for m in ('qwen3vl8b', 'internvl8b'):
            o = {k: v for k, v in soft_series(af.load_run(runs / m / run)).items() if k in keys}
            row[MODELS[m]] = dict(accuracy=accuracy(o), adaptation=adapt(o), hazard=hazard_fit(_rows(o)))
        res[f] = row
    E = [eps[b] for b in bases]
    res['rules'] = {}
    for r in RULES:
        s = {(b, 'scenario'): v for (b, _), v in rule_soft(E, r).items()}
        res['rules'][r] = dict(accuracy=accuracy(s), adaptation=adapt(s))
    res['subset'] = dict(n_episode_pairs=len(bases), sampled_t=sorted(T), block_length=10)
    return res


# ----------------------------------------------------------------------------- api_effort

def api_effort():
    eps = {e['episode_id']: e for e in (json.loads(l) for l in open(DATA_DIR / 'episodes_v3/episodes.jsonl'))}
    files = {'low': RUNS_API_DIR / 'main_gpt6astra.jsonl', 'high': RUNS_API_DIR / 'main_gpt6astra_high.jsonl'}
    raw = {k: {(r['episode_id'], r['t']): r for r in (json.loads(l) for l in open(p))
               if r['condition'] == 'raw' and r.get('y') is not None} for k, p in files.items()}
    common = set(raw['low']) & set(raw['high'])
    T = {t for (_, t) in common}

    def series(k):
        acc = defaultdict(lambda: defaultdict(list))
        for (eid, t) in common:
            b = eid[:-1] if eid.endswith('t') else eid
            acc[(b, 'scenario')][t].append(float(raw[k][(eid, t)]['y']))
        return {kk: (eps[kk[0]], {t: float(np.mean(v)) for t, v in d.items()}) for kk, d in acc.items()}

    def accuracy(sr):
        per = defaultdict(list)
        for (b, _), (ep, c) in sr.items():
            ts = [t for t in c if t >= 2]
            cr = am.choice_credit([c[t] for t in ts])
            ac = np.array([ep['trials'][t - 1]['a_correct'] for t in ts])
            per[b].append(float(np.mean(cr * ac + (1 - cr) * (1 - ac))))
        v = np.array([np.mean(per[b]) for b in sorted(per)])
        lo, hi = am.boot_mean_ci(v)
        return v, dict(mean=float(v.mean()), ci=[float(lo), float(hi)], n=len(v))
    res = {}
    accs = {}
    for k in files:
        sr = series(k)
        accs[k], a = accuracy(sr)
        it = items({kk: (ep, {t: float(am.choice_credit([x])[0]) for t, x in c.items()}) for kk, (ep, c) in sr.items()},
                   5, (4, 5, 6, 7, 8, 9), allowed_t=T)
        rt = [(raw[k][x]['usage'].get('output_tokens_details') or {}).get('reasoning_tokens', 0) or 0 for x in common]
        res[k] = dict(accuracy=a, adaptation=dict(mean=mean_adapt(list(it.values())),
                                                  ci=boot_by_episode(it, mean_adapt, n=2000), n=len(it)),
                      hazard=hazard_fit(_rows(sr)), share_with_reasoning=float(np.mean(np.array(rt) > 0)),
                      median_reasoning_tokens_when_used=float(np.median([x for x in rt if x > 0])) if any(rt) else 0.0,
                      mean_output_tokens=float(np.mean([raw[k][x]['usage'].get('output_tokens', 0) for x in common])))
    d = accs['high'] - accs['low']
    lo, hi = am.boot_mean_ci(d)
    same = np.mean([raw['low'][x]['y'] == raw['high'][x]['y'] for x in common])
    res['high_minus_low_accuracy'] = dict(mean=float(d.mean()), ci=[float(lo), float(hi)], wilcoxon_p=float(am.wilcoxon_p(d)))
    res['choice_agreement'] = float(same)
    res['n_calls_compared'] = len(common)
    return res


# ----------------------------------------------------------------------------- hazard_by_block / api_dense

def _api_soft(paths, cond, eps):
    acc = defaultdict(lambda: defaultdict(list))
    for p in paths:
        for r in (json.loads(l) for l in open(p)):
            if r['condition'] == cond and r.get('y') is not None and r['episode_id'].rstrip('t') in eps:
                b = r['episode_id'][:-1] if r['episode_id'].endswith('t') else r['episode_id']
                acc[(b, r['domain_slot'])][r['t']].append(float(r['y']))
    return {k: (eps[k[0]], {t: float(np.mean(v)) for t, v in d.items()}) for k, d in acc.items()}


def _credit(sr):
    return {k: (ep, {t: float(am.choice_credit([x])[0]) for t, x in c.items()}) for k, (ep, c) in sr.items()}


def _restrict(sr, keys, T=None):
    return {k: (ep, {t: x for t, x in c.items() if T is None or t in T}) for k, (ep, c) in sr.items() if k in keys}


def hazard_by_block(runs):
    E = {e['episode_id']: e for e in (json.loads(l) for l in open(DATA_DIR / 'episodes_balanced_v1/episodes.jsonl'))
         if not e['episode_id'].endswith('t')}
    paths = [RUNS_API_DIR / 'bal10_gpt6astra_low.jsonl', RUNS_API_DIR / 'bal2040_gpt6astra_low.jsonl']
    open8 = {(m, f): soft_series(af.load_run(runs / m / run)) for m in ('qwen3vl8b', 'internvl8b')
             for f, run in (('Raw', 'bal_raw'), ('Correctness-only', 'bal_coded'))}
    res = {}
    for L in (10, 20, 40):
        eps = {b: e for b, e in E.items() if e['block_length'] == L}
        api = _api_soft(paths, 'raw', eps)
        keys = set(api)
        T = {t for (_, c) in api.values() for t in c}
        row = {'_true_h': (80 // L - 1) / 80, '_n_pairs': len(eps)}
        row['GPT-6-Astra Raw'] = dict(hazard=hazard_fit(_rows(api)),
                                      adaptation=mean_adapt(list(items(_credit(api), 5, (4, 5, 6, 7, 8, 9), allowed_t=T).values())))
        for (m, f), sr in open8.items():
            r = _restrict(sr, keys, T)
            row[f'{MODELS[m]} {f}'] = dict(hazard=hazard_fit(_rows(r)),
                                          adaptation=mean_adapt(list(items(_credit(r), 5, (4, 5, 6, 7, 8, 9), allowed_t=T).values())))
        for rule in ('Bayesian volatility learner', 'Count rule (last 5)'):
            r = _restrict({(b, 'scenario'): v for (b, _), v in rule_soft(list(eps.values()), rule).items()}, keys, T)
            row[rule] = dict(hazard=hazard_fit(_rows(r)),
                             adaptation=mean_adapt(list(items(_credit(r), 5, (4, 5, 6, 7, 8, 9), allowed_t=T).values())))
        res[f'L{L}'] = row
    return res


def api_dense(runs):
    E = {e['episode_id']: e for e in aa.heldout_episodes()}
    api = _api_soft([RUNS_API_DIR / 'main_dense12_gpt6astra_low.jsonl'], 'raw', E)
    keys = set(api)
    res = {'_n_pairs': len({k[0] for k in keys}), '_trials_per_copy': max(len(c) for _, c in api.values())}

    def summ(sr):
        it = items(_credit(sr), 3, (7, 8, 9))
        per = defaultdict(list)
        for (b, _), (ep, c) in sr.items():
            ts = [t for t in c if t >= 2]
            cr = am.choice_credit([c[t] for t in ts])
            ac = np.array([ep['trials'][t - 1]['a_correct'] for t in ts])
            per[b].append(float(np.mean(cr * ac + (1 - cr) * (1 - ac))))
        return dict(adaptation=mean_adapt(list(it.values())), adaptation_ci=boot_by_episode(it, mean_adapt, n=2000),
                    n_reversals=len(it), accuracy=float(np.mean([np.mean(v) for v in per.values()])),
                    lead_le6=mean_adapt([x for x in it.values() if x['lead'] <= 6]),
                    lead_ge15=mean_adapt([x for x in it.values() if x['lead'] >= 15]))
    res['GPT-6-Astra Raw'] = summ(api)
    for f, run in FMT4.items():
        per = [items(_credit(_restrict(soft_series(af.load_run(runs / m / run)), keys)), 3, (7, 8, 9)) for m in MODELS]
        it = pooled(per)
        res[f'Open models {f} (mean of five)'] = dict(adaptation=mean_adapt(list(it.values())),
                                                      adaptation_ci=boot_by_episode(it, mean_adapt, n=2000),
                                                      n_reversals=len(it))
    eps = [E[b] for b in sorted({k[0] for k in keys})]
    for rule in RULES:
        r = {(b, 'scenario'): v for (b, _), v in rule_soft(eps, rule).items()}
        res[rule] = summ(r)
    return res


# ----------------------------------------------------------------------------- hazard_by_block_families

ALPHAS = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
KS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 40, 80]
FAMILIES = {
    'change-point hazard h': (HS, lambda o, h: cm.changepoint_belief(o, h), 'higher = more volatile'),
    'delta-rule alpha': (ALPHAS, lambda o, a: cm.delta_rule(o, np.full(len(o), a)), 'higher = more volatile'),
    'window K': (KS, lambda o, k: cm.count_belief(o, k), 'lower = more volatile'),
}
_BC = {}


def _belief(fam, o, prm):
    k = (fam, prm, o.tobytes())
    if k not in _BC:
        _BC[k] = FAMILIES[fam][1](o, prm)
    return _BC[k]


def _design(rows, fam, prm):
    return np.concatenate([np.column_stack([np.ones(len(r[1])), _belief(fam, r[3], prm)[r[1] - 1] - 0.5])
                           for r in rows])


def family_fit(rows, fam, n_boot=1000, seed=0):
    grid = FAMILIES[fam][0]
    bases = sorted({r[0] for r in rows})
    bi = {b: i for i, b in enumerate(bases)}
    ridx = np.concatenate([np.full(len(r[1]), bi[r[0]]) for r in rows])
    y = np.clip(np.concatenate([r[2] for r in rows]), 1e-6, 1 - 1e-6)
    Xs = [_design(rows, fam, g) for g in grid]
    Ws = [mech.fit_soft_logistic(X, y) for X in Xs]
    tot = [float(_soft_nll(X, y, w).sum()) for X, w in zip(Xs, Ws)]
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        c = np.bincount(rng.integers(0, len(bases), len(bases)), minlength=len(bases)).astype(float)
        wr = c[ridx]
        bs.append(grid[int(np.argmin([wr @ _soft_nll(X, y, _wfit(X, y, wr, w0)) for X, w0 in zip(Xs, Ws)]))])
    bs = np.array(bs)
    return dict(best=grid[int(np.argmin(tot))], ci=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                dnll_range=float(max(tot) - min(tot))), bs


def _cv(rows_by_L, fam, shared, folds=6, seed=0):
    """Test NLL per trial; parameter (and readout) chosen on training pairs; shared=True picks one parameter for
    all block lengths (readout still fitted per block length)."""
    grid = FAMILIES[fam][0]
    rng = np.random.default_rng(seed)
    fold = {}
    for L, rows in rows_by_L.items():
        bases = sorted({r[0] for r in rows})
        for i, b in enumerate(rng.permutation(bases)):
            fold[(L, b)] = i % folds
    per_pair = defaultdict(float)
    n = 0
    for f in range(folds):
        tr = {L: [r for r in rows if fold[(L, r[0])] != f] for L, rows in rows_by_L.items()}
        te = {L: [r for r in rows if fold[(L, r[0])] == f] for L, rows in rows_by_L.items()}
        train_nll = {L: [] for L in rows_by_L}
        fits = {L: [] for L in rows_by_L}
        for L in rows_by_L:
            y = np.concatenate([r[2] for r in tr[L]])
            for g in grid:
                X = _design(tr[L], fam, g)
                w = mech.fit_soft_logistic(X, y)
                fits[L].append(w)
                train_nll[L].append(float(_soft_nll(X, y, w).sum()))
        if shared:
            j = int(np.argmin(np.sum([train_nll[L] for L in rows_by_L], 0)))
            pick = {L: j for L in rows_by_L}
        else:
            pick = {L: int(np.argmin(train_nll[L])) for L in rows_by_L}
        for L in rows_by_L:
            for r in te[L]:
                X = _design([r], fam, grid[pick[L]])
                v = _soft_nll(X, np.clip(r[2], 1e-6, 1 - 1e-6), fits[L][pick[L]])
                per_pair[(L, r[0])] += float(v.sum())
                n += len(v)
    return per_pair, n


def hazard_by_block_families():
    E = {e['episode_id']: e for e in (json.loads(l) for l in open(DATA_DIR / 'episodes_balanced_v1/episodes.jsonl'))
         if not e['episode_id'].endswith('t')}
    paths = [RUNS_API_DIR / 'bal10_gpt6astra_low.jsonl', RUNS_API_DIR / 'bal2040_gpt6astra_low.jsonl']
    systems = defaultdict(dict)
    for L in (10, 20, 40):
        eps = {b: e for b, e in E.items() if e['block_length'] == L}
        api = _api_soft(paths, 'raw', eps)
        keys, T = set(api), {t for (_, c) in api.values() for t in c}
        systems['GPT-6-Astra Raw'][L] = _rows(api)
        for rule in ('Bayesian volatility learner', 'Count rule (last 5)'):
            systems[rule][L] = _rows(_restrict({(b, 'scenario'): v for (b, _), v in
                                                rule_soft(list(eps.values()), rule).items()}, keys, T))
    return {name: _family_block(by_L) for name, by_L in systems.items()}


def _family_block(by_L):
    out = {}
    for fam in FAMILIES:
        fits, boots = {}, {}
        for L, rows in by_L.items():
            fits[f'L{L}'], boots[L] = family_fit(rows, fam)
        sign = -1 if fam == 'window K' else 1   # orient so that "more volatile" is larger
        diff = {}
        for a, b in ((10, 40), (10, 20), (20, 40)):
            d = sign * (boots[a] - boots[b])
            diff[f'L{a} vs L{b}'] = dict(share_more_volatile_at_shorter=float(np.mean(d > 0)),
                                         share_equal=float(np.mean(d == 0)), share_reversed=float(np.mean(d < 0)))
        pp_sep, n = _cv(by_L, fam, shared=False)
        pp_sh, _ = _cv(by_L, fam, shared=True)
        ks = sorted(pp_sep)
        dv = np.array([pp_sh[k] - pp_sep[k] for k in ks])   # > 0: block-length-specific predicts better
        bases = sorted({k[1] for k in ks})
        rng = np.random.default_rng(0)
        # per-base totals, weighted by how often each base is drawn (a base drawn several times counts several times)
        by_base = np.array([dv[[k[1] == bb for k in ks]].sum() for bb in bases])
        bt = [float(np.bincount(rng.choice(len(bases), len(bases)), minlength=len(bases)) @ by_base) for _ in range(2000)]
        out[fam] = dict(by_L=fits, differences=diff, direction=FAMILIES[fam][2],
                        cv_nll_per_trial_specific=float(sum(pp_sep.values()) / n),
                        cv_nll_per_trial_shared=float(sum(pp_sh.values()) / n),
                        cv_gain_specific_minus_shared_total=float(dv.sum()),
                        cv_gain_boot_share_positive=float(np.mean(np.array(bt) > 0)), cv_n_trials=n)
    return out



def api_compact_prompt(n_boot=10000, seed=0):
    """api_compact_prompt: GPT-6-Astra under the original vs the compact prompt, same 24 main
    held-out pairs, trials 4,8,...,80, effort low. Restricted to (episode, t, condition) answered under both prompts.
    Accuracy per pair; adaptation in the sparse window (pre 5, post 4-9) as in api_adaptation. Episode-pair bootstrap of
    differences. Decision rule fixed before results: "prompt dependence mainly affects open models" if the Raw
    adaptation difference has a 95% CI within +-0.1."""
    eps = {e['episode_id']: e for e in (json.loads(l) for l in open(DATA_DIR / 'episodes_v3/episodes.jsonl'))}
    files = {'orig': RUNS_API_DIR / 'main_gpt6astra.jsonl', 'compact': RUNS_API_DIR / 'main_compact_gpt6astra_low.jsonl'}
    conds = {'Raw': 'raw', 'Correctness-only': 'correct_only', 'Summary': 'summary'}
    R = {k: {(r['episode_id'], r['t'], r['condition']): r for r in (json.loads(l) for l in open(p))
             if r.get('y') is not None} for k, p in files.items()}
    common = set(R['orig']) & set(R['compact'])
    T = {x[1] for x in common}
    cells = {}
    for pr in files:
        for f, c in conds.items():
            acc = defaultdict(lambda: defaultdict(list))
            for (eid, t, cc) in common:
                if cc == c:
                    b = eid[:-1] if eid.endswith('t') else eid
                    acc[(b, 'scenario')][t].append(float(R[pr][(eid, t, cc)]['y']))
            sr = {k: (eps[k[0]], {t: float(np.mean(v)) for t, v in d.items()}) for k, d in acc.items()}
            pacc = {}
            for (b, _), (ep, cdict) in sr.items():
                ts = [t for t in cdict if t >= 2]
                cr = am.choice_credit([cdict[t] for t in ts])
                ac = np.array([ep['trials'][t - 1]['a_correct'] for t in ts])
                pacc[b] = float(np.mean(cr * ac + (1 - cr) * (1 - ac)))
            it = items(_credit(sr), 5, (4, 5, 6, 7, 8, 9), allowed_t=T)
            ad = defaultdict(list)
            for k, v in it.items():
                ad[k[0]].append(v['adapt'])
            cells[(pr, f)] = dict(acc=pacc, adapt=ad)
    bases = sorted(set.intersection(*[set(v['acc']) for v in cells.values()]))

    def m(cell, k, bs):
        if k == 'acc':
            return float(np.mean([cells[cell]['acc'][b] for b in bs]))
        return float(np.mean([x for b in bs for x in cells[cell]['adapt'].get(b, [])]))

    rng = np.random.default_rng(seed)
    samples = [list(rng.choice(bases, len(bases))) for _ in range(n_boot)]

    def est(fn):
        v = np.array([fn(bs) for bs in samples])
        v = v[np.isfinite(v)]
        return dict(est=fn(bases), ci95=[float(np.quantile(v, .025)), float(np.quantile(v, .975))],
                    p_boot=float(min(1.0, 2 * min(np.mean(v <= 0), np.mean(v >= 0)))))

    res = {'n_pairs': len(bases), 'n_common_calls': len(common), 'cells': {}, 'contrasts': {}}
    for (pr, f) in cells:
        res['cells'][f'{pr} | {f}'] = {k: m((pr, f), k, bases) for k in ('acc', 'adapt')}
    for k in ('acc', 'adapt'):
        for f in conds:
            res['contrasts'][f'{f}: compact minus orig | {k}'] = est(
                lambda bs, f=f: m(('compact', f), k, bs) - m(('orig', f), k, bs))
        for f in ('Summary', 'Correctness-only'):
            for pr in files:
                res['contrasts'][f'{f} minus Raw | {pr} | {k}'] = est(
                    lambda bs, f=f, pr=pr: m((pr, f), k, bs) - m((pr, 'Raw'), k, bs))
            res['contrasts'][f'[{f} minus Raw] compact minus orig | {k}'] = est(
                lambda bs, f=f: (m(('compact', f), k, bs) - m(('compact', 'Raw'), k, bs)) - (m(('orig', f), k, bs) - m(('orig', 'Raw'), k, bs)))
    ci = res['contrasts']['Raw: compact minus orig | adapt']['ci95']
    res['decision_raw_adaptation_within_0.1'] = bool(ci[0] > -0.1 and ci[1] < 0.1)
    return res

API_BAL = {'GPT-6-Astra': [RUNS_API_DIR / 'bal10_gpt6astra_low.jsonl', RUNS_API_DIR / 'bal2040_gpt6astra_low.jsonl'],
           'Claude Fable 5.2': [RUNS_API_DIR / 'bal_fable52.jsonl']}


def api_hazard_by_block():
    """api_hazard_by_block: schedule sensitivity of implied hazard, GPT-6-Astra and Claude Fable 5.2, Raw, balanced
    schedules. Primary: h(L10) - h(L40), CI from independent per-block-length bootstraps (different episodes per L);
    the readout is refitted in every bootstrap sample. Also hazard_by_block_families families (incl. cross-validation) per model."""
    E = {e['episode_id']: e for e in (json.loads(l) for l in open(DATA_DIR / 'episodes_balanced_v1/episodes.jsonl'))
         if not e['episode_id'].endswith('t')}
    res = {}
    for name, paths in API_BAL.items():
        row, boots, by_L = {}, {}, {}
        for L in (10, 20, 40):
            eps = {b: e for b, e in E.items() if e['block_length'] == L}
            api = _api_soft(paths, 'raw', eps)
            T = {t for (_, c) in api.values() for t in c}
            recs = [json.loads(l) for p in paths for l in open(p)]
            recs = [r for r in recs if r['condition'] == 'raw' and r['episode_id'].rstrip('t') in eps]
            ok = [r for r in recs if r.get('correct') is not None]
            hz = hazard_fit(_rows(api), seed=L, return_boot=True)
            boots[L] = hz.pop('_boot')
            by_L[L] = _rows(api)
            row[f'L{L}'] = dict(true_h=(80 // L - 1) / 80, hazard=hz, n_calls=len(recs), n_parsed=len(ok),
                                accuracy=float(np.mean([float(r['correct']) for r in ok])),
                                adaptation=mean_adapt(list(items(_credit(api), 5, (4, 5, 6, 7, 8, 9), allowed_t=T).values())))
        q = lambda v: [float(np.quantile(v, .025)), float(np.quantile(v, .975))]
        for a, b in ((10, 40), (10, 20), (20, 40)):
            d = boots[a] - boots[b]
            row[f'h L{a} minus L{b}'] = dict(est=row[f'L{a}']['hazard']['best_h'] - row[f'L{b}']['hazard']['best_h'],
                                             ci95=q(d), share_positive=float(np.mean(d > 0)),
                                             share_zero=float(np.mean(d == 0)), share_negative=float(np.mean(d < 0)))
        row['families'] = _family_block(by_L)
        res[name] = row
    return res


SECTIONS = ('lead_vs_order', 'window_sensitivity', 'api_adaptation', 'repeat_vs_adaptation', 'implied_hazard',
            'recent_vs_older', 'reasoning_vs_uncertainty', 'api_balanced', 'api_effort', 'hazard_by_block', 'api_dense',
            'hazard_by_block_families', 'api_hazard_by_block', 'api_compact_prompt')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=Path, default=af.RUN_ROOT)
    ap.add_argument('--out', type=Path, default=RESULTS_DIR / 'posthoc')
    ap.add_argument('--only', nargs='*', default=list(SECTIONS), choices=SECTIONS)
    a = ap.parse_args()
    res = {}
    if 'lead_vs_order' in a.only:
        res['lead_vs_order'] = lead_vs_order(a.runs)
    if 'window_sensitivity' in a.only:
        res['window_sensitivity'] = window_sensitivity(a.runs)
    if 'api_adaptation' in a.only:
        res['api_adaptation'] = api_adaptation(a.runs)
    if 'repeat_vs_adaptation' in a.only:
        res['repeat_vs_adaptation'] = repeat_vs_adaptation()
    if 'implied_hazard' in a.only or 'recent_vs_older' in a.only:
        res['implied_hazard'], res['recent_vs_older'], res['implied_hazard_robust'] = implied_hazard_and_recent(a.runs)
        res['implied_hazard_recovery'] = implied_hazard_recovery()
    if 'reasoning_vs_uncertainty' in a.only:
        res['reasoning_vs_uncertainty'] = reasoning_vs_uncertainty()
    if 'hazard_by_block_families' in a.only:
        res['hazard_by_block_families'] = hazard_by_block_families()
    if 'api_hazard_by_block' in a.only:
        res['api_hazard_by_block'] = api_hazard_by_block()
    if 'api_compact_prompt' in a.only:
        res['api_compact_prompt'] = api_compact_prompt()
    if 'hazard_by_block' in a.only:
        res['hazard_by_block'] = hazard_by_block(a.runs)
    if 'api_dense' in a.only:
        res['api_dense'] = api_dense(a.runs)
    if 'api_effort' in a.only:
        res['api_effort'] = api_effort()
    if 'api_balanced' in a.only:
        res['api_balanced'] = api_balanced(a.runs)
    a.out.mkdir(parents=True, exist_ok=True)
    old = json.loads((a.out / 'posthoc.json').read_text()) if (a.out / 'posthoc.json').exists() else {}
    old.update(res)
    (a.out / 'posthoc.json').write_text(json.dumps(old, indent=1))
    print(json.dumps(res, indent=1)[:200])


if __name__ == '__main__':
    main()
