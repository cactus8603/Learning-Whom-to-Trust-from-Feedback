"""Prompt x format interactions for the two 8B models (post hoc, post-review).

Separate significance tests per prompt are not a test of whether a format effect depends on the prompt. This
script estimates the interaction directly: for each model and format X, gap_X(prompt) = X - Raw on the same
episode pair, and contrasts of gaps across prompts, with an episode-pair bootstrap (10,000 resamples).

Prompts (held-out 48 pairs, same episodes, slots and readout; runs/<model>/<job>):
  orig                    original prompt (ho_full_text, ho_full_rawcoded, ho_full_coded, ho_sum_all)
  compact_lines           compact history lines only (ho_compact_lines_*)
  compact_header_lines    compact header and history lines, original current trial and question
                          (ho_compact_header_lines_*)
  compact_lines_question  original header, compact history lines, current trial and question
                          (ho_compact_lines_question_*)
  compact                 full compact prompt: compact header, history lines, current trial and question (ho_compact_*)
With all four prompts with compact history lines present, the 2x2 (header x current-trial/question) is decomposed into main effects and an
interaction. Masking: compact-prompt masks (ho_compact_c_*) vs. original-prompt masks (ho_mask_*), each relative to the
Raw+Correctness run of its own prompt.

Outcomes: accuracy (acc) and reversal adaptation (prepost), both from analyze_followup.episode_table.

  python -m vtrust.analysis.analyze_prompt_interaction [--out results/prompt_interaction]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from vtrust.analysis import analyze_followup as af
from vtrust.paths import RESULTS_DIR

MODELS = {'qwen3vl8b': 'Qwen3-VL-8B', 'internvl8b': 'InternVL3.5-8B'}
FMTS = ('raw', 'rawcoded', 'coded', 'sumall')
PROMPTS = {'orig': af.ORIG, **{p: {f: f'{pre}_{f}' for f in FMTS} for p, pre in
                               (('compact_lines', 'ho_compact_lines'), ('compact_header_lines', 'ho_compact_header_lines'),
                                ('compact_lines_question', 'ho_compact_lines_question'), ('compact', 'ho_compact'))}}
NAMES = {'rawcoded': 'Raw+Correctness', 'coded': 'Correctness-only', 'sumall': 'Summary'}
METRICS = ('acc', 'prepost')
NB = 10000


def table(path):
    if not (path / 'results_shard0of1.jsonl').exists() or not list(path.glob('_COMPLETE*')):
        return None
    run = af.load_run(path)
    return af.episode_table(run) if run else None


def boot(fn, bases, seed=0):
    """fn(list_of_bases) -> float. Returns estimate, 95% CI, two-sided bootstrap p (share of sign flips x 2)."""
    est = fn(bases)
    rng = np.random.default_rng(seed)
    bs = np.array([fn(list(rng.choice(bases, len(bases)))) for _ in range(NB)])
    bs = bs[np.isfinite(bs)]
    p = float(min(1.0, 2 * min(np.mean(bs <= 0), np.mean(bs >= 0))))
    return dict(est=float(est), ci95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))], p_boot=p,
                n_pairs=len(bases))


def mean_key(tab, bases, key):
    v = [tab[b][key] for b in bases if np.isfinite(tab[b][key])]
    return float(np.mean(v)) if v else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(af.RUN_ROOT))
    ap.add_argument('--out', default=str(RESULTS_DIR / 'prompt_interaction'))
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res, md = {}, ['# Prompt x format interactions (post hoc)', '',
                   'Estimates are differences in percentage points (acc) or proportion (prepost); 95% episode-pair '
                   'bootstrap CI; p = two-sided bootstrap p.', '']
    for m, mname in MODELS.items():
        T = {p: {f: table(root / m / runs[f]) for f in FMTS} for p, runs in PROMPTS.items()}
        T = {p: d for p, d in T.items() if all(v is not None for v in d.values())}
        bases = sorted(set.intersection(*[set(v) for d in T.values() for v in d.values()]))
        r = {'prompts_available': list(T), 'n_pairs': len(bases), 'cells': {}, 'gaps': {}, 'contrasts': {}}
        for p, d in T.items():
            r['cells'][p] = {f: {k: mean_key(d[f], bases, k) for k in METRICS} for f in FMTS}
        gap = lambda p, f, k: (lambda bs: mean_key(T[p][f], bs, k) - mean_key(T[p]['raw'], bs, k))
        for f in ('rawcoded', 'coded', 'sumall'):
            for k in METRICS:
                for p in T:
                    r['gaps'][f'{NAMES[f]}-Raw | {p} | {k}'] = boot(gap(p, f, k), bases)
                pairs = [('compact', 'orig'), ('compact_lines', 'orig'), ('compact', 'compact_lines')]
                for pa, pb in pairs:
                    if pa in T and pb in T:
                        r['contrasts'][f'[{NAMES[f]}-Raw] {pa} minus {pb} | {k}'] = boot(
                            lambda bs, pa=pa, pb=pb: gap(pa, f, k)(bs) - gap(pb, f, k)(bs), bases)
                if all(p in T for p in ('compact_lines', 'compact_header_lines', 'compact_lines_question', 'compact')):
                    g = lambda p, bs: gap(p, f, k)(bs)
                    r['contrasts'][f'[{NAMES[f]}-Raw] header effect (compact - original, mean over question) | {k}'] = boot(
                        lambda bs: 0.5 * ((g('compact_header_lines', bs) - g('compact_lines', bs))
                                          + (g('compact', bs) - g('compact_lines_question', bs))), bases)
                    r['contrasts'][f'[{NAMES[f]}-Raw] question effect (compact - original, mean over header) | {k}'] = boot(
                        lambda bs: 0.5 * ((g('compact_lines_question', bs) - g('compact_lines', bs))
                                          + (g('compact', bs) - g('compact_header_lines', bs))), bases)
                    r['contrasts'][f'[{NAMES[f]}-Raw] header x question interaction | {k}'] = boot(
                        lambda bs: (g('compact', bs) - g('compact_lines_question', bs))
                        - (g('compact_header_lines', bs) - g('compact_lines', bs)), bases)
        # Raw alone and the structured formats alone, orig -> compact (does Raw improve, do the others degrade?)
        for f in FMTS:
            for k in METRICS:
                if 'compact' in T:
                    r['contrasts'][f'[{f}] compact minus orig | {k}'] = boot(
                        lambda bs, f=f, k=k: mean_key(T['compact'][f], bs, k) - mean_key(T['orig'][f], bs, k), bases)
        # Masking: compact vs original prompt, each relative to its own Raw+Correctness
        mk = {}
        for mask in ('rep_ok', 'out_ok', 'mask_ok'):
            c = table(root / m / f'ho_compact_c_{mask}')
            o = table(root / m / f'ho_mask_{mask}')
            orc = table(root / m / af.ORIG['rawcoded'])
            if c is None or o is None or orc is None or 'compact' not in T:
                continue
            bb = sorted(set(bases) & set(c) & set(o) & set(orc))
            for k in METRICS:
                ec = lambda bs: mean_key(c, bs, k) - mean_key(T['compact']['rawcoded'], bs, k)
                eo = lambda bs: mean_key(o, bs, k) - mean_key(orc, bs, k)
                mk[f'{mask} | {k}'] = dict(original=boot(eo, bb), compact=boot(ec, bb),
                                           compact_minus_original=boot(lambda bs: ec(bs) - eo(bs), bb))
        r['masking'] = mk
        res[m] = r
        md += [f'## {mname} ({len(bases)} pairs; prompts: {", ".join(T)})', '', '| prompt | ' +
               ' | '.join(f'{f} acc' for f in FMTS) + ' | ' + ' | '.join(f'{f} prepost' for f in FMTS) + ' |',
               '|---' * (1 + 2 * len(FMTS)) + '|']
        for p in T:
            md.append(f'| {p} | ' + ' | '.join(f"{100 * r['cells'][p][f]['acc']:.1f}" for f in FMTS) + ' | ' +
                      ' | '.join(f"{r['cells'][p][f]['prepost']:+.3f}" for f in FMTS) + ' |')
        md += ['', '| contrast | estimate [95% CI] | p |', '|---|---|---|']
        for name, v in list(r['gaps'].items()) + list(r['contrasts'].items()):
            sc = 100 if name.endswith('acc') else 1
            md.append(f"| {name} | {v['est'] * sc:+.2f} [{v['ci95'][0] * sc:+.2f}, {v['ci95'][1] * sc:+.2f}] | {v['p_boot']:.4f} |")
        for name, v in mk.items():
            sc = 100 if name.endswith('acc') else 1
            md.append(f"| mask {name}: original / compact / difference | "
                      f"{v['original']['est'] * sc:+.2f} / {v['compact']['est'] * sc:+.2f} / "
                      f"{v['compact_minus_original']['est'] * sc:+.2f} [{v['compact_minus_original']['ci95'][0] * sc:+.2f}, "
                      f"{v['compact_minus_original']['ci95'][1] * sc:+.2f}] | {v['compact_minus_original']['p_boot']:.4f} |")
        md.append('')
    (out / 'prompt_interaction.json').write_text(json.dumps(res, indent=1))
    (out / 'summary.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
