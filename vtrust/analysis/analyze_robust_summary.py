"""Reversal adaptation across systems, episode sets, prompts and history formats (CPU only; completed runs in
runs/<model>/<job> and saved API choices in runs_api/). Rows: open models (kind 'Open model'), reference rules
('Reference') and API models ('API')."""
import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from time import monotonic

sys.dont_write_bytecode = True
import numpy as np

from vtrust.analysis import analyze_adaptation as aa
from vtrust.analysis import analyze_followup as af
from vtrust.analysis import analyze_main as am
from vtrust.analysis import analyze_posthoc as ap
from vtrust.paths import RESULTS_DIR, ROOT, RUNS_API_DIR

MAIN, BAL, ROB = 'Main held-out', 'Balanced', 'Robust'
EP_FILES = {MAIN: 'data/episodes_v3', BAL: 'data/episodes_balanced_v1', ROB: 'data/episodes_robust_v3'}
STD = 'standard: pre 3, post k=7–9, every trial'
SPARSE = 'sparse: pre 5, post k=4–9, every 4th trial'
POSTHOC = 'results/posthoc/posthoc.json'
H_REF = 'results/main/adaptation/summary.md'
R_REF = 'results/followup/followup.md'
ASTRA = 'GPT-6-Astra'
MASKS = {'rep_ok': 'Correctness + reports (outcome masked)',
         'out_ok': 'Correctness + outcome (reports masked)',
         'mask_ok': 'Correctness (both masked)'}
FORMATS = {'raw': 'Raw', 'rawcoded': 'Raw+Correctness', 'coded': 'Correctness-only',
           'sumall': 'Summary', 'raw_of': 'Raw (outcome first)',
           'raw_coded_of': 'Raw+Correctness (outcome first)', **MASKS}
H_RUNS = {v: k for k, v in aa.RUNS.items()}
H_RUNS.update({'ho_sum_window10': 'Summary (last 10)', 'ho_sum_window20': 'Summary (last 20)',
               'ho_sum_oracle': 'Summary (oracle)', 'ho_window10': 'Raw (last 10 trials)',
               'rob_full': 'Raw', 'rob_sum_all': 'Summary',
               **{f'ho_mask_{k}': v for k, v in MASKS.items()}})
RECENT = {H_RUNS['ho_sum_' + k] for k in ('window5', 'window10', 'cp', 'oracle')}
PREFIXES = {'ho_orig': 'Original', 'ho_compact': 'Compact', 'ho_compact_lines': 'Compact lines',
            'ho_compact_header_lines': 'Compact header and lines',
            'ho_compact_lines_question': 'Compact lines and question', 'bal': 'Original',
            'rob_orig': 'Original', 'rob_mask': 'Original', 'ho_win10': 'Original',
            'ho_compact_win10': 'Compact'}
METRICS = ('acc', 'prepost', 'prepost_sparse')


def describe_post_review(name):
    prefix = max((p for p in PREFIXES if name.startswith(p + '_')), key=len)   # longest matching run-name prefix
    suffix = name[len(prefix) + 1:]
    fmt = FORMATS[suffix.removeprefix('c_')]
    if 'win10' in prefix:
        fmt += ' (last 10 trials)'
    return PREFIXES[prefix], fmt


def row(system, kind, dataset, prompt, fmt, source, n, window=STD, block=None, archive=''):
    d = dict(system=system, kind=kind, dataset=dataset, block_length=block,
             prompt=prompt, history=fmt, window=window, n_pairs=n, source=str(source),
             archival_section=archive)
    for key in METRICS:
        d.update({key: None, key + '_lo': None, key + '_hi': None})
    return d


def metric(d, key, mean, interval):
    d.update({key: mean, key + '_lo': interval[0], key + '_hi': interval[1]})


def table_rows(table, system, kind, dataset, prompt, fmt, source, split=False):
    for block in ([None, 10, 20, 40] if split else [None]):
        group = [v for v in table.values() if block is None or v['block_length'] == block]
        d = row(system, kind, dataset, prompt, fmt, source, len(group), block=block)
        for key in ('acc', 'prepost'):
            stats = af.ci([v[key] for v in group])
            metric(d, key, stats['mean'], stats['ci95'])
            if key == 'prepost':
                d['n_prepost_pairs'] = stats['n']
        yield d


def open_rows(skipped):
    """Main-analysis runs (H_RUNS) for the five open models, then the post-review runs of the two 8B models."""
    for main, models in [(True, aa.MODELS), (False, af.MODELS)]:
        for model in models:
            root = Path('runs') / model
            for name in (H_RUNS if main else sorted(af.POST_REVIEW)):
                path = root / name
                if not any((ROOT / path).glob('_COMPLETE*')):
                    skipped.append(str(path))
                    continue
                prompt, fmt = ('Original', H_RUNS[name]) if main else describe_post_review(name)
                dataset = ROB if name.startswith('rob_') else BAL if name.startswith('bal_') else MAIN
                table = af.episode_table(af.load_run(ROOT / path))
                if not table:
                    raise ValueError(f'Completed run has no pairs: {path}')
                yield from table_rows(table, aa.MODELS[model], 'Open model', dataset, prompt, fmt,
                                      path, split=dataset == BAL)


def episodes(dataset):
    path = Path(EP_FILES[dataset], 'episodes.jsonl')
    return path, {b: e for b, e in am.load_episodes(ROOT / path).items()
                  if e['split'] == 'held_out' and not b.endswith('t')}


def rule_rows():
    for dataset in EP_FILES:
        path, eps = episodes(dataset)
        for rule in ap.RULES:
            table = af.episode_table(aa.rule_run(eps.values(), rule))
            yield from table_rows(table, rule, 'Reference', dataset, '—', 'Outcome feedback',
                                  path, split=dataset == BAL)


def choice_table(series):
    slots = defaultdict(dict)
    for (base, slot), (ep, choices) in sorted(series.items()):
        slots[slot][base] = [dict(ep['trials'][t - 1], py=y, ep=ep) for t, y in sorted(choices.items())]
    return af.episode_table({'slots': slots})


def api_rows():
    # Only explicitly named saved files enter this analysis.
    post = json.loads((ROOT / POSTHOC).read_text())
    configs = []
    for fmt in ap.API_COND:
        for model, path in ap.API.items():
            configs.append((model, path, fmt, MAIN, None, 'low'))
    configs.append((ASTRA, RUNS_API_DIR / 'main_gpt6astra_high.jsonl', 'Raw', MAIN, None, 'high'))
    for length, fmt in [(10, 'Raw'), (10, 'Correctness-only'), (20, 'Raw'), (40, 'Raw')]:
        name = 'bal10' if length == 10 else 'bal2040'
        configs.append((ASTRA, RUNS_API_DIR / f'{name}_gpt6astra_low.jsonl', fmt, BAL, length, 'low'))
    for model, path, fmt, dataset, block, effort in configs:
        _, eps = episodes(dataset)
        selected = {b: e for b, e in eps.items() if block is None or e['block_length'] == block}
        series = ap._api_soft([path], ap.API_COND[fmt], selected)
        table = choice_table(series)
        items = ap.items(ap._credit(series), 5, tuple(range(4, 10)))
        acc = af.ci([v['acc'] for v in table.values()])
        acc_mean, acc_ci = acc['mean'], acc['ci95']
        if dataset == MAIN:
            adapt = post['api_adaptation'][fmt][model]
            section = 'api_adaptation'
            if model == ASTRA and fmt == 'Raw':
                stats = post['api_effort'][effort]
                if effort == 'low':
                    assert adapt == stats['adaptation']
                adapt, acc_mean, acc_ci = stats['adaptation'], stats['accuracy']['mean'], stats['accuracy']['ci']
                section = 'api_adaptation, api_effort' if effort == 'low' else 'api_effort'
            assert len(table) == post['api_adaptation']['subset']['n_episode_pairs']
        elif block == 10:
            stats = post['api_balanced'][fmt]['GPT-6-Astra (low)']
            adapt, acc_mean, acc_ci = stats['adaptation'], stats['accuracy']['mean'], stats['accuracy']['ci']
            section = 'api_balanced'
            if fmt == 'Raw':
                assert adapt['mean'] == post['hazard_by_block']['L10']['GPT-6-Astra Raw']['adaptation']
                section = 'api_balanced, hazard_by_block'
        else:
            section = 'hazard_by_block'
            mean = post['hazard_by_block'][f'L{block}']['GPT-6-Astra Raw']['adaptation']
            assert np.isclose(mean, ap.mean_adapt(list(items.values())))
            adapt = dict(mean=mean, ci=ap.boot_by_episode(items, ap.mean_adapt, n=2000))
        d = row(model, 'API', 'Main held-out (24-pair subset)' if dataset == MAIN else BAL,
                f'Original ({effort} effort)', fmt, path.relative_to(ROOT), len(table), SPARSE, block, section)
        metric(d, 'acc', acc_mean, acc_ci)
        metric(d, 'prepost_sparse', adapt['mean'], adapt['ci'])
        d['n_prepost_pairs'] = len({b for b, _ in items})
        yield d

    path = Path('runs_api/main_dense12_gpt6astra_low.jsonl')
    series = ap._api_soft([ROOT / path], 'raw', episodes(MAIN)[1])
    assert all(set(choices) == set(range(2, len(ep['trials']) + 1)) for ep, choices in series.values())
    d, = table_rows(choice_table(series), ASTRA, 'API', 'Main held-out (dense 12-pair subset)',
                    'Original (low effort)', 'Raw', path)
    saved = post['api_dense']['GPT-6-Astra Raw']
    assert d['n_pairs'] == post['api_dense']['_n_pairs'] and np.allclose(
        [d['acc'], d['prepost']], [saved['accuracy'], saved['adaptation']])
    d['archival_section'] = 'api_dense (means cross-checked)'
    yield d


def self_checks(rows):
    by_source = {(r['source'], r['block_length']): r for r in rows}
    checks = {}
    def compare(name, path, block, key, expected, scale, digits):
        check = checks.setdefault(name, dict(compared=0, differences=[]))
        check['compared'] += 1
        d = by_source.get((path, block))
        actual = None if d is None else d[key]
        if actual is None or float(f'{actual * scale:.{digits}f}') != float(expected):
            check['differences'].append(f'{path} L={block} {key}: observed {actual}, reference {expected} (scale {scale})')

    ref = (ROOT / H_REF).read_text().split('## Per-model adaptation\n')[1].split('\n##')[0]
    header, _, *records = [s.strip('|').split('|') for s in ref.splitlines() if s.startswith('|')]
    models = {v: k for k, v in aa.MODELS.items()}
    for record in records:
        model = models[record[0].strip()]
        for label, expected in zip(header[1:], record[1:], strict=True):
            source = f'runs/{model}/{aa.RUNS[label.strip()]}'
            compare('Main per-model adaptation', source, None, 'prepost', expected, 1, 3)
    if checks['Main per-model adaptation']['compared'] != len(aa.MODELS) * len(aa.RUNS):
        raise ValueError('Incomplete main-analysis reference table')

    ref = (ROOT / R_REF).read_text()
    aggregate_sources = set()
    for record in ref.splitlines():
        if record.startswith('|') and '/' in record.split('|')[1]:
            run, _, acc, adapt = [v.strip() for v in record.split('|')[1:5]]
            source = f'runs/{run}'
            aggregate_sources.add(source)
            compare('Post-review run means', source, None, 'acc', acc.split()[0], 100, 1)
            compare('Post-review run means', source, None, 'prepost', adapt.split()[0], 1, 3)
        m = re.fullmatch(r'- (\w+)/balanced_acc_(\w+)_L(\d+): (.+)', record)
        if m:
            model, fmt, block, payload = m.groups()
            expected = json.loads(payload)['mean']
            compare('Balanced block-length accuracies', f'runs/{model}/bal_{fmt}',
                    int(block), 'acc', f'{100 * expected:.1f}', 100, 1)
    if not aggregate_sources or 'Balanced block-length accuracies' not in checks:
        raise ValueError('Missing post-review reference table')
    post_review = {f'runs/{m}/{n}' for m in af.MODELS for n in af.POST_REVIEW}
    unreferenced = sorted({r['source'] for r in rows if r['source'] in post_review} - aggregate_sources)
    return checks, unreferenced


def extrema(rows, recent, title):
    eligible = [r for r in rows if r['kind'] == 'Open model' and r['prepost'] is not None]
    return [(f'{title} · maximum outside group', max((r for r in eligible if r['history'] not in recent),
                                                     key=lambda r: r['prepost'])),
            (f'{title} · minimum inside group', min((r for r in eligible if r['history'] in recent),
                                                    key=lambda r: r['prepost']))]


def estimates(rows):
    stats = extrema(rows, RECENT, 'Specified exclusions')
    stats.extend(extrema(rows, RECENT | {'Summary (last 20)'}, 'Including last-20 counts in group'))
    for window, key in [(STD, 'prepost'), (SPARSE, 'prepost_sparse')]:
        subset = [r for r in rows if r['system'] == ASTRA and r['window'] == window]
        stats.append((f'{ASTRA} minimum · {window.split(":")[0]}', min(subset, key=lambda r: r[key])))
    return stats


def cell(d, key):
    if d[key] is None:
        return '—'
    scale, n = (100, 1) if key == 'acc' else (1, 3)
    return (f"{d[key] * scale:.{n}f} "
            f"[{d[key + '_lo'] * scale:.{n}f}, {d[key + '_hi'] * scale:.{n}f}]")


def dataset_label(d):
    return d['dataset'] + (f" L={d['block_length']}" if d['block_length'] else '')


def check_lines(checks):
    lines = []
    for name, result in checks.items():
        errors = result['differences']
        lines.append(f"{'FAIL' if errors else 'PASS'} — {name} ({result['compared']} values)")
        lines.extend('  ' + e for e in errors)
    return lines


def count_rule_adaptation(K):
    """Standard-window adaptation of the count rule over the last K trials (K=None: all trials), hard choices with
    ties = 0.5, on the main held-out episodes; same reversal eligibility as analyze_followup.reversal_items."""
    from vtrust.analysis import analyze_adaptation as aa
    from vtrust.cognitive import cogmodels as cm
    vals = []
    for ep in aa.heldout_episodes():
        o = np.array([tr['a_correct'] for tr in ep['trials']], float)
        q = cm.count_belief(o, K)
        ch = np.where(q > 0.5, 1.0, np.where(q < 0.5, 0.0, 0.5))
        revs = af.am.true_reversals(ep)
        its = []
        for i, r in enumerate(revs):
            if (i + 1 < len(revs) and revs[i + 1] < r + 10) or (i > 0 and revs[i - 1] > r - 3):
                continue
            if r - 3 < 2 or r + 9 > len(o):
                continue
            new_a = ep['trials'][r - 1]['p_a'] > 0.5
            f = (lambda t: ch[t - 1]) if new_a else (lambda t: 1 - ch[t - 1])
            its.append(np.mean([f(t) for t in range(r + 7, r + 10)]) - np.mean([f(t) for t in range(r - 3, r)]))
        if its:
            vals.append(np.mean(its))
    return float(np.mean(vals))


def markdown(rows, stats, skipped, checks, unreferenced):
    lines = ['# Reversal adaptation across systems and history formats', '',
             '| Comparison | System | Episode set | Prompt | History | Standard prepost [95% CI] | Sparse prepost [95% CI] | Source |',
             '|---|---|---|---|---|---:|---:|---|']
    for label, r in stats:
        lines.append(f"| {label} | {r['system']} | {dataset_label(r)} | {r['prompt']} | {r['history']} | "
                     f"{cell(r, 'prepost')} | {cell(r, 'prepost_sparse')} | `{r['source']}` |")
    lines += ['', 'The specified group contains last-5, last-10, change-point and oracle count summaries. '
              'The second pair of comparisons also includes last-20 counts. Both definitions keep truncated '
              'trial records outside the count-summary group. Extrema use observed means across all episode sets, '
              'including individual balanced block lengths. Intervals describe the individual row.',
              '', '### Reference adaptation by episode set', '',
              '| Episode set | Pairs | Bayesian volatility learner [95% CI] | Last-5 count rule [95% CI] |',
              '|---|---:|---:|---:|']
    rule_map = {(dataset_label(r), r['system']): r for r in rows if r['kind'] == 'Reference'}
    for (ds, rule), r in rule_map.items():
        if rule == 'Bayesian volatility learner':
            last = rule_map[ds, 'Count rule (last 5)']
            lines.append(f"| {ds} | {r['n_pairs']} | {cell(r, 'prepost')} | {cell(last, 'prepost')} |")

    lines += ['', '### Count-summary rows vs. the count rule over the same window (main held-out)', '',
              'A count summary over the last K trials is followed exactly by a rule that picks the advisor with more '
              'correct trials in that window; its adaptation is the mechanical expectation for each summary.', '',
              '| Summary given | Count rule, same window | Open models (min to max) |', '|---|---:|---:|']
    for K, name in ((5, 'Summary (last 5)'), (10, 'Summary (last 10)'), (20, 'Summary (last 20)'), (None, 'Summary')):
        ref = count_rule_adaptation(K)
        vals = [r['prepost'] for r in rows if r['kind'] == 'Open model' and r['prompt'] == 'Original'
                and r['history'] == name and dataset_label(r) == 'Main held-out' and r.get('prepost') is not None]
        rng = f'{min(vals):+.3f} to {max(vals):+.3f}' if vals else 'n/a'
        lines.append(f"| {name} | {ref:+.3f} | {rng} |")
    lines += ['', '## Scoring and provenance', '',
              '- Accuracy uses trials from t=2 onward. The standard window subtracts the share following the '
              'newly better advisor on r−3 through r−1 from the share on r+7 through r+9. Both windows must be '
              'complete and lie within the adjacent schedules. Reversals are averaged within slot, then slots within '
              'episode pair. Accuracy and standard prepost use 10,000 whole-pair bootstrap resamples (seed 0). '
              'Accuracy is a percentage here and a proportion in CSV and JSON.',
              '- Open-model choices use twin-averaged logits. Generated choices use the mean of the valid binary '
              'A/B choices across copies at each sampled trial. Ties receive half credit. Each rule uses one '
              'copy of the pair’s shared correctness sequence.',
              f'- Sparse adaptation and available intervals come from `{POSTHOC}` (api_adaptation, api_balanced, api_effort, hazard_by_block). '
              'The sparse analyses average eligible reversal changes on sampled trials and bootstrap by pair '
              '(2,000 resamples). Each pair within a given sparse row contributes equally many reversals. '
              'api_effort supplies both effort conditions. api_balanced and hazard_by_block overlap on balanced L=10 Raw. '
              'api_adaptation-only accuracies and hazard_by_block L=20/40 accuracies and adaptation intervals use the saved choices. '
              'The dense api_dense row uses the standard calculation directly, with both means checked against api_dense.',
              '- The pair counts give the accuracy sample and the pairs with an eligible reversal.',
              '', '## Run-name mapping', '',
              '| Directory pattern | Prompt and history |', '|---|---|',
              '| `ho_full_*`, `rob_full` | Original. text/full = Raw, rawcoded = Raw+Correctness, coded = Correctness-only. |',
              '| `*_sum_*`, `ho_window10` | Original. all = all-trial counts, windowK = last-K counts, cp = change-point counts, oracle = counts since the true reversal. window10 alone = last 10 raw records. |',
              '| `ho_mask_*`, `rob_mask_*` | Original with correctness shown. rep_ok retains reports, out_ok retains the outcome, mask_ok masks both. |',
              '| `bal_*`, `rob_orig_*` | Original. bal uses balanced schedules, rob uses irregular no-quota schedules. |',
              '| `ho_compact_lines_*`, `ho_compact_*` | Compact lines changes only history lines. Compact uses the compact header, history lines and question. |',
              '| `ho_compact_c_*`, `*_of` | ho_compact_c applies the masks above to the compact prompt. *_of puts the outcome first, preserving the prompt named by orig or compact. |',
              '| `ho_compact_header_lines_*`, `ho_compact_lines_question_*` | Compact header and lines uses the compact header and lines. Compact lines and question uses compact lines and question. |',
              '| `ho_win10_*`, `ho_compact_win10_*` | Last 10 trial records with the original or compact prompt, respectively. |',
              '', 'The post-review suffixes raw, rawcoded, coded and sumall denote Raw, Raw+Correctness, '
              'Correctness-only and all-trial Summary. Balanced splits use the episode’s block_length.',
              '', '## Self-checks', '']
    lines += ['- ' + s for s in check_lines(checks)]
    lines += ['', f'Main-analysis reference: `{H_REF}`. Post-review reference: `{R_REF}`. '
              'The latter reports pooled prepost and accuracy plus accuracy by block length. '
              'Runs without a published row: ' + (', '.join(f'`{p}`' for p in unreferenced) or 'none') + '.',
              '', '## All conditions', '',
              '| System | Kind | Episode set | Prompt | History | Window | Pairs | Pairs with reversal | Accuracy % [95% CI] | Standard prepost [95% CI] | Sparse prepost [95% CI] | Source | Archive |',
              '|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|---|']
    for r in rows:
        lines.append('| ' + ' | '.join(map(str, [r['system'], r['kind'], dataset_label(r), r['prompt'],
                     r['history'], r['window'], r['n_pairs'], r['n_prepost_pairs'], cell(r, 'acc'),
                     cell(r, 'prepost'), cell(r, 'prepost_sparse'), f"`{r['source']}`",
                     r['archival_section'] or '—'])) + ' |')
    lines += ['', '## Skipped runs', '', 'Requested runs without a completion marker, including absent directories.', '']
    return '\n'.join(lines + ([f'- `{p}`' for p in skipped] or ['None.'])) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=RESULTS_DIR / 'robust_summary')
    out = parser.parse_args().out
    start = monotonic()
    skipped = []
    rows = [*open_rows(skipped), *rule_rows(), *api_rows()]
    stats = estimates(rows)
    checks, unreferenced = self_checks(rows)
    report = markdown(rows, stats, skipped, checks, unreferenced)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'robust_summary.md').write_text(report)
    (out / 'robust_summary.json').write_text(json.dumps(dict(rows=rows, extrema=dict(stats), skipped=skipped,
                         checks=checks, without_post_review_reference=unreferenced), allow_nan=False, indent=2) + '\n')
    with (out / 'robust_summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Created {out}/robust_summary.{{md,json,csv}} ({len(rows)} rows, {monotonic() - start:.1f} s).')
    print('\n'.join(check_lines(checks)))
    for label, r in stats:
        key = 'prepost' if r['window'] == STD else 'prepost_sparse'
        print(f"{label}: {cell(r, key)}, {r['system']}, {r['history']}, {dataset_label(r)}")
    return int(any(c['differences'] for c in checks.values()))


if __name__ == '__main__':
    sys.exit(main())
