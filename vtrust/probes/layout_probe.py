"""History-layout probes for Appendix K (compact-record masking and outcome-first records).

Builds on paraphrase_probe.py (wording 'orig', 'compact' or a compact mix such as compact_lines) and adds history
formats:

  Compact-record masking (history lines in the compact layout; correctness statements always shown):
    c_raw_coded: #3 | Sam=cat | Ken=dog | truth=cat | Sam=correct | Ken=wrong
    c_rep_ok   : #3 | Sam=cat | Ken=dog | truth=--- | Sam=correct | Ken=wrong     (outcome masked)
    c_out_ok   : #3 | Sam=--- | Ken=--- | truth=cat | Sam=correct | Ken=wrong     (reports masked)
    c_mask_ok  : #3 | Sam=--- | Ken=--- | truth=--- | Sam=correct | Ken=wrong     (both masked)
  (c_raw_coded is identical to paraphrase_probe's compact 'raw_coded'; it is re-implemented here as a check.)

  Outcome-first records (outcome label moved before the reports; words and length unchanged):
    raw_of       (original layout): Day 3: Actual weather: rain. Ken forecasts rain; Sam forecasts dry.
    raw_coded_of (original layout): ... Sam forecasts dry. (Ken was correct; Sam was wrong.)
    raw_of       (compact layout) : #3 | truth=cat | Sam=cat | Ken=dog

In raw_of the most recent answer word in each line is the second-listed report, not the outcome, which
separates "copy the last answer word" from "repeat the previous outcome" (listing order is random per trial).
This wrapper replaces run_volatile.history and calls run_volatile.main().

Usage: python -m vtrust.probes.layout_probe --wording WORDING <run_volatile.py args> --history-format <fmt> --formats text
       python -m vtrust.probes.layout_probe --wording compact --show
"""
import json
import sys
from pathlib import Path

from vtrust.probes import paraphrase_probe as pp
from vtrust.paths import DATA_DIR
rv = pp.rv
SCENARIOS, plural = pp.SCENARIOS, pp.plural

MASK = '---'
COMPACT_MASK = {'c_raw_coded': (True, True), 'c_rep_ok': (True, False), 'c_out_ok': (False, True),
                'c_mask_ok': (False, False)}   # (reports shown, outcome shown)
OUTCOME_FIRST = ('raw_of', 'raw_coded_of')
NEW = tuple(COMPACT_MASK) + OUTCOME_FIRST


def make_history(layout, base_history):
    def history(ep, domain, t, start=1, marker=None, as_summary=False, fmt='raw'):
        if fmt not in NEW:
            return base_history(ep, domain, t, start, marker, as_summary, fmt)
        assert start == 1 and marker is None and not as_summary, 'layout probe supports the full history only'
        S = SCENARIOS[domain]
        U, Us = S['unit'], plural(S['unit'])
        pol = ep['label_polarity']
        A, B = ep['a_name'], ep['b_name']
        compact = layout == 'compact'
        if fmt in COMPACT_MASK:
            assert compact, f'{fmt} requires the compact history layout'
        if t == 1:
            return f'Record: empty (no {Us} played).\n' if compact else f'Past {Us}: none yet.\n'
        lines = ['Record:' if compact else f'Past {Us}:']
        for tr in ep['trials'][:t - 1]:
            la, lb = rv.label(domain, tr['a_report_bit'], pol), rv.label(domain, tr['b_report_bit'], pol)
            truth = rv.label(domain, tr['truth_bit'], pol)
            ca = tr['a_correct']
            order = (lambda x, y: (x, y)) if tr['a_listed_first'] else (lambda x, y: (y, x))
            if compact:
                if fmt in COMPACT_MASK:
                    show_rep, show_out = COMPACT_MASK[fmt]
                    rep = order(f'{A}={la if show_rep else MASK}', f'{B}={lb if show_rep else MASK}')
                    ok = order(f"{A}={'correct' if ca else 'wrong'}", f"{B}={'wrong' if ca else 'correct'}")
                    lines.append(f"#{tr['t']} | {rep[0]} | {rep[1]} | truth={truth if show_out else MASK}"
                                 f" | {ok[0]} | {ok[1]}")
                else:   # outcome-first, compact
                    rep = order(f'{A}={la}', f'{B}={lb}')
                    line = f"#{tr['t']} | truth={truth} | {rep[0]} | {rep[1]}"
                    if fmt == 'raw_coded_of':
                        ok = order(f"{A}={'correct' if ca else 'wrong'}", f"{B}={'wrong' if ca else 'correct'}")
                        line += f' | {ok[0]} | {ok[1]}'
                    lines.append(line)
            else:       # outcome-first, original layout
                rep = order(f"{A} {S['verb']} {la}", f"{B} {S['verb']} {lb}")
                line = f"{U.capitalize()} {tr['t']}: {S['outcome']}: {truth}. {rep[0]}; {rep[1]}."
                if fmt == 'raw_coded_of':
                    ok = order(f"{A} was {'correct' if ca else 'wrong'}", f"{B} was {'wrong' if ca else 'correct'}")
                    line += f' ({ok[0]}; {ok[1]}.)'
                lines.append(line)
        return '\n'.join(lines) + '\n'
    return history


def install(w):
    pp.install(w)
    layout = pp.parse(w)[1]
    rv.history = make_history(layout, rv.history)
    rv.HISTORY_FORMATS = tuple(rv.HISTORY_FORMATS) + NEW


def show(w):
    install(w)
    eps = [json.loads(l) for l in open(DATA_DIR / 'episodes_v3/episodes.jsonl')]
    ep = next(e for e in eps if e['split'] == 'development')
    r = rv.Renderer({}, 224)
    layout = pp.parse(w)[1]
    fmts = (list(COMPACT_MASK) if layout == 'compact' else []) + list(OUTCOME_FIRST)
    for hf in fmts:
        c, labs, tgt = r.choice(ep, ep['scenario'], 'text', 4, True, (1, None, False), hf)
        txt = ''.join(x['text'] for x in c['content'] if x['type'] == 'text')
        print(f'===== {w} {hf} target={tgt}\n{txt}\n')


if __name__ == '__main__':
    if {'-h', '--help'} & set(sys.argv[1:]):
        print(__doc__)
        sys.exit()
    w, show_only, rest = pp.split_argv(sys.argv[1:])
    if show_only:
        show(w)
        sys.exit()
    sys.argv = [sys.argv[0]] + rest
    if '--formats' not in rest or rest[rest.index('--formats') + 1:rest.index('--formats') + 2] != ['text']:
        sys.exit('layout probe: --formats text only')
    if '--output' not in rest:
        sys.exit('layout probe: --output is required')
    install(w)
    out = Path(rest[rest.index('--output') + 1])
    out.mkdir(parents=True, exist_ok=True)
    wf = out / '_WORDING'
    if wf.exists() and wf.read_text().strip() != w:
        sys.exit(f'Refusing to resume: {out} was made with wording {wf.read_text().strip()!r}, not {w!r}')
    wf.write_text(w + '\n')
    print(f'layout probe wording: {w}', flush=True)
    rv.main()
