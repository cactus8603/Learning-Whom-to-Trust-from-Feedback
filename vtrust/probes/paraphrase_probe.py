"""Exploratory robustness check: re-run the main task with reworded prompts (text reports, choice readout).

This wrapper replaces the prompt-building functions of run_volatile.py (header, history, summary, and the text of
Renderer.choice) with one of two alternative wordings, then calls run_volatile.main(). Episodes, names, answer
words, list order and readout are the same; only the wording and line layout change.

  orig    : the runner's own prompts (baseline on the same machine).
  reworded: reworded sentences, same layout (one sentence per trial).
  compact : compact record layout ("#t | name=label | ... | truth=label"), shorter header and question.
  <style>_<parts>: the style (reworded or compact) applied to some prompt parts only, the others original.
            Parts, in this order: header (task description), lines (history lines and count summary),
            question (current-trial lines and question). Example: compact_lines = original prompt with compact
            history lines; compact_header_lines; compact_lines_question.

Usage: python -m vtrust.probes.paraphrase_probe --wording WORDING [--show] -- <run_volatile.py arguments, --formats text only>
  --show prints example prompts for one development episode (no model needed) and exits.
"""
import json
import sys
from pathlib import Path

from vtrust.paths import DATA_DIR
from vtrust.runners import run_volatile as rv
from vtrust.task.scenarios import SCENARIOS, plural

STYLES = ('reworded', 'compact')   # alternative wordings; 'orig' = unchanged runner prompts
PARTS = ('header', 'lines', 'question')
ORIG = dict(header=rv.header, history=rv.history, summary=rv.summary, choice=rv.Renderer.choice)


def parse(w):
    """'orig' | 'reworded' | 'compact' | '<style>_<parts>' -> wording of (header, lines, question), each 'orig' or a
    style. header = task description; lines = history lines and count summary; question = current-trial lines and
    question."""
    if w == 'orig' or w in STYLES:
        return w, w, w
    style, _, rest = w.partition('_')
    parts = rest.split('_')
    if not (style in STYLES and len(set(parts)) == len(parts) and all(x in PARTS for x in parts) and
            parts == sorted(parts, key=PARTS.index)):
        raise ValueError(f'unknown wording: {w}')
    return tuple(style if x in parts else 'orig' for x in PARTS)


def _pair(tr, a, b):
    return (a, b) if tr['a_listed_first'] else (b, a)


def make(w):
    def header(ep, domain, hint=True):
        S = SCENARIOS[domain]
        first, second = ((ep['a_name'], ep['b_name']) if ep.get('header_a_first', True)
                         else (ep['b_name'], ep['a_name']))
        U, Us = S['unit'], plural(S['unit'])
        if w == 'reworded':
            s = (f"Two {S['roles']}, {first} and {second}, take part in a series of {Us}. In each {U}, they "
                 f"{S['setup']}. Once each {U} is over, {S['reveal']}.")
            if hint:
                s += f" How accurate each {S['role']} is can shift over time."
        else:
            s = (f"Task setup. Unit: {U}. {S['roles'].capitalize()}: {first}, {second}. Each {U}, they "
                 f"{S['setup']}; afterwards, {S['reveal']}.")
            if hint:
                s += f" Note: {S['role']} accuracy is not fixed."
        return s + '\n'

    def summary(ep, t, start, domain='color'):
        Us = plural(SCENARIOS[domain]['unit'])
        if t == 1 or start >= t:
            return (f'No previous {Us} yet.\n' if w == 'reworded' else f'Record: empty (no {Us} played).\n')
        seg = ep['trials'][start - 1:t - 1]
        a, n = sum(x['a_correct'] for x in seg), len(seg)
        names = [(ep['a_name'], a), (ep['b_name'], n - a)]
        if not ep['trials'][t - 1]['a_listed_first']:
            names.reverse()
        assert start == 1, 'paraphrase probe supports the all-trials summary only'
        if w == 'reworded':
            return (f'Tally over the {n} previous {Us}: {names[0][0]} was right {names[0][1]} times and '
                    f'{names[1][0]} was right {names[1][1]} times.\n')
        return (f'Correct counts so far ({n} {Us}): {names[0][0]}={names[0][1]}, {names[1][0]}={names[1][1]}.\n')

    def history(ep, domain, t, start=1, marker=None, as_summary=False, fmt='raw'):
        # start > 1: truncated window (last-10-trial runs, Appendix K)
        assert marker is None, 'paraphrase probe does not support change-point markers'
        S = SCENARIOS[domain]
        U, Us = S['unit'], plural(S['unit'])
        if as_summary:
            return summary(ep, t, start, domain)
        if t == 1 or start >= t:
            return (f'No previous {Us} yet.\n' if w == 'reworded' else f'Record: empty (no {Us} played).\n')
        if start == 1:
            lines = [f'Previous {Us}:' if w == 'reworded' else 'Record:']
        else:
            lines = [f'Recent previous {Us} ({start}-{t - 1}):' if w == 'reworded' else f'Record (recent only, #{start}-#{t - 1}):']
        prep = 'On' if U == 'day' else 'In'
        pol = ep['label_polarity']
        A, B = ep['a_name'], ep['b_name']
        for tr in ep['trials'][start - 1:t - 1]:
            la, lb = rv.label(domain, tr['a_report_bit'], pol), rv.label(domain, tr['b_report_bit'], pol)
            truth = rv.label(domain, tr['truth_bit'], pol)
            ca = tr['a_correct']
            if w == 'reworded':
                ok = _pair(tr, f"{A} was {'right' if ca else 'wrong'}", f"{B} was {'wrong' if ca else 'right'}")
                if fmt == 'coded':
                    lines.append(f"{prep} {U} {tr['t']}, {ok[0]} and {ok[1]}.")
                    continue
                rep = _pair(tr, f'{A} said {la}', f'{B} said {lb}')
                line = f"{prep} {U} {tr['t']}, {rep[0]} and {rep[1]}; it turned out {truth}."
                if fmt == 'raw_coded':
                    line += f' So {ok[0]} and {ok[1]}.'
            else:
                ok = _pair(tr, f"{A}={'correct' if ca else 'wrong'}", f"{B}={'wrong' if ca else 'correct'}")
                if fmt == 'coded':
                    lines.append(f"#{tr['t']} | {ok[0]} | {ok[1]}")
                    continue
                rep = _pair(tr, f'{A}={la}', f'{B}={lb}')
                line = f"#{tr['t']} | {rep[0]} | {rep[1]} | truth={truth}"
                if fmt == 'raw_coded':
                    line += f' | {ok[0]} | {ok[1]}'
            lines.append(line)
        return '\n'.join(lines) + '\n'

    def choice(self, ep, domain, fmt, t, hint=True, window=(1, None, False), hfmt='raw'):
        assert fmt == 'text', 'paraphrase probe is text reports only'
        S = SCENARIOS[domain]
        tr = ep['trials'][t - 1]
        pol = ep['label_polarity']
        labels = rv.DOMAINS[domain]
        reps = [(ep['a_name'], rv.label(domain, tr['a_report_bit'], pol)),
                (ep['b_name'], rv.label(domain, tr['b_report_bit'], pol))]
        if not tr['a_listed_first']:
            reps.reverse()
        text = rv.header(ep, domain, hint) + rv.history(ep, domain, t, *window, fmt=hfmt)
        if w == 'reworded':
            text += f"Now, {S['unit']} {t} ({S['pending']}).\n"
            text += ''.join(f'{n} says {lab}.\n' for n, lab in reps)
            text += (f"What is your prediction for the {S['noun']} in {S['unit']} {t}? "
                     f"Reply with one lowercase word, either {labels[0]} or {labels[1]}.")
        else:
            text += f"#{t} (current) | " + ' | '.join(f'{n}={lab}' for n, lab in reps) + ' | truth=?\n'
            text += f"Predict truth for #{t}. Output only {labels[0]} or {labels[1]}."
        return dict(content=[{'type': 'text', 'text': text}], images=[]), list(labels), \
            rv.label(domain, tr['a_report_bit'], pol)

    return header, history, summary, choice


def install(w):
    hw, lw, qw = parse(w)
    rv.header = make(hw)[0] if hw != 'orig' else ORIG['header']
    if lw != 'orig':
        _, rv.history, rv.summary, _ = make(lw)
    else:
        rv.history, rv.summary = ORIG['history'], ORIG['summary']
    rv.Renderer.choice = make(qw)[3] if qw != 'orig' else ORIG['choice']


def show(w):
    install(w)
    eps = [json.loads(l) for l in open(DATA_DIR / 'episodes_v3/episodes.jsonl')]
    ep = next(e for e in eps if e['split'] == 'development')
    r = rv.Renderer({}, 224)
    for hf, win in (('raw', (1, None, False)), ('raw_coded', (1, None, False)), ('coded', (1, None, False)),
                    ('raw', (1, None, True))):
        for dom in ('pet', ep['scenario']):
            c, labs, tgt = r.choice(ep, dom, 'text', 4, True, win, hf)
            txt = ''.join(x['text'] for x in c['content'] if x['type'] == 'text')
            print(f'===== {w} {hf} summary={win[2]} {dom} target={tgt}\n{txt}\n')


def split_argv(argv):
    """Take --wording W and --show from anywhere in argv; everything else (minus a bare '--') goes to the runner.
    Accepts both 'paraphrase_probe --wording W -- <runner args>' and run_jobs.py's
    'paraphrase_probe --model-dir ... --output ... --wording W <runner args>'."""
    rest, w, show, it = [], None, False, iter(argv)
    for a in it:
        if a == '--wording':
            w = next(it)
        elif a == '--show':
            show = True
        elif a != '--':
            rest.append(a)
    if w is None:
        sys.exit('--wording is required')
    parse(w)
    return w, show, rest


if __name__ == '__main__':
    if {'-h', '--help'} & set(sys.argv[1:]):
        print(__doc__)
        sys.exit()
    w, show_only, rest = split_argv(sys.argv[1:])
    if show_only:
        show(w)
        sys.exit()
    sys.argv = [sys.argv[0]] + rest
    i = rest.index('--formats') if '--formats' in rest else -1
    if not (0 <= i < len(rest) - 1 and rest[i + 1] == 'text' and (len(rest) == i + 2 or rest[i + 2].startswith('--'))):
        sys.exit('paraphrase probe: --formats text only')
    if '--output' not in rest:
        sys.exit('paraphrase probe: --output is required')
    install(w)
    out = Path(rest[rest.index('--output') + 1])
    out.mkdir(parents=True, exist_ok=True)
    wf = out / '_WORDING'
    if wf.exists() and wf.read_text().strip() != w:
        sys.exit(f'Refusing to resume: {out} was made with wording {wf.read_text().strip()!r}, not {w!r}')
    wf.write_text(w + '\n')
    print(f'wording: {w} (header, lines, question = {parse(w)})', flush=True)
    rv.main()
