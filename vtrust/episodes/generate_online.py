"""Online-volatility episodes (post-review online-volatility experiment; added 2026-12-08, before any calls).

Each episode has 160 trials in two 80-trial periods. The slow period has two 40-trial blocks, the fast period eight
10-trial blocks. Order SF = slow then fast, FS = fast then slow, alternating by base index. A is the better advisor
on trial 1 (p_A = .8) and blocks alternate between A and B better. The advisor better on trial 80 stays better on
trial 81, so both orders contain the same 50-trial run across the period boundary (40+10 or 10+40) and there is no
reversal at the change in volatility. In each period each advisor is better on 40 trials; with the per-10-trial
quotas of episodes_v3 (A correct on exactly 8 or 2 trials, each outcome label on exactly 5 trials) the cumulative
correctness lead is exactly zero after trial 80. Twins, names, listing order, header order and cover stories follow
generate_balanced.py; generate_episodes.py is imported, not modified (its module constant T is set to 160 only
while an episode is built).

Bases 0..N-1 are analysis pairs; bases r000, r001 are the two reserve pilot pairs (one per order), never analysed.

  python -m vtrust.episodes.generate_online [--n 28] [--seed 20261208]
"""
import argparse
import copy
import hashlib
import json
import random
from pathlib import Path

from vtrust.episodes import generate_episodes as ge
from vtrust.task.scenarios import TEXT_SCENARIOS
from vtrust.paths import DATA_DIR

P, WINDOW, HIGH, LOW = 80, ge.WINDOW, ge.HIGH, ge.LOW
T = 2 * P


def schedule(order):
    """Per-trial (p_A, phase) for order 'SF' or 'FS'; blocks alternate, starting with A better."""
    lengths = {'SF': [(40, 'slow')] * 2 + [(10, 'fast')] * 8, 'FS': [(10, 'fast')] * 8 + [(40, 'slow')] * 2}[order]
    out, p, i = [], HIGH, 0
    while i < len(lengths):
        L, phase = lengths[i]
        out += [(p, phase)] * L
        # the boundary block continues the same advisor: no flip between trial 80 and 81
        if not (len(out) == P):
            p = HIGH + LOW - p
        i += 1
    return out


def episode(eid, order, rng, pools):
    sched = schedule(order)
    orig_s, orig_t = ge.schedule, ge.T
    ge.schedule, ge.T = (lambda _o: sched), T
    try:
        ep = ge.episode(eid, order, 'held_out', rng, pools)
    finally:
        ge.schedule, ge.T = orig_s, orig_t
    return ep


def validate(r):
    tr = r['trials']
    assert len(tr) == T
    for w in range(0, T, WINDOW):
        blk = tr[w:w + WINDOW]
        assert sum(x['a_correct'] for x in blk) == round(WINDOW * blk[0]['p_a'])
        assert sum(x['truth_bit'] for x in blk) == WINDOW // 2
    for per in (tr[:P], tr[P:]):
        assert sum(x['p_a'] > .5 for x in per) == P // 2
        assert sum(x['a_correct'] for x in per) == P // 2          # lead returns to zero at each period end
    assert tr[P - 1]['p_a'] == tr[P]['p_a']                          # no reversal at the change in volatility
    n_rev = {'SF': 1 + 7, 'FS': 7 + 1}[r['order']]
    assert len(r['reversals']) == n_rev, (r['order'], r['reversals'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=DATA_DIR / 'episodes_online_v1')
    ap.add_argument('--n', type=int, default=28, help='analysis pairs (half per order)')
    ap.add_argument('--seed', type=int, default=20261208)
    a = ap.parse_args()
    pools = ge.load_pools()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    bases = [(f'on_{i:03d}', i) for i in range(a.n)] + [(f'on_r{j:03d}', a.n + j) for j in range(2)]
    for eid, i in bases:
        order = ('SF', 'FS')[i % 2]
        rng = random.Random(a.seed * 7919 + i)
        ep = episode(eid, order, rng, pools)
        ep['period_length'] = P
        ep['reserve_pilot'] = eid.startswith('on_r')
        ep['header_a_first'] = (i // 2) % 2 == 0
        ep['scenario'] = TEXT_SCENARIOS[(i // 4) % len(TEXT_SCENARIOS)]
        validate(ep)
        rows.append(ep)
    with open(a.out / 'episodes.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    digest = hashlib.sha256((a.out / 'episodes.jsonl').read_bytes()).hexdigest()
    with open(a.out / 'episodes.jsonl', 'a') as f:
        for e in rows:
            t = copy.deepcopy(e)
            t['episode_id'] = e['episode_id'] + 't'
            t['a_name'], t['b_name'] = e['b_name'], e['a_name']
            t['label_polarity'] = 1 - e['label_polarity']
            t['header_a_first'] = not e['header_a_first']
            t['twin_of'] = e['episode_id']
            f.write(json.dumps(t) + '\n')
    src = DATA_DIR / 'episodes_v3' / 'image_index.json'
    (a.out / 'image_index.json').write_text(src.read_text())
    (a.out / 'protocol.json').write_text(json.dumps(dict(
        T=T, period=P, window=WINDOW, high=HIGH, low=LOW, n_analysis_pairs=a.n, reserve_pairs=2, seed=a.seed,
        orders={'SF': 'slow (40-trial blocks) then fast (10-trial blocks)', 'FS': 'fast then slow'},
        episodes_sha256=digest,
        episodes_sha256_with_twins=hashlib.sha256((a.out / 'episodes.jsonl').read_bytes()).hexdigest(),
        notes=['Online-volatility experiment, post hoc, written before any calls.',
               'No reversal at trial 80/81; cumulative lead zero after trial 80.',
               'Per-10-trial quotas identical to episodes_v3. Reserve pilot pairs on_r000/on_r001 are never analysed.']),
        indent=1))
    print(json.dumps(dict(episodes=len(rows), sha256=digest)))


if __name__ == '__main__':
    main()
