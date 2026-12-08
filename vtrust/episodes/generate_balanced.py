"""Balanced-schedule episodes for the post-review runs (added 2026-12-06).

Each episode has 80 trials split into blocks of length L (10, 20 or 40). Blocks alternate between
A better (p_A = .8) and B better (p_A = .2), starting with A, so each advisor is the better advisor on
40 of 80 trials and always-follow-A scores 50%. Within every 10-trial window the same quotas as
episodes_v3 apply (A correct on exactly 8 or 2 trials; each outcome label on exactly 5 trials).
L = 10 is the main balanced schedule; L = 20 and 40 test whether accuracy rises when
more evidence accumulates between reversals. Twins, names, listing order, header order and cover
stories follow generate_episodes.py. generate_episodes.py is imported, not modified.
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

T, WINDOW, HIGH, LOW = ge.T, ge.WINDOW, ge.HIGH, ge.LOW


def schedule(L):
    assert T % L == 0 and L % WINDOW == 0
    out = []
    for b in range(T // L):
        p = HIGH if b % 2 == 0 else LOW
        out += [(p, f'block{L}')] * L
    return out


def episode(eid, L, split, rng, pools):
    sched = schedule(L)
    orig = ge.schedule
    ge.schedule = lambda order: sched          # reuse the frozen trial/quota/image logic
    try:
        ep = ge.episode(eid, f'BAL{L}', split, rng, pools)
    finally:
        ge.schedule = orig
    return ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=DATA_DIR / 'episodes_balanced_v1')
    ap.add_argument('--n', type=int, default=24, help='held-out episodes per block length')
    ap.add_argument('--lengths', type=int, nargs='+', default=[10, 20, 40])
    ap.add_argument('--seed', type=int, default=20261206)
    a = ap.parse_args()
    pools = ge.load_pools()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for li, L in enumerate(a.lengths):
        for i in range(a.n):
            rng = random.Random(a.seed * 7919 + 100000 * li + i)
            ep = episode(f'b{L:02d}_{i:03d}', L, 'held_out', rng, pools)
            ep['block_length'] = L
            ep['header_a_first'] = (i // 2) % 2 == 0
            ep['scenario'] = TEXT_SCENARIOS[(i // 4) % len(TEXT_SCENARIOS)]
            rows.append(ep)
    for r in rows:   # validation
        tr, L = r['trials'], r['block_length']
        for w in range(0, T, WINDOW):
            blk = tr[w:w + WINDOW]
            assert sum(x['a_correct'] for x in blk) == round(WINDOW * blk[0]['p_a'])
            assert sum(x['truth_bit'] for x in blk) == WINDOW // 2
        assert sum(x['p_a'] > .5 for x in tr) == T // 2
        assert len(r['reversals']) == T // L - 1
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
        T=T, window=WINDOW, high=HIGH, low=LOW, block_lengths=a.lengths, n_per_length=a.n, seed=a.seed,
        episodes_sha256=digest,
        episodes_sha256_with_twins=hashlib.sha256((a.out / 'episodes.jsonl').read_bytes()).hexdigest(),
        notes=['Blocks alternate A better / B better starting with A; always-A = 50%.',
               'Per-10-trial quotas identical to episodes_v3. All episodes are held_out (test image pool).',
               'Generated after seeing episodes_v3 model results; post-review, exploratory.']), indent=1))
    print(json.dumps(dict(episodes=len(rows), sha256=digest)))


if __name__ == '__main__':
    main()
