"""Robustness episodes (Appendix I): IID Bernoulli correctness, unbalanced truth labels,
irregular volatile dwell times (drawn uniformly from 6-16 trials; a final remainder shorter than 6 is
merged into the previous dwell, which can then exceed 16). Held-out only; same schema as episodes_v3 (+twins)."""
import argparse
import copy
import json
import random
from pathlib import Path

from vtrust.episodes.generate_episodes import NAMES, load_pools
from vtrust.paths import DATA_DIR

T, HIGH, LOW = 80, 0.8, 0.2


def irregular_volatile(first, n, rng):
    """Dwell times uniform 6-16; a leftover shorter than 6 is merged into the previous dwell."""
    dwells = []
    while sum(dwells) < n:
        dwells.append(rng.randint(6, 16))
    dwells[-1] -= sum(dwells) - n
    if dwells[-1] < 6 and len(dwells) > 1:
        leftover = dwells.pop()
        dwells[-1] += leftover
    assert sum(dwells) == n and min(dwells) >= 6
    out, p = [], first
    for d in dwells:
        out += [(round(p, 2), 'volatile')] * d
        p = HIGH + LOW - p
    return out


def episode(eid, order, rng, pool):
    if order == 'SV':
        sched = [(HIGH, 'stable')] * 40 + irregular_volatile(LOW, 40, rng)
    else:
        v = irregular_volatile(HIGH, 40, rng)
        last = v[-1][0]
        sched = v + [(round(HIGH + LOW - last, 2), 'stable')] * 40   # reversal entering stable phase (B may be the better one)
    trials = []
    for t, (p, ph) in enumerate(sched, 1):
        ac = int(rng.random() < p)
        truth = rng.randrange(2)
        a_rep = truth if ac else 1 - truth
        trials.append(dict(t=t, p_a=p, phase=ph, a_correct=ac, truth_bit=truth, a_report_bit=a_rep,
                           b_report_bit=1 - a_rep, a_listed_first=rng.random() < 0.5))
    a, b = rng.sample(NAMES, 2)
    imgs = {t: {lab: rng.choice(pool[lab])['id'] for lab in ('cat', 'dog')} for t in range(1, T + 1)}
    rev = [t + 1 for t in range(1, T) if sched[t][0] != sched[t - 1][0]]
    return dict(episode_id=eid, split='held_out', order=order, a_name=a, b_name=b,
                label_polarity=rng.randrange(2), reversals=rev, trials=trials, pet_image_ids=imgs,
                generator='robust_iid_irregular')


def main(n=24, seed=20261112):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=DATA_DIR / 'episodes_robust_v3')
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    pools = load_pools()
    rows = []
    for i in range(n):
        rng = random.Random(seed * 31 + i)
        ep = episode(f'rob{i:03d}', 'SV' if i % 2 == 0 else 'VS', rng, pools['held_out'])
        ep['header_a_first'] = (i // 2) % 2 == 0
        from vtrust.task.scenarios import TEXT_SCENARIOS
        ep['scenario'] = TEXT_SCENARIOS[(i // 4) % len(TEXT_SCENARIOS)]
        rows.append(ep)
    twins = []
    for e in rows:
        t = copy.deepcopy(e)
        t.update(episode_id=e['episode_id'] + 't', a_name=e['b_name'], b_name=e['a_name'],
                 label_polarity=1 - e['label_polarity'], header_a_first=not e['header_a_first'],
                 twin_of=e['episode_id'])
        twins.append(t)
    with open(out / 'episodes.jsonl', 'w') as f:
        for r in rows + twins:
            f.write(json.dumps(r) + '\n')
    src = (out.parent / 'episodes_v3' / 'image_index.json')
    if not src.exists():
        src = DATA_DIR / 'episodes_v3' / 'image_index.json'
    (out / 'image_index.json').write_text(src.read_text())
    (out / 'protocol.json').write_text(json.dumps(dict(
        n=n, seed=seed, T=T, dwell='uniform int 6-16 in volatile phase; leftover <6 merged into previous dwell', correctness='IID Bernoulli(p_A)',
        truth='IID uniform', reversals_per_episode=[len(r['reversals']) for r in rows]), indent=1))
    print(len(rows) + len(twins), [len(r['reversals']) for r in rows])


if __name__ == '__main__':
    main()
