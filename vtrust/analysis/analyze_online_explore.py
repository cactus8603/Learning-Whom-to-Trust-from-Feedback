"""Exploratory: follow-better share in identical fast blocks, first period
(order FS, trials 1-80) vs second period (order SF, trials 81-160), by position after a reversal (2 or 5); trial 85
excluded. Bootstrap over bases within order (10,000). Reference: Bayesian volatility learner on the same trials
(`learner`: share of trials on which its belief favours the better advisor, > .5; `learner_mean_belief`: mean belief).

  python -m vtrust.analysis.analyze_online_explore
"""
import argparse
import json
from collections import defaultdict

import numpy as np

from vtrust.analysis import analyze_online as ao
from vtrust.cognitive import cogmodels as cm
from vtrust.paths import RESULTS_DIR


def main():
    eps, y, _ = ao.load('runs_api/online_gpt6astra_low.jsonl')
    m, L = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    for (b, t), v in y.items():
        e = eps[b]
        key = (e['order'], 1 + (t - 1) // ao.P)
        if key not in (('FS', 1), ('SF', 2)) or t == 85:
            continue
        better_a = e['trials'][t - 1]['p_a'] > .5
        pos = (t - 1) % 10 + 1
        m[pos][(e['order'], b)].append(v if better_a else 1 - v)
        q = cm.volatile_belief(np.array([tr['a_correct'] for tr in e['trials']], float))['q'][t - 1]
        L[(pos, e['order'])].append(q if better_a else 1 - q)
    rng = np.random.default_rng(0)
    out = {}
    for pos in sorted(m):
        A = np.array([np.mean(v) for (o, _), v in m[pos].items() if o == 'FS'])
        B = np.array([np.mean(v) for (o, _), v in m[pos].items() if o == 'SF'])
        bs = [rng.choice(A, len(A)).mean() - rng.choice(B, len(B)).mean() for _ in range(10000)]
        out[f'position {pos}'] = dict(first_period=A.mean(), second_period=B.mean(), diff=A.mean() - B.mean(),
                                     ci95=list(np.quantile(bs, [.025, .975])), n=[len(A), len(B)],
                                     learner=[float(np.mean(np.array(L[(pos, o)]) > .5)) for o in ('FS', 'SF')],
                                     learner_mean_belief=[float(np.mean(L[(pos, o)])) for o in ('FS', 'SF')])
    (RESULTS_DIR / 'online').mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / 'online/explore.json').write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    main()
