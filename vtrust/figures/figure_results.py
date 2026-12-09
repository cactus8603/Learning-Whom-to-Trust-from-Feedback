"""Figure 2: accuracy of the five open models and the two API models on the same matched test subset."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vtrust.figures.make_figures import FORMATS, FULL_WIDTH, GRID, INK, INK2, grid, save_figure


def _marker(model, color, size=4):
    return dict(marker=model['marker'], ms=size, mec=color, mew=.85,
                mfc=color if model['large'] else 'white', ls='none')


def fig_gap(D, out, api):
    """Three history-format panels (rows = models) from analyze_api_behavior's per-copy matched-subset scores."""
    fig = plt.figure(figsize=(FULL_WIDTH, 2.80))
    models = list(D.values())
    entries = [(d['name'], d) for d in models]
    entries += [('GPT-6-Astra', dict(marker='^', large=True)),
                ('Claude Fable 5.2', dict(marker='v', large=True))]
    arms = [('raw', 'Raw', FORMATS[0][2]),
            ('correct_only', 'Correctness-only', FORMATS[2][2]),
            ('summary', 'Summary', FORMATS[3][2])]
    fig.text(.095, .96, 'Same test trials across systems',
             fontsize=9.5, fontweight='bold')
    fig.text(.095, .895, '24 episode pairs; copies scored separately', fontsize=9, color=INK2)
    fig.text(.985, .895, 'Dashed lines: 50% chance', fontsize=9, color=INK2, ha='right')
    bs = []
    for j, (arm, label, color) in enumerate(arms):
        b = fig.add_axes([.225 + j * .26, .22, .24, .55])
        bs.append(b)
        for i, (name, d) in enumerate(entries):
            result = api['agents'][name][arm]
            mean, lo, hi = np.asarray(result['acc'], dtype=float) * 100
            b.plot([lo, hi], [i] * 2, color=color, lw=.9, zorder=2)
            b.plot(mean, i, **_marker(d, color, 4), zorder=3)
        b.axhspan(4.5, 6.5, color='#f3f3f0', zorder=0)
        b.axhline(4.5, color='#b4b4b0', lw=.6)
        b.axvline(50, color=INK2, lw=.7, ls='--')
        b.set(yticks=range(len(entries)),
              yticklabels=[name for name, _ in entries] if j == 0 else [],
              ylim=(len(entries) - .45, -.55), xlim=(40, 72), xticks=[40, 50, 60, 70])
        b.tick_params(axis='y', length=0, pad=5)
        b.set_title(label, color=color, fontweight='bold', pad=6)
        grid(b, 'x')
        b.spines['left'].set_visible(False)
        if j == 0:
            for tick_label in b.get_yticklabels()[-2:]:
                tick_label.set_fontweight('bold')

    # Model names are printed once for all three facets. A separate group label
    # and the divider identify API rows even when colour is unavailable.
    for label, row in [('Open', 2), ('API', 5.5)]:
        y = bs[0].transData.transform((40, row))[1] / fig.bbox.height
        fig.text(.025, y, label, fontsize=9, color=INK2, ha='left', va='center')
    fig.text(.615, .035, 'Accuracy (%)', fontsize=9, ha='center', color=INK2)

    save_figure(fig, Path(out), 'fig_gap')

