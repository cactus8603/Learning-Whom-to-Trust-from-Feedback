"""Figure: GPT-6-Astra's effective integration across balanced schedules (post hoc; hazard_by_block and
hazard_by_block_families).

Reads results/posthoc/posthoc.json (run `python -m vtrust.analysis.analyze_posthoc --only hazard_by_block
hazard_by_block_families` first) and writes paper/figures/fig_volatility.{pdf,svg,png}. From the repository root:
  python -m vtrust.figures.make_volatility_fig
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from vtrust.figures.figure_pdf import save_outlined_pdf
from vtrust.paths import FIGURES_DIR, RESULTS_DIR

SYSTEMS = (('GPT-6-Astra Raw', 'GPT-6-Astra', '#17619C', 'o'),
           ('Bayesian volatility learner', 'Volatility learner', '#56616E', 's'),
           ('Count rule (last 5)', 'Fixed last-5 rule', '#9F4232', '^'))
LS = ('L40', 'L20', 'L10')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--posthoc', type=Path, default=RESULTS_DIR / 'posthoc/posthoc.json')
    ap.add_argument('--out', type=Path, default=FIGURES_DIR)
    a = ap.parse_args()
    P = json.loads(a.posthoc.read_text())
    hz, fam = P['hazard_by_block'], P['hazard_by_block_families']
    true_h = [hz[L]['_true_h'] for L in LS]
    settings = {'font.family': 'serif', 'font.serif': ['Times New Roman', 'Nimbus Roman', 'DejaVu Serif'],
                'font.size': 9, 'pdf.fonttype': 42, 'svg.fonttype': 'none', 'svg.hashsalt': 'volatility-fig'}
    with plt.rc_context(settings):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.33, 1.75))
        ax1.plot([0, .11], [0, .11], color='#D8DDE2', lw=.8, ls='--', zorder=0)
        for key, label, col, mk in SYSTEMS:
            h = [hz[L][key]['hazard']['best_h'] for L in LS]
            ci = [hz[L][key]['hazard']['boot_ci'] for L in LS]
            ax1.errorbar(true_h, h, yerr=[[v - c[0] for v, c in zip(h, ci)], [c[1] - v for v, c in zip(h, ci)]],
                         color=col, marker=mk, ms=3.5, lw=1, capsize=1.5, label=label)
            k = [fam[key]['window K']['by_L'][L]['best'] for L in LS]
            kci = [fam[key]['window K']['by_L'][L]['ci'] for L in LS]
            ax2.errorbar(true_h, k, yerr=[[v - c[0] for v, c in zip(k, kci)], [c[1] - v for v, c in zip(k, kci)]],
                         color=col, marker=mk, ms=3.5, lw=1, capsize=1.5)
        for ax in (ax1, ax2):
            ax.set_xticks(true_h, ['40', '20', '10'])
            ax.set_xlabel('Trials between reversals')
            ax.spines[['top', 'right']].set_visible(False)
        ax1.set_ylabel(r'Fitted hazard $\hat h$')
        ax1.set_ylim(0, .115)
        ax2.set_ylabel('Fitted window $K$')
        ax2.set_ylim(0, 13)
        ax1.set_title('(a) Change-point fit', fontsize=9)
        ax2.set_title('(b) Last-$K$ fit', fontsize=9)
        fig.legend(loc='lower center', ncol=3, frameon=False, fontsize=8, handlelength=1.2, columnspacing=.8,
                   bbox_to_anchor=(.5, -.02))
        fig.tight_layout(rect=(0, .1, 1, 1), w_pad=1.2)
        a.out.mkdir(parents=True, exist_ok=True)
        save_outlined_pdf(fig, a.out / 'fig_volatility.pdf', metadata={'CreationDate': None, 'ModDate': None})
        fig.savefig(a.out / 'fig_volatility.png', dpi=300)
        fig.savefig(a.out / 'fig_volatility.svg', metadata={'Date': None})
        plt.close(fig)


if __name__ == '__main__':
    main()
