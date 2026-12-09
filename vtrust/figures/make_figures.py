"""Paper figures (Figure 1, 2, the reversal curves, kernels, masking, strategies, task schedule and human comparison).

Usage:
  python -m vtrust.figures.make_figures [--analysis-dir results/main] [--out paper/figures]
Inputs (defaults match the commands in the README):
  --analysis-dir   main_<model>.json, mech_<model>.json, masking/masking.json and api_behavior/api_behavior.json
                   (all written by reproduce_analysis.sh)
  results/main/learner_reference.json        python -m vtrust.cognitive.learner_reference_curves
  results/main/reversal_choice_curves.json   python -m vtrust.analysis.reversal_choice_curves
  results/robust_summary/robust_summary.json python -m vtrust.analysis.analyze_robust_summary (Figure 1 adaptation panel)
  results/psych101/analysis.json             python -m vtrust.psych101.analyze_xiong --results ... (human figure)
"""
import argparse
import json
from pathlib import Path
from vtrust.figures.figure_pdf import save_outlined_pdf

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from vtrust.paths import DATA_DIR, FIGURES_DIR, RESULTS_DIR

# models: (key, name, marker, large). Shape = VLM series; filled = 27B and above.
MODELS = [('qwen3vl8b', 'Qwen3-VL-8B', 'o', False), ('internvl8b', 'InternVL3.5-8B', 's', False),
          ('gemma3_27b', 'Gemma-3-27B', 'D', True), ('qwen3vl32b', 'Qwen3-VL-32B', 'o', True),
          ('internvl38b', 'InternVL3.5-38B', 's', True)]
# family colours (Fig. 2 only; validated with the dataviz checks, all pairs, light surface)
FAMILY = {'qwen': '#2f6fd1', 'internvl': '#943f8e', 'gemma': '#a56710'}
# history formats: (arm key, label, colour) -- colour follows the format wherever formats are coloured
FORMATS = [('A|full|text', 'Raw', '#b44435'), ('A+|full|text', 'Raw+Correctness', '#95660e'),
           ('B|full|text', 'Correctness-only', '#078567'), ('C|sum_all|text', 'Summary', '#2366ab')]
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
FULL_WIDTH, COLUMN_WIDTH = 7.0, 3.3125  # AAAI-27: 7in text, .375in gutter.

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'Nimbus Roman', 'DejaVu Serif'],
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9.5, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
    'legend.fontsize': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
    'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'pdf.fonttype': 42, 'lines.linewidth': 1.4,
    'svg.fonttype': 'path', 'legend.frameon': False})


def save_figure(fig, out, name):
    """Export at the final included size; PDF text is vector outlines for AAAI.

    The fixed canvas must not be tightly cropped: that would change the font
    size when LaTeX rescales the PDF to columnwidth or textwidth.
    """
    from matplotlib.text import Text
    fig.canvas.draw()
    sizes = [t.get_fontsize() for t in fig.findobj(Text)
             if t.get_visible() and t.get_text().strip()]
    save_outlined_pdf(fig, out / f'{name}.pdf', facecolor='white')
    fig.savefig(out / f'{name}.svg', facecolor='white')
    svg = out / f'{name}.svg'
    svg.write_text('\n'.join(row.rstrip() for row in svg.read_text().splitlines()) + '\n')
    fig.savefig(out / f'{name}.png', dpi=300, facecolor='white')
    print(f'{name}: {fig.get_figwidth():.4g}in wide; minimum text {min(sizes):g}pt; vector outlines')
    plt.close(fig)


def load(ad):
    out = {}
    for key, name, mk, large in MODELS:
        p = ad / f'main_{key}.json'
        if p.exists():
            fam = next(f for f in FAMILY if key.startswith(f))
            out[key] = dict(name=name, marker=mk, large=large, color=FAMILY[fam], main=json.loads(p.read_text()),
                            mech=json.loads((ad / f'mech_{key}.json').read_text())
                            if (ad / f'mech_{key}.json').exists() else None)
    return out


def grid(ax, axis='y'):
    ax.grid(axis=axis, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def mstyle(d, ms=4.5):
    """Shape/colour identify the VLM series; filled = 27B and above, hollow = 8B."""
    return dict(marker=d['marker'], ms=ms, mec=d['color'], mew=0.9,
                mfc=d['color'] if d['large'] else 'white', ls='none')


def fig_kernel_models(D, out, split_label):
    """Appendix: integration kernels per model and the weight on the previous outcome."""
    keys = [k for k in D if D[k]['mech']]
    fig, axs = plt.subplots(2, 3, figsize=(FULL_WIDTH, 5.0))
    axes = axs.ravel()
    fig.subplots_adjust(left=.09, right=.985, bottom=.34, top=.93, hspace=.65, wspace=.38)
    for ax, key in zip(axes, keys):
        kern = D[key]['mech']['kernels']
        for arm, lab, col in FORMATS:
            kv = next((v for k, v in kern.items() if k.split('/')[-1] == arm), None)
            if kv is None:
                continue
            w = np.array(kv['kernel'][:10])
            lo, hi = np.array(kv['kernel_lo'][:10]), np.array(kv['kernel_hi'][:10])
            x = np.arange(1, len(w) + 1)
            ax.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
            ax.plot(x, w, color=col, label=lab)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_title(D[key]['name'], loc='left')
        ax.set_xlabel('Trials in the past')
        ax.set_ylim(-0.25, 1.15)
        ax.set_yticks([0, .5, 1.0])
        ax.set_xticks([1, 5, 10])
        grid(ax)
    axes[0].set_ylabel('Weight (log-odds)')
    axes[3].set_ylabel('Weight (log-odds)')
    # last panel: weight on copying the previous outcome
    ax = axes[-1]
    for i, key in enumerate(keys):
        kern = D[key]['mech']['kernels']
        for j, (arm, lab, col) in enumerate(FORMATS):
            kv = next((v for k, v in kern.items() if k.split('/')[-1] == arm), None)
            if kv is None:
                continue
            c = kv['coef']['copy_prev_truth']
            x = j + (i - (len(keys) - 1) / 2) * 0.18
            ax.plot([x, x], c['ci95'], color=col, lw=1.0)
            ax.plot(x, c['w'], **{**mstyle(D[key], 4), 'mec': col, 'mfc': col if D[key]['large'] else 'white'})
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xticks(range(len(FORMATS)))
    ax.set_xticklabels(['Raw', 'Raw+\nCorrectness', 'Correctness-\nonly', 'Summary'], rotation=55, ha='right')
    ax.set_title('Previous-outcome weight', loc='left')
    grid(ax)
    ax.set_ylim(-0.25, 1.15)
    ax.set_yticks([0, .5, 1.0])
    ax.set_xlim(-.65, 3.65)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, bbox_to_anchor=(.5, .10),
               handlelength=1.5, columnspacing=1.8)
    h, l = [], []
    for key in keys:
        h.append(plt.Line2D([], [], marker=D[key]['marker'], color=INK2, mfc=INK2 if D[key]['large'] else 'white', ls='none', ms=4))
        l.append(D[key]['name'])
    fig.legend(h, l, loc='lower center', ncol=3, bbox_to_anchor=(.5, .005), handlelength=1.1,
               columnspacing=1.8)
    save_figure(fig, out, 'fig_kernel_models')


def main():
    # figure modules import the shared style from this module, so they are imported here
    from vtrust.figures.figure_dynamics import fig_curves, fig_human
    from vtrust.figures.figure_mechanism import fig_mech
    from vtrust.figures.figure_results import fig_gap
    from vtrust.figures.make_teaser import draw_teaser, snapshot_from_models
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--analysis-dir', default=str(RESULTS_DIR / 'main'))
    ap.add_argument('--out', default=str(FIGURES_DIR))
    ap.add_argument('--split-label', default='held-out')
    ap.add_argument('--masking', default=None,
                    help='analyze_masking.py output (default: <analysis-dir>/masking/masking.json)')
    ap.add_argument('--masking-label', default='held-out')
    ap.add_argument('--psych101', default=str(RESULTS_DIR / 'psych101/analysis.json'),
                    help='analyze_xiong.py report with human and model sources (human figure)')
    ap.add_argument('--skip-teaser', action='store_true', help='do not redraw Figure 1')
    a = ap.parse_args()
    ad, out = Path(a.analysis_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    D = load(ad)
    if not D:
        raise SystemExit(f'no main_<model>.json in {ad}; run vtrust/analysis/reproduce_analysis.sh first')
    if not a.skip_teaser:
        draw_teaser(snapshot_from_models(D, a.split_label), out)
    fig_gap(D, out, json.loads((ad / 'api_behavior/api_behavior.json').read_text()))
    fig_curves(D, out, a.split_label)
    fig_kernel_models(D, out, a.split_label)
    mk = Path(a.masking) if a.masking else ad / 'masking/masking.json'
    fig_mech(D, json.loads(mk.read_text()), out, a.split_label, a.masking_label)
    fig_task(out)
    fig_human(a.psych101, out)
    print('wrote', sorted(p.name for p in out.glob('fig_*.pdf')))


def fig_task(out):
    """Appendix: example schedule and the cumulative accuracy of advisor A."""
    fig, b = plt.subplots(figsize=(COLUMN_WIDTH, 2.40))
    fig.subplots_adjust(left=.18, right=.98, top=.84, bottom=.36)
    t = np.arange(1, 81)
    scheduled = np.where(t <= 40, .8, np.where(((t - 41) // 10) % 2 == 0, .2, .8))
    b.axvspan(40.5, 80.5, color=GRID, alpha=.6, lw=0)
    b.step(t, scheduled, where='mid', color=INK2, ls='--', lw=.9, label='Scheduled')
    eps = [json.loads(x) for x in open(DATA_DIR / 'episodes_v3/episodes.jsonl')]
    ep = next(e for e in eps if e['split'] == 'development' and e['trials'][0]['phase'] == 'stable')
    observations = np.array([tr['a_correct'] for tr in ep['trials']], float)
    cumulative = [observations[:k].mean() if k else np.nan for k in range(80)]
    b.plot(t, cumulative, color=FORMATS[3][2], lw=1.2, label='Share correct so far')
    fig.legend(*b.get_legend_handles_labels(), loc='lower center', ncol=1,
               bbox_to_anchor=(.57, .025), handlelength=2,
               handletextpad=.6, labelspacing=.35, borderaxespad=0)
    b.text(20, 1.05, 'Stable', ha='center', color=INK2)
    b.text(60, 1.05, 'Volatile', ha='center', color=INK2)
    b.set_ylim(0, 1.16)
    b.set_xlim(.5, 80.5)
    b.set_yticks([0, .5, 1])
    b.set_yticklabels(['0', '50', '100'])
    b.set_xticks([1, 20, 40, 60, 80])
    b.set_xlabel('Trial', labelpad=3)
    b.set_ylabel('Advisor A accuracy (%)', labelpad=4)
    b.set_title('Example schedule (stable first)', loc='left', fontweight='bold', pad=9)
    grid(b)
    save_figure(fig, out, 'fig_task')


# The BOCPD strategy thresholds its posterior predictive probability; it is
# distinct from the count rule over the inferred MAP run used by Summary (change-point).
STRATS = [('copy_prev_truth', 'Repeat'), ('follow_prev_correct', 'WSLS'),
          ('last5', 'Last-five\ncount rule'), ('count_all', 'All-trial\ncount rule'),
          ('bocpd', 'BOCPD\nposterior-\npredictive rule'), ('label_prior', 'Label')]


def arm_entry(block, arm):
    return next((v for k, v in block.items() if k.split('/')[-1] == arm), None)


if __name__ == '__main__':
    main()
