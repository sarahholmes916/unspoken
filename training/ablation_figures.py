"""Regenerate every figure/table from <out>/results.json. Usage: python ablation_figures.py ablation-results
Reads saved results only; never retrains and never changes selection."""
import csv, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
from matplotlib.lines import Line2D

CLASSES = ['Neutral', 'Confused', 'Pleased', 'Surprised', 'Frustrated']
REPS = ['engineered', 'native', 'combined']
DIMS = {'engineered': 48, 'native': 312, 'combined': 360}
LABEL = {'engineered': 'Engineered (8 signals)', 'native': 'Native (52 blendshapes)', 'combined': 'Combined (8 + 52)'}
COLOR = {'engineered': '#257de0', 'native': '#f47230', 'combined': '#00b894', 'rule': '#666666'}
INK, MUTED, GRID = '#191919', '#666666', '#e7e7e7'
plt.rcParams.update({'font.size': 11, 'axes.titlesize': 13, 'axes.titleweight': 'bold', 'axes.labelsize': 11, 'axes.edgecolor': '#c2c2c2',
                     'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED, 'text.color': INK, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': .8, 'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'svg.fonttype': 'none', 'figure.dpi': 100})
METRICS = ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1']
NOTE = 'Single participant, posed cue-labeled expressions; 5 seeds = training randomness only (same 50-trial held-out block).'


def method_color(name):
    return COLOR['rule'] if name == 'rule_based' else COLOR[name.split('_', 1)[1]]


def pretty(name):
    if name == 'rule_based':
        return 'Rule-based'
    kind, rep = name.split('_', 1)
    return ('NN ' if kind == 'nn' else 'LogReg ') + rep.capitalize()


def save(fig, figdir, name):
    fig.tight_layout()
    fig.savefig(figdir / f'{name}.png', dpi=200)
    fig.savefig(figdir / f'{name}.svg')
    plt.close(fig)


def mean_sd(vals):
    a = np.asarray(vals, dtype=float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


def bar_style(ax, name, x, h, yerr=0, width=.7):
    ax.bar(x, h, width=width, yerr=yerr, capsize=3, color=method_color(name), hatch='//' if name.startswith('lr_') else None,
           edgecolor='white' if not name.startswith('lr_') else '#ffffffcc', linewidth=0, error_kw={'ecolor': INK, 'lw': 1})


def method_legend(ax, loc='upper left', fig=None):
    (fig or ax).legend(handles=[Patch(color=COLOR[r], label=LABEL[r]) for r in REPS] + [Patch(facecolor='white', edgecolor=MUTED, hatch='//', label='Hatched = logistic regression'),
              Patch(color=COLOR['rule'], label='Rule-based')], loc=loc, fontsize=9, ncol=1 if fig is None else 5)


def make_all(out):
    out = Path(out)
    r = json.loads((out / 'results.json').read_text(encoding='utf-8'))
    figdir = out / 'figures'
    figdir.mkdir(exist_ok=True)
    runs = r['runs']
    names = list(runs)
    sel = r['selection']
    export_tables(out, r)

    # 1. Consolidated comparison (validation + test macro F1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, part in zip(axes, ['validation', 'test']):
        for i, n in enumerate(names):
            m, s = r['summary'][n][part]['macro_f1']['mean'], r['summary'][n][part]['macro_f1']['std']
            bar_style(ax, n, i, m, s)
            ax.text(i, m + s + .02, f'{m:.2f}', ha='center', fontsize=9, color=INK)
        ax.set_xticks(range(len(names)), [pretty(n) for n in names], rotation=30, ha='right')
        ax.set_ylim(0, 1.1)
        ax.set_title(('Validation (block 5)' if part == 'validation' else 'Held-out test (block 6)') + ' macro F1')
    axes[0].set_ylabel('Macro F1 (mean ± sample SD over 5 seeds)')
    fig.tight_layout(rect=(0, .14, 1, .94))
    method_legend(None, 'lower center', fig=fig)
    fig.legends[0].set_bbox_to_anchor((.5, .045))
    fig.suptitle('Model comparison across feature representations', fontweight='bold', y=.995)
    fig.text(.5, .012, NOTE + ' Rule-based abstains on many trials (counted as errors).', ha='center', fontsize=8, color=MUTED)
    fig.savefig(figdir / 'model_comparison.png', dpi=200)
    fig.savefig(figdir / 'model_comparison.svg')
    plt.close(fig)

    # 2. Feature representation ablation (NN only, with per-seed points) - validation and test
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for j, part in enumerate(['validation', 'test']):
        for i, rep in enumerate(REPS):
            vals = [x[part]['macro_f1'] for x in runs['nn_' + rep]]
            xpos = i * 3 + j
            m, s = mean_sd(vals)
            ax.bar(xpos, m, width=.9, color=COLOR[rep], alpha=1 if part == 'validation' else .55, yerr=s, capsize=3, error_kw={'ecolor': INK, 'lw': 1})
            ax.scatter(np.full(len(vals), xpos) + np.linspace(-.25, .25, len(vals)), vals, s=14, color=INK, zorder=3)
    ax.set_xticks([.5, 3.5, 6.5], [f'{LABEL[x]}\n{DIMS[x]} inputs, {runs["nn_" + x][0]["parameter_count"]:,} params' for x in REPS])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel('Macro F1 (bars: mean ± SD; dots: individual seeds)')
    ax.set_title('Feature representation ablation (NN 48/312/360 → 16 → 8 → 5)')
    ax.legend(handles=[Patch(color=MUTED, label='Validation'), Patch(color=MUTED, alpha=.55, label='Test')], loc='lower right')
    save(fig, figdir, 'feature_ablation')

    # 3. Per-class F1 on held-out test, NN only plus LR
    fig, ax = plt.subplots(figsize=(12, 4.8))
    show = [n for n in names if n != 'rule_based']
    w = .8 / len(show)
    for i, n in enumerate(show):
        vals = np.array([[x['test']['per_class'][c]['f1'] for c in CLASSES] for x in runs[n]])
        ax.bar(np.arange(5) + (i - (len(show) - 1) / 2) * w, vals.mean(0), width=w, yerr=vals.std(0, ddof=1), capsize=2, color=method_color(n),
               hatch='//' if n.startswith('lr_') else None, edgecolor='white', linewidth=0, error_kw={'ecolor': INK, 'lw': .8})
    ax.set_xticks(range(5), CLASSES)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel('Held-out test F1 (mean ± SD over seeds)')
    ax.set_title('Per-class F1 by model')
    method_legend(ax, 'lower left')
    save(fig, figdir, 'per_class_f1')

    # 4. Confusion matrices: mean over seeds for each NN + exact selected checkpoint
    for n in [f'nn_{x}' for x in REPS] + ['rule_based']:
        mats = np.array([x['test']['confusion_matrix'] for x in runs[n]], dtype=float)
        confusion(mats.mean(0), figdir, f'confusion_{n}', f'{pretty(n)} - held-out test (mean count over {len(mats)} seed(s))', n)
    selrun = next(x for x in runs[sel['architecture']] if x['key'] == sel['checkpoint'])
    confusion(np.array(selrun['test']['confusion_matrix'], dtype=float), figdir, 'confusion_selected_checkpoint',
              f'Selected checkpoint {sel["checkpoint"]} - held-out test (exact counts)', sel['architecture'], integer=True)

    # 5. Training curves: loss, macro F1, accuracy
    for metric, key_t, key_v, ylabel in [('loss', 'train_loss', 'validation_loss', 'Cross-entropy loss'),
                                         ('macro_f1', 'train_macro_f1', 'validation_macro_f1', 'Macro F1'),
                                         ('accuracy', 'train_accuracy', 'validation_accuracy', 'Accuracy')]:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
        for ax, rep in zip(axes, REPS):
            hs = [h for k, h in r['history'].items() if k.startswith(f'nn_{rep}_seed')]
            for i, h in enumerate(hs):
                ep = [x['epoch'] for x in h]
                ax.plot(ep, [x[key_t] for x in h], color='#257de0', alpha=.55, lw=1.4, label='Training' if i == 0 else None)
                ax.plot(ep, [x[key_v] for x in h], color='#f47230', alpha=.55, lw=1.4, label='Validation' if i == 0 else None)
            ax.set_title(f'{LABEL[rep]}')
            ax.set_xlabel('Epoch (each seed stops at early stopping)')
        axes[0].set_ylabel(ylabel)
        axes[0].legend()
        fig.suptitle(f'Training vs validation {ylabel} - one line per seed (5 seeds)', fontweight='bold', y=1.0)
        save(fig, figdir, f'curves_{metric}')

    # 6. Learning curves (validation only)
    fig, ax = plt.subplots(figsize=(9, 5))
    sizes = sorted({x['training_trials'] for x in r['learning_curves']})
    for n in [x for x in names if x != 'rule_based']:
        stats = [mean_sd([x['validation_macro_f1'] for x in r['learning_curves'] if x['model'] == n and x['training_trials'] == s]) for s in sizes]
        m = np.array([a for a, _ in stats])
        sd = np.array([b for _, b in stats])
        ax.plot(sizes, m, color=method_color(n), ls='--' if n.startswith('lr_') else '-', marker='o', ms=5, lw=2, label=pretty(n))
        ax.fill_between(sizes, m - sd, m + sd, color=method_color(n), alpha=.12, lw=0)
    ax.set_xticks(sizes)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel('Class-balanced training trials (nested random subsets of blocks 1-4)')
    ax.set_ylabel('Validation macro F1 (block 5), mean ± SD over seeds')
    ax.set_title('Learning curves: performance vs training-set size')
    ax.legend(ncol=2, fontsize=9, loc='lower right')
    save(fig, figdir, 'learning_curves')

    # 7. Latency and parameters
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for i, n in enumerate(names):
        m, s = mean_sd([x['latency_ms'] for x in runs[n]]) if runs[n][0]['latency_ms'] is not None else (0, 0)
        bar_style(axes[0], n, i, m, s)
        axes[0].text(i, m + s + .02 * max(1e-3, m), f'{m:.3f}', ha='center', fontsize=8, color=INK)
        bar_style(axes[1], n, i, runs[n][0]['parameter_count'])
        axes[1].text(i, runs[n][0]['parameter_count'] + 40, f'{runs[n][0]["parameter_count"]:,}', ha='center', fontsize=8, color=INK)
    for ax, t, yl in [(axes[0], 'Inference latency (median of 100 single-trial calls, CPU)', 'Milliseconds'), (axes[1], 'Trainable parameters', 'Parameters')]:
        ax.set_xticks(range(len(names)), [pretty(n) for n in names], rotation=30, ha='right')
        ax.set_title(t, fontsize=11)
        ax.set_ylabel(yl)
    method_legend(axes[1], 'upper left')
    fig.text(.5, -.02, 'Latency covers the classifier only; excludes temporal feature extraction and the face-landmark detector. Rule-based latency is a lookup of recorded events.', ha='center', fontsize=8, color=MUTED)
    save(fig, figdir, 'latency_and_parameters')

    architecture_diagrams(figdir, runs)
    print('Figures and tables written to', out)


def confusion(m, figdir, name, title, key, integer=False):
    fig, ax = plt.subplots(figsize=(7.8, 5.2))
    ax.imshow(m, cmap='Blues', vmin=0, vmax=max(10, m.max()))
    ax.grid(False)
    ax.set_ylim(4.5, -.5)
    cols = CLASSES + ['Abstain']
    ax.set_xticks(range(6), cols, rotation=30, ha='right')
    ax.set_yticks(range(5), CLASSES)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Cue label (true)')
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, f'{int(v)}' if integer else f'{v:.1f}', ha='center', va='center', color='white' if v > m.max() * .55 else INK, fontsize=10)
    ax.set_title(title, fontsize=11)
    save(fig, figdir, name)


def architecture_diagrams(figdir, runs):
    fig, axes = plt.subplots(3, 1, figsize=(12, 9.5))
    for ax, rep in zip(axes, REPS):
        ax.axis('off')
        ax.grid(False)
        ax.set_xlim(0, 12)
        ax.set_ylim(-.6, 3)
        sizes = [DIMS[rep], 16, 8, 5]
        labels = [f'Input\n{DIMS[rep]}', 'Dense 16\nReLU + Dropout .2', 'Dense 8\nReLU + Dropout .2', 'Output 5\nsoftmax']
        xs = [1.2, 4.4, 7.4, 10.4]
        hs = [1.8, 1.5, 1.2, .9]
        for x, h, t in zip(xs, hs, labels):
            ax.add_patch(FancyBboxPatch((x - .9, 1.3 - h / 2), 1.8, h, boxstyle='round,pad=.05,rounding_size=.12', fc=COLOR[rep], ec='none', alpha=.9))
            ax.text(x, 1.3, t, ha='center', va='center', color='white', fontsize=10, fontweight='bold')
        for a, b in zip(xs[:-1], xs[1:]):
            ax.add_patch(FancyArrowPatch((a + 1, 1.3), (b - 1, 1.3), arrowstyle='-|>', mutation_scale=14, color=MUTED, lw=1.5))
        n_stats = 6
        ax.text(6, 2.75, f'{LABEL[rep]}: {DIMS[rep]} → 16 → 8 → 5 ({runs["nn_" + rep][0]["parameter_count"]:,} trainable parameters)', ha='center', fontsize=12, fontweight='bold')
        ch = DIMS[rep] // n_stats
        ax.text(1.2, -.25, f'{ch} channels × 6 statistics\n(mean, max, std, Δ baseline,\nduration, onset velocity)', ha='center', va='center', fontsize=8.5, color=MUTED)
    fig.suptitle('Neural network architectures compared in the ablation', fontweight='bold')
    save(fig, figdir, 'architecture_diagrams')


def export_tables(out, r):
    runs = r['runs']
    rows = []
    for n, rs in runs.items():
        row = {'method': n, 'parameters': rs[0]['parameter_count'], 'latency_ms_mean': mean_sd([x['latency_ms'] for x in rs])[0] if rs[0]['latency_ms'] is not None else ''}
        for part in ['validation', 'test']:
            for k in METRICS:
                s = r['summary'][n][part][k]
                row[f'{part}_{k}_mean'], row[f'{part}_{k}_sd'] = round(s['mean'], 4), round(s['std'], 4)
            row[f'{part}_coverage'] = round(float(np.mean([x[part]['prediction_coverage'] for x in rs])), 4)
        rows.append(row)
    write_csv(out / 'model_comparison.csv', rows)
    per_seed = []
    for n, rs in runs.items():
        for x in rs:
            for part in ['training', 'validation', 'test']:
                if part in x:
                    per_seed.append({'method': n, 'seed': x['seed'], 'partition': part, 'best_epoch': x.get('best_epoch', ''), **{k: round(x[part][k], 4) for k in METRICS}})
    write_csv(out / 'per_seed_metrics.csv', per_seed)
    pc = []
    for n, rs in runs.items():
        for part in ['validation', 'test']:
            for c in CLASSES:
                for k in ['precision', 'recall', 'f1']:
                    m, s = mean_sd([x[part]['per_class'][c][k] for x in rs])
                    pc.append({'method': n, 'partition': part, 'class': c, 'metric': k, 'mean': round(m, 4), 'sd': round(s, 4)})
    write_csv(out / 'per_class_metrics.csv', pc)
    lc = []
    for n in {x['model'] for x in r['learning_curves']}:
        for s in sorted({x['training_trials'] for x in r['learning_curves']}):
            m, sd = mean_sd([x['validation_macro_f1'] for x in r['learning_curves'] if x['model'] == n and x['training_trials'] == s])
            lc.append({'method': n, 'training_trials': s, 'validation_macro_f1_mean': round(m, 4), 'validation_macro_f1_sd': round(sd, 4)})
    write_csv(out / 'learning_curves.csv', sorted(lc, key=lambda z: (z['method'], z['training_trials'])))
    rule = runs['rule_based'][0]
    cov = {}
    for part in ['validation', 'test']:
        cm = np.array(rule[part]['confusion_matrix'])
        answered = cm[:, :5].sum()
        cov[part] = {'coverage': rule[part]['prediction_coverage'], 'abstentions': int(cm[:, 5].sum()), 'answered': int(answered),
                     'accuracy_overall_abstain_as_error': rule[part]['accuracy'], 'accuracy_when_answered': float(np.trace(cm[:, :5]) / answered) if answered else None}
    (out / 'rule_based_coverage.json').write_text(json.dumps(cov, indent=2), encoding='utf-8')
    sel = {'selection': r['selection'], 'summary': r['summary'], 'rule_based_coverage': cov, 'config': r['config'], 'limitations': r['limitations']}
    (out / 'summary.json').write_text(json.dumps(sel, indent=2), encoding='utf-8')


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    make_all(sys.argv[1] if len(sys.argv) > 1 else 'ablation-results')
