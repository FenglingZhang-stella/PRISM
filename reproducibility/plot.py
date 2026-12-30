from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, to_rgba
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from PIL import Image
parser = argparse.ArgumentParser(description='Plot the supplied performance and spatial comparisons.')
parser.add_argument('--output-dir', type=Path, default=Path('outputs/reproducibility'))
dest = parser.parse_args().output_dir
dest.mkdir(exist_ok=True, parents=True)
if any((dest / f'{name}.{ext}').exists() for name in ('comparison', 'ablation') for ext in ('pdf', 'png', 'svg')):
    parser.error('Choose a new output directory')
DATA = Path(__file__).resolve().parent
plt.rcParams.update({'font.family': ['Liberation Sans', 'DejaVu Sans'], 'text.color': '#22272A', 'axes.labelcolor': '#22272A', 'axes.edgecolor': '#22272A', 'xtick.color': '#22272A', 'ytick.color': '#22272A', 'font.size': 6.5, 'axes.labelsize': 6.8, 'axes.titlesize': 7.5, 'xtick.labelsize': 6.2, 'ytick.labelsize': 6.2, 'axes.linewidth': 0.55, 'legend.frameon': False, 'xtick.major.size': 2.4, 'ytick.major.size': 2.4, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
W, H = (178, 172)
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
axes = {}
def axis(name, x, y, w, h, **kw):
    ax = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H], **kw)
    axes[name] = ax
    return ax
def text(x, y, value, **kw):
    fig.text(x / W, 1 - y / H, value, **kw)
read = pd.read_csv
MODELS = ['HisToGene', 'Hist2ST', 'TCGN', 'THItoGene', 'FmH2ST', 'ST-Net', 'DeepSpaCE', 'HE2Gene', 'PRISM']
COLORS = dict(zip(MODELS, ['#E8C547', '#E8963E', '#6DB5AB', '#C9A3CB', '#7BA8D4', '#9EC97A', '#9EAAC7', '#ADADAD', '#C24B4B']))
letters = [('A', 1, 3.2), ('B', 51, 3.2), ('C', 114, 3.2), ('D', 1, 49.1), ('E', 1, 132.5), ('F', 57, 132.5), ('G', 110, 132.5)]
for letter, x, y in letters:
    text(x, y, letter, fontsize=10, weight='bold', va='center')

# A. All genes
metrics = ['PCC_gene', 'SSIM', 'AUC_gt0', 'PCC_spot', 'CCC', 'MAE', 'JSD']
scores = read(DATA / 'a_radar_normalized.csv').set_index('method').loc[MODELS, metrics]
raw = read(DATA / 'a_radar_raw_means.csv').set_index('method').loc[MODELS, metrics]
corrected = raw.copy()
corrected[['MAE', 'JSD']] *= -1
np.testing.assert_allclose(scores, (corrected - corrected.min()) / (corrected.max() - corrected.min()), atol=1e-14)
ax = axis('radar', 10.2, 7.5, 26.3, 26.3, projection='polar')
angles = np.arange(7) * 2 * np.pi / 7
ax.set_theta_offset(np.pi / 2)
ax.set_theta_direction(-1)
for model in MODELS:
    values = scores.loc[model].to_numpy()
    ax.plot(np.r_[angles, angles[0]], np.r_[values, values[0]], color=COLORS[model], linewidth=1.8 if model == 'PRISM' else 0.8)
    if model == 'PRISM':
        ax.fill(np.r_[angles, angles[0]], np.r_[values, values[0]], color=COLORS[model], alpha=0.07)
ax.set_ylim(0, 1)
ax.set_xticks(angles, [''] * 7)
ax.set_yticks([0.25, 0.5, 0.75, 1], [''] * 4)
for angle, label in zip(angles, ['PCC (gene level) ↑', 'SSIM ↑', 'AUC (>0) ↑', 'PCC (spot level) ↑', 'CCC ↑', 'MAE ↓', 'JSD ↓']):
    ha = 'left' if np.sin(angle) > 0.1 else 'right' if np.sin(angle) < -0.1 else 'center'
    ax.text(angle, 1.31 if label in ['SSIM ↑', 'JSD ↓'] else 1.24, label, ha=ha, va='center', fontsize=6.25, clip_on=False)
ax.grid(color='#D1D1D1', linewidth=0.55)
ax.spines['polar'].set_color('#B6B6B6')
fig.legend(handles=[Line2D([0], [0], color=COLORS[m], linewidth=1.5, label=m) for m in MODELS], loc='center', bbox_to_anchor=(25.1 / W, 1 - 42.5 / H), ncol=3, frameon=False, fontsize=6.1, handlelength=1.1, handletextpad=0.4, columnspacing=0.6, labelspacing=0.24)

# B and C. Highly variable genes
df = read(DATA / 'd_top50_hvg_gene_metrics.csv')
violin_x = (64, 127)
for metric, x in zip(['PCC', 'SSIM'], violin_x):
    ax = axis(metric, x, 5.9, 48.5, 29.1)
    arrays = [df.loc[df.method == m, metric].to_numpy() for m in MODELS]
    assert all((len(v) == 50 for v in arrays))
    pos = np.arange(9)
    bodies = ax.violinplot(arrays, positions=pos, orientation='horizontal', widths=0.55, points=100, bw_method='scott', showextrema=False)['bodies']
    boxes = ax.boxplot(arrays, positions=pos, orientation='horizontal', widths=0.19, patch_artist=True, showfliers=True, flierprops={'marker': '.', 'markersize': 1.3, 'markeredgewidth': 0, 'markerfacecolor': '#999999'}, showcaps=False, manage_ticks=False, medianprops={'color': '#272727', 'linewidth': 0.7}, whiskerprops={'color': '#555555', 'linewidth': 0.45})
    for m, b, q in zip(MODELS, bodies, boxes['boxes']):
        b.set(facecolor=to_rgba(COLORS[m], 0.19), edgecolor=COLORS[m], alpha=None, linewidth=0.65)
        q.set(facecolor=to_rgba(COLORS[m], 0.38), edgecolor=COLORS[m], linewidth=0.5)
    lo = min((v.min() for v in arrays))
    hi = max((v.max() for v in arrays))
    pad = 0.04 * (hi - lo)
    ax.set(yticks=pos, yticklabels=MODELS, ylim=(8.55, -0.55), xlabel=metric, xlim=(np.floor((lo - pad) / 0.05) * 0.05, np.ceil((hi + pad) / 0.05) * 0.05))
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.get_yticklabels()[-1].set(color=COLORS['PRISM'], weight='bold')

# D. Spatial maps
rows = read(DATA / 'selected_spatial_examples.csv')
models = ['Ground truth', 'PRISM'] + MODELS[:-1]
colx = np.arange(10) * 16.25 + 15.5
tile = 15.05
for x, m in zip(colx, models):
    text(x + tile / 2, 49.2, m, ha='center', va='center', fontsize=6.5, color=COLORS['PRISM'] if m == 'PRISM' else 'black')
display_norm = Normalize(0, 1)
for j, case in enumerate(rows.itertuples()):
    y = 51.8 + j * 19.35
    table = read(DATA / f'spatial_{case.group}_{case.slide}_{case.gene}.csv')
    raw = table[models].to_numpy()
    lo, hi = (raw.min(), raw.max())
    assert np.isfinite(raw).all() and hi > lo
    scaled = Normalize(lo, hi)(raw)
    with np.load(DATA / f'{case.slide}.npz') as geo:
        x0, x1, y0, y1 = geo['bounds']
        extent = geo['background_extent']
        spacing = geo['spot_spacing']
        xy = dict(zip(geo['patch_id'].astype(str), geo['pixel_xy']))
    np.testing.assert_allclose(table[['pixel_x', 'pixel_y']], np.array([xy[p] for p in table.patch_id]))
    background = np.asarray(Image.open(DATA / f'{case.slide}.jpg'))
    text(1, y + 6.4, case.gene, style='italic', fontsize=7.3)
    text(1, y + 10.1, 'Section ' + case.slide, fontsize=6.3)
    for i, (m, x) in enumerate(zip(models, colx)):
        ax = axis(f'd{j}_{i}', x, y, tile, tile)
        ax.imshow(background, cmap='gray', vmin=0, vmax=255, origin='upper', extent=extent)
        ax.scatter(table.pixel_x, table.pixel_y, c=scaled[:, i], norm=display_norm, cmap='viridis', s=(0.7 * spacing / (x1 - x0) * tile / 25.4 * 72) ** 2, linewidths=0, rasterized=True)
        ax.set(xlim=(x0, x1), ylim=(y1, y0), aspect='equal')
        ax.set_axis_off()
        if i:
            score = np.corrcoef(raw[:, i], raw[:, 0])[0, 1]
            text(x + tile / 2, y + tile + 1.85, f'PCC = {score:.3f}', ha='center', va='center', fontsize=6.1, weight='bold' if i == 1 else 'normal')
text(95, 45.2, 'Expression', ha='right', va='center', fontsize=6.5)
bar = axis('scale', 99, 44.46, 34, 1.48)
cb = fig.colorbar(plt.cm.ScalarMappable(norm=display_norm, cmap='viridis'), cax=bar, orientation='horizontal')
cb.set_ticks([])
cb.outline.set_linewidth(0.4)
text(98, 45.2, '0', va='center', ha='right', fontsize=6.1)
text(134, 45.2, '1', va='center', fontsize=6.1)

# E. Cell-level correlations
cellmodels = ['PRISM', 'Path2Space', 'GHIST', 'FmH2ST']
cellcolors = ['#CA4A4D', '#9FCB7C', '#C5A0CC', '#7EAAD4']
data = read(DATA / 'a_per_gene_metrics.csv')
wide = data.pivot(index='gene', columns='model', values='pcc')[cellmodels]
ax = axis('e', 12, 143.7, 43.5, 18.1)
pos = np.arange(1, 5)
vp = ax.violinplot(wide.to_numpy(), positions=pos + 0.089, widths=0.57, side='high', showextrema=False, bw_method=0.3, points=256)
bp = ax.boxplot(wide.to_numpy(), positions=pos, widths=0.115, showfliers=False, patch_artist=True, medianprops={'color': '#333333', 'lw': 0.65}, whiskerprops={'lw': 0.45}, capprops={'lw': 0.45})
for k, (color, v, b) in enumerate(zip(cellcolors, vp['bodies'], bp['boxes']), 1):
    v.set(facecolor=to_rgba(color, 0.45), edgecolor=color, alpha=None, linewidth=0.6)
    b.set(facecolor=to_rgba(color, 0.5), edgecolor=color, linewidth=0.55)
    ax.scatter(k + np.random.default_rng(53 + k).uniform(-0.33, -0.1, len(wide)), wide.iloc[:, k - 1], s=1.6, lw=0, color='#51565B', alpha=0.65)
ax.set(xlim=(0.5, 4.5), ylim=(-0.2, 0.79), yticks=np.arange(-0.2, 0.79, 0.2), ylabel='PCC', xticks=pos, xticklabels=cellmodels)
ax.tick_params(axis='x', length=0)
ax.get_xticklabels()[0].set(color=cellcolors[0], weight='bold')
stats = read(DATA / 'a2_PCC_spatial_bootstrap.csv').query('block_mm == 1').set_index('comparator')
for j, m in enumerate(cellmodels[1:]):
    y = 1.04 + j * 0.187
    stat = stats.loc[m]
    assert stat.wins == (wide['PRISM'] > wide[m]).sum() and stat.p_holm < 0.001
    ax.plot([1, 1, 2 + j, 2 + j], [y, y + 0.02, y + 0.02, y], transform=ax.get_xaxis_transform(), clip_on=False, c='#333333', lw=0.42)
    ax.text((3 + j) / 2, y + 0.035, f'PRISM higher in {stat.wins / stat.n_genes:.0%} of genes', transform=ax.get_xaxis_transform(), va='bottom', ha='center', fontsize=6.05)
ax = axis('f', 69.5, 139.1, 38.5, 22.7)

# F. Detection thresholds
auc = read(DATA / 'd_mean_auc.csv')
for m, color in zip(cellmodels, cellcolors):
    v = auc[auc.model == m].sort_values('threshold')
    ax.plot(v.threshold, v.mean_auc, marker='o', ms=2, lw=0.9, color=color, label=m)
ax.set(ylabel='Mean ROC AUC', xlabel='Raw-count threshold', xticks=sorted(auc.threshold.unique()), yticks=[0.72, 0.76, 0.8], ylim=(0.7, 0.82))
ax.legend(ncol=2, loc='center', bbox_to_anchor=(85.5 / W, 1 - 133.6 / H), bbox_transform=fig.transFigure, fontsize=6.05, columnspacing=0.75, handlelength=1.15, handletextpad=0.35, borderpad=0, borderaxespad=0)

# G. Branch ablation
ab = read(DATA / 'ablation.csv', usecols=['label', 'mean', 'sd'])
means = ab['mean'].to_numpy()
sd = ab['sd'].to_numpy()

def plot_ablation(ax):
    colors = ['#C24B4B', '#9EC97A', '#8DB6DB', '#9F94BE', '#6DB5AB', '#9EC97A', '#BA9AC7']
    y = np.arange(len(ab))
    ax.barh(y, means, height=0.55, color=[to_rgba(c, 0.65) for c in colors], edgecolor=colors, lw=0.5)
    ax.errorbar(means, y, xerr=sd, fmt='none', ecolor='#35383A', elinewidth=0.7, capsize=1.9, capthick=0.65)
    ax.set_yticks(y, ab.label.to_list())
    ax.tick_params(axis='y', length=0, pad=2.5)
    ax.get_yticklabels()[0].set(color='#B84043', weight='bold')
    ax.set_ylim(6.65, -0.65)
    ax.set_xlim(0, max(means + sd) * 1.07)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax.set_xlabel('Mean gene PCC')

plot_ablation(axis('g', 139, 136.4, 28.4, 25.4))
panel = plt.figure(figsize=(65 / 25.4, 42 / 25.4))
panel.text(1 / 65, 1 - 2.9 / 42, 'G', fontsize=10, weight='bold', va='center')
panel_ax = panel.add_axes([30 / 65, 9.8 / 42, 28.4 / 65, 25.4 / 42])
plot_ablation(panel_ax)
for ax in (axes['e'], axes['f'], axes['g'], panel_ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='x' if ax in (axes['g'], panel_ax) else 'y', color='#E7E7E7', lw=0.4)
for figure, name in ((fig, 'comparison'), (panel, 'ablation')):
    figure.savefig(dest / f'{name}.pdf', dpi=600)
    figure.savefig(dest / f'{name}.png', dpi=600)
    figure.savefig(dest / f'{name}.svg', dpi=600)
    plt.close(figure)
