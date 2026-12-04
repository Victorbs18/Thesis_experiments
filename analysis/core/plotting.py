"""Shared figure style: one palette (categorical slots in fixed order) and recessive axes."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402  (re-exported for the scripts)

INK, BLUE, ORANGE, AQUA = '#262626', '#257de0', '#f47230', '#00b894'   # true / ours / AGL / noise-free
GREEN, RED, GRID, MUTED = '#2e7d32', '#c62828', '#e6e6e6', '#4d4d4d'


def style(ax, xlabel=None, ylabel=None, title=None):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#b3b3b3')
    ax.tick_params(colors='#666666', labelsize=9)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10, color=MUTED)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10, color=MUTED)
    if title:
        ax.set_title(title, loc='left', fontsize=11, color=INK)


def save(fig, path, title=None):
    if title:
        fig.suptitle(title, fontsize=13, x=0.01, ha='left', color=INK)
    import os
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fig.savefig(path, dpi=130, facecolor='white', bbox_inches='tight')
    plt.close(fig)
    print(f'saved {path}')
