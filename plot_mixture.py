"""Plot the pre-change and post-change mixture densities (Fig. 2).

Example: python plot_mixture.py --no-components --output results/reproduced/mixture_density.png
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_mixture(a_pre, a_post, output, show_components=True):
    """Compare mixtures before and after the change on shared axes."""
    for a in (a_pre, a_post):
        if not np.isfinite(a) or not 0 <= a < 1:
            raise ValueError('a must be finite and satisfy 0 <= a < 1')
    sigmas = [np.sqrt(1 - a * a) for a in (a_pre, a_post)]
    limit = max(a + 4 * sigma for a, sigma in zip((a_pre, a_post), sigmas))
    # Resolve both narrow peaks even when a is close to one.
    grids = [np.linspace(-limit, limit, 2000)]
    for a, sigma in zip((a_pre, a_post), sigmas):
        for mean in (-a, a):
            grids.append(np.linspace(mean - 4 * sigma, mean + 4 * sigma, 1000))
    x = np.unique(np.concatenate(grids))

    fig, ax = plt.subplots(figsize=(9, 5))
    try:
        for a, sigma, regime, color, style in zip(
            (a_pre, a_post), sigmas, ('Before', 'After'),
            ('tab:blue', 'tab:orange'), ('--', ':'),
        ):
            left = 0.5 * np.exp(-0.5 * ((x + a) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
            right = 0.5 * np.exp(-0.5 * ((x - a) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
            density = left + right
            ax.fill_between(x, 0, density, color=color, alpha=0.25, zorder=2)
            ax.plot(x, density, color=color, linewidth=2.5,
                    label=f'{regime} change ($a={a:g}$)', zorder=3)
            if show_components:
                ax.plot(x, left, color='tab:green', linestyle=style,
                        label=f'{regime}: weighted component −a')
                ax.plot(x, right, color='tab:purple', linestyle=style,
                        label=f'{regime}: weighted component +a')
        ax.set_ylim(bottom=0)
        ax.set_axisbelow(True)
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=300)
    finally:
        plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--a-pre', type=float, default=0.5, help='Before change: 0 <= a < 1')
    parser.add_argument('--a-post', type=float, default=0.9, help='After change: 0 <= a < 1')
    parser.add_argument('--output', type=Path, default=Path('mixture_density.png'))
    parser.add_argument('--no-components', action='store_true', help='Show only the two mixture densities')
    args = parser.parse_args()
    for name, a in (('--a-pre', args.a_pre), ('--a-post', args.a_post)):
        if not np.isfinite(a) or not 0 <= a < 1:
            parser.error(f'{name} must be finite and satisfy 0 <= a < 1')
    print(f'Plot saved to: {plot_mixture(args.a_pre, args.a_post, args.output, not args.no_components)}')


if __name__ == '__main__':
    main()
