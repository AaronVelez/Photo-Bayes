"""Shared PhotoBayes colors, assigned by visual role within each panel."""

from matplotlib import colormaps, patheffects, rcParams
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_hex, to_rgba

GREEN = '#7AD151'
VIOLET = '#440154'
YELLOW = '#FDE725'
OUTLINE = '#303030'
PALETTE = (GREEN, VIOLET, YELLOW)
CMAP = 'viridis'
# Approved predictive-band palette D; density maps still use viridis.
PREDICTIVE_BLUE = '#004CFF'
BAND_EDGE_ALPHA = 0.12


def role_color(ax, role, override=None):
    """Reuse a role's color across artists, respecting explicit overrides.

    Additional experimental groups beyond three use other viridis shades.
    Only PhotoBayes roles are registered; text and neutral borders are excluded.
    """
    if not hasattr(ax, '_photobayes_colors'):
        ax._photobayes_colors = {}
    colors = ax._photobayes_colors
    if role not in colors:
        index = len(colors)
        colors[role] = (PALETTE[index] if index < len(PALETTE)
                        else to_hex(colormaps[CMAP]((0.45 + (index - 3) * 0.15) % 1)))
    return colors[role] if override is None else override


def outline_line(artist, solid=False):
    """Draw a 1.5 pt colored stroke inside a subtle 1.9 pt dark outline."""
    artist.set_linewidth(1.5)
    if solid:
        artist.set_linestyle('-')
    artist.set_path_effects([
        patheffects.Stroke(linewidth=1.9, foreground=OUTLINE),
        patheffects.Normal()])
    return artist


def style_yellow_line(artist):
    """Outline yellow strokes while retaining their continuous/dashed pattern."""
    if to_hex(artist.get_color()).upper() == YELLOW:
        outline_line(artist)
    return artist


def observation_style(color=None):
    """Defaults for measured assimilation and fluorescence, including simulations."""
    return dict(marker='o', s=10, color=GREEN if color is None else color,
                edgecolors=OUTLINE, linewidths=0.2, alpha=1)


def predictive_line(artist, median=False):
    """Outlined 6/6 pt dashes, offset by 6 pt for the predictive median."""
    outline_line(artist)
    scale = artist.get_linewidth() if rcParams['lines.scale_dashes'] else 1
    artist.set_linestyle(((6 if median else 0) / scale, (6 / scale, 6 / scale)))
    artist.set_dash_capstyle('butt')
    return artist


def prediction_scale(axes, color=None, coverage=0.8):
    """One shared scale for central predictive intervals (not density).

    Add after laying out the parent axes. The color/opacity matches the bands;
    coverage is the probability between the lower and upper quantiles.
    """
    axes = list(axes)
    color = PREDICTIVE_BLUE if color is None else color
    r, g, b, alpha = to_rgba(color)
    cmap = LinearSegmentedColormap.from_list('photobayes_intervals',
        [(r, g, b, alpha), (r, g, b, alpha * BAND_EDGE_ALPHA)], N=256)
    scale = axes[0].figure.colorbar(
        ScalarMappable(norm=Normalize(0, coverage * 100), cmap=cmap), ax=axes,
        orientation='horizontal', fraction=0.055, pad=0.25, aspect=40)
    ticks = sorted(set([0, *[v for v in (20, 50) if v < coverage * 100], coverage * 100]))
    labels = ['Median' if v == 0 else 'P%g-P%g' % ((100-v)/2, (100+v)/2)
              for v in ticks]
    scale.set_ticks(ticks, labels=labels)
    scale.set_label('Central predictive interval (quantiles)')
    return scale


def reference_line(ax, value, color=YELLOW):
    """Full-height posterior reference with physical 12.5/7.5 point dashes."""
    width = 1.5
    scale = width if rcParams['lines.scale_dashes'] else 1
    return outline_line(ax.axvline(
        value, color=color, linewidth=width,
        linestyle=(0, (12.5 / scale, 7.5 / scale)), zorder=4))
