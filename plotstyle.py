"""Shared PhotoBayes colors, assigned by visual role within each panel."""

from matplotlib import colormaps, patheffects, rcParams
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_hex, to_rgba

GREEN = '#7AD151'
VIOLET = '#440154'
YELLOW = '#FDE725'
ORANGE = '#E66101'
OUTLINE = '#303030'
PALETTE = (GREEN, VIOLET, YELLOW)
CMAP = 'viridis'
# Explicit single-color band overrides; default interval shading uses CMAP.
PREDICTIVE_BLUE = '#004CFF'
BAND_EDGE_ALPHA = 0.16
LINE_WIDTH = 0.55
OUTLINE_WIDTH = 0.855
DASH_BORDER_WIDTH = 0.1
MEDIAN_LINE_WIDTH = 0.4
PREDICTION_MAP_LINE_WIDTH = 0.75
MARGINAL_MAP_LINE_WIDTH = 0.75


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


def outline_dashed_line(artist):
    """Preserve the stroke and dash pattern, adding a 0.1 pt border per side."""
    artist.set_path_effects([
        patheffects.Stroke(linewidth=artist.get_linewidth() + 2 * DASH_BORDER_WIDTH,
                           foreground=OUTLINE),
        patheffects.Normal()])
    return artist


def outline_line(artist, solid=False, scale=1.0):
    """Apply shared widths; dashed strokes keep a fixed border on each side."""
    artist.set_linewidth(LINE_WIDTH * scale)
    if solid:
        artist.set_linestyle('-')
    if getattr(artist, 'is_dashed', lambda: False)():
        return outline_dashed_line(artist)
    artist.set_path_effects([
        patheffects.Stroke(linewidth=OUTLINE_WIDTH * scale, foreground=OUTLINE),
        patheffects.Normal()])
    return artist


def style_yellow_line(artist):
    """Outline dashed strokes in any color, and solid yellow strokes."""
    if artist.is_dashed():
        return outline_dashed_line(artist)
    if to_hex(artist.get_color()).upper() == YELLOW:
        outline_line(artist)
    return artist


def observation_style(color=None):
    """Defaults for measured assimilation and fluorescence, including simulations."""
    return dict(marker='o', s=9, color=GREEN if color is None else color,
                edgecolors=OUTLINE, linewidths=0.15, alpha=1)


def predictive_line(artist, median=False, phase=None, linewidth=None):
    """Style prediction medians or 3.5/4.5 pt dashed summary strokes.

    Prediction medians are thin, solid and have no outline. Other summaries
    use shared line widths and 0/4.5/9 pt offsets for coincident paths.
    Dash lengths and offsets remain physical points.
    linewidth overrides the main dashed stroke width. Every dashed stroke has
    a dark 0.1 pt border on each side, regardless of its main width.
    """
    if median:
        artist.set_linewidth(MEDIAN_LINE_WIDTH)
        artist.set_linestyle('-')
        artist.set_path_effects([])
        return artist
    artist.set_linewidth(LINE_WIDTH if linewidth is None else linewidth)
    dash_scale = artist.get_linewidth() if rcParams['lines.scale_dashes'] else 1
    if phase is None:
        phase = 0
    artist.set_linestyle((phase / dash_scale, (3.5 / dash_scale, 4.5 / dash_scale)))
    artist.set_dash_capstyle('butt')
    return outline_dashed_line(artist)


def prediction_legend(axes, handles):
    """Shared prediction key below the panels, beside the compact interval scale.

    Reuse a labeled observation artist when present so marker size, color and
    outline match the data. The supplied line artists preserve caller overrides.
    """
    axes = list(axes)
    observations = [handle for ax in axes
                    for handle, label in zip(*ax.get_legend_handles_labels())
                    if label == 'Observations']
    handles = observations[:1] + list(handles)
    figure = axes[0].figure
    figure.tight_layout(rect=(0, 0.16, 1, 1))
    return figure.legend(handles=handles, loc='center',
                         bbox_to_anchor=(0.27, 0.075), ncols=2,
                         fontsize=12, handlelength=2.8, columnspacing=1.2,
                         frameon=False)


def prediction_scale(axes, color=None, coverage=0.95, compact=False):
    """One shared scale for central predictive intervals (not density).

    Add after laying out the parent axes. Viridis matches the default bands;
    an explicit color selects the matching single-color opacity scale.
    coverage is the probability between the lower and upper quantiles.
    compact: place a short scale beside prediction_legend in the figure footer.
    """
    axes = list(axes)
    if color is None:
        cmap = colormaps[CMAP]
    else:
        r, g, b, alpha = to_rgba(color)
        cmap = LinearSegmentedColormap.from_list('photobayes_intervals',
            [(r, g, b, alpha), (r, g, b, alpha * BAND_EDGE_ALPHA)], N=256)
    mappable = ScalarMappable(norm=Normalize(0, coverage * 100), cmap=cmap)
    if compact:
        figure = axes[0].figure
        cax = figure.add_axes((0.64, 0.10, 0.29, 0.018))
        scale = figure.colorbar(mappable, cax=cax, orientation='horizontal')
        scale.ax.tick_params(labelsize=10, length=3, pad=2)
    else:
        scale = axes[0].figure.colorbar(
            mappable, ax=axes, orientation='horizontal',
            fraction=0.055, pad=0.25, aspect=40)
    ticks = sorted(set([0, *[v for v in (20, 50) if v < coverage * 100], coverage * 100]))
    labels = ['Median' if v == 0 else 'P%g-P%g' % ((100-v)/2, (100+v)/2)
              for v in ticks]
    scale.set_ticks(ticks, labels=labels)
    if compact:
        scale.set_label('Central predictive interval (quantiles)', fontsize=11, labelpad=2)
    else:
        scale.set_label('Central predictive interval (quantiles)')
    return scale


def reference_line(ax, value, color=YELLOW):
    """Full-height posterior reference using the prediction MAP dash style."""
    return predictive_line(ax.axvline(value, color=color, zorder=4))
