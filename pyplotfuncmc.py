#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Oct 29 11:33:08 2021

@author: jac
"""

from numpy import zeros, quantile, append, array, isnan, histogram, arange, ceil, floor, meshgrid, linspace
#from scipy.interpolate import interp1d
from matplotlib import colormaps
from matplotlib.pylab import plot, hist, subplots
from matplotlib.colors import to_rgba
from plotstyle import (CMAP, VIOLET, YELLOW, PREDICTIVE_BLUE, BAND_EDGE_ALPHA,
                       role_color, predictive_line, style_yellow_line)


def _fill_quantile_gradient(ax, x, solns, outer_q, color=None, drop_nan=False, min_samples=0):
    """Render central intervals with opaque viridis or an explicit color gradient.

    Extra quantiles only control the shading; public helpers return their
    original quantiles. Viridis runs from violet at the median to yellow at the
    outer interval, below observations. Explicit colors retain compensated
    opacity. Retain each helper's existing missing-sample policy.
    """
    max_coverage = 1 - 2 * outer_q
    if max_coverage <= 0:
        return
    coverage = linspace(max_coverage, 0, 161)[:-1]
    probs = append((1 - coverage) / 2, (1 + coverage) / 2)
    bounds = zeros((probs.size, x.size))
    for j in range(x.size):
        values = solns[:, j]
        if drop_nan:
            values = values[~isnan(values)]
        bounds[:, j] = (quantile(values, probs) if values.size > min_samples
                        else float('nan'))
    cmap = colormaps[CMAP] if color is None else None
    if color is not None:
        r, g, b, alpha = to_rgba(color)
    accumulated = 0.0
    for i, central in enumerate(coverage):
        if cmap is not None:
            facecolor = cmap(central / max_coverage)
            layer_alpha = 1.0
        else:
            target = alpha * (1 - (1 - BAND_EDGE_ALPHA) * central / max_coverage)
            layer_alpha = (target - accumulated) / (1 - accumulated)
            facecolor = (r, g, b)
            accumulated = target
        ax.fill_between(x, bounds[i], bounds[len(coverage) + i],
                        facecolor=facecolor, alpha=layer_alpha,
                        edgecolor='none', linewidth=0, antialiased=False,
                        zorder=0.5 if cmap is not None else 2)


def PlotFuncAtMC( f, x, sample, ax=None, color=None, histtype='bar'):
    """Plot a histogram of $f_\theta(x)$
        for every $\theta$ in MC sample.
    """
    if ax == None:
        fig, ax = subplots()

    T = sample.shape[0] # sample size
    solns = zeros(T)
    for i in range(T):
        solns[i] = f( x, pars=sample[i,:])
    ax.hist( solns, color=role_color(ax, 'prediction', color),histtype=histtype )
    return ax, solns


def PlotFuncEvolveMC( f, x, sample, q=[0.025,0.25], ax=None, fill=True, color=None, med_col=None):
    """Plot evolution of quantiles q of $f_\theta(x)$, x a 1D array of values.
        for every $\theta$ in MC sample.
        q: quantiles below 0.5, these will be repeated with 1-q to make quantiles ranges.
        fill: If True, shade central intervals up to the outermost q pair with
            viridis; explicit color selects a single-color opacity gradient.
            Otherwise draw each requested quantile.
        med_col: median color (violet by default). Returned quantiles are unchanged.
    """

    if ax == None:
        fig, ax = subplots()

    line_color = PREDICTIVE_BLUE if color is None else color
    med_col = VIOLET if med_col is None else med_col
    q = array(q)
    q = append(append( q, [0.5]), 1-q)
    ### First, evaluate the function
    T = sample.shape[0] # sample size
    m = x.size #Number of points in x
    solns = zeros((T,x.size))
    for i in range(T):
        solns[i,:] = f( x, pars=sample[i,:])
        #print( solns[i,:])
    n = q.size
    quan = zeros((n,m))
    ### Calculate the quantiles
    for j in range(m):
        quan[:,j] = quantile( solns[:,j], q)
    ###Plot the quiantiles:
    k = n//2
    if fill:
        if k:
            _fill_quantile_gradient(ax, x, solns, min(q), color)
    else:
        for i in range(n):
            style_yellow_line(ax.plot(x, quan[i,:], '--', color=line_color, linewidth=0.5)[0])
    ###Plot the median
    predictive_line(ax.plot(x, quan[k,:], color=med_col, zorder=3)[0], median=True)

    return ax, quan


def PlotSolnsMC( x, solns, q=[0.025,0.25], ax=None, fill=True, color=None, med_col=None, label="",
                 show_mean=False, mean_col=None):
    """Plot evolution of quantiles q of $f_\theta(x)$
        for every $\theta$ in MC sample.
       solns: is a $T \times m$ array, with the $T$ simulations
         $f_{\theta^{(t)}}(x); T=0,1,\ldots,m-1$.
       q: quantiles below 0.5, these will be repeated with 1-q to make quantiles ranges.
       fill: If True, shade central intervals up to the outermost q pair with
           viridis; explicit color selects a single-color opacity gradient.
           Otherwise draw each requested quantile.
       med_col: median color (violet by default). Returned quantiles are unchanged.
       show_mean: also draw the posterior mean of the predictions, in yellow
           unless mean_col is supplied. Use the same valid draws as the median.
    """

    if ax == None:
        fig, ax = subplots()

    line_color = PREDICTIVE_BLUE if color is None else color
    med_col = VIOLET if med_col is None else med_col
    q = array(q)
    q = append(append( q, [0.5]), 1-q)
    n = q.size

    m = x.size #Number of points in x
    T, m1 = solns.shape #sample size and number of points in x
    if not(m == m1):
        print("Size of x (%d) not equal to the number of columns (%d) in solns" %\
              (m,m1))
        return

    quan = zeros((n,m))
    prediction_mean = zeros(m) if show_mean else None
    ### Calculate the quantiles
    for j in range(m):
        tmp = solns[:,j]
        tmp = tmp[~isnan(tmp)]
        if tmp.size > 100:
            quan[:,j] = quantile( tmp, q)
        else:
            quan[:,j] = [None]*n
        if show_mean:
            prediction_mean[j] = tmp.mean() if tmp.size > 100 else float('nan')
    ###Plot the quiantiles:
    k = n//2
    if fill:
        if k:
            _fill_quantile_gradient(ax, x, solns, min(q), color,
                                    drop_nan=True, min_samples=100)
    else:
        for i in range(n):
            style_yellow_line(ax.plot(x, quan[i,:], '--', color=line_color, linewidth=0.5)[0])
    if show_mean:
        predictive_line(ax.plot(x, prediction_mean,
                                color=YELLOW if mean_col is None else mean_col,
                                label="Posterior mean", zorder=3)[0])
    ###Plot the median
    predictive_line(ax.plot(x, quan[k,:], color=med_col, label=label, zorder=3)[0], median=True)

    return ax, quan



def PlotSolnsMC2( x, solns, n_y_grid, ax=None, cmap=CMAP):
    """Plot evolution of vertical histograms of $f_\theta(x)$
        for every $\theta$ in MC sample.
       solns: is a $T \times m$ array, with the $T$ simulations
       $f_{\theta^{(t)}}(x); T=0,1,\ldots,m-1$, where $x$ is a
       size $m$ array.
       n_y_grid: grid size to used by the histograms in the y-axis
       ax: Axes to plot, if None, create one.
       cmap: color map to use (default: viridis).

       Returns: ax and the hs $n \times m$ array with the histograms
    """

    if ax == None:
        fig, ax = subplots()

    m = x.size #Number of points in x
    T, m1 = solns.shape #sample size and number of points in x
    if not(m == m1):
        print("Size of x (%d) not equal to the number of columns (%d) in solns" %\
              (m,m1))
        return

    ### Calculating the grid
    mn = float('inf')
    mx = -float('inf')
    for j in range(m):
        tmp = solns[:,j]
        tmp = tmp[~isnan(tmp)]
        if tmp.size == 0:
            continue
        else:
            mn = min( mn, tmp.min())
            mx = max( mx, tmp.max())
    #y_grid = arange( mn, floor(mx), step=y_by)
    y_grid = linspace(mn, mx, num=n_y_grid)
    print("y_grid: ", mn, floor(mx), y_grid.shape)
    n = y_grid.size-1 #y_grid are the bins break pounts ... would it better as the mid points
    hs = zeros((n,m))

    ### Calculate the histogramshttps://zoom.us/download
    for j in range(m):
        tmp = solns[:,j]
        tmp = tmp[~isnan(tmp)]
        if tmp.size == 0:
            hs[:,j] = zeros(n)
        else:
            hs[:,j] = histogram( tmp, bins=y_grid, density=True)[0]


    ###Plot the histograms: extent=(left, right, bottom, top)#extent=( x[0], x[-1], y_grid[0], y_grid[-1]),\
    #ax.matshow(1-hs,cmap='gray') #extent=( x[0], x[-1], y_grid[0], y_grid[-1]),
    ax.imshow( 1-hs,extent=( x[0], x[-1], y_grid[0], y_grid[-1]),\
      cmap=cmap, aspect='auto', origin='lower', interpolation='nearest')

    #ax.set_xticks(x)
    #ax.set_yticks(y_grid[:-1]+y_by)

    return y_grid, hs, ax
