#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Three-limitation FvCB models identified by the models.tex registry."""
from pathlib import Path
import numpy as np
from numpy import argmin, ones, linspace, zeros, exp
from scipy.constants import R  # J mol^-1 K^-1
from matplotlib.pylab import subplots, close, rcParams
from plotstyle import (GREEN, VIOLET, YELLOW, ORANGE, role_color,
                       outline_line, predictive_line, prediction_legend, prediction_scale,
                       PREDICTION_MAP_LINE_WIDTH)
from pyplotfuncmc import PlotSolnsMC
from PhotoBayes import PhotoBayesModel, PhotoBayes

K_C = 273.15
rcParams['font.size'] = 14.0


def _variable(name, support, reference, units, description):
    return dict(name=name, supp=list(support), ref_val=reference,
                units=units, info=description)


def _contribute(kwargs, *, factors=None, variables=None, parameters=(), estimable=()):
    """Accumulate fresh per-construction state before the root validates par."""
    kwargs['_factors'] = {**(factors or {}), **kwargs.get('_factors', {})}
    kwargs.setdefault('_variables', {}).update(variables or {})
    kwargs['_parameters'] = tuple(kwargs.get('_parameters', ())) + tuple(parameters)
    kwargs['_estimable'] = tuple(kwargs.get('_estimable', ())) + tuple(estimable)
    return kwargs


def _nonnegative(value, name, *, positive=False):
    value = np.asarray(value, dtype=float)
    invalid = value <= 0 if positive else value < 0
    if not np.isfinite(value).all() or np.any(invalid):
        qualifier = 'positive' if positive else 'nonnegative'
        raise ValueError(f'{name} must be finite and {qualifier}.')
    return value


def _condition_array(value, name):
    """Convert real numeric conditions, rejecting nonfinite or negative values."""
    try:
        values = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} must contain real numeric values.') from exc
    if values.dtype.kind not in 'iuf':
        raise ValueError(f'{name} must contain real numeric values.')
    values = values.astype(float, copy=True)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f'{name} must contain finite, nonnegative values.')
    return values


def _resolve_prediction_condition(condition, grid, name):
    """Resolve a scalar, a grid callable (once), or an aligned 1D array."""
    value = condition(grid) if callable(condition) else condition
    values = _condition_array(value, name)
    if values.ndim == 0:
        return np.full(grid.size, values.item())
    if values.ndim != 1 or values.shape != grid.shape:
        raise ValueError(f'{name} must be scalar or a one-dimensional vector '
                         f'of length {grid.size}, aligned with its panel grid.')
    return values


def _linear_condition(independent, condition, curve):
    """Return a NumPy linear interpolator and its observed lower/upper bounds.

    Copy and sort paired 1D observations. Collapse exact duplicate pairs, but
    reject conflicting conditions at the same independent value. At least two
    distinct independent values are required; queries cannot extrapolate.
    """
    x = _condition_array(independent, f'{curve}: independent values')
    y = _condition_array(condition, f'{curve}: conditions')
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape:
        raise ValueError(f'{curve}: observations must be paired one-dimensional '
                         'vectors of equal length.')
    order = np.argsort(x, kind='stable')
    x, y = x[order], y[order]
    repeated = x[1:] == x[:-1]
    if np.any(repeated & (y[1:] != y[:-1])):
        raise ValueError(f'{curve}: repeated independent values have different conditions.')
    keep = np.r_[True, ~repeated] if x.size else np.empty(0, dtype=bool)
    x, y = x[keep], y[keep]
    if x.size < 2:
        raise ValueError(f'{curve}: select at least two distinct independent values.')

    def interpolate(grid):
        grid = _condition_array(grid, f'{curve}: interpolation query')
        if grid.ndim > 1:
            raise ValueError(f'{curve}: interpolation query must be scalar or one-dimensional.')
        if np.any(grid < x[0]) or np.any(grid > x[-1]):
            raise ValueError(f'{curve}: interpolation cannot extrapolate beyond observed bounds.')
        return np.interp(grid, x, y)

    return interpolate, float(x[0]), float(x[-1])


class GasExchange(PhotoBayesModel):
    """Assimilation-only inference, regardless of fluorescence columns in data."""
    uses_fluorescence = False

    def __init__(self, **kwargs):
        super().__init__(**_contribute(kwargs, factors={'InstrumentFamily': 'GasExchange'}))


class FvCB3(GasExchange):
    """Common evaluation, Rubisco limitation, minimum selection and plotting.

    Descendants supply kinetics, Cc, electron transport, Aj and Ap. In particular,
    this ancestor does not prescribe a photorespiratory export formulation.
    """
    def __init__(self, **kwargs):
        rate = r'$\mu$mol m$^{-2}$ s$^{-1}$'
        variables = {
            'A': _variable('$A$', (0, 1000), 200, rate, 'Net CO2 assimilation rate'),
            'Phi2': _variable(r'$J/I$ (diagnostic)', (0, 1), .5, '',
                             'J/I diagnostic; not calibrated PSII fluorescence'),
            'I': _variable(r'$I_{inc}$', (0, 2000), 1000, rate, 'Incident photon flux density'),
            'O': _variable('$O$', (0, 300), 209.5, r'mmol O$_2$ mol$^{-1}$ air', 'Oxygen mole fraction'),
            'T': _variable('$T$', (5, 45), 25, 'C', 'Leaf temperature'),
            'Vmax': _variable(r'$V_{cmax}$', (50., 150), 100, rate, 'Maximum carboxylation capacity'),
            'Rd': _variable(r'$R_d$', (0., 10), 1.5, rate, 'Mitochondrial respiratory CO2 release'),
        }
        super().__init__(**_contribute(kwargs, factors={'ModelFamily': 'FvCB3'},
                                      variables=variables, parameters=('Vmax', 'Rd'),
                                      estimable=('Vmax', 'Rd')))
        self.Olo, self.Ohi = 16.42, 172.49

    @staticmethod
    def _divide(numerator, denominator, name):
        if np.any(np.asarray(denominator) == 0):
            raise ValueError(f'{name} is singular: denominator is zero.')
        if not np.isfinite(denominator).all():
            raise ValueError(f'{name} denominator is nonfinite.')
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            value = numerator / denominator
        if not np.isfinite(value).all():
            raise ValueError(f'{name} produced nonfinite values.')
        return value

    def Ac(self, C, O, Gs, Kc, Ko, Vmax, Rd):
        return self._divide(Vmax*(C-Gs), C+Kc*(1+O/Ko), 'Ac') - Rd

    @staticmethod
    def _minimum(Ac, Aj, Ap):
        return np.minimum(np.minimum(Ac, Aj), Ap)

    def A(self, C, I, O, Gs, Kc, Ko, J, Vmax, Tp, Rd):
        """Evaluate the three limitations at the supplied biochemical CO2 concentration."""
        Ac = self.Ac(C, O, Gs, Kc, Ko, Vmax, Rd)
        Aj = self.Aj(C, O, Gs, J, Rd)
        Ap = np.broadcast_to(self.Ap(Tp, Rd, Cc=C, Gs=Gs), np.shape(Ac))
        return self._minimum(Ac, Aj, Ap)

    @staticmethod
    def _inputs(C, I, O, T):
        C, I, O = (_nonnegative(v, name) for v, name in ((C, 'C'), (I, 'I'), (O, 'O')))
        if C.ndim != 1 or I.shape != C.shape or O.shape != C.shape:
            raise ValueError('C, I and O must be one-dimensional vectors of equal length.')
        T = np.asarray(T, dtype=float)
        if T.ndim != 0 and T.shape != C.shape:
            raise ValueError('T must be scalar or a vector with the same length as C.')
        if not np.isfinite(T).all() or np.any(T <= -K_C):
            raise ValueError('T must be finite and above absolute zero (-273.15 C).')
        return C, I, O, T

    def Components(self, C, I, O, T, x):
        """Single source of evaluated components for Eval and PlotComponents."""
        C, I, O, T = self._inputs(C, I, O, T)
        self.TranslatePars(x)
        for name in ('Vmax', 'Rd', 'Tp'):
            if np.ndim(getattr(self, name)) != 0:
                raise ValueError(f'{name} must be scalar.')
            _nonnegative(getattr(self, name), name)
        Kc, Ko, Gs = self.Kinetics(T, O)
        J = self.J(I)
        Cc = self.Cc(C, O=O, Gs=Gs, Kc=Kc, Ko=Ko, J=J)
        Ac = self.Ac(Cc, O, Gs, Kc, Ko, self.Vmax, self.Rd)
        Aj = self.Aj(Cc, O, Gs, J, self.Rd)
        Ap = np.broadcast_to(self.Ap(self.Tp, self.Rd, Cc=Cc, Gs=Gs), C.shape).copy()
        A = self._minimum(Ac, Aj, Ap)
        if not np.isfinite(A).all():
            raise ValueError('Assimilation produced nonfinite values.')
        return dict(Ac=Ac, Aj=Aj, Ap=Ap, A=A, J=J, Cc=Cc,
                    Kc=Kc, Ko=Ko, Gs=Gs, Phi2=self.Phi2(Cc, I, O, J))

    def Phi2(self, C, I, O, J):
        """J/I diagnostic, zero at darkness; no fluorescence calibration."""
        return np.divide(J, I, out=np.zeros_like(J, dtype=float), where=I != 0)

    def Eval(self, C, I, O, T, x):
        values = self.Components(C, I, O, T, x)
        return values['A'], values['Phi2']

    def PlotComponents(self, est, T=25, Imax=2100, Cmin=0, Cmax=1300,
                       LC_C=285, CC_I=1090, O=210, color=None, n=100, ax=None):
        """Plot exactly the components used by Eval, including T, O and x."""
        if ax is None:
            _, ax = subplots(ncols=2, figsize=(12, 5))
        carbon, light = linspace(Cmin, Cmax, n), linspace(0, Imax, n)
        for axis, grid, C, I, variable in (
                (ax[0], carbon, carbon, CC_I*ones(n), 'C'),
                (ax[1], light, LC_C*ones(n), light, 'I')):
            values = self.Components(C, I, O*ones(n), T, est)
            for key, style, default in (('Aj', '--', VIOLET), ('Ap', ':', YELLOW), ('Ac', '-', GREEN)):
                outline_line(axis.plot(grid, values[key], style, label=key,
                                       color=default if color is None else color)[0])
            axis.set_xlabel(self.var_info[variable]['name'] + ' (' + self.var_info[variable]['units'] + ')')
            axis.set_ylabel(self.var_info['A']['name'] + ' (' + self.var_info['A']['units'] + ')')
            axis.legend(loc='lower right')
        return ax

    def PlotResult( self, est, sample=None,
                   T=25, Imax=2100, Cmin=0, Cmax=1300, LC_C=285, CC_I=1090, O=210, 
                   color=None, med_col=None, q_color=None, n=100, ax=None,
                   show_scale=True, mean_col=None, estimate_label="Estimate", *, Imin=0):
        """Plot a carbon curve in ax[0] and a light curve in ax[1] at est.
           Each panel has exactly n points (default 100): linspace(Cmin, Cmax, n)
           and linspace(Imin, Imax, n). Imin is keyword-only.
           CC_I supplies I along the carbon grid; LC_C supplies Ci along the
           light grid. Each accepts a scalar, a callable of that full grid,
           or a 1D array of length n aligned with that grid. Callables run once
           and may return a scalar or a matching 1D vector. Resolved conditions
           must be real numeric, finite and nonnegative. Both are prepared
           before Eval and reused for est and every posterior sample.
           With sample, show viridis central 95% quantile bands and a thin,
           solid violet median without an outline or legend entry. The orange
           dashed curve is the model at est, drawn in front of the median;
           callers providing a MAP can use
           estimate_label="MAP". The shared legend below the panels includes
           the estimate and labeled observations; no mean curve is drawn.
           Panel boxes show the condition value when constant, or 'variable'.
           Assimilation is evaluated for each draw before computing quantiles;
           only the Ci/I conditions are interpolated by callable inputs.
           show_scale: add a compact shared quantile scale beside the legend.
           Explicit color (estimate) and med_col override defaults.
           q_color selects a single-color band; None uses viridis.
           mean_col is retained for call compatibility; no mean curve is drawn.
        """
        C = linspace(Cmin, Cmax, num=n)
        I = linspace(Imin, Imax, num=n)
        carbon_I = _resolve_prediction_condition(CC_I, C, 'CC_I')
        light_C = _resolve_prediction_condition(LC_C, I, 'LC_C')
        
        if ax is None:
            fig, ax = subplots( ncols=2, nrows=1, figsize=(12,5))

        color = ORANGE if color is None else color
        med_col = VIOLET if med_col is None else med_col
        
        self.TranslatePars(est)
        
        if sample is not None:
            ssize=sample.shape[0]
            solns=zeros(( ssize, n))
        
        Ones = ones(n)
      
        ### plot carbon curve
        E = self.Eval( C=C, I=carbon_I, O=O*Ones, T=T,
                        x=est)[0]
        value = f'{carbon_I[0]:.1f}' if np.all(carbon_I == carbon_I[0]) else 'variable'
        condition = self.var_info['I']['name'] + '= ' + value + ' (' + self.var_info['I']['units'] + ')'
        estimate_line = predictive_line(ax[0].plot(C, E, color=color,
                 zorder=4, label=estimate_label)[0], phase=9,
                 linewidth=PREDICTION_MAP_LINE_WIDTH)
        if sample is not None:
            for i in range(ssize):
                solns[i,:] = self.Eval( C=C, I=carbon_I, O=O*Ones, T=T, x=sample[i,:])[0]
            PlotSolnsMC(C, solns, ax=ax[0], color=q_color, med_col=med_col,
                        label="_nolegend_", show_mean=False)
        ax[0].set_xlabel(self.var_info['C']['name'] + " (" + self.var_info['C']['units'] + ")")
        ax[0].set_ylabel(self.var_info['A']['name'] + " (" + self.var_info['A']['units'] + ")")
        handles = [estimate_line]
        ax[0].legend(handles=[], title=condition, loc='lower right')
        
        ### plot light curve
        E = self.Eval( C=light_C, I=I, O=O*Ones, T=T,
                        x=est)[0]
        value = f'{light_C[0]:.1f}' if np.all(light_C == light_C[0]) else 'variable'
        condition = self.var_info['C']['name'] + '= ' + value + ' (' + self.var_info['C']['units'] + ')'
        estimate_line = predictive_line(ax[1].plot(I, E, color=color,
                 zorder=4, label=estimate_label)[0], phase=9,
                 linewidth=PREDICTION_MAP_LINE_WIDTH)
        if sample is not None:
            for i in range(ssize):
                solns[i,:] = self.Eval( C=light_C, I=I, O=O*Ones, T=T, x=sample[i,:])[0]
            PlotSolnsMC(I, solns, ax=ax[1], color=q_color, med_col=med_col,
                        label="_nolegend_", show_mean=False)
        ax[1].set_xlabel(self.var_info['I']['name'] + " (" + self.var_info['I']['units'] + ")")
        ax[1].set_ylabel(self.var_info['A']['name'] + " (" + self.var_info['A']['units'] + ")")
        ax[1].legend(handles=[], title=condition, loc='lower right')

        prediction_legend(ax, handles)
        if sample is not None and show_scale:
            prediction_scale(ax, color=q_color, compact=True)

        return ax


class CcEqualsCi(FvCB3):
    def __init__(self, **kwargs):
        super().__init__(**_contribute(kwargs, factors={'CcMode': 'CcEqualsCi'}, variables={
            'C': _variable(r'$C_i$', (0, 1000), 200, r'$\mu$mol CO$_2$ mol$^{-1}$ air',
                           'Intercellular CO2 mole fraction; Cc = Ci')}))

    def Cc(self, C, **conditions):
        return C


class ConstantGm(FvCB3):
    """Couple diffusion to the selected biochemical limitations at constant gm."""

    @staticmethod
    def _inputs(C, I, O, T):
        """Repeat scalar conditions across rows, including a single scalar observation."""
        C, I, O, T = np.broadcast_arrays(np.atleast_1d(C), I, O, T)
        return FvCB3._inputs(C, I, O, T)

    def Cc(self, C, *, O, Gs, Kc, Ko, J):
        """Apply Cc = Ci - A/gm algebraically to the active FvCB limitations.

        For A = Q*(Cc-Gs)/(Cc+D) - Rd, substitution gives a quadratic.
        In Cc its coefficients are gm, Q-Rd+gm*(D-Ci), -(gm*Ci+Rd)*D-Q*Gs.
        Computing Cc directly retains precision when Ci and A/gm nearly coincide.
        """
        gm = _nonnegative(self.gm, 'gm', positive=True).item()
        scale = max(1., gm)
        g = gm / scale
        supply = g * C + self.Rd / scale

        def quadratic_cc(capacity, offset):
            # Scaled equation g*Cc**2 + 2*b*Cc - k = 0, with k >= 0.
            b = 0.5 * ((capacity - self.Rd) / scale + g * (offset - C))
            k = supply * offset + (capacity / scale) * Gs
            # Choose the equivalent positive-root formula that adds like signs.
            magnitude = np.hypot(b, np.sqrt(g) * np.sqrt(k)) + np.abs(b)
            cc = np.divide(k, magnitude, out=np.zeros_like(magnitude),
                           where=(b >= 0) & (magnitude != 0))
            return np.divide(magnitude, g, out=cc, where=b < 0)

        def constant_cc(ci, net_rate):
            # A negative candidate cannot limit: the Rubisco root is nonnegative.
            return np.maximum(0., g * ci - net_rate / scale) / g

        rubisco_cc = quadratic_cc(self.Vmax, Kc * (1 + O / Ko))
        return self._cc_with_export(C, Gs, J, rubisco_cc, quadratic_cc, constant_cc)


class GmFitConst(ConstantGm):
    """One finite mesophyll conductance shared by every observation in a fit."""

    def __init__(self, **kwargs):
        gm = _variable(r'$g_m$', (0.01, 1.00), 0.30, r'mol CO$_2$ m$^{-2}$ s$^{-1}$',
                       'Mesophyll conductance shared across observations')
        settings = (kwargs.get('var_info') or {}).get('gm', {})
        bounds = np.asarray(settings.get('supp', gm['supp']))
        if (bounds.shape != (2,) or bounds.dtype.kind not in 'iuf' or
                not np.isfinite(bounds).all() or not 0 < bounds[0] < bounds[1]):
            raise ValueError('gm support must have two finite, positive, increasing bounds.')
        super().__init__(**_contribute(kwargs, factors={'CcMode': 'GmFitConst'}, variables={
            'gm': gm,
            'C': _variable(r'$C_i$', (0, 1000), 200, r'$\mu$mol CO$_2$ mol$^{-1}$ air',
                           'Measured intercellular CO2 mole fraction')},
            parameters=('gm',), estimable=('gm',)))
        if np.ndim(self.gm) != 0:
            raise ValueError('gm must be scalar.')
        _nonnegative(self.gm, 'gm', positive=True)


class LightHyperbola:
    def __init__(self, **kwargs):
        super().__init__(**_contribute(kwargs, variables={
            'Jmax': _variable(r'$J_{max}$', (0., 300), 200, r'$\mu$mol m$^{-2}$ s$^{-1}$',
                              'Maximum electron transport capacity')},
            parameters=('Jmax',), estimable=('Jmax',)))


class JLightNRH(LightHyperbola):
    def __init__(self, **kwargs):
        super().__init__(**_contribute(kwargs, factors={'JMode': 'JLightNRH'}, variables={
            'th': _variable(r'$\theta$', (0., 1), .85, '', 'NRH curvature factor')},
            parameters=('th',), estimable=('th',)))

    def J(self, I, al=None, Jmax=None, th=None):
        """Stable smaller NRH root, including RH (th=0) and zero capacity.

        Rationalization avoids subtractive cancellation; scaling by max(alpha I,
        Jmax) avoids squaring large fluxes. No denominator epsilon is needed.
        Explicit arguments override the configured light-response parameters.
        """
        I = _nonnegative(I, 'I')
        al = self.LightEfficiency() if al is None else al
        Jmax = self.Jmax if Jmax is None else Jmax
        th = self.th if th is None else th
        for value, name in ((al, 'al'), (Jmax, 'Jmax'), (th, 'th')):
            _nonnegative(value, name)
            if np.ndim(value) != 0:
                raise ValueError(f'{name} must be scalar.')
        if al > 1 or th > 1:
            raise ValueError('al and th must lie in [0, 1].')
        high = np.maximum(al*I, Jmax)
        low = np.minimum(al*I, Jmax)
        ratio = np.divide(low, high, out=np.zeros_like(high), where=high != 0)
        return low * (2 / (1 + ratio + np.sqrt((1-ratio)**2 + 4*(1-th)*ratio)))


class AlphaLumped:
    def __init__(self, **kwargs):
        super().__init__(**_contribute(kwargs, factors={'AlphaMode': 'AlphaLumped'}, variables={
            'al': _variable(r'$\alpha$', (0., 1.), .35, '',
                            'Effective light efficiency: absorptance x PSII partition x maximum yield')},
            parameters=('al',), estimable=('al',)))

    def LightEfficiency(self):
        return self.al


class RubiscoKinetics:
    """Shared reference constants, fixed energies, units and oxygen scaling."""
    kinetic_names = ('Kc', 'Ko', 'Gs')

    def __init__(self, *, Kc_P25=404.9, Ko_P25=278.4, Gs_P25=42.75,
                 Kc_E=79430., Ko_E=36380., Gs_E=37830., O_ref=210.,
                 kinetics_source='Bernacchi et al. (2001), Table 1, apparent Ci-based set; '
                                 'constructor/var_info overrides are user supplied', **kwargs):
        self.kinetics_source = kinetics_source
        values = dict(Kc_P25=Kc_P25, Ko_P25=Ko_P25, Gs_P25=Gs_P25,
                      Kc_E=Kc_E, Ko_E=Ko_E, Gs_E=Gs_E, O_ref=O_ref)
        variables = {}
        for name, bounds, unit in (('Kc', (250, 900), 'umol/mol'),
                                   ('Ko', (100, 500), 'mmol/mol'),
                                   ('Gs', (0, 100), 'umol/mol')):
            key = name + '_P25'
            variables[key] = _variable(key, bounds, values[key], unit,
                                        'Reference at 25 C' + (' and O_ref' if name == 'Gs' else ''))
            variables[name + '_E'] = dict(name=name + '_E', ref_val=values[name + '_E'],
                                          units='J/mol', info='Fixed activation energy')
        variables['O_ref'] = dict(name='O_ref', ref_val=O_ref, units='mmol/mol',
                                  info='Positive oxygen reference for Gs_P25')
        super().__init__(**_contribute(kwargs, variables=variables, parameters=tuple(values)))
        self._validate_kinetics()

    def _validate_kinetics(self):
        for name in ('Kc_P25', 'Ko_P25', 'Gs_P25', 'Kc_E', 'Ko_E', 'Gs_E', 'O_ref'):
            value = getattr(self, name)
            if np.ndim(value) != 0:
                raise ValueError(f'{name} must be scalar.')
            _nonnegative(value, name, positive=name in ('Kc_P25', 'Ko_P25', 'O_ref'))

    def TempResponse(self, P25, E, T=25):
        """25 C-normalized Arrhenius; E in J/mol, T in C, no unit conversions."""
        T = np.asarray(T, dtype=float)
        if not np.isfinite(T).all() or np.any(T <= -K_C):
            raise ValueError('T must be finite and above absolute zero (-273.15 C).')
        with np.errstate(over='ignore', invalid='ignore'):
            value = P25 * exp(E/R * (1/298.15 - 1/(T+K_C)))
        if not np.isfinite(value).all():
            raise ValueError('Arrhenius response is nonfinite for the supplied T, P25 and E.')
        return value

    def Kinetics(self, T, O):
        self._validate_kinetics()
        O = _nonnegative(O, 'O')
        self.Kc = self.TempResponse(self.Kc_P25, self.Kc_E, T)
        self.Ko = self.TempResponse(self.Ko_P25, self.Ko_E, T)
        self.Gs = self.TempResponse(self.Gs_P25, self.Gs_E, T) * O/self.O_ref
        _nonnegative(self.Kc, 'Kc(T)', positive=True)
        _nonnegative(self.Ko, 'Ko(T)', positive=True)
        _nonnegative(self.Gs, 'Gs(T,O)')
        return self.Kc, self.Ko, self.Gs

    def ModelMetadata(self):
        metadata = super().ModelMetadata()
        metadata['kinetics'] = {
            'source': self.kinetics_source, 'temperature_reference': {'value': 25., 'units': 'degC'},
            'oxygen_reference': {'value': self.O_ref, 'units': 'mmol/mol'},
            'constants': {name + '_P25': {'value': getattr(self, name + '_P25'),
                           'ref_val': self.var_info[name + '_P25']['ref_val'],
                           'units': self.var_info[name + '_P25']['units'],
                           'inferred': name + '_P25' in self.par} for name in self.kinetic_names},
            'fixed_activation_energies': {name + '_E': {'value': getattr(self, name + '_E'),
                                           'units': 'J/mol'} for name in self.kinetic_names},
            'oxygen_scaling': 'Gs(T,O) = TempResponse(Gs_P25,Gs_E,T) * O/O_ref',
        }
        metadata['Phi2_role'] = 'J/I diagnostic; not calibrated fluorescence or a likelihood observable'
        return metadata


class LitTemp(RubiscoKinetics):
    def __init__(self, **kwargs):
        super().__init__(**_contribute(kwargs, factors={'KineticsMode': 'LitTemp'}))


class InferConstants(RubiscoKinetics):
    def __init__(self, **kwargs):
        super().__init__(**_contribute(kwargs, factors={'KineticsMode': 'InferConstants'},
                                      estimable=('Kc_P25', 'Ko_P25', 'Gs_P25')))


class PRClosed:
    """No photorespiratory export; ordinary photorespiration remains in Gs."""
    def __init__(self, **kwargs):
        super().__init__(**_contribute(kwargs, factors={'PhotorespiratoryExportMode': 'PRClosed'}, variables={
            'Tp': _variable(r'$T_{pmax}$', (0., 15), 10, r'$\mu$mol m$^{-2}$ s$^{-1}$',
                            'Maximum TPU capacity (Tpmax); public parameter key Tp')},
            parameters=('Tp',), estimable=('Tp',)))

    def Aj(self, C, O, Gs, J, Rd):
        return self._divide(J*(C-Gs), 4*C+8*Gs, 'Aj') - Rd

    def Ap(self, Tp, Rd, *, Cc=None, Gs=None):
        return 3*Tp - Rd

    def _cc_with_export(self, ci, Gs, J, rubisco_cc, quadratic_cc, constant_cc):
        """Combine the Rubisco intersection with the closed-path Aj and Ap intersections."""
        light_cc = np.where(Gs == 0, constant_cc(ci, J / 4 - self.Rd),
                            quadratic_cc(J / 4, 2 * Gs))
        tpu_cc = constant_cc(ci, self.Ap(self.Tp, self.Rd))
        # Fick's flux decreases with Cc: the largest closed-path intersection limits assimilation.
        return np.maximum(np.maximum(rubisco_cc, light_cc), tpu_cc)


class GEX_018(PRClosed, LitTemp, AlphaLumped, JLightNRH, CcEqualsCi):
    """Canonical GEX-018: fixed reference kinetics and fixed activation energies."""
    model_id = 'GEX-018'
    is_canonical = True
    default_parameters = ('Vmax', 'Rd', 'al', 'th', 'Jmax', 'Tp')


class GEX_020(PRClosed, InferConstants, AlphaLumped, JLightNRH, CcEqualsCi):
    """GEX-020."""
    model_id = 'GEX-020'
    default_parameters = ('Vmax', 'Rd', 'al', 'th', 'Jmax', 'Tp', 'Kc_P25', 'Ko_P25', 'Gs_P25')


class GEX_068(PRClosed, InferConstants, AlphaLumped, JLightNRH, GmFitConst):
    """GEX-068: infer constant mesophyll conductance and Cc-based reference kinetics."""
    model_id = 'GEX-068'
    default_parameters = GEX_020.default_parameters + ('gm',)

    def __init__(self, *, kinetics_source=None, **kwargs):
        defaults = dict(Kc_P25=272.38, Ko_P25=165.82, Gs_P25=37.43,
                        Kc_E=80990., Ko_E=23720., Gs_E=24460.)
        if kinetics_source is None:
            kinetics_source = ('Bernacchi et al. (2002), Table I, Cc-based set at nominal '
                               '1 bar; constructor/var_info overrides are user supplied')
        super().__init__(kinetics_source=kinetics_source, **(defaults | kwargs))

    def Aj(self, C, O, Gs, J, Rd):
        # At zero Gs the branch equals J/4 - Rd for every positive C, down to its limit at zero.
        C = np.where((C == 0) & (Gs == 0), 1., C)
        return super().Aj(C, O, Gs, J, Rd)


MODEL_REGISTRY = {'GEX-018': GEX_018, 'GEX-020': GEX_020, 'GEX-068': GEX_068}


def AnalyzePlantClassic( plant, Data, model, SimulateData=False, 
                sel_A_I=True, sel_A_C=True, 
                RefO=None, T_ref=25,
                runMCMC=True, Ite=400_000, burn_in=50_000,
                output_dir='.'):
    """
        Analyze plant data with model assuming classic experiments:
            sel_A_C: boolean numpy array with the carbon curve data selection. 
            sel_A_I: boolean numpy array with the light curve data selection. 
                True selects all observations in the corresponding panel.
            Predictions linearly interpolate I(Ci) for A-Ci and Ci(I) for A-I,
                using effective phb.C/phb.I observations after the selections
                and the high-oxygen filter (phb.O >= phb.lot). When loading a
                chain, use the restored observations. Each curve requires two
                distinct independent values and finite nonnegative pairs;
                identical duplicates are collapsed, conflicting duplicates
                raise ValueError. Prediction grids contain 100 points within
                each observed range, without extrapolation. Assimilation is
                evaluated with Eval for every draw before taking quantiles.
            output_dir: directory for the complete chain, numerical archive,
                and PNG/PDF analysis figures. Existing names are overwritten.

        return the PhotoBayes instance .
    """        

    
    ### Open a PhotoBayes instance:
    ### With T_ref 25 C and model GEX_018, then effectively there is no
    ### temperature response and only P25 is used (i.e. E is not effectively used)
    phb = PhotoBayes( Data, model=model, T_ref=T_ref)

    if SimulateData:
        A, Phi2, true_x = phb.SimData()
        phb.SetData( A, Phi2, true_x=true_x)
        sim = "_Sim"
    else:
        sim = ""
    
    if runMCMC:
        ### run MCMC
        fnam = str(Path(output_dir) / (plant + sim + "_Output.csv"))
        phb.RunMCMC(T=Ite, burn_in=burn_in, fnam=fnam)
    else: # read the MCMC from a file
        fnam = str(Path(output_dir) / (plant + sim + "_Output.csv"))
        print("Reading MCMC output from %s" %fnam)
        phb.LoadMCMC(fnam = fnam)
        if burn_in > 0:
            phb.Ana(burn_in=burn_in)

    if not 0 <= burn_in < phb.ptw.Output.shape[0]:
        raise ValueError("burn_in must leave stored draws for analysis.")

    # Match exactly the effective observations drawn by Plot_A_proj, including
    # archive-restored conditions and the existing high-oxygen threshold.
    conditions = []
    for curve, selection, independent, condition in (
            ('A-I', sel_A_I, phb.I, phb.C),
            ('A-Ci', sel_A_C, phb.C, phb.I)):
        try:
            selection = np.asarray(selection)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{curve}: selection must be a boolean scalar or vector.') from exc
        if (selection.dtype.kind != 'b' or selection.ndim > 1 or
                (selection.ndim == 1 and selection.shape != phb.O.shape)):
            raise ValueError(f'{curve}: selection must be boolean, either scalar '
                             'or a one-dimensional vector matching the observations.')
        selected = (phb.O >= phb.lot) & selection
        conditions.append(_linear_condition(independent[selected], condition[selected], curve))
    (Ci_de_I, Imin_observado, Imax_observado), (I_de_Ci, Cmin_observado, Cmax_observado) = conditions
        
    ### Do some plots
    ### Plot all marginal posteriors of all parameters:
    ### Marginal densities with labeled posterior mean, median and joint MAP.
    ax_posts = phb.PlotAllPost(burn_in=burn_in, kde=True, bw_adjust=2)

    ### Bayes estimates:
    ### MAP, Maximum of the posterior:
    argmp = argmin(phb.ptw.Output[:,-1] )
    mp = phb.ptw.Output[ argmp, :-1]
    phb.map_estimate = mp.copy()
    ### Posterior mean:
    #pm = mean(phb.ptw.Output, axis=0)[:-1]
            
    _, ax3d = subplots(subplot_kw={"projection": "3d"}, figsize=(7.5,8))
    ### Use the MAP as Bayes estimate, to make it directly comparable to photroch
    est = mp
    phb.PlotFit3D( x=est, ox='high', ax3d=ax3d)

    ### PLot the projections, i.e. A_I and A_C curves
    fig, ax = subplots(nrows=1,ncols=2, figsize=(12,5))
    ### Measurements only; the posterior summaries below provide the model curves.
    phb.Plot_A_proj( x=est, ox='high', sel_A_I=sel_A_I, sel_A_C=sel_A_C,
                    ax=ax, show_model=False)
    # J/I diagnostic only; GasExchange does not fit fluorescence.
    ax_phi2 = phb.Plot_Phi2_proj( x=mp, ox='high', sel=sel_A_I, 
                            linestyle='--',
                            ax=None)
    ax_phi2 = phb.Plot_Phi2_proj( x=mp, ox='high', sel=sel_A_I, 
                            linestyle=None, marker='*',
                            ax=ax_phi2)


    ### thinning needed to obtain a sample size of 1000
    ### This is to prodice a sample to calculate the quantiles in PLotResults
    ### Otherwise it takes too long
    thin = max(1, (phb.ptw.Output.shape[0] - burn_in) // 1000)
    model.PlotResult(est=est, sample=phb.ptw.Output[burn_in::thin,:-1], 
                     LC_C=Ci_de_I, CC_I=I_de_Ci, O=RefO,
                     Cmin=Cmin_observado, Cmax=Cmax_observado,
                     Imin=Imin_observado, Imax=Imax_observado,
                     ax=ax, estimate_label="MAP")
    
    phb.figures.update(posterior=ax_posts[0].get_figure(),
                       fit_3d=ax3d.get_figure(), fit_projections=fig)
    if ax_phi2 is not None:
        phb.figures['fluorescence'] = ax_phi2.get_figure()
    # Retain numerical results even if a figure export subsequently fails.
    phb.SaveMCMC(fnam)
    phb.SaveFigures(Path(output_dir) / (plant + sim))

    return phb


if __name__ == "__main__":
    
    ### Example analyzing plant data using the canonical GEX_018 model
    from ReadData import ReadEly

    plant = "P35L4C"
    Data = ReadEly(plant=plant)

    sel_A_I = (Data['curve_type'] == 'A-I').to_numpy()
    sel_A_C = (Data['curve_type'] == 'A-Ci').to_numpy()
    RefO = Data['O'].loc[0] # One single O level is assumed

    ### Make an instance of the model:
    model = GEX_018(par=['Vmax', 'Rd', 'al', 'th', 'Jmax', 'Tp'])
    ### This are the model (learnable) parameters:
    ### model.par
    ### This is the information on each parameter, for example:
    ### model.var_info['Vmax'] ... in particular:
    ### model.var_info['Vmax']['ref_val']

    phb = AnalyzePlantClassic( plant, Data, model, SimulateData=False, 
                 sel_A_I=sel_A_I, sel_A_C=sel_A_C, 
                 RefO=RefO, T_ref=25,
                 runMCMC=True, Ite=600_000, burn_in=50_000)
