#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Three-limitation FvCB models and the explicitly retained GEX_014 legacy model."""
from pathlib import Path
import numpy as np
from numpy import argmin, sqrt, ones, linspace, zeros, exp, tanh
from scipy.constants import R  # J mol^-1 K^-1
from matplotlib.pylab import subplots, close, rcParams
from plotstyle import (GREEN, VIOLET, YELLOW, ORANGE, PREDICTIVE_BLUE, role_color,
                       outline_line, predictive_line, prediction_legend, prediction_scale)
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
                             'Legacy diagnostic; not calibrated PSII fluorescence'),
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
        """Public component minimum retained for historical callers."""
        Ac = self.Ac(C, O, Gs, Kc, Ko, Vmax, Rd)
        Aj = self.Aj(C, O, Gs, J, Rd)
        Ap = np.broadcast_to(self.Ap(Tp, Rd), Ac.shape)
        return self._minimum(Ac, Aj, Ap)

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
        Cc = self.Cc(C)
        J = self.J(I)
        Ac = self.Ac(Cc, O, Gs, Kc, Ko, self.Vmax, self.Rd)
        Aj = self.Aj(Cc, O, Gs, J, self.Rd)
        Ap = np.broadcast_to(self.Ap(self.Tp, self.Rd), C.shape).copy()
        A = self._minimum(Ac, Aj, Ap)
        if not np.isfinite(A).all():
            raise ValueError('Assimilation produced nonfinite values.')
        return dict(Ac=Ac, Aj=Aj, Ap=Ap, A=A, J=J, Cc=Cc,
                    Kc=Kc, Ko=Ko, Gs=Gs, Phi2=self.Phi2(Cc, I, O, J))

    def Phi2(self, C, I, O, J):
        """Legacy J/I diagnostic, zero at darkness; no fluorescence calibration."""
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
                   show_scale=True, mean_col=None, estimate_label="Estimate"):
        """Plot a Carbon curve in ax[0] and a Light curve in x[1] at the estimator est.
           With sample, show unchanged blue central quantile bands, a violet
           median and the yellow mean of the predictions (not the model at
           mean parameters). The orange curve is the model at est; callers
           providing a MAP can identify it with estimate_label="MAP".
           All three curves use one-third-cycle offset dashes and a shared
           legend below the panels, including labeled observations if present.
           Panel boxes contain only their fixed experimental conditions.
           show_scale: add a compact shared quantile scale beside the legend.
           Explicit color (estimate), mean_col, med_col and q_color override
           the defaults.
        """
        
        if ax is None:
            fig, ax = subplots( ncols=2, nrows=1, figsize=(12,5))

        color = ORANGE if color is None else color
        med_col = VIOLET if med_col is None else med_col
        q_color = PREDICTIVE_BLUE if q_color is None else q_color
        
        self.TranslatePars(est)
        
        if sample is not None:
            ssize=sample.shape[0]
            solns=zeros(( ssize, n))
        
        Ones = ones(n)
      
        ### plot carbon curve
        C = linspace( Cmin, Cmax, num=n)
        E = self.Eval( C=C, I=CC_I*Ones, O=O*Ones, T=T, 
                        x=est)[0]
        condition = self.var_info['I']['name'] + "= %.1f " %CC_I + "(" + self.var_info['I']['units'] + ")"
        estimate_line = predictive_line(ax[0].plot(C, E, color=color,
                 zorder=3, label=estimate_label)[0], phase=12)
        if sample is not None:
            for i in range(ssize):
                solns[i,:] = self.Eval( C=C, I=CC_I*Ones, O=O*Ones, T=T, x=sample[i,:])[0]
            PlotSolnsMC(C, solns, ax=ax[0], color=q_color, med_col=med_col,
                        label="Posterior median", show_mean=True, mean_col=mean_col)
        ax[0].set_xlabel(self.var_info['C']['name'] + " (" + self.var_info['C']['units'] + ")")
        ax[0].set_ylabel(self.var_info['A']['name'] + " (" + self.var_info['A']['units'] + ")")
        handles = [ax[0].lines[-1], ax[0].lines[-2], estimate_line] if sample is not None else [estimate_line]
        ax[0].legend(handles=[], title=condition, loc='lower right')
        
        ### plot light curve
        I = linspace(0, Imax, num=n)
        E = self.Eval( C=LC_C*Ones, I=I, O=O*Ones, T=T, 
                        x=est)[0]
        condition = self.var_info['C']['name'] + "= %.1f " %LC_C + "(" + self.var_info['C']['units'] + ")"
        estimate_line = predictive_line(ax[1].plot(I, E, color=color,
                 zorder=3, label=estimate_label)[0], phase=12)
        if sample is not None:
            for i in range(ssize):
                solns[i,:] = self.Eval( C=LC_C*Ones, I=I, O=O*Ones, T=T, x=sample[i,:])[0]
            PlotSolnsMC(I, solns, ax=ax[1], color=q_color, med_col=med_col,
                        label="Posterior median", show_mean=True, mean_col=mean_col)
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

    def Cc(self, C):
        return C


class JLightNRH(CcEqualsCi):
    def __init__(self, **kwargs):
        super().__init__(**_contribute(kwargs, factors={'JMode': 'JLightNRH'}, variables={
            'Jmax': _variable(r'$J_{max}$', (0., 300), 200, r'$\mu$mol m$^{-2}$ s$^{-1}$',
                              'Maximum electron transport capacity'),
            'th': _variable(r'$\theta$', (0., 1), .85, '', 'NRH curvature factor')},
            parameters=('Jmax', 'th'), estimable=('Jmax', 'th')))

    def J(self, I, al=None, Jmax=None, th=None):
        """Stable smaller NRH root, including RH (th=0) and zero capacity.

        Rationalization avoids subtractive cancellation; scaling by max(alpha I,
        Jmax) avoids squaring large fluxes. No denominator epsilon is needed.
        Explicit arguments preserve the historical public calling convention.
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


class AlphaLumped(JLightNRH):
    default_parameters = ('Vmax', 'Rd', 'al', 'th', 'Jmax', 'Tp')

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
                           'units': self.var_info[name + '_P25']['units'],
                           'inferred': name + '_P25' in self.par} for name in self.kinetic_names},
            'fixed_activation_energies': {name + '_E': {'value': getattr(self, name + '_E'),
                                           'units': 'J/mol'} for name in self.kinetic_names},
            'oxygen_scaling': 'Gs(T,O) = TempResponse(Gs_P25,Gs_E,T) * O/O_ref',
        }
        metadata['Phi2_role'] = 'Legacy J/I diagnostic; not calibrated fluorescence or a likelihood observable'
        return metadata


class LitTemp(RubiscoKinetics, AlphaLumped):
    def __init__(self, **kwargs):
        super().__init__(**_contribute(kwargs, factors={'KineticsMode': 'LitTemp'}))


class InferConstants(RubiscoKinetics, AlphaLumped):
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

    def Ap(self, Tp, Rd):
        return 3*Tp - Rd


class GEX_018(PRClosed, LitTemp):
    """Canonical GEX-018: fixed reference kinetics and fixed activation energies."""
    canonical_id = 'GEX-018'
    default_parameters = ('Vmax', 'Rd', 'al', 'th', 'Jmax', 'Tp')


class GEX_020(PRClosed, InferConstants):
    """Canonical GEX-020: infer reference constants; activation energies stay fixed."""
    canonical_id = 'GEX-020'
    default_parameters = ('Vmax', 'Rd', 'al', 'th', 'Jmax', 'Tp', 'Kc_P25', 'Ko_P25', 'Gs_P25')


MODEL_REGISTRY = {'GEX-018': GEX_018, 'GEX-020': GEX_020}


def AnalyzePlantClassic( plant, Data, model, SimulateData=False, 
                sel_A_I=True, sel_A_C=True, 
                RefO=None, T_ref=25,
                runMCMC=True, Ite=400_000, burn_in=50_000,
                output_dir='.'):
    """ 
        Analyze plant data with model assuming classic experiments:
            sel_A_C: boolean numpy array with the carbon curve data selection. 
            sel_A_I: boolean numpy array with the light curve data selection. 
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
    # Legacy diagnostic only; canonical GasExchange does not fit fluorescence.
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
    ### Fixed C in light curve:
    LC_C = 250 #mean(Data['Ci'][sel_A_I])
    ### Fixed I in C curve
    CC_I = 1100 #mean(Data['Qin'][sel_A_C])
    model.PlotResult(est=est, sample=phb.ptw.Output[burn_in::thin,:-1], 
                     LC_C=LC_C, CC_I=CC_I, O=RefO,
                     ax=ax, estimate_label="MAP")
    
    phb.figures.update(posterior=ax_posts[0].get_figure(),
                       fit_3d=ax3d.get_figure(), fit_projections=fig)
    if ax_phi2 is not None:
        phb.figures['fluorescence'] = ax_phi2.get_figure()
    # Retain numerical results even if a figure export subsequently fails.
    phb.SaveMCMC(fnam)
    phb.SaveFigures(Path(output_dir) / (plant + sim))

    return phb




class GEX_014(PRClosed, LitTemp):
    """LEGACY Python class, not catalogue GEX-014. FvCB model with Ci input and apparent Bernacchi (2001) kinetics.

        This implementation assumes Cc = Ci and omits mesophyll resistance
        (gm -> infinity). Its parameters are interpreted as apparent, so the
        defaults use the Ci-based set in Bernacchi et al. (2001), Table 1.
        This assumption does not imply infinite gm in the original plants.
        The Cc-based Bernacchi (2002) set, incorporating estimated gm, is not
        the selected default parameterization.

        Gs_P25: Gamma* at 25 degrees Celsius; default 42.75 micromol CO2/mol air.
        Kc_P25: apparent Kc (also Kmc) at 25 degrees Celsius;
            default 404.9 micromol CO2/mol air.
        Ko_P25: apparent Ko (also Kmo) at 25 degrees Celsius;
            default 278.4 mmol O2/mol air.
        Gs_E, Kc_E, Ko_E: activation energies in J mol^-1, matching
            scipy.constants.R in J mol^-1 K^-1. The published 37.83, 79.43
            and 36.38 kJ mol^-1 are converted once in the defaults below.
        par: names and order of parameters supplied to Eval as x.

        Explicit kinetic arguments override the defaults without conversion;
        they do not change the Cc = Ci assumption. For Gs, Kc and Ko, var_info
        records ref_val at 25 degrees Celsius, including user-supplied values.
        These reference values remain unchanged by Eval; the Gs, Kc and Ko
        attributes hold P(T) at the most recently evaluated temperature.

        Reference: Bernacchi, C. J., Singsaas, E. L., Pimentel, C., Portis,
        A. R. Jr, and Long, S. P. (2001). Improved temperature response functions
        for models of Rubisco-limited photosynthesis. Plant, Cell & Environment,
        24, 253-259. https://doi.org/10.1111/j.1365-3040.2001.00668.x
    """    
    # Compatibility exceptions: old parameter translation, fluorescence policy,
    # oxygen-independent Gamma*, subtractive NRH and reference-only plotting.
    canonical_id = None
    strict_parameters = False
    uses_fluorescence = True

    def __init__( self, par=None,
                 Gs_P25=42.75, Gs_E=37.83e3,
                 Kc_P25=404.9, Kc_E=79.43e3,
                 Ko_P25=278.4, Ko_E=36.38e3 ):

        ### The order in par MOST be the same in which the parameters are sent to Eval in x
        super().__init__(par=par)
        # Historical public derived-variable metadata and J0 remain available.
        for name, label, units in (('Gs', r'$\Gamma^*$', r'$\mu$mol CO$_2$ mol$^{-1}$ air'),
                                    ('Kc', r'$K_c$', r'$\mu$mol mol$^{-1}$'),
                                    ('Ko', r'$K_o$', r'mmol mol$^{-1}$')):
            self.var_info[name] = dict(self.var_info[name + '_P25'], name=label, units=units)
        self.var_info['Phi2'].update(name=r'$\Phi_{II}$',
                                    info='Effective quantum efficiency of PSII electron transport')
        self.var_info['Tp'].update(name=r'$T_{p}$', info='Actual rate of triose phosphate utilisation')
        self.var_info['J0'] = _variable(r'$J_0$', (0., 2000), 100,
                                       r'$\mu$mol m$^{-2}$ s$^{-1}$', 'Potential electron transport')
        self.J0 = 100
        # The base constructor initializes generic info; set model info afterward.
        self.info = {'InstrumentFamily': 'GasExchange', 'ModelFamily': 'FvCB3',
                     'CcMode': 'CcEqualsCi', 'JMode': 'JLightNRH',
                     'AlphaMode': 'AlphaLumped', 'KineticsMode': 'LitTemp',
                     'PhotorespiratoryExportM': 'PRClosed'}
        ### factor CcEqualsCi :
        self.var_info['C'] = { 'name': r"$C_i$",        'supp': [ 0.0, 1000], 's_test': lambda x: 0.0 < x <1000, 'ref_val': 200, 'units': r"$\mu$mol CO$_2$ mol$^{-1}$ air", 'info': "Intercellular CO2 mole fraction"}

        ### J is a function now with additional parametrs 'al', 'Jmax', 'th'
        ### These come from factors JLightNRH  AlphaLumped
        ### Values for 25 C, taken from Busch et al, DOI: 10.1111/pce.14815
        self.var_info['al']   = { 'name': r"$\alpha$",  'supp': [ 0.0, 1.0],  'units': "", 'ref_val': 0.35, 'info': "Product of leaf absorptance, the fraction of light directed to PSII and the maximum quantum efficiency of PSII; initial slope of an J/I curve"}
        self.var_info['Jmax'] = { 'name': r"$J_{max}$", 'supp': [ 0.0,  300], 'units': r"$\mu$mol m$^{-2}$ s$^{-1}$", 'ref_val': 200, 'info': "Maximum rate of electron transport"}
        self.var_info['th'] =   { 'name': r"$\theta$",  'supp': [ 0.0,    1], 'units': "", 'ref_val': 0.85, 'info': "Empirical curvature factor"}

        self.Gs_P25 = Gs_P25
        self.Gs_E = Gs_E
        self.Kc_P25 = Kc_P25
        self.Kc_E = Kc_E
        self.Ko_P25 = Ko_P25
        self.Ko_E = Ko_E
        ### This is factor LitTemp

        # Keep reference metadata consistent with the configured values at 25 C.
        self.var_info['Gs']['ref_val'] = Gs_P25
        self.var_info['Kc']['ref_val'] = Kc_P25
        self.var_info['Ko']['ref_val'] = Ko_P25

        ### Here we put reference inital values at 25 C
        ### Internally in self.Eval are calculated using the registered temperature
        self.Gs = self.TempResponse( P25=self.Gs_P25, E=self.Gs_E)
        self.Kc = self.TempResponse( P25=self.Kc_P25, E=self.Kc_E)
        self.Ko = self.TempResponse( P25=self.Ko_P25, E=self.Ko_E)

        ### Set up initial/fixed values for each parameter
        ### These are all possible parameters
        ### 'Vmax', 'Rd', 'al', 'th', 'Jmax', 'Tp'
        self.Vmax = self.var_info['Vmax']['ref_val']
        self.Rd   = self.var_info['Rd']['ref_val']
        self.al   = self.var_info['al']['ref_val']
        self.th   = self.var_info['th']['ref_val']
        self.Jmax = self.var_info['Jmax']['ref_val']
        self.Tp   = self.var_info['Tp']['ref_val']

                
    @staticmethod
    def _divide(numerator, denominator, name):
        """Legacy compatibility: retain historical unguarded division."""
        return numerator / denominator

    def Phi2(self, C, I, O, J):
        """Legacy compatibility: retain the historical diagnostic epsilon."""
        return J / (I + 1e-6)

    def ModelMetadata(self):
        # Never describe this old Python class as the catalogue's GEX-014.
        metadata = PhotoBayesModel.ModelMetadata(self)
        metadata['compatibility'] = 'Historical Python GEX_014; not catalogue GEX-014'
        return metadata

    def J( self, I, al, Jmax, th):
        """Does not depend on C, O, T."""
        b = al*I + Jmax
        return (b - sqrt(b**2 - 4*th*al*Jmax* I))/(2*th)

    def J_A( self, I, al, Jmax, th):
        ###Alternative form of J, for demostration purposes only.
        return Jmax * tanh( th* I/Jmax) # al is not used 
        
    def Eval(self, C, I, O, T, x):
        """Return A and Phi2 using the configured temperature-dependent kinetics.

        C is Ci in micromol CO2/mol; O is in mmol O2/mol on a compatible gas
        basis. I is in micromol photons m^-2 s^-1 and T is in degrees Celsius.
        A is in micromol CO2 m^-2 s^-1; Phi2 is dimensionless. The order of x
        follows self.par. Partial pressures require conversion before use;
        total pressure and wet/dry gas basis must be known and compatible.
        """
        self.TranslatePars(x)
        
        self.Gs = self.TempResponse( P25=self.Gs_P25, E=self.Gs_E, T=T)
        self.Kc = self.TempResponse( P25=self.Kc_P25, E=self.Kc_E, T=T)
        self.Ko = self.TempResponse( P25=self.Ko_P25, E=self.Ko_E, T=T)

        J = self.J( I, al=self.al, Jmax=self.Jmax, th=self.th)
        Phi2 = self.Phi2(C, I, O, J=J) 
        A = self.A(C, I, O, Gs=self.Gs, Kc=self.Kc, Ko=self.Ko, J=J, 
                   Vmax=self.Vmax, Tp=self.Tp, Rd=self.Rd)
        return A, Phi2
    
    def PlotComponents( self, est,
                   T=25, Imax=2100, Cmin=0, Cmax=1300, LC_C=285, CC_I=1090, O=210, 
                   color=None, n=100, ax=None):
        """Legacy compatibility: ignores T and uses P25 constants.

        Plot a Carbon curve in ax[0] and a Light curve in x[1] at the estimator est.
           Plot the evolution of quatiles of the sample if plot_components=False,
           and sample is not None
           if plot_components=True, ignore sample and only plot the model at estimator est,
           adding each of the components Ac, Aj and Ap.
        """
        
        if ax is None:
            fig, ax = subplots( ncols=2, nrows=1, figsize=(12,5))
        
        self.TranslatePars(est)
        
        Ones = ones(n)
        
        ### plot carbon curve
        C = linspace( Cmin, Cmax, num=n)
        J = self.J( I=CC_I*Ones, al=self.al, Jmax=self.Jmax, th=self.th)
        Aj = self.Aj( C=C, O=O*Ones, Gs=self.Gs_P25, J=J, Rd=self.Rd)
        Ac = self.Ac( C=C, O=O*Ones, Gs=self.Gs_P25, Kc=self.Kc_P25, Ko=self.Ko_P25, 
                     Vmax=self.Vmax, Rd=self.Rd)
        Ap = self.Ap( self.Tp*Ones, Rd=self.Rd*Ones)
        outline_line(ax[0].plot(C, Aj, '--', color=VIOLET if color is None else color)[0])
        outline_line(ax[0].plot(C, Ap, ':', color=YELLOW if color is None else color)[0])
        outline_line(ax[0].plot(C, Ac, '-', color=GREEN if color is None else color)[0])
        ax[0].set_xlabel(self.var_info['C']['name'] + " (" + self.var_info['C']['units'] + ")")
        ax[0].set_ylabel(self.var_info['A']['name'] + " (" + self.var_info['A']['units'] + ")")
        ax[0].legend(loc='lower right')
        
        ### plot light curve
        I = linspace(0, Imax, num=n)
        J = self.J( I=I, al=self.al, Jmax=self.Jmax, th=self.th)
        Aj = self.Aj( C=LC_C*Ones, O=O*Ones, Gs=self.Gs_P25, J=J, Rd=self.Rd)
        Ac = self.Ac( C=LC_C*Ones, O=O*Ones, Gs=self.Gs_P25, Kc=self.Kc_P25, Ko=self.Ko_P25, 
                     Vmax=self.Vmax, Rd=self.Rd)
        Ap = self.Ap( self.Tp*Ones, Rd=self.Rd*Ones)
        outline_line(ax[1].plot(I, Aj, '--', color=VIOLET if color is None else color)[0])
        outline_line(ax[1].plot(I, Ap, ':', color=YELLOW if color is None else color)[0])
        outline_line(ax[1].plot(I, Ac, '-', color=GREEN if color is None else color)[0])
        ax[1].set_xlabel(self.var_info['I']['name'] + " (" + self.var_info['I']['units'] + ")")
        ax[1].set_ylabel(self.var_info['A']['name'] + " (" + self.var_info['A']['units'] + ")")
        ax[1].legend(loc='lower right')

        return ax

        
if __name__ == "__main__":
    
    ### Example analyzing plant data using the canonical GEX_018 model
    ### Create an interfase to read, clean and/or adapt the data to PhotoBayes
    from ReadData import ReadUriel
    
    #  Examples of Uriel plants, "P1L10A" does not have Error column
    plants = [ "P6L2E", "P11L7C", "P32L8E", "P8L1D", "P19L11C", "P3L5B"]
    
    plant = plants[1] # select one
    
    ### Read the data for the plant:
    Data = ReadUriel(plant=plant)
    
    sel_A_I = (Data['CurveID'] == 1).to_numpy() # Light varying experiment
    sel_A_C = (Data['CurveID'] == 2).to_numpy() # Carbon varying experiment
    RefO = Data['O'].loc[0] # One single O level is assumed
    Data['Error'] *= 10 # OJO !!!!!!!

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
