#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Mar 18 12:58:45 2026

@authors: Andres Christen, Antonio Capella, Uriel Perez and Aaron Velez

PhotoBayes:

Bayesian inference of photosynthetic data, with multiple models.

"""



import json
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path

from numpy import array, ones, where, outer, linspace, zeros
from numpy import asarray, argmin, ceil, isfinite, load, median, savez_compressed
from numpy import max as np_max
from numpy import sum as np_sum
from scipy.stats import uniform, norm

from matplotlib.pylab import subplots, rcParams
from matplotlib.cbook import normalize_kwargs
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
rcParams['font.size'] = 14.0
from seaborn import kdeplot
from plotstyle import (GREEN, VIOLET, YELLOW, ORANGE, OUTLINE, role_color, reference_line,
                       outline_line, observation_style, style_yellow_line, predictive_line,
                       MARGINAL_MAP_LINE_WIDTH)

from pytwalk import pytwalk 

def Uniform(Int):
    """Returns a frozen instance of unifirm U(a,b) distribution, Int=[a,b].
        uniform( loc=a, scale=b-a)
    """
    a = Int[0]
    b = Int[1]
    return uniform( loc=a, scale=b-a)

class Indicator:
    """Return a callable instance with the indicator in the interval
         Int=[a,b].
    """
    def __init__(self, Int):
        self.a = Int[0]
        self.b = Int[1]
    
    def Info(self):
        return self.a, self.b
    
    def __call__(self, x):
        return self.a <= x <= self.b

class PhotoBayesModel:
    """Base class for photosynthesis models.

        Subclasses implement Eval to calculate model predictions.
        It has the methods
       Phi2 and A, with the signature call A(C, I, O, T, **kwargs) and
       Eval, with the signature call Eval(C, I, O, T, x).
           x is a list of q parameters, in the order of par (see below).
           return the corresponding values of A and Phi2.
           It is vectorized in C, I, O, T and these most always be 1D array's
           of the same size.
           
           See example in PHB_FvCB.py
        
       var_info: a dictionary with each parameter/variable information  
        ### e.g. {'Vmax': { 'name': r"$V_{cmax}$",   'supp': [10.0,  200], 's_test': lambda x:10.0 < x < 200, 'units': "", 'info': ""}, ...} 

       
        par: list of parameters to be estimated eg. [ 'Vmax', 'Ko', etc]

    """
    model_id = None
    is_canonical = False
    default_parameters = ()
    strict_parameters = True
    uses_fluorescence = True  # Instrument families declare their observation policy.

    def __init__(self, var_info=None, par=None, *, _variables=None,
                 _parameters=(), _estimable=None, _factors=None):
        """Finalize contributions from cooperative constructors, then validate par.

        The base contract contains no biochemical assumptions. ``var_info`` may
        override individual metadata fields; each instance owns its dictionaries.
        """
        super().__init__()
        ### Dictonary with information on all variables (C,O,I) and parameters,
        self.var_info = deepcopy(_variables or {})
        for name, fields in (var_info or {}).items():
            self.var_info.setdefault(name, {}).update(deepcopy(fields))
        self.info = deepcopy(_factors or {})
        self.parameter_names = tuple(_parameters)
        self.estimable_parameters = tuple(_estimable if _estimable is not None
                                         else self.var_info)
        for name in self.parameter_names:
            setattr(self, name, self.var_info[name]['ref_val'])
        for fields in self.var_info.values():
            if 'supp' in fields:
                fields['s_test'] = Indicator(fields['supp'])
        # var_info is a dictionary of this sort:
        #    { 'A' : { 'name': r"$A$",          'supp': [ 0.0, 1000], 'ref_val': 200, 'units': r"$\mu$mol m$^2$ s$^{-1}$", 'info': "Net CO2 assimilation rate"},
        #  'Phi2' : { 'name': r"$\Phi_{II}$",  'supp': [ 0.0,    1], 'ref_val': 0.5, 'units': "", 'info': "Effective quantum efficiency of PSII electron transport"}}
        # 'info' is optional, and other items could be added.
        
        ### par: List of actual parameters to be estimated
        ### Eval will expect x = numpy array, defining the values of each
        ### parameter, in precisely the order of par:
        self.par = list(self.default_parameters if par is None else par)
        if self.strict_parameters:
            if len(set(self.par)) != len(self.par):
                raise ValueError('par must not contain duplicate names.')
            invalid = [name for name in self.par if name not in self.estimable_parameters]
            if invalid:
                raise ValueError(f'Parameters unavailable for inference: {invalid}. '
                                 f'Allowed: {self.estimable_parameters}')
        ### See method TranslatePars below.
        self.q =len(self.par) # Number of parameters in the model to be estimated
        ### Define the parameters, for example self.Vmax = 100 etc.
        
    def Phi2( self, C, I, O, T, **kwargs): 
        pass
    
    def A( self, C, I, O, T, **kwargs):
        pass
    
    def TranslatePars( self, x):
        """The list x of values is interpreted as the parameters values to
           be inferred.  These should be previously defined in __init__, e.g.
           self.Vmax = self.var_info['Vmax']['ref_val'] .
           
           The orther of the parameters is as in the list self.par.
           
        """
        if self.strict_parameters:
            x = asarray(x, dtype=float)
            if x.shape != (self.q,) or not isfinite(x).all():
                raise ValueError(f'x must be a finite vector of length {self.q}, ordered as par.')
        for i,par in enumerate(self.par):
            self.__dict__[par] = x[i]
        ### This is a convinient and fast way to retrive the parameter values.
        ### It is as fast as doing this, for example:
        ### self.Vmax, self.Tp, self.Rd, self.Gs, self.Ko  = x

    def ModelMetadata(self):
        """Serializable model identity and the actual free/fixed configuration."""
        return {'model_id': self.model_id, 'is_canonical': self.is_canonical,
                'factors': deepcopy(self.info),
                'inferred_parameters': list(self.par),
                'fixed_parameters': {name: getattr(self, name)
                                     for name in self.parameter_names if name not in self.par},
                'likelihood_observables': ['A', 'Phi2'] if self.uses_fluorescence else ['A']}

    def Eval( self, C, I, O, T, x):
        """This function has the same signature always and returns A and Phi2.
           x list or tuple with the rest of parameters.
           
           Should be fully vectorized.  It is assumed that C, I, O are
           ****** always 1D array's of the same size ******* e.g.
           model.Eval( C=85, I=array([500,600]), O=172) IS NOT PERMITED, do
           model.Eval( C=85*ones(2), I=array([500,600]), O=172*ones(2))           
        """
        ### 1) translate x into parameter names and self.par
        ### e.g. self.Vmax, self.Tp, self.Rd, self.Gs, self.Ko ... = x
        ### This may be done conviniently and efficiently with
        ### self.TranslatePars(x)
        ### with all parameters previouly defined in the constructor
        
        ### 2) Call Phi2 and A accordingly:
        ### Phi2 = self.Phi2( C, I, O, parname=self.parname, etc.) #may not depend on all parameters
        ### A = self.A( C, I, O, parname=self.parname, etc.)
        
        ### 3) return A, Phi2
        pass

class PhotoBayes:
    """
        PhotBayes class:
            Data: DataFrame containing the columns 'A', 'C', 'O', 'Qin'
                    optionally: 'T', 'Phi2', 'Error', 'Phi2_Error'
                    - If 'T' is missing, use one single temperature, 
                      T_ref (= 25, default).
                    - If 'Error' is missing, use one single error
                      Error_ref (= 1, default).
                    - GasExchange models fit only A, even if Phi2 exists.
                      Other instrument families declare their observation policy.
                    - If 'Phi2_Error' is missing, use one single error
                      Phi2_Error_ref (=1 default).
                    
                    The description of these variables is as in the 
                    PhotoBayesModel used, model.var_info

            model: An instance of PhotoBayesModel .
            par_true: 'true' parameter values if simulated data.  The order of 
                    the values is as in self.model.par
            lot: Low Oxigen threshold, below which, low oxigen is to be assumed.
    """
    
    def __init__( self, Data, model, par_true=None, 
                 T_ref=25, Error_ref=1, Phi2_Error_ref=1, lot=30):
        self.m = Data.shape[0] # sample size
        self.Aobs = Data['A'].to_numpy()
        #self.Ap = 1.05*np_max(self.Aobs)*ones(self.m)
        self.C = Data['C'].to_numpy()
        self.O = Data['O'].to_numpy()
        self.I = Data['Qin'].to_numpy()
        if T_ref is None:
            self.T = Data['T'].to_numpy()
        else:
            self.T = T_ref*ones(self.m) #Repeat the reference temperature value
        if 'Phi2' in Data.keys():
            self.Phi2 = Data['Phi2'].to_numpy()
            self.Phi2_available = True
            if 'Phi2_Error' in Data.keys():
                self.Phi2_sig = Data['Phi2_Error'].to_numpy()
                self.Phi2_Error = self.Phi2_sig
            else:
                self.Phi2_sig = ones(self.m)*Phi2_Error_ref # No error, 1 as reference value                
        else:
            self.Phi2_available = False
        self.Phi2_in_likelihood = self.Phi2_available and model.uses_fluorescence
        #self.PCi=Data['PCi'] # no PCi data
        if 'Error' in Data.keys():
            self.sig = Data['Error'] #Do not use the name sigma
        else:
            self.sig = ones(self.m)*Error_ref # No error, 1 as reference value
        self.par_true = par_true
        self.lot = lot #Low oxigen upper threshold
        self.O_low = 16
        self.O_high = 209.6
        #self.al = al
        self.model = model
        
        ### The parameters in the twalk will be interpreted
        ### in the order of self.model.par
        self.par_names = [self.model.var_info[k]['name'] for k in self.model.par]
        self.par_supp  = [Indicator(self.model.var_info[k]['supp']) for k in self.model.par]
        self.par_prior = [Uniform( self.model.var_info[k]['supp']) for k in self.model.par]
        
        self.n = len(self.par_names) # number of parameters in the posterior
        ### Open the twalk instance
        self.ptw =  pytwalk( n=self.n, U=self.Energy, Supp=self.Supp)
        self.figures = {}
        self.run_info = {}

    def fpi( self, pname):
        """Find the index of parameter in self.model.par with (possible partial) 
             name pname.
           returns -1 if no matches, < -1 if several matches or
             the index if only one match.
        """
        tmp = where([pn.count(pname)>0 for pn in self.model.par])[0]
        if tmp.size != 1:
            ### pnam not found or several matches found
            return -tmp.size -1 #-1 no matches, < -1 several matches
        else:
            return tmp[0]

    def SimPrior(self):
        """Simulated from the prior.
           Overload this method for a more complex, non-independant, prior, if needed.
        """
        return array([prior.rvs() for prior in self.par_prior])
    
    def SimInit(self):
        """Simulates an initial value for the t-walk, from the prior."""
        return self.SimPrior()

    def logprior(self, x):
        """The log prior assumes independece and multiplies the marginal prior
            for each parameter.
            Overload this method if a more complex, non-independant, prior is needed.
        """
        return sum([prior.logpdf(x[i]) for i,prior in enumerate(self.par_prior)])

    def loglikelihood(self, x):
        """
            Log likelihood for parameters x: 
                ### The order of the parameters in x is as in self.model.par
        """
        Ax, Phi2x = self.model.Eval( C=self.C, I=self.I, O=self.O, T=self.T, x=x )
        ll = np_sum(-0.5*((self.Aobs - Ax)/self.sig)**2) #Normal noise
        if self.Phi2_in_likelihood:
            ll += np_sum(-0.5*((self.Phi2 - Phi2x)/self.Phi2_sig)**2) #Normal noise
        return ll

    def Supp(self, x):
        """Checks if all parameters are in the support, evaluating par_supp.
           Overload this method if a more complex, non-independant, support is needed.
                ### The order of the parameters in x is as in self.model.par
        """
        return all([supp(x[i]) for i,supp in enumerate(self.par_supp)])
    
    def Energy( self, x):
        """-log of the posterior.  The likelihood may be penalized with self.k."""
        return -1*(self.loglikelihood(x) + self.logprior(x)) 

    def SimData( self, x=None):
        """Simulate data using current C, I, O and T values, with std error sig.
           if x is None, use the reference values for the parameters in the model.
           Returns A, Phi2, x
        """
        if x is None:
            x = [self.model.var_info[k]['ref_val'] for k in self.model.par]
            print("Simulate data using reference values:")
            print([k + "=" + str(self.model.var_info[k]['ref_val']) for k in self.model.par])
        Ax, Phi2 = self.model.Eval(  C=self.C, I=self.I, O=self.O, T=self.T, x=x )
        return norm( loc=Ax, scale=self.sig).rvs(), norm( loc=Phi2, scale=self.sig).rvs(), x

    def SetData( self, A, Phi2, true_x=None):
        self.Aobs = A
        self.Phi2 = Phi2
        if true_x is not None:
            self.par_true = true_x
        
    def RunMCMC( self, T, burn_in=0, fnam=None, x0=None, xp0=None, **kwargs):
        """Run t-walk and save all retained draws before optional diagnostics.

        burn_in counts stored rows, including when thin > 1. With burn_in=0,
        call Ana explicitly afterward. fnam writes a chain file and a lossless
        .npz companion containing numerical results and run metadata.
        """
        thin = kwargs.get('thin', 1)
        if T <= 0 or thin <= 0 or not 0 <= burn_in < T // thin:
            raise ValueError("Require T > 0, thin > 0 and 0 <= burn_in < T // thin.")
        if x0 is None:
            x0 = self.SimInit()
        if xp0 is None:
            xp0 = self.SimInit()
        self.run_info = {'iterations_requested': T, 'burn_in': burn_in,
                         'thin': thin, 'save_xp': kwargs.get('save_xp', False),
                         'diagnostics': 'not_run'}
        # Clear results that pytwalk does not clear on a new run.
        for name in ('Outputp', 'iat'):
            self.ptw.__dict__.pop(name, None)
        self.figures = {}
        self.__dict__.pop('map_estimate', None)
        self.__dict__.pop('saved_metadata', None)
        status = self.ptw.Run(T=T, x0=x0, xp0=xp0, **kwargs)
        self.run_info['sampler_status'] = status
        if fnam is not None:
            self.SaveMCMC(fnam)
        if status != 1:
            raise RuntimeError("t-walk did not report a successful run; inspect the saved output.")
        if burn_in == 0:
            print("Now run: self.Ana(burn_in=??).")
            iat = 1
        else:
            try:
                iat = self.Ana(burn_in=burn_in)
            except Exception as exc:
                self.run_info['diagnostics'] = 'failed'
                self.run_info['diagnostic_error'] = str(exc)
                raise
            finally:
                # Preserve the completed chain even if analysis raises.
                if fnam is not None:
                    self.SaveMCMC(fnam)
        return iat

    def Ana(self, burn_in=0, par=-1, end=None, maxlag=0):
        """Report t-walk diagnostics without its NumPy scalar conversion bug.

        Analyze one column (energy by default). pytwalk 2.0.1 ignores the
        burn_in argument in IAT, so supply its working start argument too.
        Warnings from the underlying IAT estimator are deliberately retained.
        """
        if end is None:
            end = self.ptw.Output.shape[0]
        if not 0 <= burn_in < end <= self.ptw.Output.shape[0]:
            raise ValueError("Require 0 <= burn_in < end <= the number of stored draws.")
        if hasattr(self.ptw, 'kercall'):
            print("Acceptance rates for the Walk, Traverse, Blow and Hop kernels:"
                  + str(self.ptw.Acc[1:5]))
            print("Global acceptance rate: %7.5f" % self.ptw.Acc[5])
        else:
            print("Acceptance rates are unavailable for this chain-only load.")
        ### This is no longer necessary in the new version of pytwalk
        raw_iat = asarray(self.ptw.IAT(par=par, burn_in=burn_in,
                                     start=burn_in, end=end, maxlag=maxlag))
        if raw_iat.size != 1 or not isfinite(raw_iat).all() or raw_iat.item() <= 0:
            raise ValueError("IAT must be one finite positive value; inspect the chain and lag warnings.")
        self.ptw.iat = int(ceil(raw_iat).item())
        print("Integrated Autocorrelation Time: %d, IAT/n: %7.1f"
              % (self.ptw.iat, self.ptw.iat / self.n))
        ax = self.PlotTs(par=par, burn_in=burn_in, end=end)
        self.figures['trace'] = ax.figure
        self.run_info.update(diagnostics='completed', diagnostic_burn_in=burn_in,
                             diagnostic_end=end, diagnostic_column=par,
                             iat_raw=raw_iat.item(), iat=self.ptw.iat)
        return self.ptw.iat

    def SaveMCMC(self, fnam):
        """Save every stored row plus a lossless numerical-results archive.

        The text chain keeps pytwalk's existing whitespace-separated format.
        The companion '<fnam>.npz' stores numerical t-walk/model attributes,
        effective observations and metadata, without pickle or executable code.
        It is an analysis archive, not a restart checkpoint with RNG state.
        """
        fnam = Path(fnam)
        fnam.parent.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for prefix, obj in (('twalk', self.ptw), ('model', self.model)):
            for name, value in vars(obj).items():
                if isinstance(value, (int, float, bool)) or hasattr(value, 'dtype'):
                    value = asarray(value)
                    if value.dtype.kind in 'biufc':
                        arrays[prefix + '__' + name] = value
        for name in ('Aobs', 'C', 'I', 'O', 'T', 'sig', 'Phi2', 'Phi2_sig',
                     'par_true', 'map_estimate', 'lot', 'O_low', 'O_high'):
            value = getattr(self, name, None)
            if value is not None:
                value = asarray(value)
                if value.dtype.kind in 'biufc':
                    arrays['photo__' + name] = value
        metadata = {'format_version': 2, 'parameters': list(self.model.par),
                    'model_class': type(self.model).__module__ + '.' + type(self.model).__name__,
                    'run': self.run_info, 'Phi2_available': self.Phi2_available,
                    'Phi2_in_likelihood': self.Phi2_in_likelihood,
                    'model': self.model.ModelMetadata(),
                    'var_info': {name: {key: value for key, value in fields.items()
                                        if not callable(value)}
                                 for name, fields in self.model.var_info.items()},
                    'versions': {name: version(name) for name in
                                 ('numpy', 'scipy', 'pandas', 'matplotlib', 'seaborn', 'pytwalk')},
                    'priors': [{'distribution': prior.dist.name,
                                'args': prior.args, 'kwds': prior.kwds}
                               for prior in self.par_prior],
                    'figure_names': list(self.figures)}
        arrays['metadata'] = asarray(json.dumps(metadata, default=lambda v: asarray(v).tolist()))
        # Write the lossless archive first, using replacement to protect an older copy.
        archive = Path(str(fnam) + '.npz')
        temporary = archive.with_name(archive.name + '.tmp')
        with temporary.open('wb') as stream:
            savez_compressed(stream, **arrays)
        temporary.replace(archive)
        self.ptw.SavetwalkOutput(str(fnam), end=self.ptw.Output.shape[0])

    def SaveFigures(self, prefix):
        """Export registered analysis figures as PNG and PDF."""
        prefix = Path(prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        for name, figure in self.figures.items():
            for extension in ('png', 'pdf'):
                figure.savefig(str(prefix) + '_' + name + '.' + extension,
                               bbox_inches='tight')
    
    def LoadMCMC(self, fnam, *, allow_unverified=False):
        """Restore numerical results, preferring the lossless companion archive.

        Construct the same model (including its parameter order) before loading.
        Archives restore effective observations and numerical model attributes;
        version-2 uniform/normal priors and variable metadata are restored too.
        Archives must match the model class and parameter order.
        Registered models reject unidentified text chains unless the caller
        explicitly opts in with allow_unverified=True; provenance is then unknown.
        """
        archive = Path(str(fnam) + '.npz')
        if archive.exists():
            with load(archive, allow_pickle=False) as saved:
                metadata = json.loads(saved['metadata'].item())
                model_class = type(self.model).__module__ + '.' + type(self.model).__name__
                if (metadata['format_version'] not in (1, 2) or
                        metadata['parameters'] != list(self.model.par) or
                        metadata['model_class'] != model_class):
                    raise ValueError("The saved model and parameter order must match this PhotoBayes instance.")
                if self.model.model_id is not None:
                    identity = metadata.get('model', {})
                    saved_model_id = identity.get('model_id', identity.get('canonical_id'))
                    if (saved_model_id != self.model.model_id or
                            identity.get('is_canonical', self.model.is_canonical) != self.model.is_canonical or
                            identity.get('factors') != self.model.info):
                        raise ValueError('The saved model identifier, canonical status and seven factors must match.')
                restored_priors = None
                if metadata['format_version'] == 2:
                    distributions = {'uniform': uniform, 'norm': norm}
                    if any(p['distribution'] not in distributions for p in metadata['priors']):
                        raise ValueError('Cannot restore this archive: unsupported prior distribution.')
                    restored_priors = [distributions[p['distribution']](*p['args'], **p['kwds'])
                                       for p in metadata['priors']]
                # Do not retain auxiliary results from a previous run/load.
                for name in ('Outputp', 'Output_u', 'Acc', 'iat', 'kercall', 'Dim',
                             'x', 'xp', 'u', 'up', 'll_e', 'prior_e'):
                    self.ptw.__dict__.pop(name, None)
                for name in ('Phi2', 'Phi2_sig', 'map_estimate'):
                    self.__dict__.pop(name, None)
                self.par_true = None
                for key in saved.files:
                    if '__' not in key:
                        continue
                    prefix, name = key.split('__', 1)
                    target = {'twalk': self.ptw, 'model': self.model, 'photo': self}[prefix]
                    value = saved[key]
                    setattr(target, name, value.item() if value.ndim == 0 else value.copy())
                self.run_info = metadata['run']
                self.saved_metadata = metadata
                self.Phi2_available = metadata['Phi2_available']
                self.Phi2_in_likelihood = self.Phi2_available and self.model.uses_fluorescence
                if metadata['format_version'] == 2:
                    self.model.var_info = deepcopy(metadata['var_info'])
                    for fields in self.model.var_info.values():
                        if 'supp' in fields:
                            fields['s_test'] = Indicator(fields['supp'])
                    self.par_names = [self.model.var_info[k]['name'] for k in self.model.par]
                    self.par_supp = [Indicator(self.model.var_info[k]['supp']) for k in self.model.par]
                    self.par_prior = restored_priors
                    kinetics = metadata['model'].get('kinetics')
                    if kinetics is not None:
                        self.model.kinetics_source = kinetics['source']
                self.m = len(self.Aobs)
        else:
            if self.model.model_id is not None and not allow_unverified:
                raise ValueError('Text-only chains have no model identity. Use allow_unverified=True '
                                 'only when the model and parameter order are known.')
            self.ptw.LoadtwalkOutput(str(fnam), ndmin=2)
            for name in ('Outputp', 'Output_u', 'Acc', 'iat', 'kercall', 'Dim',
                         'x', 'xp', 'u', 'up', 'll_e', 'prior_e'):
                self.ptw.__dict__.pop(name, None)
            self.__dict__.pop('map_estimate', None)
            self.__dict__.pop('saved_metadata', None)
            self.run_info = {'diagnostics': 'not_run', 'source': 'unverified_text'}
        self.figures = {}
    
    def PlotTs(self, par=-1, burn_in=0, iat=1, end=-1, ax=None, ylabel=None, **kwargs):
        """Style t-walk's trace after plotting, preserving its data and sign."""
        if isinstance(par, str):
            par = self.fpi(par)
            if par < 0:
                raise ValueError('Trace parameter must identify one model parameter.')
        previous = len(ax.lines) if ax is not None else 0
        ax = self.ptw.PlotTs(par=par, burn_in=burn_in, iat=iat, end=end,
                             ax=ax, ylabel=ylabel, **kwargs)
        color = role_color(ax, ('trace', par),
                           kwargs.get('color', kwargs.get('c')))
        for line in ax.lines[previous:]:
            line.set_color(color)
            style_yellow_line(line)
        return ax

    def PlotAllPost( self, burn_in, kde=False, par_list=None, ax=None,
                     reference_color=None, show_summaries=True, show_legend=True,
                     summary_colors=None, show_mean=False, show_median=False, **kwargs):
        """Plot all marginal posteriors
            burn_in: burn in to be used.
            kde: If True, plot the marginals using Kernel Density Estimation, using
                    from seaborn import kdeplot .  kwargs are passed to kdeplot.
                Otherwise, plot the marginals using ax.hist, kwargs are passed to hist.
            par_list: Named list of parameter marginals to plot, if None, use
                    par_list = self.model.par .
            ax: flatten array of Axes's to use.  ax[i] will hold the marginal
                    for parameter par_list[i].
                    If ax=None,  nrows= (n+1) // 2, ncols=2 figure is creted,
                    to hold all plots.
            
            By default, show only the joint MAP component (orange). Enable
            show_mean and/or show_median for the mean (yellow) and median
            (violet). The MAP marker is 0.75 pt wide; other markers are 0.55 pt.
            All markers are full-height dashed lines, with 3.5 pt dashes and
            4.5 pt gaps, matching the dash pattern of prediction MAP curves.
            Each dashed marker has a dark 0.1 pt border on each side.
            Mean and median use the plotted draws after burn-in, including
            histogram start/end/iat selections. The MAP is the minimum-energy
            stored joint draw, as in AnalyzePlantClassic, not the marginal mode.
            show_summaries=False omits all summary markers. summary_colors may
            override 'mean', 'median' and 'map' independently.
            show_legend: use a shared legend for a newly created figure, or
            panel legends when the caller supplies axes.
            If self.par_true is not None, also label its full-height reference.
            reference_color overrides its neutral dark color.
            KDEs use opaque fills and a 0.6 pt border; color overrides are retained.
            
            returns: ax .
        """
        if par_list is None:
            par_list = self.model.par
            n = self.n
        else:
            n = len(par_list)
        
        tight_layout = ax is None
        if ax is None:
            fig, ax= subplots( nrows= (n+1) // 2, ncols=2, figsize=(10,9))
        ax = ax.flatten()

        colors = dict(mean=YELLOW, median=VIOLET, map=ORANGE)
        if summary_colors is not None:
            colors.update(summary_colors)
        summaries = []
        if show_summaries:
            """*** This is a holucination of codex:
            start, end, step = burn_in, None, 1
            if not kde:
                start = kwargs.get('start', -1) THIS IS NOT A GOOD IDEA, TO INVENT KWARGS!
                start = start if start > 0 else burn_in
                end = kwargs.get('end', -1)
                end = self.ptw.T if end == -1 else end
                step = kwargs.get('iat', 1)
            **** we are not using start and end nor the iat in this function.
            """
            sample = self.ptw.Output[burn_in:, :-1]
            if sample.shape[0] == 0:
                raise ValueError('Posterior summaries require at least one draw.')
            if show_mean:
                summaries.append((sample.mean(axis=0), 'mean', 'Posterior mean', 0))
            if show_median:
                summaries.append((median(sample, axis=0), 'median', 'Posterior median', 4.5))
            joint_map = self.ptw.Output[argmin(self.ptw.Output[:, -1]), :-1]
            summaries.append((joint_map, 'map', 'MAP', 9))
        legend_handles = []
        
        for i,par in enumerate(par_list):
            par = self.fpi(par)
            style = dict(kwargs)
            if 'color' not in style and 'c' not in style:
                style['color'] = role_color(ax[i], 'density')
            if kde:
                style.update(fill=True, alpha=1, linewidth=0.6)
                style.pop('lw', None)
                if 'edgecolor' not in style and 'ec' not in style:
                    style['edgecolor'] = OUTLINE
                kdeplot( self.ptw.Output[burn_in:, par], ax=ax[i], **style)
            else:
                self.ptw.PlotMarg( par=par, burn_in=burn_in, ax=ax[i], **style)
            handles = []
            for values, key, label, phase in summaries:
                handles.append(predictive_line(ax[i].axvline(
                    values[par], color=colors[key], label=label, zorder=4), phase=phase,
                    linewidth=MARGINAL_MAP_LINE_WIDTH if key == 'map' else None))
            if self.par_true is not None:
                ref_color = OUTLINE if reference_color is None else reference_color
                reference = reference_line(ax[i], self.par_true[par], ref_color)
                reference.set_label('True value')
                handles.append(reference)
            if show_legend and handles:
                if tight_layout:
                    legend_handles = handles
                else:
                    ax[i].legend(handles=handles, loc='best', fontsize=10, handlelength=2.8)
            pid = self.model.par[par]
            ax[i].set_xlabel( self.model.var_info[pid]['name'] + " (" + self.model.var_info[pid]['units'] + ")")
            ax[i].set_ylabel("Density")
        if tight_layout:
            if legend_handles:
                fig.legend(handles=legend_handles, loc='lower center',
                           bbox_to_anchor=(0.5, 0.008), ncols=len(legend_handles),
                           fontsize=12, handlelength=2.8, frameon=False)
                fig.tight_layout(rect=(0, 0.055, 1, 1))
            else:
                fig.tight_layout()
        return ax
    
    def PlotEnergyBP( self, burn_in, thin=1, positions=[1], showfliers=False, ax=None, **kwargs):
        """
            Plot the Energy (-log Posterior) of the MCMC series in a boxplot
            usiing ax.boxplot 
            burn_in: BUrn in to use.
            thin: thinning to used (=1).
            positions=[1], showfliers=False and kwargs are passed to ax.boxplot.
            
            ax: Axes, if None, create one.
            
            returns: ax
        """

        if ax is None:
            _, ax = subplots()
        # Style each part of this one energy distribution without changing geometry.
        for part in ('box', 'whisker', 'cap', 'median', 'mean', 'flier'):
            artist = PathPatch if part == 'box' and kwargs.get('patch_artist', False) else Line2D
            props = normalize_kwargs(kwargs.get(part + 'props', {}), artist)
            if part in ('mean', 'flier'):
                props.setdefault('markeredgecolor', props.get('color', GREEN))
                props.setdefault('markerfacecolor', props.get('color', GREEN))
            if part == 'box' and kwargs.get('patch_artist', False):
                if 'color' not in props:
                    props.setdefault('edgecolor', GREEN)
                    props.setdefault('facecolor', GREEN)
            else:
                props.setdefault('color', GREEN)
            kwargs[part + 'props'] = props
        previous = len(ax.lines)
        ax.boxplot( self.ptw.Output[burn_in::thin,-1], positions=positions, showfliers=showfliers, **kwargs)
        for line in ax.lines[previous:]:
            style_yellow_line(line)
        return ax
        
    def Plot_A_C( self, x, ox='low', sel=True, T=25, 
                 marker='*', linestyle=None, color=None, data_color=None,
                 ax=None, show_model=True):
        """Plot the A/C projection of the model and data with parameters x, 
                in Axes ax .
            For Oxigen os='low' or 'high'           
          Add the selection sel, a boolean array of the 
          size of the data (e.g. a selection over the Carbon curve experiment in
            conventional data). 
          If sel=True, no additoional selection is used.
          If linestyle is not None, plot the model with solid outlined lines
           instead of using ax.scatter.
          Set show_model=False to draw only the selected observations.

           returns ax
        """
        if ax is None:
            _, ax = subplots()
        
        if ox == "low":
            sel = (self.O <  self.lot) * sel
        else:
            sel = (self.O >= self.lot) * sel
        data_color = role_color(ax, ('observations', ox), GREEN if data_color is None else data_color)
        if show_model:
            color = role_color(ax, ('model', ox), color)
            A, Phi2 = self.model.Eval( C=self.C[sel], I=self.I[sel], O=self.O[sel], T=T, x=x)
            if linestyle is not None:
                outline_line(ax.plot(self.C[sel], A, color=color, zorder=3)[0], solid=True)
            else:
                ax.scatter( self.C[sel], A, marker=marker, c=color, alpha=0.5)
        ax.scatter(self.C[sel], self.Aobs[sel], label='Observations', **observation_style(data_color))
        
        ax.set_xlabel(self.model.var_info['C']['name'] + " (" + self.model.var_info['C']['units'] + ")")
        ax.set_ylabel(self.model.var_info['A']['name'] + " (" + self.model.var_info['A']['units'] + ")")
        return ax

    def Plot_A_I( self, x, ox='low', sel=True, T=25, 
                 marker='*', linestyle=None, color=None, data_color=None,
                 ax=None, show_model=True):
        """Plot the the A/I projection model and data with parameters x,
               in Axes ax .
            For Oxigen os='low' or 'high'           
          Add the selection sel, a boolean array of the 
          size of the data (e.g. a selection over the Light curve experiment in
            conventional data). 
          If sel=True, no additoional selection is used.
          If linestyle is not None, plot the model with solid outlined lines
           instead of using ax.scatter.
          Set show_model=False to draw only the selected observations.

           returns ax
        """
        if ax is None:
            _, ax = subplots()
        
        if ox == "low":
            sel = (self.O <  self.lot) * sel
        else:
            sel = (self.O >= self.lot) * sel
        data_color = role_color(ax, ('observations', ox), GREEN if data_color is None else data_color)
        if show_model:
            color = role_color(ax, ('model', ox), color)
            A, Phi2 = self.model.Eval( C=self.C[sel], I=self.I[sel], O=self.O[sel], T=T, x=x)
            if linestyle is not None:
                outline_line(ax.plot(self.I[sel], A, color=color, zorder=3)[0], solid=True)
            else:
                ax.scatter( self.I[sel], A, marker=marker, color=color, alpha=0.5)
        ### Plot data
        ax.scatter(self.I[sel], self.Aobs[sel], label='Observations', **observation_style(data_color))

        ax.set_xlabel(self.model.var_info['I']['name'] + " (" + self.model.var_info['I']['units'] + ")")
        ax.set_ylabel(self.model.var_info['A']['name'] + " (" + self.model.var_info['A']['units'] + ")")

        return ax
            
    def Plot_A_proj( self, x, ox='high', sel_A_C=True, sel_A_I=True, T=25, 
                    marker='*', linestyle=None, ax=None, show_model=True):
        """Plot the model and data with parameters x,
           in ax[0] the A/C projection and in ax[1] the A/I projection.
            For Oxigen os='low' or 'high'.
           Add the selections sel_A_C and sel_A_I, boolean arrays of the 
           size of the data (e.g. a selection over the Carbon/Light curve 
            experiment in conventional data). 
           If sel=True, no additoional selection is used.
           
           If linestyle is not None, plot the model with solid outlined lines
           instead of using ax.scatter.
           Set show_model=False to draw only the selected observations.

           returns ax
        """
        if ax is None:
            _, ax = subplots( nrows=1, ncols=2, figsize=(12,5))
        self.Plot_A_C( x=x, ox=ox, sel=sel_A_C, T=T, marker=marker, linestyle=linestyle, ax=ax[0], show_model=show_model)
        self.Plot_A_I( x=x, ox=ox, sel=sel_A_I, T=T, marker=marker, linestyle=linestyle, ax=ax[1], show_model=show_model)
        
        return ax

    def Plot_Phi2_proj( self, x, ox='low', sel=True, T=25, 
                 marker='*', linestyle=None, color=None, data_color=None,
                 ax=None):
        """Plot the the Phi2/I projection model and data with parameters x,
               in Axes ax .
            For Oxigen os='low' or 'high'           
          Add the selection sel, a boolean array of the 
          size of the data (e.g. a selection over the Light curve experiment in
            conventional data). 
          If sel=True, no additoional selection is used.
          If linestyle is not None, plot the model with solid outlined lines
           instead of using ax.scatter.

           returns ax
        """
        if not self.Phi2_available:
            print("No Phi2 data available.")
            return ax
        
        if ax is None:
            _, ax = subplots()
        
        if ox == "low":
            sel = (self.O <  self.lot) * sel
        else:
            sel = (self.O >= self.lot) * sel
        data_color = role_color(ax, ('observations', ox), GREEN if data_color is None else data_color)
        color = role_color(ax, ('model', ox), color)
        
        A, Phi2 = self.model.Eval( C=self.C[sel], I=self.I[sel], O=self.O[sel], T=T, x=x)
        if linestyle is not None:
            outline_line(ax.plot(self.I[sel], Phi2, color=color, zorder=3)[0], solid=True)
        else:
            ax.scatter( self.I[sel], Phi2, marker=marker, color=color, alpha=0.5)
        ### Plot data
        ax.scatter(self.I[sel], self.Phi2[sel], **observation_style(data_color))

        ax.set_xlabel(self.model.var_info['I']['name'] + " (" + self.model.var_info['I']['units'] + ")")
        ax.set_ylabel(self.model.var_info['Phi2']['name'] + " (" + self.model.var_info['Phi2']['units'] + ")")

        return ax

    def PlotData3D( self, ox='high', color=None, ax3d=None):
        """Plot the data in a 3D plot, ox='low' or 'high',
             returns the Axes ax3d
        """
        if ax3d is None:
            fig, ax3d = subplots(subplot_kw={"projection": "3d"}, figsize=(8,9))
        
        if ox == "low":
            sel = (self.O <  self.lot)
        else:
            sel = (self.O >= self.lot)
        color = role_color(ax3d, ('observations', ox), GREEN if color is None else color)
        
        ax3d.scatter(self.C[sel], self.I[sel], self.Aobs[sel],
                     depthshade=False, **observation_style(color))
        ax3d.set_xlabel(self.model.var_info['C']['name'] + " (" + self.model.var_info['C']['units'] + ")")
        ax3d.set_ylabel(self.model.var_info['I']['name'] + " (" + self.model.var_info['I']['units'] + ")")
        ax3d.set_zlabel(self.model.var_info['A']['name'] + " (" + self.model.var_info['A']['units'] + ")")
        
        return ax3d
    
    def PlotFit3D(self, x, ox='low', C_range=[0,1200], I_range=[0.1,2200], T=25, num=20, ax3d=None):
        """Plot the model with parameters x in a 3D plot, 
                ox='low' or 'high', 
            returns the Axes ax3d
        """
        if ox == 'low':
            O = self.O_low
        else:
            O = self.O_high
        
        ax3d = self.PlotData3D(ox=ox, ax3d=ax3d)
        color2 = role_color(ax3d, ('model', ox))
        X = outer( linspace( C_range[0], C_range[1], num=num), ones(num)) # C
        Y = outer( linspace( I_range[0], I_range[1], num=num), ones(num)).T # C
        A = zeros((num,num))
        for j in range(num):
            A[:,j], Phi2 = self.model.Eval( C=X[:,j], I=Y[:,j], O=O*ones(num), T=T, x=x)
        outline_line(ax3d.plot_wireframe(X, Y, A, colors=color2), solid=True, scale=0.75)
        return ax3d

