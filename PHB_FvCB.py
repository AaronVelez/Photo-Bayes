#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Mar 19 11:19:32 2026

@author: jac
"""



from pathlib import Path
from plotstyle import (GREEN, VIOLET, YELLOW, ORANGE, PREDICTIVE_BLUE, role_color,
                       outline_line, predictive_line, prediction_legend, prediction_scale)

from numpy import argmin, sqrt, ones, c_, linspace, zeros
from numpy import min as np_min
from matplotlib.pylab import subplots, close, rcParams
rcParams['font.size'] = 14.0

from pyplotfuncmc import PlotSolnsMC
from PhotoBayes import PhotoBayesModel, PhotoBayes




class FvCB3(PhotoBayesModel):
    """Farquhar–von Caemmerer–Berry biochemical model of C3 photosynthesis
        This is the basic Canonical three-limitation FvCB structure,
        see section 3.1 of the document.
          
       Is a derive class from PhotoBayesModel .
       
       par: (possible) list of parameters to be estimated.
    """
    def __init__(self, par = ['Gs', 'Kc', 'Ko', 'J', 'Vmax', 'Tp', 'Rd']):

        self.info = "Generic FvCB3 model"
        ### Sate and parameter information
        ### References values for 25 C, taken from Busch et al, DOI: 10.1111/pce.14815
        var_info = \
            { 'A' : { 'name': r"$A$",          'supp': [ 0.0, 1000], 'ref_val': 200, 'units': r"$\mu$mol m$^{-2}$ s$^{-1}$", 'info': "Net CO2 assimilation rate"},
           'Phi2' : { 'name': r"$\Phi_{II}$",  'supp': [ 0.0,    1], 'ref_val': 0.5, 'units': "", 'info': "Effective quantum efficiency of PSII electron transport"},

              'C' : { 'name': r"$C_c$",        'supp': [ 0.0, 1000], 'ref_val': 200, 'units': r"$\mu$mol CO$_2$ mol$^{-1}$ air", 'info': "Chloroplastic CO2 mole fraction"},
              'I' : { 'name': r"$I_{inc}$",    'supp': [ 0.0, 2000], 'ref_val':1000, 'units': r"$\mu$mol m$^{-2}$ s$^{-1}$", 'info': "Flux density of incident photosynthetically active radiation"},
              'O' : { 'name': r"$O$",          'supp': [ 0.0,  300], 'ref_val':209.5,'units': r"mmol O$_2$ mol$^{−1}$ air", 'info': "Oxygen mole fraction"},
              'T' : { 'name': r"$T$",          'supp': [   5,   45], 'ref_val':  25, 'units': r"C", 'info': "Leaf temperature"},

             'Gs' : { 'name': r"$\Gamma^*$",   'supp': [ 0.0,  100], 'ref_val': 37.47, 'units': r"$\mu$mol CO$_2$ mol$^{-1}$ air", 'info': "CO2 compensation point in the absence of Rd"},
             'Kc' : { 'name': r"$K_c$",        'supp': [ 250,  900], 'ref_val':404.9, 'units': r"$\mu$mol mol$^{-1}$", 'info': "Michaelis–Menten constant for CO2"},
             'Ko' : { 'name': r"$K_o$",        'supp': [ 100,  500], 'ref_val':278.4, 'units': r"mmol mol$^{-1}$", 'info': "Michaelis–Menten constant for O2"},
             'J0' : { 'name': r"$J_0$",        'supp': [ 0.0, 2000], 'ref_val': 100, 'units': r"$\mu$mol m$^{-2}$ s$^{-1}$", 'info': "Potential rate of electron transport at a given light intensity"},
            'Vmax': { 'name': r"$V_{cmax}$",   'supp': [50.0,  150], 'ref_val': 100, 'units': r"$\mu$mol m$^{-2}$ s$^{-1}$", 'info': "Maximum rate of carboxylation by Rubisco"},
             'Tp' : { 'name': r"$T_{p}$",      'supp': [ 0.0,   15], 'ref_val':  10, 'units': r"$\mu$mol m$^{-2}$ s$^{-1}$", 'info': "Actual rate of triose phosphate utilisation"},
             'Rd' : { 'name': r"$R_d$",        'supp': [ 0.0,   10], 'ref_val': 1.5, 'units': r"$\mu$mol m$^{-2}$ s$^{-1}$", 'info': "Rate of respiratory CO2 release from the mitochondria"},
            }
        super().__init__( var_info=var_info, par=par)

        ### Define and set up initial/fixed values for each parameter
        ### These are all possible parameters
        ### 'Gs', 'Kc', 'Ko', 'J', 'Vmax', 'Tp', 'Rd'
        self.Gs   = self.var_info['Gs']['ref_val']
        self.Kc   = self.var_info['Kc']['ref_val']
        self.Ko   = self.var_info['Ko']['ref_val']
        self.J0   = self.var_info['J0']['ref_val'] 
        self.Vmax = self.var_info['Vmax']['ref_val']
        self.Rd   = self.var_info['Rd']['ref_val']
        self.Tp   = self.var_info['Tp']['ref_val']

        ### References values for low and high Oxigen
        self.Olo = 16.42
        self.Ohi = 172.49
                
        ### Add a test for the support of each parameters        
        for var in self.var_info.keys():
            self.var_info[var]['s_test'] = lambda x: self.var_info[var]['supp'][0] <= x <= self.var_info[var]['supp'][1] 

    
    def Ac( self, C, O, Gs, Kc, Ko, Vmax, Rd):
        """Generic FvCB3 model functions Ac, Aj, Ap."""
        return (Vmax*(C - Gs))/(C + Kc*(1 + O/Ko)) - Rd

    def Aj( self, C, O, Gs, J, Rd):
        """Generic FvCB3 model functions Ac, Aj, Ap."""
        return (J*(C - Gs))/(4*C + 8*Gs) - Rd
    
    def Ap( self, Tp, Rd):
        """Generic FvCB3 model functions Ac, Aj, Ap."""
        return 3*Tp - Rd
    
    def Phi2(self, C, I, O, J):
        """Devide by I+0.1 to void problems near or at zero. """
        return J/(I + 1e-6)

        
    def A( self, C, I, O, Gs, Kc, Ko, J, Vmax, Tp, Rd):
        """Most be vectorized.
           It is assumed that C, I, O are **always** 1D 
           arrays of the same size.
        """
        Ac = self.Ac( C, O, Gs, Kc, Ko, Vmax, Rd)
        n = Ac.shape[0]
        Aj = self.Aj( C, O, Gs, J, Rd)
        Ap = self.Ap( Tp, Rd)*ones(n)
        return np_min( c_[Ac, Aj, Ap], axis=1)

    def TempResponse( self, P25, E, T=25):
        """Temperature response with T in degrees Celsius and E in J mol^-1.

        P25 is the value at 25 degrees Celsius; P(T) retains its units.
        T may be a scalar or a NumPy array. No energy conversion is performed.
        See Bernacchi et al. (2001), Table 1. Convert activation energies
        reported in kJ mol^-1 to J mol^-1 before passing them to this method.
        """

        # scipy.constants.R is in J mol^-1 K^-1, so E must use joules as well.
        # ( K_C = 273.15 # Kelvin at 0 C ) 
        # This expression is the same as P25*exp( (T-25)*E/((25+K_C)*R*(T+K_C)))
        # in PhoTorch they use k25, which is P25 here and \Delta{H_a} which is here E
        # and use excatly this expression, for TempResp_type = 1
        return P25 * exp(E/R *(1/(25+K_C) - 1/(T+K_C)))

    def Eval( self, C, I, O, T, x):
        """This function has the same signature always and returns A and Phi2.
            At this point, the dependency on T is not explicit, specific derived models
            may have a dependency on T.
        """
        ### ['Gs', 'Kc', 'Ko', 'J', 'Vmax', 'Tp', 'Rd']
        self.TranslatePars(x)
        
        Phi2 = self.Phi2(C, I, O, J=self.J)        

        A = self.A(C, I, O, 
           Gs=self.Gs, Kc=self.Kc, Ko=self.Ko, J=self.J0, 
               Vmax=self.Vmax, Tp=self.Tp, Rd=self.Rd)

        return A, Phi2

    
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
    ### With T_ref 25 C and model GEX_014, then effectively there is no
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
    ### Mark available true values in yellow, reserving violet for the MAP below.
    ax_posts = phb.PlotAllPost(burn_in=burn_in, 
                    kde=True, bw_adjust=2, reference_color=YELLOW)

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
    ### This plots Phi2 data and model, if available
    ### However, GEX_014.J() (chicharronera) has a  terrible performance
    ### Phi2 = GEX_014.J()/I tends to ZERO (!) as I tends to 0 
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
    
    ### Mark the MAP; the posterior reference (if present) uses the third color.
    for i in range(len(model.par)):
        ax_posts[i].axvline( x=est[i], ymax=0.1, color=VIOLET)
    ax_posts[0].get_figure().tight_layout()
      
    phb.figures.update(posterior=ax_posts[0].get_figure(),
                       fit_3d=ax3d.get_figure(), fit_projections=fig)
    if ax_phi2 is not None:
        phb.figures['fluorescence'] = ax_phi2.get_figure()
    # Retain numerical results even if a figure export subsequently fails.
    phb.SaveMCMC(fnam)
    phb.SaveFigures(Path(output_dir) / (plant + sim))

    return phb



from numpy import exp, tanh
from scipy.constants import R  # Molar gas constant in J mol^-1 K^-1.
K_C = 273.15 # Kelvin at 0 Centigrades 

class GEX_014(FvCB3):
    """FvCB model with Ci input and apparent Bernacchi (2001) kinetics.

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
    def __init__( self, par=['Vmax', 'Rd', 'al', 'th', 'Jmax', 'Tp'], 
                 Gs_P25=42.75, Gs_E=37.83e3,
                 Kc_P25=404.9, Kc_E=79.43e3,
                 Ko_P25=278.4, Ko_E=36.38e3 ):

        ### The order in par MOST be the same in which the parameters are sent to Eval in x
        super().__init__(par = par)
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
        """Plot a Carbon curve in ax[0] and a Light curve in x[1] at the estimator est.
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
    
    ### Example analyzing a plant data using GEX_014 model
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
    model = GEX_014(par=['Vmax', 'Rd', 'al', 'th', 'Jmax', 'Tp'])
    ### This are the model (learnable) parameters:
    ### model.par
    ### This is the information on each parameter, for example:
    ### model.var_info['Vmax'] ... in particular:
    ### model.var_info['Vmax']['ref_val']

    phb = AnalyzePlantClassic( plant, Data, model, SimulateData=False, 
                 sel_A_I=sel_A_I, sel_A_C=sel_A_C, 
                 RefO=RefO, T_ref=25,
                 runMCMC=True, Ite=600_000, burn_in=50_000)
