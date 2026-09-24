#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Mar 18 12:58:45 2026

@author: jac

Andres Christen and Aaron Velez

PhotoBayes:

Bayesian inference of photosynthetic data, with multiple models.

"""



from numpy import array, ones, where, outer, linspace, zeros
from numpy import max as np_max
from numpy import sum as np_sum
from scipy.stats import uniform, norm

from matplotlib.pylab import subplots, rcParams
rcParams['font.size'] = 14.0
from seaborn import kdeplot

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
    """Template class to define the photosynthesis model.  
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
    def __init__( self, var_info, par):
        ### Dictonary with information on all variables (C,O,I) and parameters,
        self.var_info = var_info
        # var_info is a dictionary of this sort:
        #    { 'A' : { 'name': r"$A$",          'supp': [ 0.0, 1000], 'ref_val': 200, 'units': r"$\mu$mol m$^2$ s$^{-1}$", 'info': "Net CO2 assimilation rate"},
        #  'Phi2' : { 'name': r"$\Phi_{II}$",  'supp': [ 0.0,    1], 'ref_val': 0.5, 'units': "", 'info': "Effective quantum efficiency of PSII electron transport"}}
        # 'info' is optional, and other items could be added.
        
        ### par: List of actual parameters to be estimated
        ### Eval will expect x = numpy array, defining the values of each
        ### parameter, in precisely the order of par:
        self.par = par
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
        for i,par in enumerate(self.par):
            self.__dict__[par] = x[i]
        ### This is a convinient and fast way to retrive the parameter values.
        ### It is as fast as doing this, for example:
        ### self.Vmax, self.Tp, self.Rd, self.Gs, self.Ko  = x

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
                    - If Phi2 is missing, the likelihood only contains the 
                      Assimilates 'A' part and 'Phi2_Error' is ignored.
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
            self.T = Data['T'].to_numpy
        else:
            self.T = T_ref*ones(self.m) #Repeat the reference temperature value
        if 'Phi2' in Data.keys():
            self.Phi2 = Data['Phi2'] ### Phi2 is not currently used in the likelihood!!!
            self.Phi2_available = True
            if 'Phi2_Error' in Data.keys():
                self.Phi2_Error = Data['Phi2_Error']
            else:
                self.Phi2_sig = ones(self.m)*Phi2_Error_ref # No error, 1 as reference value                
        else:
            self.Phi2_available = False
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
           Overload this method if a more complex, non-independant, prior, if needed.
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
        if self.Phi2_available:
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
           if x is None, use the reference values for the used parameters.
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
        """Runs the t-walk for T iterations.  Ana is called to calculate
             the IAT with a burn in of burn_in.
             fnam is an optional file name to save twalk Output to.
        """
        if x0 is None:
            x0 = self.SimInit()
        if xp0 is None:
            xp0 = self.SimInit()
        self.ptw.Run( T=T, x0=x0, xp0=xp0, **kwargs)
        if burn_in == 0:
            #print("Use burn_in > 0 to run the sample analysis Ana automatically.")
            #self.ptw.PlotTs()
            print("Now run: self.Ana(burn_in=??).")
            iat = 1
        else:
            iat = self.ptw.Ana(burn_in=burn_in)
        if fnam is not None:
            self.ptw.SavetwalkOutput(fnam)
        return iat
    
    def LoadMCMC( self, fnam):
        """Load the MCMC Output saved by RunMCMC."""
        self.ptw.LoadtwalkOutput(fnam)
    
    def PlotAllPost( self, burn_in, kde=False, par_list=None, ax=None, **kwargs):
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
            
            If self.par_true is not None, adds a black mark at the 'true' value
                    for each plot.
            
            returns: ax .
        """
        if par_list is None:
            par_list = self.model.par
            n = self.n
        else:
            n = len(par_list)
        
        if ax is None:
            fig, ax= subplots( nrows= (n+1) // 2, ncols=2, figsize=(10,9))
            tight_layout = True
        ax = ax.flatten()
        
        for i,par in enumerate(par_list):
            par = self.fpi(par)
            if kde:
                kdeplot( self.ptw.Output[burn_in:, par], ax=ax[i], **kwargs)
            else:
                self.ptw.PlotMarg( par=par, burn_in=burn_in, ax=ax[i], **kwargs)
            if self.par_true is not None:
                ax[i].axvline( x=self.par_true[i], ymax=0.1, color='black')
            pid = self.model.par[i]
            ax[i].set_xlabel( self.model.var_info[pid]['name'] + " (" + self.model.var_info[pid]['units'] + ")")
            ax[i].set_ylabel("Density")
        if tight_layout:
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
        ax.boxplot( self.ptw.Output[burn_in::thin,-1], positions=positions, showfliers=showfliers, **kwargs)
        return ax
        
    def Plot_A_C( self, x, ox='low', sel=True, T=25, 
                 marker='*', linestyle=None, color=None, data_color='black', 
                 ax=None):
        """Plot the A/C projection of the model and data with parameters x, 
                in Axes ax .
            For Oxigen os='low' or 'high'           
          Add the selection sel, a boolean array of the 
          size of the data (e.g. a selection over the Carbon curve experiment in
            conventional data). 
          If sel=True, no additoional selection is used.
          If linestyle is not None use linestyle (e.g. '-') and plot the model with
           lines, instead of using ax.scatter .

           returns ax
        """
        if ax is None:
            _, ax = subplots()
        
        if ox == "low":
            sel = (self.O <  self.lot) * sel
            color='blue'
        else:
            sel = (self.O >= self.lot) * sel
            color='green' # High
        
        A, Phi2 = self.model.Eval( C=self.C[sel], I=self.I[sel], O=self.O[sel], T=T, x=x)
        if linestyle is not None:
            ax.plot(self.C[sel], A, linestyle=linestyle, c=color)
        else:
            ax.scatter( self.C[sel], A, marker=marker, c=color, alpha=0.5)
        ax.scatter( self.C[sel], self.Aobs[sel], marker='.', color=data_color)
        
        ax.set_xlabel(self.model.var_info['C']['name'] + " (" + self.model.var_info['C']['units'] + ")")
        ax.set_ylabel(self.model.var_info['A']['name'] + " (" + self.model.var_info['A']['units'] + ")")
        return ax

    def Plot_A_I( self, x, ox='low', sel=True, T=25, 
                 marker='*', linestyle=None, color=None, data_color='black', 
                 ax=None):
        """Plot the the A/I projection model and data with parameters x,
               in Axes ax .
            For Oxigen os='low' or 'high'           
          Add the selection sel, a boolean array of the 
          size of the data (e.g. a selection over the Light curve experiment in
            conventional data). 
          If sel=True, no additoional selection is used.
          If linestyle is not None use linestyle (e.g. '-') and plot the model with
           lines, instead of using ax.scatter .

           returns ax
        """
        if ax is None:
            _, ax = subplots()
        
        if ox == "low":
            sel = (self.O <  self.lot) * sel
            if color is None:
                color='blue'
        else:
            sel = (self.O >= self.lot) * sel
            if color is None:
                color='green' # High
        
        A, Phi2 = self.model.Eval( C=self.C[sel], I=self.I[sel], O=self.O[sel], T=T, x=x)
        if linestyle is not None:
            ax.plot( self.I[sel], A, linestyle=linestyle, color=color)
        else:
            ax.scatter( self.I[sel], A, marker=marker, color=color, alpha=0.5)
        ### Plot data
        ax.scatter( self.I[sel], self.Aobs[sel], marker='.', color=data_color)

        ax.set_xlabel(self.model.var_info['I']['name'] + " (" + self.model.var_info['I']['units'] + ")")
        ax.set_ylabel(self.model.var_info['A']['name'] + " (" + self.model.var_info['A']['units'] + ")")

        return ax
            
    def Plot_A_proj( self, x, ox='high', sel_A_C=True, sel_A_I=True, T=25, 
                    marker='*', linestyle=None, ax=None):
        """Plot the model and data with parameters x,
           in ax[0] the A/C projection and in ax[1] the A/I projection.
            For Oxigen os='low' or 'high'.
           Add the selections sel_A_C and sel_A_I, boolean arrays of the 
           size of the data (e.g. a selection over the Carbon/Light curve 
            experiment in conventional data). 
           If sel=True, no additoional selection is used.
           
           If linestyle is not None use linestyle (e.g. '-') and plot the model with
           lines, instead of using ax.scatter .

           returns ax
        """
        if ax is None:
            _, ax = subplots( nrows=1, ncols=2, figsize=(12,5))
        self.Plot_A_C( x=x, ox=ox, sel=sel_A_C, T=T, marker=marker, linestyle=linestyle, ax=ax[0])
        self.Plot_A_I( x=x, ox=ox, sel=sel_A_I, T=T, marker=marker, linestyle=linestyle, ax=ax[1])
        
        return ax

    def Plot_Phi2_proj( self, x, ox='low', sel=True, T=25, 
                 marker='*', linestyle=None, color=None, data_color='black', 
                 ax=None):
        """Plot the the Phi2/I projection model and data with parameters x,
               in Axes ax .
            For Oxigen os='low' or 'high'           
          Add the selection sel, a boolean array of the 
          size of the data (e.g. a selection over the Light curve experiment in
            conventional data). 
          If sel=True, no additoional selection is used.
          If linestyle is not None use linestyle (e.g. '-') and plot the model with
           lines, instead of using ax.scatter .

           returns ax
        """
        if not self.Phi2_available:
            print("No Phi2 data available.")
            return ax
        
        if ax is None:
            _, ax = subplots()
        
        if ox == "low":
            sel = (self.O <  self.lot) * sel
            if color is None:
                color='blue'
        else:
            sel = (self.O >= self.lot) * sel
            if color is None:
                color='green' # High
        
        A, Phi2 = self.model.Eval( C=self.C[sel], I=self.I[sel], O=self.O[sel], T=T, x=x)
        if linestyle is not None:
            ax.plot( self.I[sel], Phi2, linestyle=linestyle, color=color)
        else:
            ax.scatter( self.I[sel], Phi2, marker=marker, color=color, alpha=0.5)
        ### Plot data
        ax.scatter( self.I[sel], self.Phi2[sel], marker='.', color=data_color)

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
            if color is None:
                color='blue'
        else:
            sel = (self.O >= self.lot)
            if color is None:
                color='green' # High
        
        ax3d.scatter( self.C[sel], self.I[sel], self.Aobs[sel], color=color)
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
            color1 = "blue"
            color2 = "lightblue"
        else:
            O = self.O_high
            color1 = 'green'
            color2 = "lightgreen"
        
        ax3d = self.PlotData3D(ox=ox, color=color1, ax3d=ax3d)
        X = outer( linspace( C_range[0], C_range[1], num=num), ones(num)) # C
        Y = outer( linspace( I_range[0], I_range[1], num=num), ones(num)).T # C
        A = zeros((num,num))
        for j in range(num):
            A[:,j], Phi2 = self.model.Eval( C=X[:,j], I=Y[:,j], O=O, T=T, x=x)
        ax3d.plot_wireframe( X, Y, A, colors=color2, linewidths=1)
        return ax3d

