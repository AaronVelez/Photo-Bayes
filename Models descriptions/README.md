# GEX-018 in Photo-Bayes

| Registry factor | Question | Other choices in the registry | GEX-018 choice |
| --- | --- | --- | --- |
| `InstrumentFamily` | Which measurements inform the fit? | Combine gas exchange with chlorophyll fluorescence. A fluorescence-only family is reserved for future work. | `GasExchange` fits net CO₂ assimilation (`A`) from gas exchange alone. |
| `ModelFamily` | Which biochemical model predicts assimilation? | The original two-limitation model is a historical reference. The Christen, Capella and Vélez (CCV) family is reserved for future work. | `FvCB3` uses the three-limitation Farquhar–von Caemmerer–Berry model. |
| `CcMode` | Which CO₂ concentration enters the biochemical equations? | Calculate chloroplastic CO₂ with finite mesophyll conductance. Its value can be supplied, fitted as a constant, or allowed to vary in a coupled model. | `CcEqualsCi` uses intercellular CO₂ at Rubisco (`Cc = Ci`), so fitted biochemical parameters are apparent. |
| `JMode` | How is the electron transport rate (`J`) obtained? | Fit `J` at a given irradiance or use a rectangular hyperbola. With fluorescence, derive a rate from calibrated measurements or model a photosystem II (PSII) light response. | `JLightNRH` uses a non-rectangular hyperbola to predict `J` from incident irradiance (`I`). |
| `AlphaMode` | How is light-use efficiency (α) represented? | Some formulations use no explicit α. Others split α into components and either fix all of them or estimate those the data can distinguish. | `AlphaLumped` uses one effective α for electron transport. |
| `KineticsMode` | Which Rubisco kinetic quantities are estimated? | Estimate the reference constants, their activation energies, or both. | `LitTemp` fixes both sets at literature values. |
| `PhotorespiratoryExportMode` | Can photorespiratory carbon be diverted to another pathway? | Allow a fraction of the carbon to leave as serine. | `PRClosed` sets export to zero. |

`GEX-018` is the scientific registry identifier for this path. `GEX_018` is the class to import in Python.

```text
GasExchange
└── FvCB3
    └── CcEqualsCi
        └── JLightNRH
            └── AlphaLumped
                └── LitTemp
                    └── PRClosed   [GEX-018]
```

The choice of `JLightNRH` makes the next decision meaningful. A light-response curve needs an efficiency that relates incident photons to electron transport. `AlphaLumped` combines leaf absorptance, the fraction of absorbed light reaching PSII, and the maximum PSII quantum yield into one initial slope, α. A model that fits `J` directly has no light-response slope to specify.

For each observation, GEX-018 predicts the **minimum** of three net assimilation rates, limited respectively by Rubisco (`Ac`), electron transport (`Aj`), and triose phosphate utilization (`Ap`). `LitTemp` fixes the 25 °C reference constants and their activation energies. The evaluated Rubisco constants `Kc` and `Ko` vary with leaf temperature, and the photorespiratory CO₂ compensation point Γ\* (`Gs`) varies with both temperature and oxygen. Under `PRClosed`, ordinary photorespiratory CO₂ loss still enters `Ac` and `Aj` through Γ\*. The manuscript gives the detailed equations and is listed under [Manuscript citation](../README.md#manuscript-citation).

## How one t-walk proposal reaches the equations

In the Python inheritance diagram, a triangle points to a direct base class. `LitTemp(RubiscoKinetics, AlphaLumped)` joins the kinetic and light responses. `GEX_018(PRClosed, LitTemp)` adds the closed-export rates. The dotted arrow shows how the fitting object receives the model and stores it as `fit.model`. See [PHB_FvCB.py](../PHB_FvCB.py) and [PhotoBayes.py](../PhotoBayes.py).

```mermaid
classDiagram
    direction TB
    PhotoBayesModel <|-- GasExchange
    GasExchange <|-- FvCB3
    FvCB3 <|-- CcEqualsCi
    CcEqualsCi <|-- JLightNRH
    JLightNRH <|-- AlphaLumped
    RubiscoKinetics <|-- LitTemp
    AlphaLumped <|-- LitTemp
    PRClosed <|-- GEX_018
    LitTemp <|-- GEX_018
    PhotoBayes ..> GEX_018 : receives an instance of
```

### Once, at construction

Constructing `GEX_018` selects the equations and sets the reference parameter values. `model.par` specifies which parameters are free and their order in a proposal. `PhotoBayes` stores aligned arrays for intercellular CO₂ (`C`), incident irradiance (`I`, from `Qin`), oxygen (`O`), and leaf temperature (`T`, measured per row when `T_ref=None`). It keeps the observed assimilation and its measurement-error standard deviation (`Error` for P35L4C). It builds an independent uniform prior and support check for each free parameter, then passes `Energy` and `Supp` to the t-walk, the Markov chain Monte Carlo (MCMC) sampler.

### For each proposal

For a proposed vector `x` inside the prior support, the calls are `PhotoBayes.Energy` → `PhotoBayes.loglikelihood` → `FvCB3.Eval` → `FvCB3.Components`. The likelihood makes one vectorized call to `model.Eval` for all measurement rows.

1. In `Components`, `PhotoBayesModel.TranslatePars(x)` assigns each value in `x` to the attribute named by `model.par`. `RubiscoKinetics.Kinetics(T, O)` recalculates the temperature responses and scales Γ\* by `O / O_ref`. `CcEqualsCi.Cc(C)` supplies the intercellular CO₂ vector.
2. `JLightNRH.J(I)` takes its efficiency from `AlphaLumped.LightEfficiency()` and returns one electron transport rate per row. `FvCB3.Ac` computes the Rubisco-limited rate, `PRClosed.Aj` uses `J` for the electron-transport-limited rate, and `PRClosed.Ap` supplies the triose-phosphate-limited rate.
3. `Components` broadcasts `Ap` across the rows and calls `FvCB3._minimum` to obtain `A` element by element. Every row uses the same equations, so the limiting process can differ between rows without a search through the model tree.
4. `Eval` returns `A` and a diagnostic, `J/I` (called `Phi2` in the code and set to zero in darkness). `GasExchange.uses_fluorescence` is `False`, so only `A` enters the likelihood. `PhotoBayes.loglikelihood` divides each assimilation residual by its measurement-error standard deviation and sums the Gaussian log-likelihood terms up to an additive constant. `Energy` returns the negative sum of that log likelihood and `PhotoBayes.logprior(x)`.

## Evaluate GEX-018 for one wheat plant

By default, `model.par` lists the six free parameters in this order.

| Key | Physiological meaning |
| --- | --- |
| `Vmax` | Maximum Rubisco carboxylation capacity (apparent Vcmax). |
| `Rd` | Mitochondrial respiratory CO₂ release in the light. |
| `al` | Effective electron transport efficiency per incident photon (α). |
| `th` | Curvature of the electron transport response to light (θ). |
| `Jmax` | Maximum electron transport capacity at saturating light. |
| `Tp` | Maximum rate of triose phosphate utilization. |

Run this block from the repository root. It evaluates one proposal at the model’s reference values. The extra call to `Components` exposes the three rates so you can check the prediction for every row.

```python
import numpy as np

from PHB_FvCB import GEX_018
from PhotoBayes import PhotoBayes
from ReadData import ReadEly

data = ReadEly("P35L4C")
model = GEX_018()
fit = PhotoBayes(data, model, T_ref=None)

metadata = model.ModelMetadata()
print(metadata["model_id"], metadata["factors"])
assert metadata["likelihood_observables"] == ["A"]
x = np.array([model.var_info[name]["ref_val"] for name in model.par])

A, j_over_i = model.Eval(fit.C, fit.I, fit.O, fit.T, x)
parts = model.Components(fit.C, fit.I, fit.O, fit.T, x)
assert len(data) == 77
assert A.shape == j_over_i.shape == (len(data),)
minimum = np.minimum.reduce([parts["Ac"], parts["Aj"], parts["Ap"]])
np.testing.assert_array_equal(A, minimum)

energy = fit.Energy(x)
assert np.isfinite(energy)
print(f"{A.size} predictions, reference energy {energy:.3f}")
```

`A[i]` is the predicted net assimilation for `data.iloc[i]`, in the original measurement order. With the class defaults, the last line reads `77 predictions, reference energy 7906.023`. For the manuscript’s prior bounds, starting values, and full MCMC chain, follow [Fit one wheat plant with PhotoBayes](../Example/README.md#3-configure-the-model).

## Extending the model

1. Identify the process that changes and find the ancestor that already supplies the common calculation. For the response of electron transport to light, `FvCB3.Components` already prepares the inputs and combines the rates. `JLightNRH` inherits that calculation through `CcEqualsCi` and implements `J`.

2. Implement the method that the ancestor calls. `FvCB3.Components` passes the irradiance vector to `JLightNRH.J(self, I, al=None, Jmax=None, th=None)`. On this call the method takes the light-response parameters from the model.

   ```python
   I = _nonnegative(I, 'I')
   al = self.LightEfficiency() if al is None else al
   Jmax = self.Jmax if Jmax is None else Jmax
   th = self.th if th is None else th
   ```

   `AlphaLumped.LightEfficiency` returns `self.al`. After validating the three scalars, `J` computes the smaller root of the non-rectangular hyperbola element by element. The returned vector has the same shape as `I`.

   ```python
   high = np.maximum(al*I, Jmax)
   low = np.minimum(al*I, Jmax)
   ratio = np.divide(low, high, out=np.zeros_like(high), where=high != 0)
   return low * (2 / (1 + ratio + np.sqrt((1-ratio)**2 + 4*(1-th)*ratio)))
   ```

3. Declare the factor and parameters that the class contributes. The `JLightNRH` constructor uses `_contribute` to add its definitions and `super()` to forward them.

   ```python
   def __init__(self, **kwargs):
       super().__init__(**_contribute(kwargs, factors={'JMode': 'JLightNRH'}, variables={
           'Jmax': _variable(r'$J_{max}$', (0., 300), 200, r'$\mu$mol m$^{-2}$ s$^{-1}$',
                             'Maximum electron transport capacity'),
           'th': _variable(r'$\theta$', (0., 1), .85, '', 'NRH curvature factor')},
           parameters=('Jmax', 'th'), estimable=('Jmax', 'th')))
   ```

   `variables` supplies the metadata, including bounds and reference values. `parameters` declares attributes to initialize and `estimable` identifies which may appear in `par`. Each constructor passes its contributions to the next one. `PhotoBayesModel` applies the instance’s `var_info` overrides and validates the selected `par`.

4. Compose the concrete class and check its methods at the call site. `GEX_018(PRClosed, LitTemp)` declares `model_id = 'GEX-018'` and the default parameter order. In `FvCB3.Components`, `J = self.J(I)` supplies the irradiance, and `Aj = self.Aj(Cc, O, Gs, J, self.Rd)` passes the result to `PRClosed.Aj`. `FvCB3.Phi2` also consumes `J` for the diagnostic. Check the arguments whenever an equation changes. For example, `Components` calls `self.Ap(self.Tp, self.Rd)`. If a new formulation of `Ap` uses `Cc`, its signature must accept that vector and its callers must supply it.

If the equations already describe the experiment, configure an instance of the existing class at construction. Choose the free parameters with `par` and set their prior bounds or a parameter’s reference value with `var_info`. For example, to fix α at 0.30 throughout a fit, omit `al` from `par` and supply its value through `var_info`.

```python
fixed_model = GEX_018(
    par=[name for name in model.par if name != "al"],
    var_info={"al": {"ref_val": 0.30}},
)
fixed = fixed_model.ModelMetadata()
assert fixed["fixed_parameters"]["al"] == 0.30
assert fixed["factors"]["AlphaMode"] == "AlphaLumped"
assert fixed["model_id"] == "GEX-018"
```

Pass `fixed_model` to `PhotoBayes` to fit the other five parameters. Each proposal then uses the supplied α in the same light-response equation.
