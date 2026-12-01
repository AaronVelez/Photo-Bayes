# How photosynthesis models are organized in PhotoBayes

The model registry presents photosynthesis models as a tree of scientific decisions. Each decision node represents a **Registry factor** that asks one question, and each branch is a choice. The first factor groups models according to the measurements used for parameter estimation or calibration. The second factor identifies the biochemical model family. Within the three-limitation Farquhar–von Caemmerer–Berry (FvCB) family, five further factors determine how the model calculates net CO₂ assimilation.

Models on the same branch share the choices made up to that point. An earlier choice can determine which later choices are relevant. For instance, a model that fits the electron transport rate directly has no light-response slope to specify. A model that predicts electron transport from irradiance must specify the efficiency with which incident light drives transport. Each complete path in the registry has a permanent model ID.

| Registry factor | Question | Level and definition\* |
| --- | --- | --- |
| `InstrumentFamily` | What measurements inform parameter inference or calibration? | **`GasExchange`** uses gas exchange only, with net CO₂ assimilation (`A`) as the response. |
| | | `GasExchangeFluor` uses both gas exchange and chlorophyll fluorescence to estimate parameters or calibrate the model. |
| | | `FluorOnly` uses chlorophyll fluorescence alone to estimate parameters or calibrate the model. |
| `ModelFamily` | Which biochemical model predicts assimilation? | `FvCB2Original` is the original FvCB model in which either Rubisco activity or regeneration of ribulose-1,5-bisphosphate (RuBP) is the limiting factor for assimilation. It is in the registry as a historical model. |
| | | **`FvCB3`** adds triose phosphate utilization rate as a third potential limitation (alongside Rubisco activity and RuBP regeneration). |
| `CcMode` | How does the model calculate the CO₂ concentration at the Rubisco carboxylation site? | **`CcEqualsCi`** sets chloroplastic CO₂ (`Cc`) equal to intercellular CO₂ (`Ci`), so the fitted biochemical parameters are apparent. |
| | | `GmFixed` calculates `Cc` using an independently defined, finite value of mesophyll conductance (`gm`). |
| | | `GmFitConst` estimates a single value of `gm` from the data and then uses that value for every observation in the fit. |
| | | `GmFitVar` allows `gm` to vary and estimates it via a model that links conductance to assimilation. |
| `JMode` | How does the model estimate the electron transport rate? | `JParam` fits the electron transport rate (`J`) directly at a given irradiance. |
| | | `JLightRH` predicts `J` from incident irradiance (`I`) via a rectangular hyperbola. The initial slope and the maximum rate determine the shape of the curve. |
| | | **`JLightNRH`** predicts `J` from incident irradiance using a non-rectangular hyperbola. A separate curvature parameter governs the transition to light saturation. |
| | | `JFluorDirect` gets the transport rate directly from the chlorophyll fluorescence measurements via a calibration that links the fluorescence signal to the transport rate required by the model. |
| | | `J2LightRH` predicts electron transport through photosystem II (PSII) from absorbed irradiance using a rectangular hyperbola. |
| | | `J2LightNRH` predicts electron transport through PSII from absorbed irradiance using a non-rectangular hyperbola. |
| `AlphaMode` | How does the model represent light-use efficiency (α)? | `AlphaNotUsed` drops the light-response slope α because `J` is fitted directly or obtained from calibrated fluorescence. |
| | | **`AlphaLumped`** combines the components of light-use efficiency into one effective slope, which can be fixed or estimated. |
| | | `AlphaSplitFixed` represents the individual components of light-use efficiency and holds each at its specified value throughout the fit. |
| | | `AlphaSplitFit` estimates one component from gas exchange with the rest held fixed. With fluorescence, it can estimate several components if the observations can distinguish between their effects. |
| `KineticsMode` | Which Rubisco kinetic parameters can the model fit actually estimate? | **`LitTemp`** fixes the 25 °C reference values for Rubisco's Michaelis constants for CO₂ (`Kc`) and O₂ (`Ko`) and for the CO₂ compensation point in the absence of mitochondrial respiration (Γ\*). It also fixes their activation energies. Both sets of values use literature values by default. |
| | | `InferConstants` estimates the kinetic parameters' reference values while holding the activation energies constant. |
| | | `InferActivation` estimates the activation energies that govern the temperature response, holding the kinetic parameters' reference values constant. |
| | | `InferBoth` allows the fit to determine both the kinetic parameters' reference values and their activation energies. |
| `PhotorespiratoryExportMode` | How much photorespiratory carbon can escape the return pathway? | **`PRClosed`** sets carbon export to other pathways to zero. Normal photorespiratory CO₂ release still takes place. |
| | | `PRSerineExport` allows up to 75% of the glycolate carbon to exit the pathway as serine. All other export routes remain shut. |

\* Not all registered models have been implemented yet.

## GEX-018 as a worked example

The seven levels highlighted in the table define **GEX-018**. The path below lists them in model registry order. The corresponding Python class is `GEX_018`.

```text
GasExchange
└── FvCB3
    └── CcEqualsCi
        └── JLightNRH
            └── AlphaLumped
                └── LitTemp
                    └── PRClosed   [GEX-018]
```

`AlphaLumped` supplies α, which is the initial slope of `J` versus `I` in `JLightNRH`. α is the product of leaf absorptance, the fraction of absorbed light that goes to PSII, and the maximum PSII quantum yield.

For each observation, GEX-018 predicts net CO₂ assimilation as the **minimum** of three potential rates limited by Rubisco (`Ac`), electron transport (`Aj`), and triose phosphate utilization (`Ap`).

`LitTemp` fixes the 25 °C reference constants and their activation energies. The evaluated Rubisco constants `Kc` and `Ko` are temperature dependent. The CO₂ compensation point in the absence of mitochondrial respiration, Γ\* (`Gs` in Python), is temperature dependent and also a function of O₂ mole fraction. Under `PRClosed`, carbon export to other pathways is zero, and the equations for `Ac` and `Aj` use Γ\* to account for the CO₂ released during photorespiration. For a full description of GEX-018, see [Manuscript citation](../README.md#manuscript-citation).

## Why Photo-Bayes uses classes

The Python class hierarchy in PhotoBayes tells you which models share the same equations and where their assumptions diverge. `FvCB3` is the class that defines the common rule for combining the three limiting rates. If you want to check a particular choice (say `JLightNRH`), you simply go to the class of that name. That class will contain the light-response equation along with its `Jmax` and curvature (`th`) parameters. A correction to that equation will be applicable to every model that inherits it.

## How GEX-018 inherits its equations

Follow the triangles from `GEX_018` to its two immediate base classes. `PRClosed` provides the equations for `Aj` and `Ap` when photorespiratory export is zero. `LitTemp` takes its Rubisco kinetics from `RubiscoKinetics` and its light response from `AlphaLumped`. The dotted arrow indicates that a `PhotoBayes` fitting object will receive an instance of `GEX_018`. See [PHB_FvCB.py](../PHB_FvCB.py) and [PhotoBayes.py](../PhotoBayes.py).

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

`PhotoBayes.loglikelihood` calls `self.model.Eval(...)` on the model that it has. For a `GEX_018` instance, this is `FvCB3.Eval`, which in turn calls `FvCB3.Components`. Inside `Components`, `self` refers to the `GEX_018` instance. Its call to `self.J(I)` therefore makes a call to `JLightNRH.J`, which gets α from `AlphaLumped.LightEfficiency`.

`Components` uses `RubiscoKinetics.Kinetics` for the kinetic terms and `CcEqualsCi.Cc` for the CO₂ concentration at Rubisco. It then takes the minimum of the rates from `FvCB3.Ac`, `PRClosed.Aj` and `PRClosed.Ap` to give the net assimilation for each observation.

For a guided fit using the PhotoBayes tool, follow [Fit one wheat plant with PhotoBayes](../Example/README.md).
