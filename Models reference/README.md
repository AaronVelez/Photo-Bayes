# How photosynthesis models are organized in PhotoBayes

This PhotoBayes model reference shows how the registry organizes photosynthesis models into a tree of scientific decisions. Each decision node represents a **Registry factor** that asks one question, and each branch is a choice. The first factor groups models according to the measurements used for parameter estimation or calibration. The second factor identifies the biochemical model family. Within the three-limitation Farquhar–von Caemmerer–Berry (FvCB) family, five further factors determine how the model calculates net CO₂ assimilation.

Models on the same branch share the choices made up to that point. An earlier choice can determine which later choices are relevant. For instance, a model that fits the electron transport rate directly has no light-response slope to specify. A model that predicts electron transport from irradiance must specify the efficiency with which incident light drives transport. Each complete path in the registry has a permanent model ID.

<table>
  <thead>
    <tr>
      <th scope="col">Registry factor</th>
      <th scope="col">Question</th>
      <th scope="col">Levels and definitions*</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>InstrumentFamily</code></td>
      <td>What measurements inform parameter inference or calibration?</td>
      <td>
        <ul>
          <li><strong><code>GasExchange</code></strong> uses gas exchange only, with net CO₂ assimilation (<code>A</code>) as the response.</li>
          <li><code>GasExchangeFluor</code> uses both gas exchange and chlorophyll fluorescence to estimate parameters or calibrate the model.</li>
          <li><code>FluorOnly</code> uses chlorophyll fluorescence alone to estimate parameters or calibrate the model.</li>
        </ul>
      </td>
    </tr>
    <tr>
      <td><code>ModelFamily</code></td>
      <td>Which biochemical model predicts assimilation?</td>
      <td>
        <ul>
          <li><code>FvCB2Original</code> is the original FvCB model in which either Rubisco activity or regeneration of ribulose-1,5-bisphosphate (RuBP) is the limiting factor for assimilation. It is in the registry as a historical model.</li>
          <li><strong><code>FvCB3</code></strong> adds triose phosphate utilization rate as a third potential limitation (alongside Rubisco activity and RuBP regeneration).</li>
        </ul>
      </td>
    </tr>
    <tr>
      <td><code>CcMode</code></td>
      <td>How does the model calculate the CO₂ concentration at the Rubisco carboxylation site?</td>
      <td>
        <ul>
          <li><strong><code>CcEqualsCi</code></strong> sets chloroplastic CO₂ (<code>Cc</code>) equal to intercellular CO₂ (<code>Ci</code>), so the fitted biochemical parameters are apparent.</li>
          <li><code>GmFixed</code> calculates <code>Cc</code> using an independently defined, finite value of mesophyll conductance (<code>gm</code>).</li>
          <li><code>GmFitConst</code> estimates a single value of <code>gm</code> from the data and then uses that value for every observation in the fit.</li>
          <li><code>GmFitVar</code> allows <code>gm</code> to vary and estimates it via a model that links conductance to assimilation.</li>
        </ul>
      </td>
    </tr>
    <tr>
      <td><code>JMode</code></td>
      <td>How does the model estimate the electron transport rate?</td>
      <td>
        <ul>
          <li><code>JParam</code> fits the electron transport rate (<code>J</code>) directly at a given irradiance.</li>
          <li><code>JLightRH</code> predicts <code>J</code> from incident irradiance (<code>I</code>) via a rectangular hyperbola. The initial slope and the maximum rate determine the shape of the curve.</li>
          <li><strong><code>JLightNRH</code></strong> predicts <code>J</code> from incident irradiance using a non-rectangular hyperbola. A separate curvature parameter governs the transition to light saturation.</li>
          <li><code>JFluorDirect</code> gets the transport rate directly from the chlorophyll fluorescence measurements via a calibration that links the fluorescence signal to the transport rate required by the model.</li>
          <li><code>J2LightRH</code> predicts electron transport through photosystem II (PSII) from absorbed irradiance using a rectangular hyperbola.</li>
          <li><code>J2LightNRH</code> predicts electron transport through PSII from absorbed irradiance using a non-rectangular hyperbola.</li>
        </ul>
      </td>
    </tr>
    <tr>
      <td><code>AlphaMode</code></td>
      <td>How does the model represent light-use efficiency (α)?</td>
      <td>
        <ul>
          <li><code>AlphaNotUsed</code> drops the light-response slope α because <code>J</code> is fitted directly or obtained from calibrated fluorescence.</li>
          <li><strong><code>AlphaLumped</code></strong> combines the components of light-use efficiency into one effective slope, which can be fixed or estimated.</li>
          <li><code>AlphaSplitFixed</code> represents the individual components of light-use efficiency and holds each at its specified value throughout the fit.</li>
          <li><code>AlphaSplitFit</code> estimates one component from gas exchange with the rest held fixed. With fluorescence, it can estimate several components if the observations can distinguish between their effects.</li>
        </ul>
      </td>
    </tr>
    <tr>
      <td><code>KineticsMode</code></td>
      <td>Which Rubisco kinetic parameters can the model fit actually estimate?</td>
      <td>
        <ul>
          <li><strong><code>LitTemp</code></strong> fixes the 25 °C reference values for Rubisco's Michaelis constants for CO₂ (<code>Kc</code>) and O₂ (<code>Ko</code>) and for the CO₂ compensation point in the absence of mitochondrial respiration (Γ*). It also fixes their activation energies. Both sets of values use literature values by default.</li>
          <li><code>InferConstants</code> estimates the kinetic parameters' reference values while holding the activation energies constant.</li>
          <li><code>InferActivation</code> estimates the activation energies that govern the temperature response, holding the kinetic parameters' reference values constant.</li>
          <li><code>InferBoth</code> allows the fit to determine both the kinetic parameters' reference values and their activation energies.</li>
        </ul>
      </td>
    </tr>
    <tr>
      <td><code>PhotorespiratoryExportMode</code></td>
      <td>How much photorespiratory carbon can escape the return pathway?</td>
      <td>
        <ul>
          <li><strong><code>PRClosed</code></strong> sets carbon export to other pathways to zero. Normal photorespiratory CO₂ release still takes place.</li>
          <li><code>PRSerineExport</code> allows up to 75% of the glycolate carbon to exit the pathway as serine. All other export routes remain shut.</li>
        </ul>
      </td>
    </tr>
  </tbody>
</table>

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

For each observation, GEX-018 predicts net CO₂ assimilation as the minimum of three potential rates limited by Rubisco (`Ac`), electron transport (`Aj`), and triose phosphate utilization (`Ap`).

`LitTemp` fixes the 25 °C reference constants and their activation energies. The evaluated Rubisco constants `Kc` and `Ko` are temperature dependent. The CO₂ compensation point in the absence of mitochondrial respiration, Γ\* (`Gs` in Python), is temperature dependent and also a function of O₂ mole fraction. Under `PRClosed`, carbon export to other pathways is zero, and the equations for `Ac` and `Aj` use Γ\* to account for the CO₂ released during photorespiration. For a full description of GEX-018, see [Manuscript citation](../README.md#photobayes-manuscript-citation).

## Photo-Bayes Python classes

The Python class hierarchy in PhotoBayes tells you which models share the same equations and where their assumptions diverge. `FvCB3` is the class that defines the common rule for combining the three limiting rates. If you want to check a particular choice (say `JLightNRH`), you simply go to the class of that name. That class will contain the light-response equation along with its `Jmax` and curvature (`th`) parameters. A correction to that equation will be applicable to every model that inherits it.

## How GEX-018 inherits its equations

`PhotoBayesModel` is the **base class** for photosynthesis models. It defines the inputs and outputs of `Eval`. The actual equations used to predict assimilation are provided by the class's descendants. Each solid arrow in the diagram goes from a parent class to its immediate child. See [PhotoBayes.py](../PhotoBayes.py).

```mermaid
flowchart TB
    Base[["PhotoBayesModel<br/>model base class"]]
    Gas["GasExchange"]
    Fv["FvCB3"]
    Cc["CcEqualsCi"]
    J["JLightNRH"]
    Alpha["AlphaLumped"]
    Lit["LitTemp"]
    Rubisco{{"RubiscoKinetics<br/>shared kinetics mixin"}}
    PR{{"PRClosed<br/>photorespiratory export mixin"}}
    GEX(["GEX_018<br/>concrete model"])
    Fit["PhotoBayes<br/>model fitting"]

    Base --> Gas --> Fv --> Cc --> J --> Alpha --> Lit --> GEX
    Rubisco --> Lit
    PR --> GEX
    Fit -.->|uses an instance of| GEX

    style Base stroke-width:4px,font-weight:bold
```

`GasExchange` inherits from `PhotoBayesModel` and uses net CO₂ assimilation as the response for fitting. Its child `FvCB3` defines the Rubisco-limited rate (`Ac`) and implements `Eval`. The `Eval` method calls `Components`, which then calculates net assimilation for each observation as the minimum of `Ac`, `Aj`, and `Ap`.

`CcEqualsCi` extends `FvCB3` by setting chloroplastic CO₂ equal to intercellular CO₂. Its child `JLightNRH` defines the non-rectangular hyperbola which predicts the electron transport (`J`) from irradiance. `AlphaLumped` inherits this equation and provides its initial slope α via `LightEfficiency`.

The hexagons are mixins (base classes) that provide a particular bit of the model via multiple inheritance. `RubiscoKinetics` uses `FvCB3.TempResponse` to adjust `Kc`, `Ko`, and Γ\* (`Gs` in Python) for temperature. Its `Kinetics` method also scales Γ\* with oxygen mole fraction. `LitTemp` inherits the temperature-dependent kinetics from `RubiscoKinetics` and the light response from `AlphaLumped`. It maintains the 25 °C reference values and the activation energies as fixed during the fit.

The `PRClosed` mixin defines the equations for `Aj` and `Ap` when photorespiratory carbon export is zero. It also supplies `Tp`, the maximum triose phosphate utilization capacity used to calculate `Ap`. In the registry path for GEX-018, the choice of Rubisco kinetics (`LitTemp`) comes immediately before the choice of photorespiratory export mode (`PRClosed`). The concrete Python class `GEX_018` inherits directly from both. See [PHB_FvCB.py](../PHB_FvCB.py).

The dotted arrow shows how `PhotoBayes` makes use of an instance of `GEX_018` during the fitting process. Its `loglikelihood` method invokes the model’s inherited `Eval` method and compares the predicted net assimilation against the observations. The worked example is the application of this model to gas exchange data from a single wheat plant. [Fit a single wheat plant using PhotoBayes](../Example/README.md).
