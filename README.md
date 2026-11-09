# Photo-Bayes

## Description

Photo-Bayes provides Bayesian inference of photosynthetic model parameters using Farquhar–von Caemmerer–Berry (FvCB) models and the t-walk Markov chain Monte Carlo (MCMC) sampler. It includes tools for loading gas-exchange observations, estimating parameters, and visualizing fitted curves and posterior uncertainty.

## Releases

| Release | Description | Release date |
| --- | --- | --- |
| [v1.0.0-beta-0](https://github.com/AaronVelez/Photo-Bayes/releases/tag/v1.0.0-beta-0) | Initial beta release | 24 / Sep / 2026 |
| [v1.0.0-beta-1](https://github.com/AaronVelez/Photo-Bayes/releases/tag/v1.0.0-beta-1) | Beta release with plotting utilities | 05 / Oct / 2026 |

## Code

The code is organized into the following modules:

- [PhotoBayes.py](PhotoBayes.py): inference engine, priors, likelihood, MCMC execution, diagnostics, and saving/loading numerical results.
- [PHB_FvCB.py](PHB_FvCB.py): FvCB photosynthesis models and fitted-curve plotting.
- [ReadData.py](ReadData.py): readers and preprocessing helpers for the supported experimental data formats.
- [pyplotfuncmc.py](pyplotfuncmc.py) and [plotstyle.py](plotstyle.py): posterior uncertainty plots and shared figure styling.

### Environment

From the repository root, create and activate the environment defined in [environment.yml](environment.yml):

```shell
conda env create --file environment.yml --no-default-packages
conda activate photo_bayes
python -m pip check
python -c "import PhotoBayes, PHB_FvCB, ReadData, plotstyle, pyplotfuncmc"
```

The specification pins Python and runtime package versions from the working `data_science_global` environment. Conda packages come from `conda-forge`; pip installs `pytwalk` 2.0.1 from its official CIMAT wheel with a SHA-256 checksum. Environment creation requires Internet access.

Validation has used `data_science_global` on Windows x86-64. Fresh-environment solving and installation remain unverified because the local Conda dry run encountered a package-cache permission error. Linux and macOS have not been validated. The file specifies runtime versions; it does not lock every transitive dependency or binary build.

## Model framework

Model identifiers and factor combinations follow `models.tex` in the companion
Photo-Bayes paper repository, which is the authoritative model registry.
GEX-018 is the canonical reference model.

The shared factors are GasExchange / FvCB3 / CcEqualsCi / JLightNRH /
AlphaLumped / PRClosed. The implemented kinetics modes are LitTemp and
InferConstants. LitTemp fixes the reference constants; InferConstants allows
inference of `Kc_P25`, `Ko_P25` and `Gs_P25`. Activation energies remain fixed
in both modes. The models use only assimilation
in the likelihood, even when fluorescence columns exist, and scale Γ* by
`O/O_ref` (default `O_ref=210` mmol/mol).

The shared implementation follows this inheritance tree. `RubiscoKinetics`
supplies kinetics to both branches; `PRClosed` supplies `Aj` and `Ap` to both
leaves. Cooperative initialization completes all parameter contributions before
validating `par`; metadata belongs to each instance.

```text
PhotoBayesModel → GasExchange → FvCB3 → CcEqualsCi → JLightNRH → AlphaLumped
                                                              ├─ LitTemp → GEX_018 + PRClosed
                                                              └─ InferConstants
```

`Eval(C, I, O, T, x)` returns assimilation and a `J/I` diagnostic, zero in
darkness, which is not calibrated fluorescence. `C`, `I`, `O` are equal-length
one-dimensional vectors; `T` is scalar or a matching vector in °C.
`PlotComponents` uses the same calculations as `Eval`:

```text
Cc = Ci = C
Ac = Vmax*(Cc-Gs)/(Cc + Kc*(1 + O/Ko)) - Rd
Aj = J*(Cc-Gs)/(4*Cc + 8*Gs) - Rd
Ap = 3*Tp - Rd
A = min(Ac, Aj, Ap)
P(T) = P25 * exp[(E/R)*(1/298.15 - 1/(T + 273.15))]
Gs(T,O) = TempResponse(Gs_P25, Gs_E, T) * O/O_ref
```

`Tp` denotes maximum TPU capacity (Tpmax). No thermal responses are added to
`Vmax`, `Jmax`, `Tp` or `Rd`. NRH uses a stable smaller root, including its RH
limit at `th=0` and zero transport in darkness or with zero capacity. Invalid
inputs and singularities raise errors without arbitrary denominator offsets.

The default parameter order follows the table below. The canonical model
estimates the first six parameters; InferConstants also makes the three reference
constants available for inference. The intervals are configurable operational
priors, not prescriptions of the model catalogue.

| Parameter | Initial value | Uniform interval | Fixed activation energy |
| --- | ---: | --- | --- |
| Vmax | 100 | [50, 150] | — |
| Rd | 1.5 | [0, 10] | — |
| al | 0.35 | [0, 1] | — |
| th | 0.85 | [0, 1] | — |
| Jmax | 200 | [0, 300] | — |
| Tp | 10 | [0, 15] | — |
| Kc_P25 | 404.9 | [250, 900] | Kc_E = 79430 J/mol |
| Ko_P25 | 278.4 | [100, 500] | Ko_E = 36380 J/mol |
| Gs_P25 | 42.75 | [0, 100] | Gs_E = 37830 J/mol |

Kinetic defaults use the apparent, Ci-based Bernacchi et al. (2001), Table 1 set
at 25 °C. `C`, `Kc` and `Gs` use µmol/mol; `O`, `O_ref` and `Ko` use mmol/mol.
`Gs_P25` is defined at the positive oxygen reference `O_ref`. Energies use J/mol
with `scipy.constants.R`; partial pressures are not converted implicitly.
`Kc` and `Ko` depend on temperature, not directly on oxygen.

Explicit `par` subsets and ordering are supported; omitted parameters keep their
fixed values. Energies and derived `Kc`, `Ko`, `Gs` cannot be estimated. Configure
priors before creating `PhotoBayes`, for example:

```python
from PHB_FvCB import GEX_018

model = GEX_018(par=['Vmax', 'Tp'], Ko_P25=310., O_ref=210.)
model.al = 0.32
model.var_info['Vmax']['supp'] = [60., 140.]
# fit = PhotoBayes(data, model, T_ref=None)
```

Version-2 archives record the registered `model_id`, an `is_canonical` flag,
all seven factors, parameter order,
fixed kinetic configuration with units/references, variable metadata and priors.
Loading checks the model class, registered identity and parameter order.
Models reject unidentified text-only chains unless explicitly loaded with
`allow_unverified=True`; these retain an unverified-source marker.

## Example

This example fits the CO₂ response (A–Ci) and light-response (A–I) curves together for one plant. [Example/example_curve.csv](Example/example_curve.csv) is an unchanged, renamed copy of the prepared P9L12E observations from the companion Photo-Bayes paper repository. It contains 67 A–Ci observations and 10 A–I observations, with their measurement errors and original provenance columns.

The input columns used here are:

| Column | Meaning | Units or values |
| --- | --- | --- |
| `A` | Net CO₂ assimilation rate | μmol CO₂ m⁻² s⁻¹ |
| `C` | Intercellular CO₂ mole fraction (Ci) | μmol CO₂ mol⁻¹ air |
| `Qin` | Incident photosynthetic photon flux density | μmol photons m⁻² s⁻¹ |
| `O` | Oxygen mole fraction | mmol O₂ mol⁻¹ air |
| `Error` | Standard deviation of the assimilation observation error | Same units as `A` |
| `curve_type` | Experimental curve identifier | `A-Ci` or `A-I` |

The file also stores leaf temperature `T` in °C. Measured temperatures range from approximately 24.986 to 25.029 °C; this introductory example assumes a fixed temperature of 25 °C. `GEX_018` assumes chloroplastic CO₂ equals intercellular CO₂ (Cc = Ci). Use `T_ref=None` to evaluate each observation at its measured temperature. The supplied `Error` values are used directly.

Run the following code with the repository root as the working directory and the environment active. For example, save the block as `run_example.py` in the repository root and run `python run_example.py`. It infers `Vmax` (Vcmax), `Rd`, `al` (α), `th` (θ), `Jmax`, and `Tp` using the model's default independent uniform priors.

```python
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from PHB_FvCB import GEX_018
from PhotoBayes import PhotoBayes

np.random.seed(2026)
data = pd.read_csv('Example/example_curve.csv', float_precision='round_trip')
output = Path('runs/example')
output.mkdir(parents=True, exist_ok=True)

model = GEX_018(par=['Vmax', 'Rd', 'al', 'th', 'Jmax', 'Tp'])
fit = PhotoBayes(data, model, T_ref=25.0)
burn_in = 20_000
fit.RunMCMC(
    T=100_000, burn_in=burn_in,
    fnam=str(output / 'example_Output.csv'),
)

posterior = fit.ptw.Output[burn_in:]
samples = posterior[:, :-1]  # The last column stores posterior energy.
summary = pd.DataFrame({
    'mean': samples.mean(axis=0),
    'median': np.median(samples, axis=0),
    '2.5%': np.quantile(samples, 0.025, axis=0),
    '97.5%': np.quantile(samples, 0.975, axis=0),
}, index=model.par)
print(summary.round(3))

map_estimate = samples[np.argmin(posterior[:, -1])]
is_carbon = data['curve_type'].eq('A-Ci').to_numpy()
is_light = data['curve_type'].eq('A-I').to_numpy()
# Use the effective observations and the same oxygen filter as the panels.
high_oxygen = fit.O >= fit.lot
light_selection = is_light & high_oxygen
carbon_selection = is_carbon & high_oxygen
# Sort whole pairs and collapse only exactly identical duplicates.
light_pairs = np.unique(np.column_stack((fit.I[light_selection], fit.C[light_selection])), axis=0)
carbon_pairs = np.unique(np.column_stack((fit.C[carbon_selection], fit.I[carbon_selection])), axis=0)
for pairs in (light_pairs, carbon_pairs):
    if len(pairs) < 2 or np.any(np.diff(pairs[:, 0]) <= 0):
        raise ValueError('Each curve needs distinct independent values without conflicting conditions.')

def Ci_de_I(I):
    return np.interp(I, light_pairs[:, 0], light_pairs[:, 1], left=np.nan, right=np.nan)

def I_de_Ci(Ci):
    return np.interp(Ci, carbon_pairs[:, 0], carbon_pairs[:, 1], left=np.nan, right=np.nan)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fit.Plot_A_proj(
    x=map_estimate, ox='high', sel_A_C=is_carbon, sel_A_I=is_light,
    T=25.0, ax=axes, show_model=False,
)
model.PlotResult(
    est=map_estimate, sample=samples[::max(1, len(samples) // 500)],
    T=25.0, O=float(data['O'].iloc[0]),
    LC_C=Ci_de_I, CC_I=I_de_Ci,
    Cmin=float(carbon_pairs[0, 0]), Cmax=float(carbon_pairs[-1, 0]),
    Imin=float(light_pairs[0, 0]), Imax=float(light_pairs[-1, 0]),
    ax=axes, estimate_label='MAP',
)
fig.savefig(output / 'example_fit.png', dpi=150)
fit.figures['trace'].savefig(output / 'example_trace.png', dpi=150)
plt.show()
```

The printed table reports posterior means, medians, and the bounds of central 95% credible intervals for each parameter. The two figure panels show observations, the fitted curve at the sampled maximum a posteriori (MAP) estimate, a thin solid violet posterior median and viridis posterior uncertainty bands. The orange MAP curve uses 3.5/4.5 pt dashes and a 0.75 pt line drawn in front of the median; the median is 0.4 pt with no outline. The legend identifies observations and MAP; the interval scale identifies the median. The gradient runs from violet at the median to yellow at the outer central 95% interval (P2.5-P97.5), with opaque colors below the observations and curves. These bands do not include additional observation noise.

The example linearly interpolates measured Ci as a function of I for the light curve, and measured I as a function of Ci for the carbon curve. Predictions stay within each selected observed range, including a positive light minimum when present. Only the conditions are interpolated: `Eval` computes assimilation separately for the MAP and every posterior draw before `PlotSolnsMC` obtains the quantiles. Bands require more than 100 posterior draws. Panel labels show a numeric condition when constant and `variable` otherwise.

`PlotResult` always uses exactly `n` points per panel (`n=100` by default): `np.linspace(Cmin, Cmax, n)` and `np.linspace(Imin, Imax, n)`. `Imin=0` is keyword-only. `CC_I` supplies light along the carbon grid; `LC_C` supplies Ci along the light grid. Each accepts a scalar, a function called once with the complete corresponding grid (returning a scalar or a vector of length `n`), or a one-dimensional array of length `n` already aligned with that grid. Conditions must be real numeric, finite and nonnegative. For example:

```python
# Constant conditions; direct-call defaults remain LC_C=285 and CC_I=1090.
model.PlotResult(est=map_estimate, LC_C=300., CC_I=1100.)

# Arrays are conditions at the internal grid points, in their existing order.
n = 100
carbon_grid = np.linspace(50., 1000., n)
light_grid = np.linspace(100., 1500., n)
model.PlotResult(
    est=map_estimate, n=n, Cmin=50., Cmax=1000., Imin=100., Imax=1500.,
    CC_I=800. + 0.2 * carbon_grid, LC_C=280. + 0.03 * light_grid,
)
```

`AnalyzePlantClassic` builds these linear condition functions automatically from `phb.C` and `phb.I`, after applying `sel_A_C` / `sel_A_I` and `phb.O >= phb.lot`. When `runMCMC=False`, it uses the observations restored by `LoadMCMC`. It sorts copies of paired observations, collapses identical pairs, rejects repeated independent values with different conditions, and requires at least two distinct independent values per curve. Invalid selected data and insufficient selections raise curve-specific errors. Its interpolators reject queries outside the observed range. This workflow applies to classic curves; trajectories with direction changes are outside its scope.

`fit.PlotAllPost(burn_in=burn_in, kde=True)` plots marginal posterior densities with only the joint MAP component marked by default, using a 0.75 pt line. Set `show_mean=True` and/or `show_median=True` to include those summaries, or `show_summaries=False` to omit all summary markers. The optional summaries and known-value references use 0.55 pt lines. All use the prediction MAP dash pattern: 3.5 pt dashes and 4.5 pt gaps. When `fit.par_true` is set, its reference remains visible independently of the summary options.

Dashed strokes throughout PhotoBayes have a dark border of 0.1 pt on each side. Their total outline width follows the stroke width; both 0.75 pt MAP lines therefore use a 0.95 pt outline. The solid prediction median remains 0.4 pt without an outline.

Outputs are saved in the ignored `runs/example/` directory:

- `example_Output.csv`: the complete stored MCMC chain in t-walk's whitespace-separated format, despite the filename extension.
- `example_Output.csv.npz`: a lossless numerical archive with the chain, model/data values, registered model identity and canonical status, seven factors, inferred parameters, fixed kinetic configuration with units/references, priors and run metadata.
- `example_fit.png`: the paired fitted curves.
- `example_trace.png`: the posterior-energy trace produced by the diagnostics.

This is an introductory run with 100,000 iterations and 20,000 discarded as burn-in. Inspect the acceptance rates, integrated autocorrelation time, trace, and sampler warnings; assess mixing for the individual parameters and repeat with longer or independent runs as needed before using the estimates for research. Also assess agreement between the fitted curves and observations. Completing the run alone does not establish convergence.

The 100,000-iteration example above has not yet been validated with the registered models.

Validation on 2026-10-16 in `data_science_global` on Windows covered independent
equations, kinetic sensitivity, NRH boundaries, parameter subsets, inheritance,
fluorescence policy and archive round trips. Equation comparisons used
`rtol=2e-12, atol=2e-12`; high-precision NRH comparisons used `rtol=3e-15, atol=0`.
Short MCMC integration checks completed 120 iterations per model with finite chains.
These checks establish numerical consistency and integration, not convergence,
kinetic identifiability or physiological adequacy for a particular dataset.
