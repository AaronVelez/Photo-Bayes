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
- [PHB_FvCB.py](PHB_FvCB.py): canonical `GEX_018` and `GEX_020` models, the historical `GEX_014` compatibility class, and fitted-curve plotting.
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

## Reference models

`GEX_018` implements GasExchange / FvCB3 / CcEqualsCi / JLightNRH /
AlphaLumped / LitTemp / PRClosed. `GEX_020` uses the same factors with
InferConstants: it additionally allows inference of `Kc_P25`, `Ko_P25` and
`Gs_P25`, while keeping activation energies fixed. Both use only assimilation
in the likelihood, even when fluorescence columns exist, and scale Γ* by
`O/O_ref` (default `O_ref=210` mmol/mol).

The shared implementation follows this inheritance tree. `RubiscoKinetics`
supplies kinetics to both branches; `PRClosed` supplies `Aj` and `Ap` to both
leaves. Cooperative initialization completes all parameter contributions before
validating `par`; metadata belongs to each instance.

```text
PhotoBayesModel → GasExchange → FvCB3 → CcEqualsCi → JLightNRH → AlphaLumped
                                                              ├─ LitTemp → GEX_018 + PRClosed
                                                              └─ InferConstants → GEX_020 + PRClosed
```

`Eval(C, I, O, T, x)` returns assimilation and a legacy `J/I` diagnostic, zero in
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

The default parameter order is the table order below; GEX-018 estimates the first
six and GEX-020 additionally estimates the three reference constants. The
intervals are configurable, inherited operational priors, not prescriptions of
the model catalogue.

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
from PHB_FvCB import GEX_020

model = GEX_020(par=['Gs_P25', 'Vmax', 'Tp'], Ko_P25=310., O_ref=210.)
model.al = 0.32
model.var_info['Gs_P25']['supp'] = [10., 80.]
# fit = PhotoBayes(data, model, T_ref=None)
```

`GEX_014` retains its historical oxygen-independent Γ*, subtractive NRH,
`J/(I+1e-6)` diagnostic, fluorescence likelihood and reference-temperature
component plots. Its Python name is not the current catalogue's GEX-014, and
it is not an alias for GEX-018. Assimilation agrees at `O=210` for equivalent
configurations; agreement is not expected away from that oxygen reference.
There is no `GEX_017` alias.

New version-2 archives record model identity, all seven factors, parameter order,
fixed kinetic configuration with units/references, variable metadata and priors.
Version-1 archives remain readable with the matching historical class. Canonical
models reject unidentified text-only chains unless explicitly loaded with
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
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fit.Plot_A_proj(
    x=map_estimate, ox='high', sel_A_C=is_carbon, sel_A_I=is_light,
    T=25.0, ax=axes, show_model=False,
)
model.PlotResult(
    est=map_estimate, sample=samples[::max(1, len(samples) // 500)],
    T=25.0, O=float(data['O'].iloc[0]),
    LC_C=float(data.loc[is_light, 'C'].median()),
    CC_I=float(data.loc[is_carbon, 'Qin'].median()),
    Cmax=float(data.loc[is_carbon, 'C'].max()),
    Imax=float(data.loc[is_light, 'Qin'].max()),
    ax=axes, estimate_label='MAP',
)
fig.savefig(output / 'example_fit.png', dpi=150)
fit.figures['trace'].savefig(output / 'example_trace.png', dpi=150)
plt.show()
```

The printed table reports posterior means, medians, and the bounds of central 95% credible intervals for each parameter. The two figure panels show observations, the fitted curve at the sampled maximum a posteriori (MAP) estimate, posterior mean and median model predictions, and blue posterior uncertainty bands. The outer band contains the central 80% of the model predictions; these bands do not include additional observation noise. Each panel holds the other input at the corresponding experimental median.

Outputs are saved in the ignored `runs/example/` directory:

- `example_Output.csv`: the complete stored MCMC chain in t-walk's whitespace-separated format, despite the filename extension.
- `example_Output.csv.npz`: a lossless numerical archive with the chain, model/data values, canonical identity, seven factors, inferred parameters, fixed kinetic configuration with units/references, priors and run metadata.
- `example_fit.png`: the paired fitted curves.
- `example_trace.png`: the posterior-energy trace produced by the diagnostics.

This is an introductory run with 100,000 iterations and 20,000 discarded as burn-in. Inspect the acceptance rates, integrated autocorrelation time, trace, and sampler warnings; assess mixing for the individual parameters and repeat with longer or independent runs as needed before using the estimates for research. Also assess agreement between the fitted curves and observations. Completing the run alone does not establish convergence.

The earlier version of this 100,000-iteration example was executed with historical `GEX_014` in `data_science_global` on Windows. That validation emitted `overflow encountered in exp` and `Not enough lag to calculate IAT` warnings; convergence was not established. The updated canonical version above has not been rerun for 100,000 iterations.

Validation on 2026-10-16 in `data_science_global` on Windows passed 20 synthetic
checks, including 16 pre-refactor legacy cases and their plots, independent
equations, kinetic sensitivity, NRH boundaries, parameter subsets, inheritance,
fluorescence policy and archive round trips. Equation comparisons used
`rtol=2e-12, atol=2e-12`; high-precision NRH comparisons used `rtol=3e-15, atol=0`.
Both canonical models completed 120-iteration MCMC checks with finite chains.
These checks establish numerical consistency and integration, not convergence,
kinetic identifiability or physiological adequacy for a particular dataset.
