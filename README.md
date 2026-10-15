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
- [PHB_FvCB.py](PHB_FvCB.py): FvCB photosynthesis models, including `GEX_014`, and fitted-curve plotting.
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

## Data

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

The file also stores leaf temperature `T` in °C. Measured temperatures range from approximately 24.986 to 25.029 °C; this introductory example assumes a fixed temperature of 25 °C. `GEX_014` assumes chloroplastic CO₂ equals intercellular CO₂ (Cc = Ci). The supplied `Error` values are used directly.

Run the following code with the repository root as the working directory and the environment active. For example, save the block as `run_example.py` in the repository root and run `python run_example.py`. It infers `Vmax` (Vcmax), `Rd`, `al` (α), `th` (θ), `Jmax`, and `Tp` using the model's default independent uniform priors.

```python
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from PHB_FvCB import GEX_014
from PhotoBayes import PhotoBayes

np.random.seed(2026)
data = pd.read_csv('Example/example_curve.csv', float_precision='round_trip')
output = Path('runs/example')
output.mkdir(parents=True, exist_ok=True)

model = GEX_014(par=['Vmax', 'Rd', 'al', 'th', 'Jmax', 'Tp'])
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
- `example_Output.csv.npz`: a lossless numerical archive with the chain, model/data values, and run metadata.
- `example_fit.png`: the paired fitted curves.
- `example_trace.png`: the posterior-energy trace produced by the diagnostics.

This is an introductory run with 100,000 iterations and 20,000 discarded as burn-in. Inspect the acceptance rates, integrated autocorrelation time, trace, and sampler warnings; assess mixing for the individual parameters and repeat with longer or independent runs as needed before using the estimates for research. Also assess agreement between the fitted curves and observations. Completing the run alone does not establish convergence.

The complete example was executed in `data_science_global` on Windows with finite stored samples and all expected outputs. During validation, `pytwalk` 2.0.1 emitted `overflow encountered in exp` warnings and `Not enough lag to calculate IAT`. These messages were retained; the reported autocorrelation time should be reassessed with a longer lag window, and convergence has not been established.
