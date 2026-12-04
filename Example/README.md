# Fit one wheat plant with PhotoBayes

Fit the CO2 response (A-Ci) and light response (A-I) measurements from wheat plant **P35L4C** using one particular model. Save your MCMC chain, check its performance, and then use it to generate the three figures below. The previews use the paper's P35L4C plant. Compare your own marginals to panels A-F and your fitted curves to panel G of Supplementary Figure S28.

## 1. Download and install

You'll need Git and Conda. For an automatic download, just sign in to the [GitHub CLI](https://cli.github.com/) via 'gh auth login'. Then run the following command in PowerShell, Bash or Zsh. It will look up the most recent Photo-Bayes release (including betas) and ask Git to clone the tag.

```shell
git clone --depth 1 --branch "$(
    gh api repos/AaronVelez/Photo-Bayes/releases --paginate --slurp --jq 'add | map(select(.draft == false)) | max_by(.published_at).tag_name'
)" https://github.com/AaronVelez/Photo-Bayes.git
```

To select a release manually, copy the tag of the desired published release from [GitHub Releases](https://github.com/AaronVelez/Photo-Bayes/releases) and replace `TAG` in this command.

```shell
git clone --depth 1 --branch TAG https://github.com/AaronVelez/Photo-Bayes.git
```

After either download, enter the folder and confirm the PhotoBayes release tag. The commands below use that tag in the Conda environment name (for example, `photo_bayes_v1.0.0-beta-1`).

```shell
cd Photo-Bayes
git describe --tags --exact-match
conda env create --name "photo_bayes_$(git describe --tags --exact-match)" --file environment.yml --no-default-packages
conda activate "photo_bayes_$(git describe --tags --exact-match)"
python -c "import PhotoBayes, PHB_FvCB, ReadData, plotstyle, pyplotfuncmc"
```

A successful import returns to the prompt. Open `Example/README.md` from your downloaded copy and run the Python blocks in order in one session, either in a script launched from the repo root or in a notebook using that directory and environment.

## 2. Load plant P35L4C

```python
from ReadData import ReadEly

data = ReadEly("P35L4C")
counts = data["curve_type"].value_counts()
print(len(data), "observations")
print(counts)
assert len(data) == 77 and counts.to_dict() == {"A-Ci": 67, "A-I": 10}
```

Expect **77 observations (67 A-Ci and 10 A-I)**. `ReadEly` reads `Data/P35L4C.csv` in file order and renames `Ci`, `Oi`, and `Tleaf` to the model inputs `C`, `O`, and `T`. `Data/README.md` lists the column definitions and units.

## 3. Configure the model

The Python class `GEX_018` implements [GEX-018](../Models%20reference/README.md#gex-018-as-a-worked-example). Set the six independent uniform priors before fitting, as some of the class defaults differ from the manuscript limits. The reference values within the same block define the two starting states for the t-walk at 0.85 and 1.15 times the reference vector respectively.

```python
import numpy as np
from PHB_FvCB import GEX_018
from PhotoBayes import PhotoBayes

settings = {
    "Vmax": {"supp": [10, 200], "ref_val": 65.8},
    "Rd":   {"supp": [0, 5],    "ref_val": 1.317},
    "al":   {"supp": [0, 1],    "ref_val": 0.301},
    "th":   {"supp": [0, 1],    "ref_val": 0.725},
    "Jmax": {"supp": [2, 500],  "ref_val": 252.4},
    "Tp":   {"supp": [1, 30],   "ref_val": 12.9},
}
model = GEX_018(par=list(settings), var_info=settings)
fit = PhotoBayes(data, model, T_ref=None)
reference = np.array([settings[name]["ref_val"] for name in model.par])
x0, xp0 = 0.85 * reference, 1.15 * reference
```

With `T_ref=None` the model evaluates each observation at its measured leaf temperature. PhotoBayes uses the supplied `Error` for each row as the standard deviation of the Gaussian assimilation error.

## 4. Run and save the chain

Choose a filename for your fit and set the burn-in for later analysis.

```python
from pathlib import Path

run_dir = Path("runs/P35L4C")
chain_file = run_dir / "chain.txt"
burn_in = 200_000
```

**Run MCMC.** That is the long calculation. The Figure S28 run uses seed `20261261` and produces one draw per iteration. `RunMCMC` creates the output directory and saves the full text chain along with its lossless companion `chain.txt.npz`.

```python
np.random.seed(20261261)
fit.RunMCMC(
    T=1_200_000, thin=1, burn_in=0, x0=x0, xp0=xp0,
    save_xp=False, fnam=str(chain_file),
)
```

**Reopen your fit.** In a new session, repeat the data/model/filename blocks and then continue from here. Pass the text filename to `LoadMCMC` so that it can find the accompanying archive. Discard the first **200,000 stored draws**. From the 1.2 million draws you have, 1 million are left.

```python
fit.LoadMCMC(chain_file)
chain = fit.ptw.Output
retained = chain[burn_in:]
print(f"{len(retained):,} retained draws")
```

Each row is one joint draw of the six parameters followed by its energy (negative log posterior).

## 5. Inspect the log-posterior trace

`PlotTs(par=-1)` will already plot the log posterior with the correct sign. Look along the full trace for any persistent up or down drift after burn-in. A shorter window makes it much easier to see long stretches that are flat (i.e., where the sampler hardly moves at all).

```python
import matplotlib.pyplot as plt

fig, (full, tail) = plt.subplots(2, 1, figsize=(8, 4.5), layout="constrained")
fit.PlotTs(par=-1, ax=full, color="#275e75", linewidth=0.7)
fit.PlotTs(par=-1, burn_in=len(chain) - 5_000, ax=tail, color="#275e75", linewidth=0.8)
full.axvline(burn_in, color="#ad481d", linestyle="--", label="End of burn-in")
full.legend(loc="lower right", frameon=False)
for ax in (full, tail):
    ax.set(xlabel="", ylabel="Log posterior")
    ax.xaxis.set_major_formatter(lambda draw, _: f"{draw / 1_000:,g}")

tail.set_xlabel("Stored draw (thousands)")
full.figure.savefig(run_dir / "trace.png", dpi=120)
plt.show()
```

<img src="trace.png" alt="Full log-posterior trace with a dashed burn-in boundary and a closer view of the last 5,000 draws" width="720">

*The top panel shows the 200,000-draw mark on the full chain, and the bottom panel shows movement over the last 5,000 draws.*

## 6. Estimate the effective sample size of the log posterior

Use the retained log posterior trace to estimate how many independent draws would be required to achieve a mean log posterior of the same precision. The approximate effective sample size (ESS) is the number of retained draws divided by the trace's integrated autocorrelation time (IAT). With `par=-1`, `Ana` will look at the stored energy, which will have the same autocorrelation as the log posterior as the two are just opposite in sign.

```python
fit.Ana(par=-1, burn_in=burn_in, maxlag=256)
plt.close(fit.figures["trace"])  # Ana also creates a trace figure.
iat = fit.run_info["iat_raw"]
ess = len(retained) / iat
print(f"Approximate ESS for the log posterior: {ess:,.0f}")
```

`Ana` rounds the IAT up to the nearest whole number before printing `IAT/n` where **n=6** is the number of fitted parameters. The ESS calculation above uses the unrounded IAT. For comparison, the archived P35L4C fit gives the following result.

| Trace | Retained draws | IAT (draws) | Printed IAT/n | Approx. ESS |
| --- | ---: | ---: | ---: | ---: |
| Log posterior | 1,000,000 | 19.303 | 3.3 | 51,806 |

## 7. Plot the marginal posteriors

Read the panels across each row. The top row has carboxylation capacity (`Vmax`) and respiration (`Rd`), the middle row has light use efficiency (`al`, α) and curvature of the light response (`th`, θ), and the bottom row has electron transport capacity (`Jmax`) and triose phosphate utilization capacity (`Tp`). Use the `.figure` of any returned Matplotlib axis to save the whole grid.

```python
post_axes = fit.PlotAllPost(burn_in=200_000, kde=True)
post_axes[2].set_xlabel(r"$\alpha$ (mol electrons mol$^{-1}$ photons)")
post_axes[3].set_xlabel(r"$\theta$ (dimensionless)")
post_axes[0].figure.savefig(run_dir / "marginals.png", dpi=120)
plt.show()
```

<img src="marginals.png" alt="Six marginal posterior densities with orange joint MAP markers and a long right tail for Tp" width="720">

*Each dashed line represents one coordinate of the same joint MAP (maximum a posteriori) draw, which can lie away from the peak of an individual density.*

The densities use retained draws. `PlotAllPost` finds its MAP marker over the full stored chain and for the paper's fit that draw falls after burn-in. Compare your density widths and tails with the green densities in panels A-F of Supplementary Figure S28.

## 8. Plot A–Ci and A–I predictions from the joint posterior

Follow `AnalyzePlantClassic` and select rows at regular intervals, starting with the first retained draw. For P35L4C, take every 1,000th row from the 1,000,000 retained draws to get **1,000 joint draws**. That spacing will help to reduce the autocorrelation between the selected draws. Use the same six-parameter vectors for both the A–Ci and A–I curves.

```python
step = max(1, len(retained) // 1_000)
draws = retained[::step, :-1]  # Exclude the energy column.
```

For each protocol, use PhotoBayes' standard 100-point curve grid over the measured range. Interpolate the input conditions (including leaf temperature), then evaluate assimilation at every joint draw under those conditions.

```python
def predict_curve(curve, driver, draws):
    curve = curve.sort_values(driver)
    measured = curve[driver].to_numpy()
    grid = np.linspace(measured[0], measured[-1], 100)
    C, I, O, T = [np.interp(grid, measured, curve[col]) for col in ("C", "Qin", "O", "T")]
    predictions = np.stack([fit.model.Eval(C, I, O, T, draw)[0] for draw in draws])
    return grid, predictions
```

Use PhotoBayes' `PlotSolnsMC` with the predefined `PREDICTIVE_BLUE` color. The default settings plot the pointwise posterior median and shade the central interval out to 95%. All the P35L4C observations are in the ambient oxygen group (`ox="high"`).

```python
from plotstyle import PREDICTIVE_BLUE, prediction_scale
from pyplotfuncmc import PlotSolnsMC

fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8, 4.6), layout="constrained")
panels = [("A-Ci", "C", fit.Plot_A_C), ("A-I", "Qin", fit.Plot_A_I)]
for ax, (protocol, driver, plot_data) in zip(axes, panels):
    mask = data["curve_type"].eq(protocol)
    grid, predictions = predict_curve(data.loc[mask], driver, draws)
    plot_data(x=None, ox="high", sel=mask.to_numpy(), ax=ax, show_model=False)
    ax.collections[0].set_zorder(4)  # Keep the observations above the bands.
    PlotSolnsMC(grid, predictions, ax=ax, color=PREDICTIVE_BLUE, label="Posterior median")
    ax.set_title(protocol)

axes[0].legend(loc="lower right", frameon=False)
axes[0].set_ylabel(r"$A$ ($\mu$mol CO$_2$ m$^{-2}$ s$^{-1}$)")
axes[1].set_xlabel(r"$I_{inc}$ ($\mu$mol photons m$^{-2}$ s$^{-1}$)")
axes[1].set_ylabel("")
prediction_scale(axes, color=PREDICTIVE_BLUE)
fig.savefig(run_dir / "curves.png", dpi=120)
plt.show()
```

<img src="curves.png" alt="Green observations on both response curves, with a violet posterior median and blue bands showing uncertainty in fitted assimilation" width="720">

*The blue shading covers the central 95% of the fitted assimilation values at each point, with darker blue being closer to the median and the green points being the observations.*

Compare the shape and width of your bands with the blue PhotoBayes bands in panel G of Supplementary Figure S28.
