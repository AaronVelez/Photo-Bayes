# Fit one wheat plant with PhotoBayes

Fit the CO₂-response (A–Ci) and light-response (A–I) measurements from wheat plant **P35L4C** in one model. You’ll save your chain, check how it mixed, and use it to make the three figures below. The previews use the paper’s P35L4C chain. Compare your own marginals with panels A–F and your fitted curves with panel G of Supplementary Figure S28.

## 1. Download and install

In a terminal with Git and Conda available, run the following commands. Conda creates the `photo_bayes` environment from the repository’s `environment.yml`.

```shell
git clone https://github.com/AaronVelez/Photo-Bayes.git
cd Photo-Bayes
conda env create --file environment.yml --no-default-packages
conda activate photo_bayes
python -c "import PhotoBayes, PHB_FvCB, ReadData, plotstyle, pyplotfuncmc"
```

A successful import returns to the prompt. Run the Python blocks in order in one session, either in a script launched from the repository root or in a notebook using that directory and environment.

## 2. Load P35L4C

```python
from ReadData import ReadEly

data = ReadEly("P35L4C")
counts = data["curve_type"].value_counts()
print(len(data), "observations")
print(counts)
assert len(data) == 77 and counts.to_dict() == {"A-Ci": 67, "A-I": 10}
```

Expect **77 observations, comprising 67 A–Ci and 10 A–I**. `ReadEly` reads `Data/P35L4C.csv` in file order and renames `Ci`, `Oi`, and `Tleaf` to the model inputs `C`, `O`, and `T`. Column definitions and units are in `Data/README.md`.

## 3. Configure the S28 model

Set the six independent uniform priors before constructing the fit. Several `GEX_018` defaults differ from the manuscript limits. The reference values in the same block determine the t-walk’s two starting states, at 0.85 and 1.15 times the reference vector.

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

With `T_ref=None`, the model evaluates each observation at its measured leaf temperature. PhotoBayes uses each row’s supplied `Error` as the standard deviation of its Gaussian assimilation error.

## 4. Run and save the chain

Choose a filename for your fit and set the burn-in for later analysis.

```python
from pathlib import Path

run_dir = Path("runs/P35L4C")
chain_file = run_dir / "chain.txt"
burn_in = 200_000
```

**Run MCMC.** This is the long calculation. The S28 run uses seed `20261261` and stores one draw per iteration. `RunMCMC` creates the output directory and saves the full text chain and its lossless companion, `chain.txt.npz`.

```python
np.random.seed(20261261)
fit.RunMCMC(
    T=1_200_000, thin=1, burn_in=0, x0=x0, xp0=xp0,
    save_xp=False, fnam=str(chain_file),
)
```

**Reopen your fit.** In a fresh session, repeat the data, model, and filename blocks, then continue here. Pass the text filename to `LoadMCMC` so it finds the companion archive. Discard the first **200,000 stored draws** for analysis. Of the 1,200,000 draws, 1,000,000 remain.

```python
fit.LoadMCMC(chain_file)
chain = fit.ptw.Output
retained = chain[burn_in:]
print(f"{len(retained):,} retained draws")
```

Each row holds one joint draw of the six parameters followed by its energy (negative log posterior).

## 5. Inspect the log-posterior trace

`PlotTs(par=-1)` already plots the log posterior with the correct sign. Look along the full trace for persistent upward or downward drift after burn-in. A shorter window makes it easier to spot long flat stretches where the sampler barely moves.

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

*The upper panel marks the 200,000-draw boundary on the full chain, and the lower panel shows movement over the final 5,000 draws.*

## 6. Plot the marginal posteriors

Read the panels across each row. The first row shows carboxylation capacity (`Vmax`) and respiration (`Rd`), the second shows light-use efficiency (`al`, α) and curvature of the light response (`th`, θ), and the third shows electron transport capacity (`Jmax`) and triose phosphate utilization capacity (`Tp`). Use the `.figure` of any returned Matplotlib axis to save the whole grid.

```python
post_axes = fit.PlotAllPost(burn_in=200_000, kde=True)
post_axes[2].set_xlabel(r"$\alpha$ (mol electrons mol$^{-1}$ photons)")
post_axes[3].set_xlabel(r"$\theta$ (dimensionless)")
post_axes[0].figure.savefig(run_dir / "marginals.png", dpi=120)
plt.show()
```

<img src="marginals.png" alt="Six marginal posterior densities with orange joint MAP markers and a long right tail for Tp" width="720">

*Each dashed line marks one coordinate of the same joint maximum a posteriori (MAP) draw, which can fall away from the peak of an individual density.*

The densities use retained draws. `PlotAllPost` finds its MAP marker over the full stored chain. For the paper’s fit that draw falls after burn-in. Compare the widths and tails of your densities with the green densities in panels A–F of Supplementary Figure S28.

## 7. Plot A–Ci and A–I predictions from the joint posterior

Follow `AnalyzePlantClassic` and select rows at regular intervals, starting with the first retained draw. For P35L4C, taking every 1,000th row from the 1,000,000 retained draws gives **1,000 joint draws**. This spacing can reduce autocorrelation between selected draws, though some dependence may remain. Use the same six-parameter vectors for both the A–Ci and A–I curves.

```python
step = max(1, len(retained) // 1_000)
draws = retained[::step, :-1]  # Exclude the energy column.
```

For each protocol, use PhotoBayes’ standard 100-point curve grid over the measured range. Interpolate the input conditions, including leaf temperature, then evaluate assimilation for every joint draw at those conditions.

```python
def predict_curve(curve, driver, draws):
    curve = curve.sort_values(driver)
    measured = curve[driver].to_numpy()
    grid = np.linspace(measured[0], measured[-1], 100)
    C, I, O, T = [np.interp(grid, measured, curve[col]) for col in ("C", "Qin", "O", "T")]
    predictions = np.stack([fit.model.Eval(C, I, O, T, draw)[0] for draw in draws])
    return grid, predictions
```

Use PhotoBayes’ `PlotSolnsMC` with the predefined `PREDICTIVE_BLUE` color. Its standard settings draw the pointwise posterior median and shade central intervals out to 95%. All P35L4C observations belong to the ambient-oxygen group (`ox="high"`).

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

*The blue shading spans the central 95% of fitted assimilation values at each point, with darker blue near the median and green points marking the observations.*

Compare the shape and width of your bands with the blue PhotoBayes bands in panel G of Supplementary Figure S28.

## 8. Estimate the effective sample size of the log posterior

Use the retained log-posterior trace to estimate how many independent draws would give a mean log posterior of comparable precision. The approximate effective sample size (ESS) is the number of retained draws divided by the trace’s integrated autocorrelation time (IAT). With `par=-1`, `Ana` analyzes the stored energy, which has the same autocorrelation as the log posterior because the two differ only in sign.

```python
fit.Ana(par=-1, burn_in=burn_in, maxlag=256)
plt.close(fit.figures["trace"])  # Ana also creates a trace figure.
iat = fit.run_info["iat_raw"]
ess = len(retained) / iat
print(f"Approximate ESS for the log posterior: {ess:,.0f}")
```

`Ana` rounds the IAT up to a whole draw before printing `IAT/n`, where **n = 6** is the number of fitted parameters. The ESS calculation above uses the unrounded IAT. For comparison, the archived P35L4C fit gives the following result.

| Trace | Retained draws | IAT (draws) | Printed IAT/n | Approx. ESS |
| --- | ---: | ---: | ---: | ---: |
| Log posterior | 1,000,000 | 19.303 | 3.3 | 51,806 |
