# Photo-Bayes

## Description

Photo-Bayes provides Bayesian inference of photosynthetic model parameters using Farquhar–von Caemmerer–Berry (FvCB) models and the t-walk Markov chain Monte Carlo (MCMC) sampler. It includes tools for loading gas-exchange observations, estimating parameters, and visualizing fitted curves and posterior uncertainty.

## Releases

| Release | Description | Release date |
| --- | --- | --- |
| [v1.0.0-beta-1](https://github.com/AaronVelez/Photo-Bayes/releases/tag/v1.0.0-beta-1) | Beta release with plotting utilities | 05 / Oct / 2026 |
| [v1.0.0-beta-0](https://github.com/AaronVelez/Photo-Bayes/releases/tag/v1.0.0-beta-0) | Initial beta release | 24 / Sep / 2026 |

## Model structure

Both models set chloroplastic CO₂ equal to intercellular CO₂ and calculate electron transport with a nonrectangular hyperbola. Net assimilation is the lowest of the rates allowed by Rubisco, electron transport, and triose phosphate utilization.

```text
PhotoBayesModel
└─ GasExchange
   └─ FvCB3
      └─ CcEqualsCi
         └─ JLightNRH
            └─ AlphaLumped
               ├─ LitTemp        (+ RubiscoKinetics) → GEX_018 (+ PRClosed)
               └─ InferConstants (+ RubiscoKinetics) → GEX_020 (+ PRClosed)
```

`GEX_018` uses literature kinetic constants, while `GEX_020` allows their 25 °C reference values (`Kc_P25`, `Ko_P25`, and `Gs_P25`) to be inferred. Both classes use fixed activation energies. [Model implementation](PHB_FvCB.py)

## Manuscript citation

Uriel G. Pérez-Guerrero, J. Andres Christen, Antonio Capella Kort, Horacio A. Paz Hernandez, and Aarón I. Vélez-Ramírez. *PhotoBayes: a Bayesian inference tool that shows how precisely individual photosynthetic parameters can be estimated from experimental measurements*. [Manuscript](https://github.com/AaronVelez/Photo-Bayes_Paper/blob/main/main_v2.tex)

## Example

Fit the published measurements for wheat plant P35L4C, inspect your chain, and compare your figures with Supplementary Figure S28.

**[Start here: fit one wheat plant](Example/README.md)**
