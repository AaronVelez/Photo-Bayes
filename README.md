# Photo-Bayes

## Description

Photo-Bayes provides Bayesian inference of photosynthetic parameters using Farquhar-von Caemmerer-Berry (FvCB) models and the t-walk Markov chain Monte Carlo (MCMC) sampler. It includes tools for loading gas exchange observations, estimating parameters, and plotting the fitted curves and posterior uncertainty.

## Releases

| Release | Description | Release date |
| --- | --- | --- |
| [v1.0.0-beta-3](https://github.com/AaronVelez/Photo-Bayes/releases/tag/v1.0.0-beta-3) | First public Beta release | 11 / Dec / 2026 |
| [v1.0.0-beta-2](https://github.com/AaronVelez/Photo-Bayes/releases/tag/v1.0.0-beta-2) | Beta release at paper submission | 09 / Dec / 2026 |
| [v1.0.0-beta-1](https://github.com/AaronVelez/Photo-Bayes/releases/tag/v1.0.0-beta-1) | Beta release with plotting utilities | 05 / Oct / 2026 |
| [v1.0.0-beta-0](https://github.com/AaronVelez/Photo-Bayes/releases/tag/v1.0.0-beta-0) | Initial beta release | 24 / Sep / 2026 |

## Software structure

The two main classes in [PhotoBayes.py](PhotoBayes.py) are `PhotoBayesModel` and `PhotoBayes`. `PhotoBayesModel` is the photosynthesis model. `PhotoBayes` is the class that fits that model to the data.

`PhotoBayesModel` records which parameters are to be estimated and specifies the inputs and outputs of the `Eval` method. `PhotoBayes` calls `Eval` to predict the response at each measurement condition for a given set of parameter values and then compares those predictions against the observations. Its `RunMCMC` method uses the t-walk MCMC sampler to sample from the joint posterior of the parameters. It also provides methods for saving, reloading, and analyzing the resulting chain.

[PHB_FvCB.py](PHB_FvCB.py) contains the Farquhar–von Caemmerer–Berry photosynthesis models. The `GasExchange` derived `PhotoBayesModel` class extends and defines net CO2 assimilation as the response to be fitted. `FvCB3` is derived from  the `GasExchange` class and provides the assimilation calculation common to all of these models. Various subclasses in PHB_FvCB.py provide the equations for the specific processes (e.g., the response of electron transport to light).

[ReadData.py](ReadData.py) loads the photosynthesis measurements into the format that `PhotoBayes` expects.

[pyplotfuncmc.py](pyplotfuncmc.py) plots the fitted curves and their uncertainty bands.

[plotstyle.py](plotstyle.py) contains the definitions of the colors, line styles, and legends used in the plots.

For the assumptions that define each model, see the [Photosynthesis model registry](Models%20reference/README.md).

## PhotoBayes manuscript citation

Uriel G. Pérez-Guerrero, J. Andres Christen, Antonio Capella Kort, Horacio A. Paz Hernandez, and Aarón I. Vélez-Ramírez. *PhotoBayes: a Bayesian inference tool that shows how precisely individual photosynthetic parameters can be estimated from experimental measurements*. [bioRxiv preprint, version 1](https://www.biorxiv.org/content/10.64898/2026.12.04.771178v1), posted December 8, 2026. DOI [10.64898/2026.12.04.771178](https://doi.org/10.64898/2026.12.04.771178).

## Example

The example shows how to use PhotoBayes to estimate photosynthetic parameters from photosynthesis measurements and quantify uncertainty in those estimates.

**[Start here: fit one wheat plant](Example/README.md)**

## Copyright / Derechos de autor

**D. R. © 2026 Universidad Nacional Autónoma de México (UNAM)**

Torre de Rectoría, piso 9, Ciudad Universitaria, Alcaldía Coyoacán, C.P. 04510, Ciudad de México, México.

**All rights reserved.** Reproducing, modifying, or distributing the original PhotoBayes software requires prior written permission from UNAM, except as permitted by Mexico’s Federal Copyright Law.

**Todos los derechos reservados.** La reproducción, modificación o distribución del software original de PhotoBayes requiere autorización previa y por escrito de la UNAM, salvo en los casos permitidos por la Ley Federal del Derecho de Autor.
