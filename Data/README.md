# Wheat leaf gas-exchange data

Each plant CSV contains leaf gas exchange measurements from one wheat plant (*Triticum aestivum*) and is named for the `Sample_ID` in the original measurement records. The 36 plants are from 12 genotypes. Each plant has 67 rapid CO2-response observations (A–Ci) and 9 or 10 steady state light response observations (A–I, also known as AQ) giving a total of 2,763 observations.

Both curve types report `A`, `Ci`, `CO2s`, `Patm`, `Qin`, `RHs`, and `Tleaf` using the names and units in the [ESS-DIVE variable definitions](https://ess-dive.gitbook.io/leaf-level-gas-exchange/1a_definedvariables) of [Ely et al. (2021)](https://doi.org/10.1016/j.ecoinf.2021.101232).

The fitting tutorial uses measurements from plant `P35L4C` to estimate the parameters of [GEX-018](../Models%20reference/README.md#gex-018-as-a-worked-example).

## Data dictionary

For A–Ci curves, the empty-chamber baseline was subtracted from `A`. For A–I curves, the stored diffusion-leak correction was subtracted from `A`. In both cases, `Ci` was recalculated from corrected `A`. The first five readings of each A–Ci ramp and nine A–I observations with negative corrected `Ci` were excluded. `Error` is the estimated standard deviation of measurement error in `A`, based on reference CO₂ (`CO2r`) for A–Ci and nominal flow for A–I. On A–Ci rows, `nominal_flow` is `-9999` (not applicable).

| Column | Unit or format | Meaning |
| --- | --- | --- |
| `Sample_ID` | Text | Plant identifier shared by the CSV filename and the original measurement records. |
| `genotype` | Text | Wheat line name (CIMMYT cross name). |
| `curve_type` | `A-Ci` or `A-I` | CO₂-response or light-response protocol. |
| `curve_id` | Text | Plant and protocol identifier, ending in `_ACi` or `_AQ`. |
| `date` | YYYY-MM-DD | Date from the observation timestamp. |
| `time` | HH:MM:SS | Time of day as recorded by the instrument. |
| `A` | µmol CO₂ m⁻² s⁻¹ | Corrected net CO₂ assimilation per leaf area. |
| `Ci` | µmol CO₂ mol⁻¹ | Corrected intercellular CO₂ concentration. |
| `CO2s` | µmol CO₂ mol⁻¹ | Measured CO₂ concentration in wet air inside the chamber. |
| `Patm` | kPa | Measured atmospheric pressure. |
| `Qin` | µmol photons m⁻² s⁻¹ | Measured photosynthetic photon flux density incident on the leaf. |
| `RHs` | % | Measured relative humidity of chamber air. |
| `Tleaf` | °C | Measured leaf temperature. |
| `Oi` | mmol O₂ mol⁻¹ | Intercellular O₂ mole fraction, assumed to be 210 mmol mol⁻¹ because the measurements used ambient air (approximately 21% O₂). |
| `Error` | µmol CO₂ m⁻² s⁻¹ | Calibrated measurement-error standard deviation of `A` for this observation. |
| `CO2r` | µmol CO₂ mol⁻¹ | Measured CO₂ concentration in wet reference air entering the chamber. |
| `flow` | µmol s⁻¹ | Measured molar flow of air into the chamber. |
| `nominal_flow` | µmol s⁻¹ | Flow category used for A–I error calibration (275, 350, or 400). |
| `observation_order` | Integer | Position within the plant's CSV, starting at 1 for the first observation. |
| `observation_id` | Text | Unique observation identifier combining `Sample_ID`, `source_file`, and `source_row`. |
| `source_file` | Filename | Curated curve workbook, either `ACi-Curves.xlsx` or `AQ-Curves.xlsx`. |
| `source_row` | Integer | Physical worksheet row in `source_file`, counting from 1 and including the header and units rows. |
| `instrument_row` | Integer | Physical worksheet row in `InstrumentOutput.xlsx`, using the same numbering. |

## Wheat line identifiers

The CIMMYT GID is used to identify each wheat line. Each of the three plants taken from that line has its own `Sample_ID`.

| `genotype` | CIMMYT GID |
| --- | --- |
| `1447/PASTOR//KRICHAUFF` | 5638668 |
| `BACANORA T 88` | 16122 |
| `BAJ #1` | 5106304 |
| `BAV92/SERI` | 5180627 |
| `BAVIACORA M 92` | 447647 |
| `BECARD` | 5398160 |
| `BORLAUG100 F2014` | 7806808 |
| `HE1/2*CNO79//BAV92` | 6056238 |
| `SERI M 82` | 3895 |
| `SERI/BAV92` | 5525545 |
| `SUPER 152` | 5390612 |
| `WBLL1*2/4/BABAX/LR42//BABAX/3/BABAX/LR42//BABAX` | 6179253 |

