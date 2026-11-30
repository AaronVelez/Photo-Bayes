# Wheat leaf gas-exchange data

Each CSV contains leaf gas-exchange measurements from one wheat plant (*Triticum aestivum*) and is named for its `Sample_ID`. The 36 plants represent 12 genotypes. Each plant has 67 rapid CO₂-response observations (A–Ci) and 9 or 10 steady-state light-response observations (A–I, also called AQ), for 2,763 observations in total.

Both curve types report `A`, `Ci`, `CO2s`, `Patm`, `Qin`, `RHs`, and `Tleaf` using the variable names and units of [Ely et al. (2021)](https://doi.org/10.1016/j.ecoinf.2021.101232).

## Data dictionary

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
| `Qin` | µmol photons m⁻² s⁻¹ | Measured photosynthetic photon flux density incident on the leaf. The 32 small negative readings occurred at A–I steps with the light set to zero. |
| `RHs` | % | Measured relative humidity of chamber air. |
| `Tleaf` | °C | Measured leaf temperature. |
| `Oi` | mmol O₂ mol⁻¹ | Intercellular O₂ mole fraction, assumed to be 210 mmol mol⁻¹ because the measurements used ambient air (approximately 21% O₂). |
| `Error` | µmol CO₂ m⁻² s⁻¹ | Calibrated measurement-error standard deviation of `A` for this observation. The A–I calibration uses nominal flow. The A–Ci calibration uses reference CO₂. |
| `CO2r` | µmol CO₂ mol⁻¹ | Measured CO₂ concentration in wet reference air entering the chamber. |
| `flow` | µmol s⁻¹ | Measured molar flow of air into the chamber. |
| `nominal_flow` | µmol s⁻¹ | Flow category used for A–I error calibration (275, 350, or 400). On A–Ci rows, `-9999` means “A–I calibration does not apply.” |
| `observation_order` | Integer | Position within the plant's CSV, starting at 1 for the first observation. |
| `observation_id` | Text | Unique observation identifier combining `Sample_ID`, `source_file`, and `source_row`. |
| `source_file` | Filename | Curated curve workbook, either `ACi-Curves.xlsx` or `AQ-Curves.xlsx`. |
| `source_row` | Integer | Physical worksheet row in `source_file`, counting from 1 and including the header and units rows. |
| `instrument_row` | Integer | Physical worksheet row in `InstrumentOutput.xlsx`, using the same numbering. |

## Wheat line identifiers

The CIMMYT GID identifies each wheat line. Each of the three plants sampled from that line has its own `Sample_ID`.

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

## Measurement processing and source records

For A–I curves, `A` includes the correction for diffusive CO₂ leakage (`A_Diff_corrected` in the instrument workbook). For A–Ci curves, `A` is corrected for the rapid CO₂-response protocol (`A-RACiR_Corrected`). Both curve types use `Ci_Corrected` from the corresponding curve workbook. The A–Ci tables exclude five observations marked `QC = 1` per plant. The A–I tables exclude nine observations across the dataset with negative corrected `Ci`.

To trace an observation, use `source_file` and `source_row` for the curve workbook and `instrument_row` for `InstrumentOutput.xlsx`. The plant identifier, curve type, date, and time link the two records. `Patm` and `RHs` come from the curve workbook. `CO2s` comes from the instrument field `CO2_s` for both curve types.
