#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Aug 17 19:17:57 2026

@authors: jac, aivr

Read experimental observations into the pandas DataFrame used by PhotoBayes.

PhotoBayes expects one row per observation and columns A, C, O, and Qin in
the units required by the selected model. With T_ref=None, PhotoBayes uses
each observation's temperature from column T. Otherwise it uses T_ref
(default 25) for every observation. When present, Error is the measurement-error
standard deviation of A for each observation. If Error is absent, PhotoBayes
uses Error_ref (default 1).

For models that use fluorescence, Phi2 supplies the fluorescence observations.
Their standard deviation comes from Phi2_Error when present and from
Phi2_Error_ref (default 1) otherwise.

ReadEly(plant) reads Data/<plant>.csv relative to this module and renames Ci
to C, Oi to O, and Tleaf to T. It preserves every row in file order, all
values, and all other columns. It applies no Ci filter. Oxygen needs no
conversion because the CSVs already express Oi in mmol O₂ mol⁻¹.

To support another input format, add a separate reader function in ReadData.py
that maps its column names and units to those expected by PhotoBayes. You can
pass a DataFrame that already meets these requirements directly to PhotoBayes.
"""

from pathlib import Path
from pandas import read_csv


# Locate bundled data independently of the operating system and working directory.
path = Path(__file__).resolve().parent / "Data"

def ReadEly(plant):
    """Read one plant's CSV, for example with ReadEly(plant="P6L2E").

    Rename Ci to C, Oi to O, and Tleaf to T for PhotoBayes. Preserve all
    observations in file order, including their metadata and measured values.
    """
    data = read_csv(path / f"{plant}.csv", float_precision="round_trip")
    return data.rename(columns={"Ci": "C", "Oi": "O", "Tleaf": "T"})
