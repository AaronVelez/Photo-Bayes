#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Aug 17 19:17:57 2026

@author: jac

Interphases to read, clean and prepared 'Data' for PhotoBayes.
PhotoBayes assumes a pandas DataFrame:
    
Data: DataFrame containing the columns 'A', 'C', 'O', 'Qin'
        optionally: 'T', 'Phi2', 'Error', 'Phi2_Error'
        - If 'T' is missing, use one single temperature, 
          T_ref (= 25, default).
        - If 'Error' is missing, use one single error
          Error_ref (= 1, default).
        - If Phi2 is missing, the likelihood only contains the 
          Assimilates 'A' part and 'Phi2_Error' is ignored.
        - If 'Phi2_Error' is missing, use one single error
          Phi2_Error_ref (=1 default).
        
        The description of these variables, including the units used, 
        is as in the PhotoBayesModel to be used.
        
        That is, an interphase is in respect to the model to be used,
        regarding variable interpretation, including variable units;
        e.g. whether 'C' is Ci or Cc (intercellular CO2 concentration or 
        CO2 at carboxilation site), etc.

"""

from pathlib import Path
from pandas import read_csv


# Locate bundled data independently of the operating system and working directory.
path = Path(__file__).resolve().parent / "Data"

def ReadUriel(plant):
    ### Read the data for a plant:
    Data = read_csv( Path(path) / (plant + ".csv"),
                    sep=None, engine='python')
    ## Remove data for which Ci is < 0 or above 1500
    Data = Data.loc[(Data['Ci_Corrected'] > 0) * (Data['Ci_Corrected'] < 1500)] 
    ### Change the measured Oxygen units from mbar to mmol mool^{-1}
    ### 816 mbar is the total atmospheric pressure at 1700 m above sea level (Leon)
    Data = Data.rename(columns={"PO2": "O"})
    Data['O'] = (Data['O']/816) * 1000 # mmol mool^{-1}
    ## Select data with high/low oxigen
    Data = Data.loc[Data['O'] > 36] # > 36 mmol mool^{-1} high
    ### Rename some columns to PhotoBayes/photorxh requirements
    Data = Data.rename(columns={"A_Corrected": "A", "Ci_Corrected": "C", "Exp": "CurveID"})
    if '?2' in Data.keys():
        Data = Data.rename(columns={"?2": "Phi2"})
    ### We are going to fit one plant only:
    Data["FittingGroup"] = 1

    return Data

def ReadCinvestav(plant):    
    Data1 = read_csv( Path(path) / (plant + ".csv"))
    Data1["CurveID"].loc[Data1['curve_type'] == 'RACiR'] = 2
    Data1["CurveID"].loc[Data1['curve_type'] == 'AI'] = 1
    Data1.insert( 0, "O", 209.5) # reference value for atmospheric oxigen, mmol mool^{-1}, https://doi.org/10.5194/amt-12-35-2019 sec 5
    Data1 = Data1.rename(columns={ "Ci": "C"})
                                
    return Data1


