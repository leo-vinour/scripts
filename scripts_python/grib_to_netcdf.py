#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jan 18 10:09:02 2023

@author: lvinour
"""
import xarray as xr

path_data = "/home/datawork-cersat-public/project/shoc/outputs_model/HWRF/samples/"
file_name = "olivia17e.2018090600.hwrfprs.core.0p015.f000.grb2"
ds = xr.open_dataset(path_data+file_name,engine="pynio")
