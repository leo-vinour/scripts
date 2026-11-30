#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Feb  6 10:50:02 2023
@author: lvinour
"""
import xarray as xr
import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import pandas as pds
#import netCDF4 as nc4

path_data = os.path.join('C:','Users','leo.vinour','Mes Documents','Work','DATA','HWRF','GRIB')
path_data =r'C:\Users\leo.vinour\Mes Documents\Work\DATA\HWRF\GRIB'
files_grb_core = glob.glob(path_data+'\*.core.*.grb2')
files_grb_syno = glob.glob(path_data+'\*.synoptic.*.grb2')
fl = files_grb_core[1]
#ds = xr.open_dataset(fl,engine='cfgrib')
ds_sf = xr.open_dataset(fl,engine='cfgrib',filter_by_keys={'typeOfLevel': 'surface','stepType':'instant'})
for v in ds_sf:
    print("{}, {}, {}".format(v, ds_sf[v].attrs["long_name"], ds_sf[v].attrs["units"]))
lon,lat = ds_sf.variables['elon'].values,ds_sf.variables['nlat'].values
ds_3D = xr.open_dataset(fl,engine='cfgrib',filter_by_keys={'typeOfLevel': 'isobaricInhPa'})
for v in ds_3D:
    print("{}, {}, {}".format(v, ds_3D[v].attrs["long_name"], ds_3D[v].attrs["units"]))
u,v = ds_3D.variables['u'].values,ds_3D.variables['v'].values



#"""
#conda create -n env_xarray python=3.9 boto3=1.20 bottleneck=1.3 cdms cftime=1.5 coveralls dask-core flox h5netcdf h5py=3.6 hdf5=1.12 hypothesis iris lxml=4.7 matplotlib-base=3.5 netcdf4=1.5.7 numba=0.55 numpy=1.21 packaging=21.3 pandas=1.4 pint pip pseudonetcdf pydap pytest pytest-cov pytest-xdist rasterio=1.2 scipy=1.7 seaborn=0.11 toolz=0.11 typing_extensions zarr
#"""