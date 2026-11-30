import xarray as xr
import os
import glob
import numpy as np
#import netCDF4 as nc4
import datetime
import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/OROWSHI/')
import fcts_hwrf_proc as phwrf

#path_data = os.path.join('C:','Users','leo.vinour','Mes Documents','Work','DATA','HWRF','GRIB')
path_data = '/home/datawork-cersat-public/provider/noaa/model/hwrf/*/*/'
path_save = '/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/HWRF/SURFACE_BY_EVENT/'
#path_data =r'C:\Users\leo.vinour\Mes Documents\Work\DATA\HWRF\GRIB'
#files_grb_syno = np.array(glob.glob(os.path.join(path_data,'*.synoptic.*.grb2')))

ds_hwrf = phwrf.gen_db_hwrf_ibtracs(path_data,path_save,redo_metadata=True)

