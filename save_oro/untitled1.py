import os
import subprocess
import glob
import xarray as xr

path_wrf = '/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/'
files = glob.glob(os.path.join(path_wrf,'*','outputs_frc_wrf','wrfout_d03_2*00'))

for flwrf in fls:
    ds = xr.open_dataset(flwrf)
    dsout = xr.Dataset()
    ds['Z'] = (ds.PH+ds.PHB)/9.81
    dsout['W'] = (('t','x','y'),ds.W.isel(bottom_top_stag=1).data,{'long_name':'Vertical Velocity'}