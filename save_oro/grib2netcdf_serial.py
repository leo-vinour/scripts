import xarray as xr
import os
import glob
import numpy as np
#import netCDF4 as nc4
import datetime
import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/OROWSHI/')
import fcts_hwrf_proc as phwrf

def grib2netcdf(idx,redo_genlist=False):

    #path_data = os.path.join('C:','Users','leo.vinour','Mes Documents','Work','DATA','HWRF','GRIB')
    path_data = '/home/datawork-cersat-public/provider/noaa/model/hwrf/*/*/'
    path_save = '/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/HWRF/SURFACE_BY_EVENT/'
    #path_data =r'C:\Users\leo.vinour\Mes Documents\Work\DATA\HWRF\GRIB'
    #files_grb_syno = np.array(glob.glob(os.path.join(path_data,'*.synoptic.*.grb2')))

    ds_hwrf = phwrf.gen_db_hwrf_ibtracs(path_data,path_save)
    dss_hwrf_grps = ds_hwrf.groupby(ds_hwrf.ID_IBTRACS)
    dss_hwrf_grps[list(dss_hwrf_grps.groups.keys())[0]]['filename']

    if redo_genlist:
        cycnames = list(dss_hwrf_grps.groups.keys())
        fl_list_cycs = open(path_save+'listing_tcnames.txt','w')
        fl_list_cycs.writelines(list(np.array([cyc+'\n' for cyc in cycnames])))
        fl_list_cycs.close()

    flsk = dss_hwrf_grps[idx]

    phwrf.gen_netcdf_3D(idx,flsk,path_save) 

fl_list = '/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/HWRF/SURFACE_BY_EVENT/
fl_lines = open(fl_list,'w')
for fl in fl_lines.readlines():
    grib2netcdf(fl)

if __name__ =='__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Program for rotating images')
    parser.add_argument('--verbose',action='store_true',default=False)
    parser.add_argument('--input',default=None,required=True)

    args = parser.parse_args()
    grib2netcdf(args.input)

