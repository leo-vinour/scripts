import xarray as xr
import os
import glob
import pandas as pd
import fcts_hwrf_proc as phwrf

def proj2polar(fl,path_save_cnt,path_save_pol):
    
    ds_cyc_2D = xr.open_dataset(fl,engine='netcdf4')
    ds_cyc_2D['dates'] = ('t',pd.to_datetime(ds_cyc_2D.dates),ds_cyc_2D.dates.attrs)
    dict_hwrf = ds_cyc_2D.isel(t=0)
    
    ds_proc = dict_hwrf.copy()
    print(fl+' : '+'retrieving center...')
    ds_cnt = phwrf.get_center_loc(ds_proc)
    
    outpath = path_save_netcdf+str(ds_out.year.isel(t=0).data)+'/'+'%02d' %(ds_out.month.isel(t=0).data)+'/'+\
    str(ds_out.isel(t=0).dates.dt.strftime('%d').data)+'/'
    outname = str(ds_out.isel(t=0).dates.dt.strftime('%Y%m%d_%H%M%S').data)+'_'+\
    str(ds_out.isel(t=0).id_core.data)+'_'+str(ds_out.isel(t=0).dates_forecast_ini.dt.strftime('%Y%m%d_%H%M%S').data)+'_f'+'%003d' %(ds_out.isel(t=0).dates_forecast.data*10**(-9)/(3600))+'_hwrf_cart_surface_cnt.nc'
    if not os.path.isdir(outpath):
        os.makedirs(outpath)
    
    ds_cnt.to_netcdf(os.path.join(outpath,outname))
    print('saved centered file')
    
    ds_pol = phwrf.polar_proj(ds_cnt)

    outpath = path_save_netcdf+str(ds_out.year.isel(t=0).data)+'/'+'%02d' %(ds_out.month.isel(t=0).data)+'/'+\
    str(ds_out.isel(t=0).dates.dt.strftime('%d').data)+'/'
    outname = str(ds_out.isel(t=0).dates.dt.strftime('%Y%m%d_%H%M%S').data)+'_'+\
    str(ds_out.isel(t=0).id_core.data)+'_'+str(ds_out.isel(t=0).dates_forecast_ini.dt.strftime('%Y%m%d_%H%M%S').data)+'_f'+'%003d' %(ds_out.isel(t=0).dates_forecast.data*10**(-9)/(3600))+'_hwrf_pol_surface.nc'
    if not os.path.isdir(outpath):
        os.makedirs(outpath)
    
    ds_pol.to_netcdf(os.path.join(outpath,outname))
    print('saved polar file')

if __name__ =='__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Program for retrieving HWRF center and projecting to polar file')
    parser.add_argument('--verbose',action='store_true',default=False)
    parser.add_argument('--input',default=None,required=True)

    args = parser.parse_args()
    
    path_gen = '/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/HWRF/'
    path_save_pol = os.path.join(path_gen,"SURFACE_POLAR_CNT")
    path_save_cnt = os.path.join(path_gen,"SURFACE_CARTESIAN_CNT")

    proj2polar(args.input,path_save_cnt,path_save_pol)
