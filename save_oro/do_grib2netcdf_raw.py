import xarray as xr
import os
import glob
import fcts_hwrf_proc as phwrf

def grib2netcdf(fl):

    path_save_netcdf = '/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/HWRF/SURFACE_CARTESIAN_RAW/'

    dsf = xr.open_dataset(fl,engine='netcdf4').isel(t=0)
    dsf2D = phwrf.get_2D_fields(str(dsf.filename.data))
    ds_out = xr.merge((dsf.expand_dims(dim={'t':1}),dsf2D.expand_dims(dim={'t':1})))
    outpath = path_save_netcdf+str(ds_out.year.isel(t=0).data)+'/'+'%02d' %(ds_out.month.isel(t=0).data)+'/'+\
    str(ds_out.isel(t=0).dates.dt.strftime('%d').data)+'/'
    outname = str(ds_out.isel(t=0).dates.dt.strftime('%Y%m%d_%H%M%S').data)+'_'+\
    str(ds_out.isel(t=0).id_core.data)+'_'+str(ds_out.isel(t=0).dates_forecast_ini.dt.strftime('%Y%m%d_%H%M%S').data)+'_f'+'%003d' %(ds_out.isel(t=0).dates_forecast.data*10**(-9)/(3600))+'_hwrf_cart_surface.nc'
    if not os.path.isdir(outpath):
        os.system('mkdir -p '+outpath)
    ds_out.to_netcdf(outpath+outname)
    print("OK, saved output to "+outpath+outname)
    #phwrf.proj_to_polar(ds_cyc_3D,path_save) 

if __name__ =='__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Program for converting from GRIB to NETCDF referenced file')
    parser.add_argument('--verbose',action='store_true',default=False)
    parser.add_argument('--input',default=None,required=True)

    args = parser.parse_args()
    grib2netcdf(args.input)

