import os
import subprocess
import glob
import xarray as xr
import sys
import pandas as pd
import fcts_wrffl_proc as wrfprc
import numpy as np

def polproj_wrf(flwrf,path_out):
    print("processing "+flwrf)
    vars = ['XLONG','XLAT','Times','W','U10','V10','P','PH','PHB','LANDMASK']
    ds = xr.open_dataset(flwrf)
    dsout = xr.Dataset()
    ds['Z'] = (ds.PH+ds.PHB)/9.81
    ds['bottom_top_stag'] = ds.Z.mean(dim=('south_north','west_east')).isel(Time=0)
    dsout['date'] = (('t'),ds.Times.data,{'long_name':'Date'})
    dsout['Event'] = ('info',[flwrf.split(os.path.sep)[-3]])
    dsout['W'] = (('t','y','x'),ds.W.interp(bottom_top_stag=50.).data,{'long_name':'Vertical Velocity (at 50m)'})
    dsout['LON'] = (('t','y','x'),ds.XLONG.data,{'long_name':'Longitude'})
    dsout['LAT'] = (('t','y','x'),ds.XLAT.data,{'long_name':'Latitude'})
    dsout['U'] = (('t','y','x'),ds.U10.data,{'long_name':'Zonal Wind Speed component'})
    dsout['V'] = (('t','y','x'),ds.V10.data,{'long_name':'Meridional Wind Speed component'})
    dsout['dates'] = ('t',pd.to_datetime(dsout.date.astype('U'),format='%Y-%m-%d_%H:%M:%S'))

    dsout['lonc'] = ('t',ds.XLONG.isel(ds.P.isel(bottom_top=1).where(ds.LANDMASK==0).argmin(dim=('south_north','west_east'))).data,{'long_name':'center longitude'})
    dsout['latc'] = ('t',ds.XLAT.isel(ds.P.isel(bottom_top=1).where(ds.LANDMASK==0).argmin(dim=('south_north','west_east'))).data,{'long_name':'center latitude'})

    dss = []
    for tt in range(0,dsout.dims['t']):
        ds = dsout.isel(t=tt)
        dss.append(wrfprc.get_center_loc(ds))
    dsout['lonc'] = ('t',xr.concat(dss,dim='t').lonc.data,{'long_name':'center longitude'})
    dsout['latc'] = ('t',xr.concat(dss,dim='t').latc.data,{'long_name':'center latitude'})
    dsout['dir_trck'] = ('t',wrfprc.cmp_trackdir(dsout.lonc,dsout.latc).data)
    dss = []
    for tt in range(0,dsout.dims['t']):
        ds = dsout.isel(t=tt)
        dss.append(wrfprc.polar_proj(ds))
    dspol = xr.concat(dss,dim='t')
    dspol['r'] = dspol.r
    dspol['az'] = dspol.az
    dspol = dspol.drop(('x','y'))
    vspol = ['LON','LAT','U','V','W','XKM','YKM']
    dspol = dspol[vspol]
    for vpol in vspol:
        dspol[vpol+'_pol'] = dspol[vpol]
    dspol = dspol.drop(vspol)
    dspol['Vmax'] = np.sqrt(dspol.U_pol**2+dspol.V_pol**2).max(dim=("r","az"))
    dspol['Rmax'] = np.sqrt(dspol.U_pol**2+dspol.V_pol**2).mean(dim="az").argmax(dim=("r"))
    dspol['IntRate'] = ('t',wrfprc.cmp_intrate(dspol.Vmax,dsout.dates).data)

    dsout = xr.merge((dsout,dspol))
    for tt in range(0,dsout.dims['t']):
        dsout.isel(t=tt).to_netcdf(os.path.join(path_out,str(dsout.Event.isel(info=0).data)+'_'+\
        str(dsout.isel(t=tt).dates.dt.strftime('%Y%m%d_%H%M%S').data)+'_wrf_uvw_polar.nc'))
        print("OK, saved to "+os.path.join(path_out,str(dsout.Event.isel(info=0).data)+'_'+str(dsout.isel(t=tt).dates.dt.strftime('%Y%m%d_%H%M%S').data)+'_wrf_uvw_polar.nc'))

if __name__ =='__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Polar conversion of WRF simus')
    parser.add_argument('--verbose',action='store_true',default=False)
    parser.add_argument('--input',default=None,required=True)
    
    args = parser.parse_args()
    
    path_out = '/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/WRF_polar'
    
    polproj_wrf(args.input,path_out)