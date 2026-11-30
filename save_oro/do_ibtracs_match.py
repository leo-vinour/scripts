import xarray as xr
import os
import glob
import numpy as np
#import netCDF4 as nc4
import datetime
import sys
import fcts_hwrf_proc as phwrf
import pandas as pd
import subprocess

def gen_matched_ibtracs(fl_list,path_save):
    ### fl_list : list of HWRF files ###
    
    # open IBTRACS file (donwload if necessary by setting update_ibtracs=True) #

    update_ibtracs = False
    if update_ibtracs:
        """ update IBTRACS file """
        os.system('rm /home/datawork-cersat-public/project/shoc/best_tracks/IBTrACS.ALL.v04r00.nc*')
        os.system('wget -P /home/datawork-cersat-public/project/shoc/best_tracks/ https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r00/access/netcdf/IBTrACS.ALL.v04r00.nc')

    file_bt_ibtracs = '/home/datawork-cersat-public/project/shoc/best_tracks/IBTrACS.ALL.v04r00.nc'

    fls = fl_list.split('\n')[0].split(',')

    ds_db = []
    for fl in fls:
        try:
            ds_db.append(xr.open_dataset(fl,engine='netcdf4'))
        except:
            print('Warning : '+fl+' = bad file')

    ds_db = xr.concat(ds_db,dim='t')
    ds_db['dates'] = ('t',pd.to_datetime(ds_db.Time_str,format='%Y%m%d_%H%M%S'))
    ds_db = ds_db.sortby(ds_db.dates)

    xbt = xr.open_dataset(file_bt_ibtracs,engine='netcdf4')

    # Define IBTrACs ID = TCNAME_BASIN_YEAR #

    xbt['ID_IBTRACS'] =  xbt.name.astype('U20').str.cat(xbt.basin.isel(date_time=0).astype('U2'),sep='_').str.cat(xbt.season.astype('U4'),sep='_')

    # extract relevant data #

    xbt = xbt[['name','time','ID_IBTRACS','lon','lat','usa_wind','usa_rmw','usa_pres']]

    # Filter IBTrACs events that are unnamed or occur long before/after the HWRF simulations #

    xbt = xbt.isel(storm=(xbt.time.isel(date_time=0)>ds_db.dates.min()-\
                            xr.DataArray(datetime.timedelta(days=60)))\
                     & (xbt.time.isel(date_time=0)<ds_db.dates.max()+\
                            xr.DataArray(datetime.timedelta(days=60)))\
                     &(xbt.name.astype('U20')!='NOT_NAMED')==True)

    ds_bt = xbt.stack(idbt=('storm','date_time'))
    ds_bt = ds_bt.where(~np.isnan(ds_bt.lon),drop=True)

    ds_hwrf = ds_db

    """ Now that HWRF and IBTrACs datasets are created, we search for the IBTrACs record matching each HWRF file """

    # We define two criteria : time lag inferior to 1h and distance inferior to 200km #

    DT = abs(ds_hwrf.dates-ds_bt.time)<xr.DataArray(datetime.timedelta(hours=6))
    DX = phwrf.haversine(ds_hwrf.lonc,ds_hwrf.latc,ds_bt.lon,ds_bt.lat)<200

    # DT_value regroups the time lags corresponding to the matching records #

    DT_value = abs(ds_hwrf.dates-ds_bt.time).where(DT&DX,xr.DataArray(datetime.timedelta(days=100)))

    # We take only the minimum lag values for each matching records #

    bool_array = (DT&DX).where(DT_value == DT_value.min('idbt'), False)

    ds_bt_reduc = ds_bt.where(bool_array.any(dim='t'),drop=True)
    bool_array = bool_array.where(bool_array.any(dim='t'),drop=True)

    # We defined matched datasets regrouping both HWRF and IBTrACs matched together #

    idx_match_bt = bool_array.argmax(dim='idbt')
    ds_bt_matched_with_wrf = ds_bt_reduc.isel(idbt=idx_match_bt)
    ds_bt_matched_with_wrf = ds_bt_matched_with_wrf.where(bool_array.isel(idbt=idx_match_bt)==1)
    ds_bt_matched_with_wrf = ds_bt_matched_with_wrf.assign(bool_match=bool_array.isel(idbt=idx_match_bt))

    # We now map the matching IBTrACs ID to all timesteps of each HWRF forecast (for events where only a few timesteps have found a match) #

    def check_if_match(x):
        return xr.broadcast(x.isel(t=x.bool_match.argmax()),x)[0]

    ds_bt_matched_with_wrf['ID_IBTRACS'] = ds_bt_matched_with_wrf.groupby(ds_hwrf.Event).map(check_if_match).ID_IBTRACS
    ds_bt_matched_with_wrf['BOOL_IBTRACS'] = ds_bt_matched_with_wrf.groupby(ds_hwrf.Event).map(check_if_match).bool_match

    # We can now assign the new IBTrACs matched information to the HWRF dataset (attributes and labels are modified) #

    ds_hwrf['ID_IBTRACS'] = ('t',ds_bt_matched_with_wrf.ID_IBTRACS.values,{"long_name":"IBTrACs ID = NAME_BASIN_YEAR"})
    ds_hwrf['BOOL_IBTRACS'] = ('t',ds_bt_matched_with_wrf.BOOL_IBTRACS.values,{"units":"bool","long_name":"Match indicator : True if IBTrACs match was found"})
    ds_hwrf['DATE_IBTRACS'] = ('t',ds_bt_matched_with_wrf.time.where(ds_bt_matched_with_wrf.bool_match==1.).dt.strftime('%Y%m%d%H%M%S').values,{"long_name":"IBTrACs date"})
    ds_hwrf['LON_IBTRACS'] = ('t',ds_bt_matched_with_wrf.lon.where(ds_bt_matched_with_wrf.bool_match==1.).values,{"units":"degrees_east","long_name":"Center Longitude (IBTrACs)"})
    ds_hwrf['LAT_IBTRACS'] = ('t',ds_bt_matched_with_wrf.lat.where(ds_bt_matched_with_wrf.bool_match==1.).values,{"units":"degrees_north","long_name":"Center Latitude (IBTrACs)"})
    ds_hwrf['VMAX_IBTRACS'] = ('t',ds_bt_matched_with_wrf.where(ds_bt_matched_with_wrf.bool_match==1.).usa_wind.values,{"units":"m/s","long_name":"Maximum Wind Speed (IBTrACs)"})
    ds_hwrf['PMIN_IBTRACS'] = ('t',ds_bt_matched_with_wrf.where(ds_bt_matched_with_wrf.bool_match==1.).usa_pres.values,{"units":"hPa","long_name":"Minimum Pressure (IBTrACs)"})
    ds_hwrf['RMW_IBTRACS'] = ('t',ds_bt_matched_with_wrf.where(ds_bt_matched_with_wrf.bool_match==1.).usa_rmw.values,{"units":"km","long_name":"Radius of Maximum Wind (IBTrACs)"})
    ds_hwrf['DIR_TRCK_IBTRACS'] = ('t',((np.arctan(ds_hwrf.LAT_IBTRACS.differentiate('t')/ds_hwrf.LON_IBTRACS.differentiate('t'))+np.sign(ds_hwrf.LON_IBTRACS.differentiate('t'))*np.pi)*180./np.pi).data,{"units":"degrees_north_from_east","long_name":"IBTrACs track direction (trigonometric degrees)"})
    ds_hwrf['dates'] = ds_hwrf.dates.dt.strftime('%Y%m%d%H%M%S')
    ds_hwrf = ds_hwrf.where(~np.isnan(ds_hwrf.VMAX_IBTRACS),drop=True)
    ds_hwrf = ds_hwrf.assign_coords({'t':ds_hwrf.dates})

    # Generate NetCDF output file #

    for tt in range(0,ds_hwrf.dims['t']):
        flout = os.path.sep.join(np.concatenate(([path_save],fls[tt].split(os.path.sep)[-4:]))).split('_param_profiles.nc')[0].split('_hwrf_cart_surface_cnt.nc')[0].split('_hwrf_pol_surface_cnt.nc')[0]+'_hwrf_pol_surface_cntbt.nc'
        if not os.path.isdir(os.path.split(flout)[0]):
            os.makedirs(os.path.split(flout)[0])
        ds_hwrf.isel(t=tt).expand_dims('t').to_netcdf(path=flout)
        subprocess.check_output('ncks -O --mk_rec_dmn t '+flout+' '+flout,shell=True)
        print(flout+' : OK')

if __name__ =='__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Program for retrieving IBTrACs data')
    parser.add_argument('--verbose',action='store_true',default=False)
    parser.add_argument('--input',default=None,required=True)
    
    args = parser.parse_args()
    
    path_save = '/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/HWRF/PARAM_PROFILES_BTREF/'
    
    gen_matched_ibtracs(args.input,path_save)

