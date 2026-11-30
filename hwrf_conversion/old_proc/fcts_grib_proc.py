import xarray as xr
import os
import glob
import pandas as pd
import numpy as np
import datetime
import fcts_hwrf_proc as phwrf
import subprocess

def gen_metadata(fl,path_save,rep=True):
    outfl = os.path.join(path_save,'metadata_'+os.path.split(fl)[-1]+'.nc')
    path_data = os.path.split(fl)[0]
    if (rep | (not os.path.isfile(outfl))):
        files_trk = np.array(glob.glob(os.path.join(path_data,'*.trak.hwrf.3hourly')))
        dsk = xr.Dataset()
        dsk['filename'] = (('t'), [fl],{'long_name':'Original file name'})
        dsk['dates_forecast_ini'] = ('t', [datetime.datetime.strptime(os.path.split(fl)[-1].split('.')[1],'%Y%m%d%H')], \
                                    {'long_name':'Initial forecast date'})

        # retrieve forecast dates #

        dsk['dates_forecast'] = ('t',[datetime.timedelta(hours=int(os.path.split(fl)[-1].split('.')[5][1::]))],\
                                 {'long_name':'Time since forecast start'})
        dsk['dates'] = ('t',(dsk['dates_forecast_ini']+dsk['dates_forecast']).data,{'long_name':'Date'})

        # retrieve events names, and metadata #

        dsk['year'] = ('t',dsk['dates_forecast_ini'].dt.year.data,{'long_name':'Year'})
        dsk['month'] = ('t',dsk['dates_forecast_ini'].dt.month.data,{'long_name':'Month'})
        dsk['ID'] = ('t', [int(os.path.split(str(dsk['filename'].data[0]))[-1].split('.')[0][-3:-1])],{'long_name':'ID number = TC yearly index'})
        dsk['cycname'] = ('t', [os.path.split(str(dsk['filename'].data[0]))[-1].split('.')[0][0:-3].upper()],{'long_name':'TC name'})
        dsk['longname'] = ('t', [str(dsk['cycname'].data[0])+'_'+'%02d' %(dsk['ID'].data[0])+'_'+str(dsk['year'].data[0])\
                                 +'_'+'%02d' %(dsk['month'].data[0])],{'long_name':'TC long name = NAME_ID_BASIN_YEAR'})

        dsk['dt_core'] = ('t', [os.path.split(fl)[-1].split('.')[1]],{'long_name':'File date'})
        dsk['id_core'] = ('t', [os.path.split(fl)[-1].split('.')[0]],{'long_name':'File ID'})
        dts_trak = np.array([os.path.split(fl)[-1].split('.')[1] for fl in files_trk])
        ids_trak = np.array([os.path.split(fl)[-1].split('.')[0] for fl in files_trk])

        # retrieve Lon,Lat,Basin,Vmax from matching track file. Match = closest date in .trk. files with the same event name as .core. files #

        basins = np.zeros(len(dsk['filename']),dtype='U20')
        vmaxs = np.zeros(len(dsk['filename']))
        warnings = np.zeros(len(dsk['filename']))
        lons = np.zeros(len(dsk['filename']))
        lats = np.zeros(len(dsk['filename']))

        print(dsk['filename'])
        i_id = np.where(ids_trak==dsk['id_core'].data)[0]
        if len(i_id)>0:
            i_trk = np.abs(np.array([datetime.datetime.strptime(tt,'%Y%m%d%H') for tt in dts_trak[i_id]])-\
                           datetime.datetime.strptime(dsk['dt_core'].data[0],'%Y%m%d%H')).argmin()
            infos = phwrf.get_info(files_trk[i_id][i_trk],dsk.dates)
        else:
            ds_fl = xr.open_dataset(str(dsk['filename'].data[0]),engine='cfgrib',filter_by_keys={'typeOfLevel': 'surface','stepType':'instant'})
            ds_3D = xr.open_dataset(str(dsk['filename'].data[0]),engine='cfgrib',filter_by_keys={'typeOfLevel': 'isobaricInhPa'})[['u','v']].isel(isobaricInhPa=0)
            #infos = 
            basin,lon,lat,vmax = 'Unknown',ds_fl.elon.isel(longitude=int(ds_fl.dims['longitude']/2),\
                                                             latitude=int(ds_fl.dims['latitude']/2)),\
            ds_fl.nlat.isel(longitude=int(ds_fl.dims['longitude']/2),latitude=int(ds_fl.dims['latitude']/2)),np.sqrt(ds_3D.u**2+ds_3D.v**2).max().data
            infos = xr.Dataset({'basin':basin,'lon':float(lon.data),'lat':float(lat.data),'vmax':float(vmax),'intrate':0.,'dir':0.})
        dsk['basin'] = ('t', [infos.basin.data], {'long_name':'Basin'})
        dsk['vmaxs'] = ('t', [infos.vmax.data], {'units':'m/s','long_name':'Maximum Wind (from HWRF TRK files)'})
        dsk['lons'] = ('t', [infos.lon.data], {'units':'degrees_east','long_name':'Center Longitude (from HWRF TRK files)'})
        dsk['lats'] = ('t', [infos.lat.data], {'units':'degrees_north','long_name':'Center Latitude (from HWRF TRK files)'})
        dsk['dir_trck'] = ('t', [infos.dir.data], {"units":"degrees_north_from_east","long_name":"HWRF track direction (trigonometric degrees) (from HWRF TRK files)"})
        dsk['intrate'] = ('t', [infos.intrate.data], {"units":"m/s/day","long_name":"HWRF intensification rate (from HWRF TRK files)"})
        dsk.to_netcdf(outfl)
        subprocess.check_output('ncks -O --mk_rec_dmn t '+outfl+' '+outfl,shell=True)
    return outfl

def grib2netcdf(fl,path_save,zsel=0,rep=True):
    
    dsf = xr.open_dataset(fl,engine='netcdf4')
    outpath = os.path.join(path_save,str(dsf.year.isel(t=0).data),'%02d' %(dsf.month.isel(t=0).data),\
    str(dsf.isel(t=0).dates.dt.strftime('%d').data))
    outname = str(dsf.isel(t=0).dates.dt.strftime('%Y%m%d_%H%M%S').data)+'_'+\
    str(dsf.isel(t=0).id_core.data)+'_'+str(dsf.isel(t=0).dates_forecast_ini.dt.strftime('%Y%m%d_%H%M%S').data)+\
    '_f'+'%003d' %(dsf.isel(t=0).dates_forecast.data*10**(-9)/(3600))+'_hwrf_cart_surface.nc'
    outfl = os.path.join(outpath,outname)
    if (rep | (not os.path.isfile(outfl))):
        dsf2D = phwrf.get_2D_fields(str(dsf.isel(t=0).filename.data),zsel=zsel)
        ds_out = xr.merge((dsf,dsf2D.expand_dims(dim={'t':1})))

        if not os.path.isdir(outpath):
            os.makedirs(outpath)
        ds_out.to_netcdf(outfl)
        subprocess.check_output('ncks -O --mk_rec_dmn t '+outfl+' '+outfl,shell=True)
        print("OK, saved output to "+outfl)
        #phwrf.proj_to_polar(ds_cyc_3D,path_save)
    return outfl
    
def cmp_cnt(fl,path_save,rep=True):
    
    outfl = os.path.sep.join(np.concatenate(([path_save],fl.split(os.path.sep)[-4:]))).split('_hwrf_cart_surface.nc')[0]+'_hwrf_cart_surface_cnt.nc'
    if (rep | (not os.path.isfile(outfl))):
        ds_cyc_2D = xr.open_dataset(fl,engine='netcdf4')
        ds_cyc_2D['dates'] = ('t',pd.to_datetime(ds_cyc_2D.dates),ds_cyc_2D.dates.attrs)
        dict_hwrf = ds_cyc_2D.isel(t=0)

        ds_proc = dict_hwrf.copy()
        print(fl+' : '+'retrieving center...')
        ds_cnt = phwrf.get_center_loc(ds_proc)

        if not os.path.isdir(os.path.split(outfl)[0]):
            os.makedirs(os.path.split(outfl)[0])

        ds_cnt.to_netcdf(outfl)
        subprocess.check_output('ncks -O --mk_rec_dmn t '+outfl+' '+outfl,shell=True)
        print('saved centered file')
    return os.path.join(outfl)
    
def proj2polar(fl,path_save,rep=True):
    outfl = os.path.sep.join(np.concatenate(([path_save],fl.split(os.path.sep)[-4:]))).split('_hwrf_cart_surface_cnt.nc')[0]+'_hwrf_pol_surface_cnt.nc'
    if (rep | (not os.path.isfile(outfl))):    
        ds_cnt = xr.open_dataset(fl,engine='netcdf4')
        ds_pol = phwrf.polar_proj(ds_cnt.isel(t=0))
        if not os.path.isdir(os.path.split(outfl)[0]):
            os.makedirs(os.path.split(outfl)[0])
        ds_pol.to_netcdf(outfl)
        subprocess.check_output('ncks -O --mk_rec_dmn t '+outfl+' '+outfl,shell=True)
        print('saved polar file')
    return outfl
