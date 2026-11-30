import xarray as xr
import os
import glob
import numpy as np
#import netCDF4 as nc4
import datetime
import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/OROWSHI/')
import fcts_hwrf_proc as phwrf

def gen_metadata(fl,path_data='/home/datawork-cersat-public/cache/public/ftp/project/tempo_hwrf_archives/',\
    path_save = '/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/HWRF/GRIB_METADATA/'):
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

    dsk['dt_core'] = ('t', [fl.split('/')[-1].split('.')[1]],{'long_name':'File date'})
    dsk['id_core'] = ('t', [fl.split('/')[-1].split('.')[0]],{'long_name':'File ID'})
    dts_trak = np.array([fl.split('/')[-1].split('.')[1] for fl in files_trk])
    ids_trak = np.array([fl.split('/')[-1].split('.')[0] for fl in files_trk])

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
        infos = phwrf.get_info(files_trk[i_id][i_trk])
        basin,vmax,lon,lat = [infos['basin']],[infos['vmax']/1.944],xr.DataArray(infos['lon']),xr.DataArray(infos['lat'])
    else:
        ds_fl = xr.open_dataset(str(dsk['filename'].data[0]),engine='cfgrib',filter_by_keys={'typeOfLevel': 'surface','stepType':'instant'})
        ds_3D = xr.open_dataset(str(dsk['filename'].data[0]),engine='cfgrib',filter_by_keys={'typeOfLevel': 'isobaricInhPa'})[['u','v']].isel(isobaricInhPa=0)
        basin,lon,lat,vmax = ['Unknown'],ds_fl.elon.isel(longitude=int(ds_fl.dims['longitude']/2),\
                                                         latitude=int(ds_fl.dims['latitude']/2)),\
        ds_fl.nlat.isel(longitude=int(ds_fl.dims['longitude']/2),latitude=int(ds_fl.dims['latitude']/2)),[np.sqrt(ds_3D.u**2+ds_3D.v**2).max().data]
    dsk['basin'] = ('t', basin, {'long_name':'Basin'})
    dsk['vmaxs'] = ('t', vmax, {'units':'m/s','long_name':'Maximum Wind (from HWRF TRK files)'})
    dsk['lons'] = ('t', [float(lon.data)], {'units':'degrees_east','long_name':'Center Longitude (from HWRF TRK files)'})
    dsk['lats'] = ('t', [float(lat.data)], {'units':'degrees_north','long_name':'Center Latitude (from HWRF TRK files)'})
    dsk.to_netcdf(path_save+'metadata_'+dsk.filename.data[0].split('/')[-1]+'.nc')

if __name__ =='__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Program for rotating images')
    parser.add_argument('--verbose',action='store_true',default=False)
    parser.add_argument('--input',default=None,required=True)

    args = parser.parse_args()
    gen_metadata(args.input)

