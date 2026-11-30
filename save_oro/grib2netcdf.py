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
#import netCDF4 as nc4
import datetime
from fcts_hwrfproc import subsamp_d3D, haversine

path_data = os.path.join('C:','Users','leo.vinour','Mes Documents','Work','DATA','HWRF','GRIB')
path_data = '/home/datawork-cersat-public/provider/noaa/model/hwrf/arthur4/202104/'
path_save = '/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/HWRF/SURFACE_BY_EVENT/'
#path_data =r'C:\Users\leo.vinour\Mes Documents\Work\DATA\HWRF\GRIB'
files_grb_core = np.array(glob.glob(os.path.join(path_data,'surigae*.core.*.grb2')))
#files_grb_syno = np.array(glob.glob(os.path.join(path_data,'*.synoptic.*.grb2')))


# retrieve events names #
cycnames = np.array([os.path.split(fl)[-1].split('.')[0] for fl in files_grb_core])
# retrieve initial forecast times #
dates_0 = np.array([datetime.datetime.strptime(os.path.split(fl)[-1].split('.')[1],'%Y%m%d%H') for fl in files_grb_core])
# retrieve forecast dates (every 6h) #
dates_fc = np.array([int(os.path.split(fl)[-1].split('.')[5][1::]) for fl in files_grb_core])
# retrieve file dates = initial forecast + forecast date
dates_fl = np.array([dates_0[tt]+datetime.timedelta(hours=float(dates_fc[tt])) for tt in range(0,len(dates_0))])
# retrieve indices of 3-hours files i.e. initial + 3h forecasts
isort = np.argsort(dates_fl)
dates_fl = dates_fl[isort]
dates_0 = dates_0[isort]
dates_fc = dates_fc[isort]
cycnames = cycnames[isort]
files_grb_core =files_grb_core[isort]


i_fls = np.where((dates_fc==3)|(dates_fc==6))[0]

events = np.array(list(set(cycnames)))
fls_cyc = []
times = []
for cyc in events:
    i_cyc = np.where(cycnames[i_fls]==cyc)[0]
    fls_cyc.append(np.array(files_grb_core[i_fls])[i_cyc])
    times.append(dates_fl[i_fls][i_cyc])

#%%
for kev in range(0,len(events)):
    print('PROCESSING '+events[kev]+'...')
    cyc = events[kev]
    dss = []
    for fl in fls_cyc[kev]:
        ds_sf = xr.open_dataset(fl,engine='cfgrib',filter_by_keys={'typeOfLevel': 'surface','stepType':'instant'})
        #for v in ds_sf:
        #    print("{}, {}, {}".format(v, ds_sf[v].attrs["long_name"], ds_sf[v].attrs["units"]))
        lon,lat = ds_sf.variables['elon'].values,ds_sf.variables['nlat'].values
        ds_3D = xr.open_dataset(fl,engine='cfgrib',filter_by_keys={'typeOfLevel': 'isobaricInhPa'})
        #for v in ds_3D:
        #    print("{}, {}, {}".format(v, ds_3D[v].attrs["long_name"], ds_3D[v].attrs["units"]))

        z3D = ds_3D.variables['gh'].values/9.81
        zvect = z3D.mean(axis=1).mean(axis=1)

        vlist = ['u','v','w','absv']
        ds_3D_surf = subsamp_d3D(ds_3D)[vlist]
        #ds_3D_surf_500 = subsamp_d3D(ds_3D,z=500.,zvect=zvect)[vlist]
        if 'prate' in np.array(list(ds_sf.keys())):
            vlist_s = ['sp','prate','sr','elon','nlat','lsm']
            ds_surf = ds_sf[vlist_s]
        else:
            vlist_s = ['sp','sr','elon','nlat','lsm']
            ds_surf = ds_sf[vlist_s]
            ds_surf['prate'] = (['longitude','latitude'], ds_surf['sp'].values*np.NaN)
        #ds_3D.to_netcdf(path=fl.split('.grb2')[0]+'.nc')
        ds_all = xr.merge([ds_3D_surf,ds_surf])
        ds_all = ds_all.reset_index(('longitude', 'latitude'))
        ds_all = ds_all.rename({'longitude': 'x', 'latitude': 'y'})
        ds_all = ds_all.assign_coords({'x': np.arange(0,np.shape(ds_surf['elon'].values)[0]), 'y': np.arange(0,np.shape(ds_surf['elon'].values)[1])})
        for ky in list(ds_all.keys()):
            if not (ky in ['lsm','elon','nlat']):
                ds_all[ky].values=np.ma.array(ds_all[ky].values,mask=ds_all['lsm'].values)
        dss.append(ds_all)
    xrdates = xr.DataArray(data=times[kev],name='simu_time')
    xr_event = xr.concat(dss,xrdates)
    if os.path.isfile(os.path.join(path_save,'hwrf_surface_'+cyc+'.nc')):
        os.system('rm '+os.path.join(path_save,'hwrf_surface_'+cyc+'.nc'))
    xr_event.to_netcdf(path=os.path.join(path_save,'hwrf_surface_'+cyc+'.nc'))

