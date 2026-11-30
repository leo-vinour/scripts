#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 28 09:41:45 2018

@author: stage-legos
"""
from data_import_lib import read_netcdf_wrf_2D
import numpy as np
from data_process_lib import extract_infos_bt,haversine,track_eye_wrf_t,cart2pol,RMW_SAR,R34_maxwnd_SAR, \
eval_asymmetry,eye_shape_extraction


file_model = '/home/stage-legos/lvinour/DATA/wrfout_08_30_15H.nc'

time,lon,lat,mask,u10,v10,psfc,rain = read_netcdf_wrf_2D(file_model,['Times','XLONG','XLAT','LANDMASK','U10','V10','PSFC','RAINNC'])

windspd = np.sqrt(u10[-1]**2+v10[-1]**2)

time = time[-1]
psfc = psfc[-1]
rain = (rain[-1]-rain[0])*24
psfc.mask = mask
cycname = 'LESTER_ep_2016'

infos_bt = extract_infos_bt(cycname,time)

lon_eye_bt,lat_eye_bt,theta = infos_bt[0],infos_bt[1],infos_bt[11]

i_far_bt,j_far_bt = np.where(haversine(lon,lat,lon_eye_bt,lat_eye_bt)>100)

windspd_near_bt = windspd.copy()
windspd_near_bt.mask[i_far_bt,j_far_bt] = True
psfc_near_bt = psfc.copy()
psfc_near_bt.mask[i_far_bt,j_far_bt] = True

if (len(np.where(np.isinf(lon)==True)[0])==0) & (np.ma.max(windspd)*1.944>34.) & (len(np.where(windspd_near_bt.mask!=True)[0])!=0):
    lon_eye,lat_eye,maxwnd = track_eye_wrf_t(lon,lat,windspd_near_bt,psfc_near_bt)
    if np.max(windspd)*1.944 >= 34. :            
        eye_pos = np.array([lon_eye,lat_eye])
        radius = np.linspace(0,3,301,endpoint=True)
        azim = np.linspace(0,360,360+1,endpoint=True)
        print 'Converting to polar coordinates...'
        lon_pol,lat_pol,[windspd_pol,psfc_pol,rain_pol] = cart2pol(radius,azim,lon_eye,lat_eye,lon,lat, \
                        [windspd,psfc,rain],'nearest')
        print 'Computing RMW ...'
        rmw_rad = RMW_SAR(lon_eye,lat_eye,radius,azim,windspd_pol)
        print 'Computing 34 knots radii and wind asymmetries...'
        r34,rmaxwnd_deg,rmaxwnd_m,wnds,qdt_r34_deg,qdt_r34_m,qdt_maxwind = R34_maxwnd_SAR(radius,azim,lon_eye,lat_eye, \
                                                                        lon_pol,lat_pol,windspd_pol,theta,rmw_rad)
        rmw_azim = np.nanmean(rmaxwnd_m)
        maxwind = np.nanmax(wnds)
        print 'Evaluating asymmetry...'
        asym_coefs,qdt_hwinds,qdt_num_maxwind = eval_asymmetry(lon_eye,lat_eye,radius,azim,lon_pol,lat_pol,windspd_pol, \
                                                           theta,wnds,rmaxwnd_deg)
        print 'Extracting eye shape...'
        locs_maxgrd,locs_maxgrd_smth,azim_pks = eye_shape_extraction(radius,azim,lon_eye,lat_eye,lon_pol,lat_pol \
                                                                     ,windspd_pol,theta,rmaxwnd_deg)
        SAR_info = [eye_pos,maxwind,rmw_rad,rmw_azim,qdt_r34_m,qdt_maxwind,'','',asym_coefs,qdt_hwinds, \
                    qdt_num_maxwind,azim_pks,r34,rmaxwnd_deg,qdt_r34_deg,wnds,radius,azim,lon_pol,lat_pol \
                    ,locs_maxgrd,locs_maxgrd_smth,'none']
