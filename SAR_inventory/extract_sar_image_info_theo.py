#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Thu Feb  7 10:35:49 2019

@author: lvinour
"""
import os
import sys
import datetime
import subprocess
import numpy as np
import scipy.interpolate as interp
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/tc_center_new_algo/tc_center/tc_center/')
from functions import *
import matplotlib.pyplot as plt
import pandas as pd

def orig_file_ref(path,flname):
    fl_out = open(path+'scfile_'+flname.split('/')[-2]+'.txt','w')
    fl_out.write(flname)
    fl_out.close()

def extract_sar_image_info(imlist,infos_bt,cycnames,fl_out,outpath_gen,process_name,redos,dos,ii_beg='beg',ii_end='end',ssts=[],cws=[],shears=[],ftype='new'):
    if ii_beg=='beg' :
        ii_beg = 0
    if ii_end=='end' :
        ii_end = len(imlist)
    outpath_gen_loc = outpath_gen+process_name+'/'
    SAR_infos_dict = pd.DataFrame(data=[{}])
    redos_0 = np.copy(redos)
    for i in range(ii_beg,ii_end):
        redos = redos_0
        print(str(i+1)+'/'+str(len(imlist)))
        ncfl = '/'.join(imlist[i].split('/')[0:-1])
        if not os.path.isdir(outpath_gen_loc+'data/'+ncfl.split('/')[-1]):
            os.system('mkdir '+outpath_gen_loc+'data/'+ncfl.split('/')[-1])
        if not os.path.isdir(outpath_gen_loc+'plots/'+ncfl.split('/')[-1]):
            os.system('mkdir '+outpath_gen_loc+'plots/'+ncfl.split('/')[-1])
        orig_file_ref(outpath_gen_loc+'data/'+ncfl.split('/')[-1]+'/',imlist[i])
        ncfile = subprocess.getoutput('find '+ncfl+'/post_processing/nclight_L2M/*owi*-000003-*_ll_gd.nc')
        date_beg = datetime.datetime.strptime(ncfile.split('/')[-1].split('-')[4],'%Y%m%dT%H%M%S')
        date_end = datetime.datetime.strptime(ncfile.split('/')[-1].split('-')[5],'%Y%m%dT%H%M%S')
        cycname = cycnames[i]
        SAR_info_dict = {'ID':ncfl.split('/')[-1],'CYCNAME':cycname,'DATE':datetime.datetime.strftime(date_beg,format='%Y/%m/%d_%H:%M:%S'),\
                         'EYE_POS':np.nan,'MAXWIND':np.nan,'RIMW':np.nan,'RMW':np.nan,'MASK_H':np.nan, 'HETERO_RATIO':np.nan,'FFTS':np.nan,'INTEGRALS':np.nan,\
                     'R34':np.nan,'RMAXWND':np.nan,'WNDS':np.nan,'EYE_SLP_1':np.nan,'EYE_SLP_SMTH_1':np.nan,
                     'EYE_SLP_2':np.nan,'EYE_SLP_SMTH_2':np.nan,'RADIUS':np.nan,\
                     'AZIM':np.nan,'LON_POL':np.nan,'LAT_POL':np.nan,'LOCS':np.nan,'LOCS_SMTH':np.nan,'EL_SHP':np.nan,\
                     'EL_MAXWND':np.nan,'EL_WR':np.nan,'FRAC_PTS_WR':np.nan,'ERR_WR_STD':np.nan,'LON_POL_BESS':np.nan,\
                     'LAT_POL_BESS':np.nan,'POWERS_WN_RADIAL_DISTRIB':np.nan,'ANGLES_WN_RADIAL_DISTRIB':np.nan,\
                     'WINDSPD_POL_CMPNTS':np.nan,'DIFF_WINDMAX_SIDES':np.nan,'ERROR_MESSAGE':np.nan}
        if ((cycname != 'no_name') & (np.abs(date_end-date_beg)<=datetime.timedelta(minutes=10)) & \
        (infos_bt[i]['SPD']*1.944>=20.)):
            atcf_lon,atcf_lat,spd_bt,atcf_rmw,r34,trspd_bt,dir_trck_bt,time_bt,lons_bt,lats_bt,winds_bt = \
            infos_bt[i]['X_EYE'],infos_bt[i]['Y_EYE'],infos_bt[i]['SPD'],infos_bt[i]['RMW'],infos_bt[i]['R34'],infos_bt[i]['TRSPD'],\
            infos_bt[i]['STORM_DIR'],infos_bt[i]['TIME_VECT'],infos_bt[i]['XEYE_VECT'],infos_bt[i]['YEYE_VECT'],infos_bt[i]['INTENS_VECT']
            r34 = np.mean(r34)

            lon, lat, windspd, winddir, nrcs, nd, FB, footprint_wkt = open_SAR_image(ncfile)
        
            ## 2. mask outliers (subswaths, and isolated outliers) ##
            ## Supposed to exclude rain signatures from the process. To do that, a gradient and a sliding
            # windows to compute diff with neighbours of each pixel is used.
            [windspd, nd, nrcs], mask_flt = mask_outlier_points(lon, lat, windspd, [nd, nrcs])
            sar_maxwind_kts = np.nanmax(windspd)
            # Use atcf track point position as first guess
            lon_eye_fg = atcf_lon
            lat_eye_fg = atcf_lat

            # first guess of TC center is computed on the low-resolved wind field (25km resolution), as the location of the value of maximum wind
            # lon_eye_fg, lat_eye_fg = np.median(lon_lr[windspd_lr > np.quantile(windspd_lr, 0.99)]), np.median(
            #    lat_lr[windspd_lr > np.quantile(windspd_lr, 0.99)])

            ## 3. Apply heterogeneity and remove it near the eye ##
            # This will simply find indices around the first guess eye and remove the previously computed mask in this area.
            [windspd_hetero_msk, nd_hetero_msk], mask_h = mask_hetero(lon, lat, windspd, [nd], FB, lon_eye_fg, lat_eye_fg,max(4 * atcf_rmw, r34))

            ## 4. Track the eye position ##
            lon_eye_old, lat_eye_old, lon_eye_hwnd, lat_eye_hwnd, msk_hwind, dist_search_hwind, msk_lwind, dist_search_lwind,\
            i_hwind, j_hwind, i_lwind, j_lwind, \
            status = track_eye_sar(lon, lat, lon_eye_fg, lat_eye_fg, windspd_hetero_msk, rad=max(2 * atcf_rmw, r34 / 2),
                                   atcf_rmw=atcf_rmw)


            ## 5. Reapply heterogeneity mask outside the eye ##

            [windspd, nd, nrcs], mask_h = mask_hetero(lon, lat, windspd, [nd, nrcs], FB, lon_eye_old, lat_eye_old,
                                                      max(2 * atcf_rmw, r34 / 2))

            lons_eye_shape = []
            lats_eye_shape = []
            lon_eye = lon_eye_old
            lat_eye = lat_eye_old
            if status == 0:
                ## 6. re-center the eye position and retrieve eye shape estimation ##
                lon_eye, lat_eye, rad, azim, rads_shp = center_eye(lon, lat, lon_eye_old, lat_eye_old, windspd,
                                                                   method_shape_eye=1)
                # fact_eye_shp can be parametered in order to extend the eye shape #
                fact_eye_shp = 1.
                rads_shp_expanded = rads_shp * fact_eye_shp
                lons_eye_shape = [lon_eye_old + rads_shp_expanded[i] * np.cos(azim[i] * np.pi / 180) for i in
                                  range(0, len(azim))]
                lats_eye_shape = [lat_eye_old + rads_shp_expanded[i] * np.sin(azim[i] * np.pi / 180) for i in
                                  range(0, len(azim))]

    return SAR_infos_dict