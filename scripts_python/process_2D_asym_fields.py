#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Fri Feb  7 09:26:31 2020

@author: lvinour
"""



import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
import numpy as np
import datetime
import netCDF4 as nc4
from basic_functions import haversine,str_sign,smth_butter
from data_process_lib import cmp_chavas_profile, cat_saff_simp
import pandas as pds
import os
import matplotlib.pyplot as plt
import scipy.interpolate as interp
from sklearn.preprocessing import MinMaxScaler, StandardScaler



""" This is the main script for statistical processing of SAR image extracted data. \n \

1st section : definition of functions, reading the input file with image data and defining additional variables, \
making control plots of comparison with best-track data

"""

def process_2D_asym_fields(file_list_SAR,path_out_proc,do_chavas_adjustment=False,plot_radial_profiles=False,type_data='WRF'):
    
    nc = nc4.Dataset(file_list_SAR,'r')

    if type_data=='SAR':
        imgIDs = np.squeeze(nc.variables['ID'][:])
        cycnames = np.squeeze(nc.variables['cycname'][:])
        dates = np.array([datetime.datetime.strptime(str(dt[0]),'%Y/%m/%d, %H:%M:%S') for dt in nc.variables['date'][:]])
        times = np.squeeze(nc.variables['time_bt'][:])
        years = np.array([date.year for date in dates])
        basins = np.squeeze(nc.variables['basin'][:])
        lons_eye_bt = np.squeeze(nc.variables['eye_lon_bt'][:])
        lats_eye_bt = np.squeeze(nc.variables['eye_lat_bt'][:])
        windmaxs_bt = np.squeeze(nc.variables['max_spd_bt'][:])
        categories_bt = np.squeeze(nc.variables['cat_safsimp'][:])
        pmins_bt = np.squeeze(nc.variables['min_pres_bt'][:])
        rmws_bt = np.squeeze(nc.variables['rmw_bt'][:])
        r34s_bt = np.squeeze(nc.variables['r34_bt'][:])
        trspds_bt = np.squeeze(nc.variables['trspd'][:])
        int_vec_bt = np.squeeze(nc.variables['int_vec_bt'][:])
        #dates_shear_allvalues = np.squeeze(nc.variables['shear_dates'][:])
        #shear_allvalues = np.squeeze(nc.variables['shear_values'][:])
        #sst_100s = np.squeeze(nc.variables['SST_R100km'][:])
        #sst_200s = np.squeeze(nc.variables['SST_R200km'][:])
        #cw_100s  = np.squeeze(nc.variables['CW_R100km'][:])
        #cw_200s = np.squeeze(nc.variables['CW_R200km'][:])
        lons_eye = np.squeeze(nc.variables['lon_eye_img'][:])
        lats_eye = np.squeeze(nc.variables['lat_eye_img'][:])
        windmaxs_sar = np.squeeze(nc.variables['max_spd_img'][:])
        windmaxs_distrib = nc.variables['maxwind_distrib'][:]
        rmw_sar = np.squeeze(nc.variables['rmw_img'][:])
        rmw_distrib = nc.variables['rmw_distrib'][:]
        yslp_mean_avg = np.squeeze(nc.variables['mean_eyewall_slp_1'][:])
        yslp_mean_reg = np.squeeze(nc.variables['mean_eyewall_slp_2'][:])
        yslps_1 = nc.variables['eye_slps_1'][:]
        yslps_2 = nc.variables['eye_slps_2'][:]
        hetero_ratio = np.squeeze(nc.variables['hetero_ratio'][:])
        categories = np.array([cat_saff_simp(ii) for ii in windmaxs_sar]).astype('unicode')
        radius_vectors = nc.variables['radius_vector'][:]
        radial_profiles = nc.variables['radial_profile'][:]
        
        ffts = nc.groups['Azimuthal_Analysis']
        freqs = ffts.variables['frequencies'][:]
        power_levels_sigs = ffts.variables['power_levels_WN_sigs'][:]
        [el_shp,el_rmw,el_r34,el_mw,el_yslp1,el_yslp2] = np.transpose(power_levels_sigs,[1,0,2])
        [int_shp,int_rmw,int_r34,int_mw,int_yslp1,int_yslp2] = np.transpose(ffts.variables['integral_value_sigs'][:])
        [var_shp,var_rmw,var_r34,var_mw,var_yslp1,var_yslp2] = np.transpose(ffts.variables['variance_value_sigs'][:])
        
        eye = nc.groups['Eye_Properties']
        center_wind = eye.variables['wind_value_eye_center'][:]
        avg_eye_wind = eye.variables['average_wind_eye'][:]
        var_eye_wind = eye.variables['variance_wind_eye'][:]
    
    #ell = nc.groups['Ellipse_Fitting']
    #ell_wr_windval = ell.variables['ellipse_wr_values'][:]
    #ell_wr_angles = ell.variables['ellipse_angles_wr'][:]
    #ell_wr_npts = ell.variables['ellipse_npts_wr'][:]
    #ell_wr_errors = ell.variables['ellipse_errors_wr'][:]
        
        bess = nc.groups['Bessel_Decomposition']
        lons_bess = bess.variables['lon_bessel'][:]
        lats_bess = bess.variables['lat_bessel'][:]
        bess_powers = bess.variables['power_bessel_comp'][:]
        diff_wn1 = bess.variables['diff_wn_1'][:]
    
    elif type_data=='WRF':
        imgIDs = np.squeeze(nc.variables['ID'][:])
        cycnames = np.squeeze(nc.variables['cycname'][:])
        dates = np.array([datetime.datetime.strptime(str(dt[0]),'%Y%m%d_%H%M%S') for dt in nc.variables['date'][:]])
    #    dates = np.array([datetime.datetime.strptime(str(dt[0]),'%Y/%m/%d, %H:%M:%S') for dt in nc.variables['date'][:]])
        times = np.squeeze(nc.variables['time_bt'][:])
        years = np.array([date.year for date in dates])
        basins = np.squeeze(nc.variables['basin'][:])
        categories_bt = np.squeeze(nc.variables['cat_safsimp'][:])
        trspds_bt = np.squeeze(nc.variables['trspd'][:])
        int_vec_bt = np.squeeze(nc.variables['int_vec_bt'][:])
        #dates_shear_allvalues = np.squeeze(nc.variables['shear_dates'][:])
        #shear_allvalues = np.squeeze(nc.variables['shear_values'][:])
        #sst_100s = np.squeeze(nc.variables['SST_R100km'][:])
        #sst_200s = np.squeeze(nc.variables['SST_R200km'][:])
        #cw_100s  = np.squeeze(nc.variables['CW_R100km'][:])
        #cw_200s = np.squeeze(nc.variables['CW_R200km'][:])
        lons_eye = np.squeeze(nc.variables['lon_eye_img'][:])
        lats_eye = np.squeeze(nc.variables['lat_eye_img'][:])
        windmaxs_sar = np.squeeze(nc.variables['max_spd_img'][:])
        windmaxs_distrib = nc.variables['maxwind_distrib'][:]
        rmw_sar = np.squeeze(nc.variables['rmw_img'][:])
        rmw_distrib = nc.variables['rmw_distrib'][:]
        yslp_mean_avg = np.squeeze(nc.variables['mean_eyewall_slp_1'][:])
        yslp_mean_reg = np.squeeze(nc.variables['mean_eyewall_slp_2'][:])
        yslps_1 = nc.variables['eye_slps_1'][:]
        yslps_2 = nc.variables['eye_slps_2'][:]
        hetero_ratio = np.squeeze(nc.variables['hetero_ratio'][:])
        categories = np.array([cat_saff_simp(ii) for ii in windmaxs_sar]).astype('unicode')
        radius_vectors = nc.variables['radius_vector'][:]
        radial_profiles = nc.variables['radial_profile'][:]
        
        ffts = nc.groups['Azimuthal_Analysis']
        freqs = ffts.variables['frequencies'][:]
        power_levels_sigs = ffts.variables['power_levels_WN_sigs'][:]
        [el_shp,el_rmw,el_r34,el_mw,el_yslp1,el_yslp2] = np.transpose(power_levels_sigs,[1,0,2])
        [int_shp,int_rmw,int_r34,int_mw,int_yslp1,int_yslp2] = np.transpose(ffts.variables['integral_value_sigs'][:])
        [var_shp,var_rmw,var_r34,var_mw,var_yslp1,var_yslp2] = np.transpose(ffts.variables['variance_value_sigs'][:])
        
        eye = nc.groups['Eye_Properties']
        center_wind = eye.variables['wind_value_eye_center'][:]
        avg_eye_wind = eye.variables['average_wind_eye'][:]
        var_eye_wind = eye.variables['variance_wind_eye'][:]
    
    #ell = nc.groups['Ellipse_Fitting']
    #ell_wr_windval = ell.variables['ellipse_wr_values'][:]
    #ell_wr_angles = ell.variables['ellipse_angles_wr'][:]
    #ell_wr_npts = ell.variables['ellipse_npts_wr'][:]
    #ell_wr_errors = ell.variables['ellipse_errors_wr'][:]
        
        bess = nc.groups['Bessel_Decomposition']
        lons_bess = bess.variables['lon_bessel'][:]
        lats_bess = bess.variables['lat_bessel'][:]
        bess_powers = bess.variables['power_bessel_comp'][:]
        diff_wn1 = bess.variables['diff_wn_1'][:]

    nc.close()
    
    
    yslp_max_1 = [yslps_1[i][windmaxs_distrib[i].argmax()] for i in range(0,len(yslps_1))]
    yslp_max_2 = [yslps_2[i][windmaxs_distrib[i].argmax()] for i in range(0,len(yslps_2))]

    ###           manips intensification           ###


    labels_int_rate = ['-6_6_6','0_3_3','0_6_6','0_9_9','0_12_12','6_6_6','12_6_6','18_6_6','24_6_6','6_12_12','12_12_12','18_12_12','24_12_12']
    int_rates = []
    for j in range(0,len(labels_int_rate)):
        int_rate = []
        maturity = []
        for i in range(0,len(int_vec_bt)):
            if type(int_vec_bt[i].mask) == np.bool_:
                int_vec_bt_mask = int_vec_bt[i]*0
            else:
                int_vec_bt_mask = int_vec_bt[i].mask
            spd = int_vec_bt[i][int_vec_bt_mask==False]
    #        if len(spd) > 6:
    #            order=min(1,len(spd)/3-1)
    #            spd_smth = smth_butter(spd,order,0.15,per_bool=False)
    #        else:
    #            spd_smth=spd
            date_acq = dates[i]

            time_bt = np.array([datetime.datetime.strptime(ii,'%Y/%m/%d, %H:%M:%S') for ii in times[i][int_vec_bt_mask==False]])
            spd_t = np.interp((date_acq-time_bt[0]).total_seconds(), [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd)
            hours_interp = np.array([0,3,6,9,12,15,18,21,24,30,36])
            time_stamps = []
            time_t_vect = []
            spd_t_vect = []

            for hh in hours_interp:
                time_stamps.append(['t-'+str(hh)+'H','t+'+str(hh)+'H'])
                time_t_vect.append([date_acq-datetime.timedelta(hours=hh),date_acq+datetime.timedelta(hours=hh)])
                spd_t_vect.append([np.interp((date_acq-datetime.timedelta(hours=hh)-time_bt[0]).total_seconds(), [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd),
                                   np.interp((date_acq+datetime.timedelta(hours=hh)-time_bt[0]).total_seconds(), [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd)])
            time_stamps = np.array(time_stamps)
            time_t_vect = np.array(time_t_vect)
            spd_t_vect = np.array(spd_t_vect)

            t_0,t_1 = int(labels_int_rate[j].split('_')[0])-int(labels_int_rate[j].split('_')[1]),int(labels_int_rate[j].split('_')[0])+int(labels_int_rate[j].split('_')[2])
            sign_0,sign_1 = str_sign(t_0),str_sign(t_1)
            int_rate.append((spd_t_vect[time_stamps=='t'+sign_1+str(np.abs(t_1))+'H']-spd_t_vect[time_stamps=='t'+sign_0+str(np.abs(t_0))+'H'])[0]/ \
                            (time_t_vect[time_stamps=='t'+sign_1+str(np.abs(t_1))+'H']-time_t_vect[time_stamps=='t'+sign_0+str(np.abs(t_0))+'H'])[0].total_seconds()*3600*24)
    #        if len(scp.signal.argrelextrema(spd_smth,np.greater)[0]) > 0:
    #            dt_windmax = (date-time_bt[scp.signal.argrelextrema(spd_smth,np.greater)[0]][np.argmin(np.abs(time_bt[scp.signal.argrelextrema\
    #                         (spd_smth,np.greater)[0]]-date))]).total_seconds()
    #        else:
    #            dt_windmax = None
            maturity.append((spd_t-np.min(spd))/(np.max(spd)-np.min(spd)))
        int_rates.append(int_rate)

    [int_rate_6h_6hb,int_rate_3h,int_rate_6h,int_rate_9h,int_rate_12h,int_rate_6h_6ha,int_rate_6h_12ha,int_rate_6h_18ha,int_rate_6h_24ha,int_rate_12h_6ha,int_rate_12h_12ha,int_rate_12h_18ha,int_rate_12h_24ha] = int_rates

    int_rate_rate_6h = np.array(int_rate_6h_6ha)-np.array(int_rate_6h_6hb)

    var_life_cycle = np.array(maturity)*0
    var_life_cycle[np.where((np.array(int_rate_6h_6ha)>=0) & (np.array(int_rate_6h_6hb)>=0))[0]] = 1.
    var_life_cycle[np.where((np.array(int_rate_6h_6ha)<0) & (np.array(int_rate_6h_6hb)>=0))[0]] = 2.
    var_life_cycle[np.where((np.array(int_rate_6h_6ha)>=0) & (np.array(int_rate_6h_6hb)<0))[0]] = 0.
    var_life_cycle[np.where((np.array(int_rate_6h_6ha)<0) & (np.array(int_rate_6h_6hb)<0))[0]] = -1.

    vars_exp_rad = np.ma.array([bess_powers[:,ii,:]/np.ma.sum(bess_powers,axis=1) for ii in range(0,np.shape(bess_powers)[1])])*100
    nb_pts_longdist = np.array([len(np.where((haversine(lons_eye[ii],lats_eye[ii],lons_bess[ii,:,0],\
                lats_bess[ii,:,0])>3*rmw_sar[ii])==True)[0]) for ii in range(0,len(lons_eye))])

    vars_exp_rad[:,nb_pts_longdist<15,:] = np.nan
    for ii in range(0,len(lons_eye)):
        inds_mask = np.where((haversine(lons_eye[ii],lats_eye[ii],lons_bess[ii,:,0],\
                                         lats_bess[ii,:,0])<rmw_sar[ii]) & \
        (haversine(lons_eye[ii],lats_eye[ii],lons_bess[ii,:,0],\
                                         lats_bess[ii,:,0])>3*rmw_sar[ii]))[0]
        vars_exp_rad.mask[:,ii,inds_mask] = True
    
    vars_exp_mean = np.ma.mean(vars_exp_rad,axis=2)
    var_exp_2D_wn1 = vars_exp_mean[1]
    var_exp_2D_wn2 = vars_exp_mean[2]
    var_exp_2D_wn3 = vars_exp_mean[3]
    var_exp_2D_wn4 = vars_exp_mean[4]
    var_exp_2D_wn5 = vars_exp_mean[5]
    var_exp_2D_wn6 = vars_exp_mean[6]
    var_exp_2D_wn7 = vars_exp_mean[7]
    var_exp_2D_wn8 = vars_exp_mean[8]
    var_exp_2D_wn9 = vars_exp_mean[9]
    var_exp_2D_wn10 = vars_exp_mean[10]
    
    wns_dom_rad = []
    nbcomps_expvar = []
    
    for i in range(0,np.shape(vars_exp_rad)[1]):
        var_exp_rad = vars_exp_rad[:,i]
        wn_dom_rad = [np.argmax(var_exp_rad[:,ii]) for ii in range(0,np.shape(var_exp_rad)[1])]
        wns_dom_rad.append(wn_dom_rad)
        wns_sorted = np.sort(var_exp_rad,0)
        wns_sums = [len(np.where((np.cumsum(wns_sorted[::-1,ii])>80)==False)[0]) for ii in range(0,np.shape(wns_sorted)[1])]
        nbcomps_expvar.append(wns_sums)
    
    wns_dom_rad = np.ma.array(wns_dom_rad)
    wns_dom_rad.mask = vars_exp_rad.mask[0,:,:]
    mean_wn_2D = wns_dom_rad.mean(axis=1)
    std_wn_2D = wns_dom_rad.std(axis=1)
    
    nbcomps_expvar = np.ma.array(nbcomps_expvar)
    nbcomps_expvar.mask = vars_exp_rad.mask[0,:,:]
    mean_nbcomp_expvar = nbcomps_expvar.mean(axis=1)
    std_nbcomp_expvar = nbcomps_expvar.std(axis=1)
    #
    #shear_day = np.array([])
    #shear_1day = np.array([])
    #shear_2days = np.array([])
    #
    #for i in range(0,len(dates)):
    #    date = dates[i]
    #    dates_shear_allvalues[i] = np.array([datetime.datetime.strptime(ii,'%Y/%m/%d, %H:%M:%S') for ii in dates_shear_allvalues[i]])
    #    i_day = np.abs(dates_shear_allvalues[i]-date).argmin()
    #    i_1day = np.abs(dates_shear_allvalues[i]-(date-datetime.timedelta(days=1.))).argmin()
    #    i_2days = np.abs(dates_shear_allvalues[i]-(date-datetime.timedelta(days=2.))).argmin()
    #    shear_day = np.hstack((shear_day,shear_allvalues[i][i_day]))
    #    shear_1day = np.hstack((shear_1day,shear_allvalues[i][i_1day]))
    #    shear_2days = np.hstack((shear_2days,shear_allvalues[i][i_2days]))
    
    nb_wn = 180
    epks_shp = []
    epks_rmw = []
    epks_r34 = []
    epks_mw = []
    epks_yslp = []
    
    for i in range(0,nb_wn+1):
        epks_shp.append([ii[i]/np.sum(ii)*100 for ii in el_shp])
        epks_rmw.append([ii[i]/np.sum(ii)*100 for ii in el_rmw])
        epks_r34.append([ii[i]/np.sum(ii)*100 for ii in el_r34])
        epks_mw.append([ii[i]/np.sum(ii)*100 for ii in el_mw])
        epks_yslp.append([ii[i]/np.sum(ii)*100 for ii in el_yslp1])
    
    var_exp_shp_low = np.sum(epks_shp[0:3],axis=0)
    var_exp_shp_mid = np.sum(epks_shp[3:6],axis=0)
    var_exp_shp_high = np.sum(epks_shp[6::],axis=0)
    var_exp_rmw_low = np.sum(epks_rmw[0:3],axis=0)
    var_exp_rmw_mid = np.sum(epks_rmw[3:6],axis=0)
    var_exp_rmw_high = np.sum(epks_rmw[6::],axis=0)
    var_exp_mw_low = np.sum(epks_mw[0:3],axis=0)
    var_exp_mw_mid = np.sum(epks_mw[3:6],axis=0)
    var_exp_mw_high = np.sum(epks_mw[6::],axis=0)
    var_exp_yslp_low = np.sum(epks_yslp[0:3],axis=0)
    var_exp_yslp_mid = np.sum(epks_yslp[3:6],axis=0)
    var_exp_yslp_high = np.sum(epks_yslp[6::],axis=0)
    
#    
#    epks_shp = np.asarray(epks_shp)
#    nb_comps_exp80var_shp = [np.min(np.where((np.cumsum(epks_shp[:,ii]))>80)[0]) for ii in range(0,np.shape(epks_shp)[1])]
#    nb_comps_exp90var_shp = [np.min(np.where((np.cumsum(epks_shp[:,ii]))>90)[0]) for ii in range(0,np.shape(epks_shp)[1])]
#    nb_comps_exp95var_shp = [np.min(np.where((np.cumsum(epks_shp[:,ii]))>95)[0]) for ii in range(0,np.shape(epks_shp)[1])]
#    nb_comps_exp99var_shp = [np.min(np.where((np.cumsum(epks_shp[:,ii]))>99)[0]) for ii in range(0,np.shape(epks_shp)[1])]
#    nb_comps_exp999var_shp = [np.min(np.where((np.cumsum(epks_shp[:,ii]))>99.9)[0]) for ii in range(0,np.shape(epks_shp)[1])]
#    
#    mean_nbcomps_shp = np.mean([nb_comps_exp80var_shp,nb_comps_exp90var_shp,nb_comps_exp95var_shp,nb_comps_exp99var_shp,nb_comps_exp999var_shp],axis=0)
#    
#    epks_yslp = np.asarray(epks_yslp)
#    nb_comps_exp80var_yslp = [np.min(np.where((np.cumsum(epks_yslp[:,ii]))>80)[0]) for ii in range(0,np.shape(epks_yslp)[1])]
#    nb_comps_exp90var_yslp = [np.min(np.where((np.cumsum(epks_yslp[:,ii]))>90)[0]) for ii in range(0,np.shape(epks_yslp)[1])]
#    nb_comps_exp95var_yslp = [np.min(np.where((np.cumsum(epks_yslp[:,ii]))>95)[0]) for ii in range(0,np.shape(epks_yslp)[1])]
#    nb_comps_exp99var_yslp = [np.min(np.where((np.cumsum(epks_yslp[:,ii]))>99)[0]) for ii in range(0,np.shape(epks_yslp)[1])]
#    nb_comps_exp999var_yslp = [np.min(np.where((np.cumsum(epks_yslp[:,ii]))>99.9)[0]) for ii in range(0,np.shape(epks_yslp)[1])]
#    
#    mean_nbcomps_yslp = np.mean([nb_comps_exp80var_yslp,nb_comps_exp90var_yslp,nb_comps_exp95var_yslp,nb_comps_exp99var_yslp,nb_comps_exp999var_yslp],axis=0)
#    
#    epks_rmw = np.asarray(epks_rmw)
#    nb_comps_exp80var_rmw = [np.min(np.where((np.cumsum(epks_rmw[:,ii]))>80)[0]) for ii in range(0,np.shape(epks_rmw)[1])]
#    nb_comps_exp90var_rmw = [np.min(np.where((np.cumsum(epks_rmw[:,ii]))>90)[0]) for ii in range(0,np.shape(epks_rmw)[1])]
#    nb_comps_exp95var_rmw = [np.min(np.where((np.cumsum(epks_rmw[:,ii]))>95)[0]) for ii in range(0,np.shape(epks_rmw)[1])]
#    nb_comps_exp99var_rmw = [np.min(np.where((np.cumsum(epks_rmw[:,ii]))>99)[0]) for ii in range(0,np.shape(epks_rmw)[1])]
#    nb_comps_exp999var_rmw = [np.min(np.where((np.cumsum(epks_rmw[:,ii]))>99.9)[0]) for ii in range(0,np.shape(epks_rmw)[1])]
#    
#    mean_nbcomps_rmw = np.mean([nb_comps_exp80var_rmw,nb_comps_exp90var_rmw,nb_comps_exp95var_rmw,nb_comps_exp99var_rmw,nb_comps_exp999var_rmw],axis=0)
#    
#    epks_mw = np.asarray(epks_mw)
#    nb_comps_exp80var_mw = [np.min(np.where((np.cumsum(epks_mw[:,ii]))>80)[0]) for ii in range(0,np.shape(epks_mw)[1])]
#    nb_comps_exp90var_mw = [np.min(np.where((np.cumsum(epks_mw[:,ii]))>90)[0]) for ii in range(0,np.shape(epks_mw)[1])]
#    nb_comps_exp95var_mw = [np.min(np.where((np.cumsum(epks_mw[:,ii]))>95)[0]) for ii in range(0,np.shape(epks_mw)[1])]
#    nb_comps_exp99var_mw = [np.min(np.where((np.cumsum(epks_mw[:,ii]))>99)[0]) for ii in range(0,np.shape(epks_mw)[1])]
#    nb_comps_exp999var_mw = [np.min(np.where((np.cumsum(epks_mw[:,ii]))>99.9)[0]) for ii in range(0,np.shape(epks_mw)[1])]
#    
#    mean_nbcomps_mw = np.mean([nb_comps_exp80var_mw,nb_comps_exp90var_mw,nb_comps_exp95var_mw,nb_comps_exp99var_mw,nb_comps_exp999var_mw],axis=0)
#    
    """ Radial profiles, Chavas approximation and RMSE between image and Chavas """
    
    
    
    radius_vectors_km = haversine(np.transpose([lons_eye]),np.transpose([lats_eye]),np.transpose([lons_eye])+radius_vectors,np.transpose([lats_eye])+radius_vectors*0)
    rmws_wn0 = [radius_vectors_km[ii][radial_profiles[ii].argmax()] for ii in range(0,len(radius_vectors_km))]
    
    rads_scaled = np.ma.array([radius_vectors_km[ii]/rmws_wn0[ii] for ii in range(0,len(radius_vectors_km))])
    radial_profiles.mask[(rads_scaled>10)|(radial_profiles==0)] = True
    radius_scaled = np.linspace(0,20,300)
    radial_profiles_scaled = np.ma.array([interp.griddata(rads_scaled[ii][radial_profiles[ii].mask==False],radial_profiles[ii][radial_profiles[ii].mask==False],radius_scaled,'linear') for ii in range(0,len(radial_profiles))])
    radial_profiles_scaled.mask = np.isnan(radial_profiles_scaled)
    radial_profiles_scaled_radius_wind = radial_profiles_scaled/np.transpose([np.array([np.nanmax(prof) for prof in radial_profiles_scaled])])
    radius_vectors_km_scaled = np.array([interp.griddata(rads_scaled[ii][radius_vectors_km[ii].mask==False],radius_vectors_km[ii][radius_vectors_km[ii].mask==False],radius_scaled,'linear') for ii in range(0,len(radial_profiles))])
    
    
    radial_profiles_scaled_ic = []
    radial_profiles_scaled_nc = []
    chavas_profiles_scaled_alpha = []
    chavas_profiles_scaled_ck_cd = []
    adjustment_power_ic = []
    ck_cd_adjusted = []
    radial_prof_grads = []
    r_eye_0 = []
    r_eye_1 = []
    V_eye_0 = []
    V_eye_1 = []
    
    mean_grad_nc_2 = []
    mean_grad_nc_3 = []
    mean_secder_nc_2 = []
    mean_secder_nc_3 = []
    V1 = []
    R1 = []
    V2 = []
    V3 = []
    for i in range(0,len(radial_profiles_scaled)):

        radial_prof_ic = np.ma.copy(radial_profiles_scaled[i])
        radial_prof_nc = np.ma.copy(radial_profiles_scaled[i])
        V1.append(np.max(radial_prof_ic))
        R1.append(radius_vectors_km_scaled[i][radial_prof_ic.argmax()])
        V2.append(interp.griddata(radius_scaled[radial_prof_ic.mask==False],radial_prof_ic[radial_prof_ic.mask==False],2.,'linear'))
        V3.append(interp.griddata(radius_scaled[radial_prof_ic.mask==False],radial_prof_ic[radial_prof_ic.mask==False],3.,'linear'))
        radial_prof_ic.mask[radial_prof_ic.argmax()::]=True
        radial_prof_ic.mask[np.gradient(radial_prof_ic)<0]=True
        radial_prof_ic.mask[np.gradient(radial_prof_ic)<np.ma.min(np.gradient(radial_prof_ic))+0.2*(np.ma.max(np.gradient(radial_prof_ic))-np.ma.min(np.gradient(radial_prof_ic)))]=True
        if len(np.where(radial_prof_ic[0:np.gradient(radial_prof_ic).argmax()].mask)[0])>0:
            radial_prof_ic.mask[0:np.max(np.where(radial_prof_ic[0:np.gradient(radial_prof_ic).argmax()].mask)[0])] = True
        radial_prof_ic.mask[np.isnan(radial_prof_ic)]=True
        radial_prof_ic.mask[radial_prof_ic.argmax()::]=True
        radial_profiles_scaled_ic.append(radial_prof_ic)
        radial_prof_grads.append(np.ma.mean(np.gradient(radial_prof_ic)/np.gradient(radius_vectors_km_scaled[i])))

        radial_prof_nc.mask[0:radial_prof_nc.argmax()]=True
        radial_prof_nc.mask[np.gradient(radial_prof_nc)>0]=True
        radial_prof_nc.mask[radius_vectors_km_scaled[i]>3*radius_vectors_km_scaled[i][radial_profiles_scaled[i].argmax()]]=True
        radial_prof_nc_msk = radial_prof_nc.mask
        radial_prof_nc_smth = np.ma.array(smth_butter(radial_prof_nc,3,0.1),mask=radial_prof_nc_msk)
        mean_grad_nc_2.append(np.ma.mean((np.gradient(radial_prof_nc_smth)/
        np.gradient(radius_vectors_km_scaled[i]))[0:np.nanargmin(np.abs(radius_vectors_km_scaled[i]-2*radius_vectors_km_scaled[i][radial_prof_nc_smth.argmax()]))]))
        mean_grad_nc_3.append(np.ma.mean((np.gradient(radial_prof_nc_smth)/
        np.gradient(radius_vectors_km_scaled[i]))[0:np.nanargmin(np.abs(radius_vectors_km_scaled[i]-3*radius_vectors_km_scaled[i][radial_prof_nc_smth.argmax()]))]))
        mean_secder_nc_2.append(np.ma.mean((np.gradient(np.gradient((radial_prof_nc_smth)/np.gradient((radius_vectors_km_scaled[i]))))/np.gradient((radius_vectors_km_scaled[i])))
        [0:np.nanargmin(np.abs(radius_vectors_km_scaled[i]-2*radius_vectors_km_scaled[i][radial_prof_nc_smth.argmax()]))]))
        mean_secder_nc_3.append(np.ma.mean((np.gradient(np.gradient((radial_prof_nc_smth)/np.gradient((radius_vectors_km_scaled[i]))))/np.gradient((radius_vectors_km_scaled[i])))
        [0:np.nanargmin(np.abs(radius_vectors_km_scaled[i]-3*radius_vectors_km_scaled[i][radial_prof_nc_smth.argmax()]))]))
        r_eye_0.append(radius_vectors_km_scaled[i][np.min(np.where(radial_prof_ic.mask==False)[0])])
        r_eye_1.append(radius_vectors_km_scaled[i][np.max(np.where(radial_prof_ic.mask==False)[0])])
        
        V_eye_0.append(radial_prof_ic[np.min(np.where(radial_prof_ic.mask==False)[0])])
        V_eye_1.append(radial_prof_ic[np.max(np.where(radial_prof_ic.mask==False)[0])])
        radial_profiles_scaled_nc.append(radial_prof_nc)
    
        if do_chavas_adjustment:
            alphas=np.arange(0,2,0.02)
            profiles_chavas = []
            radius_chavas_s = []
            rmses = []
            ck_cds = np.arange(0,4.,0.01)
        
            for alpha in alphas:
        
                profile_chavas = cmp_chavas_profile(radius_vectors_km_scaled[i][np.where(radial_profiles_scaled[i]==np.nanmax(radial_profiles_scaled[i]))[0][0]],\
                                                                      np.nanmax(radial_profiles_scaled[i]),lats_eye[i],alpha=alpha)[0]
                radius_chavas = cmp_chavas_profile(radius_vectors_km_scaled[i][np.where(radial_profiles_scaled[i]==np.nanmax(radial_profiles_scaled[i]))[0][0]],\
                                                                      np.nanmax(radial_profiles_scaled[i]),lats_eye[i],alpha=alpha)[1]
                profile_chavas_scaled = interp.griddata(radius_chavas,profile_chavas,radius_vectors_km_scaled[i])
                profiles_chavas.append(profile_chavas_scaled)
                radius_chavas_s.append(radius_chavas)
                rmses.append(np.sqrt(1/np.float(len(radial_prof_ic))*np.sum((radial_prof_ic-profile_chavas_scaled)**2)))
            adjustment_power_ic.append(alphas[np.array(rmses).argmin()])
            chavas_profiles_scaled_alpha.append(profiles_chavas[np.abs(np.gradient(np.array(rmses))).argmin()])
        
        
            rmses = []
        
            for ck_cd in ck_cds:
                
                profile_chavas = cmp_chavas_profile(radius_vectors_km_scaled[i][np.where(radial_profiles_scaled[i]==np.nanmax(radial_profiles_scaled[i]))[0][0]],\
                                                                      np.nanmax(radial_profiles_scaled[i]),lats_eye[i],ck_cd = ck_cd)[0]
                radius_chavas = cmp_chavas_profile(radius_vectors_km_scaled[i][np.where(radial_profiles_scaled[i]==np.nanmax(radial_profiles_scaled[i]))[0][0]],\
                                                                      np.nanmax(radial_profiles_scaled[i]),lats_eye[i],ck_cd = ck_cd)[1]
                profile_chavas_scaled = interp.griddata(radius_chavas,profile_chavas,radius_vectors_km_scaled[i])
                profiles_chavas.append(profile_chavas_scaled)
                radius_chavas_s.append(radius_chavas)
                rmses.append(np.sqrt(1/np.float(len(radial_prof_ic))*np.sum((radial_prof_ic-profile_chavas_scaled)**2)))
        
            ck_cd_adjusted.append(ck_cds[np.abs(np.gradient(np.array(rmses))).argmin()])
            chavas_profiles_scaled_ck_cd.append(profiles_chavas[np.abs(np.gradient(np.array(rmses))).argmin()])

    V1 = np.array(V1)
    R1 = np.array(R1)
    V2 = np.array(V2)
    V3 = np.array(V3)

    r_eye_0 = np.array(r_eye_0)
    r_eye_1 = np.array(r_eye_1)
    V_eye_0 = np.array(V_eye_0)
    V_eye_1 = np.array(V_eye_1)

    grad_NC = (V1-V3)/(2*R1)

    resiliency = (V3-V1)/(2*R1)-(V2-V1)/R1
    #adjustment_power_oc = np.log(V1/V2)/np.log(3.)
    #ck_cd_adjusted = np.array(ck_cd_adjusted)
    radial_prof_grads = np.array(radial_prof_grads)
    grad_eyewall = (V_eye_1-V_eye_0)/(r_eye_1-r_eye_0)

    # adjustment power OC formula LATEX :  \overline{V_{1}}/\overline{V_{2}} = (r_{2}/r_{1})^{\alpha}

    #diff_model_obs = chavas_profiles_scaled_alpha-radial_profiles_scaled
    #rmse_avg_prof_chavas = [np.sqrt(1/np.float(len(radial_profiles_scaled[ii]))*np.sum((radial_profiles_scaled[ii]-chavas_profiles_scaled_alpha[ii])**2)) for ii in range(0,len(radial_profiles_scaled))]

    #rmse_avg_prof_chavas_inner_core = [np.sqrt(1/np.float(len(radial_profiles_scaled_ic[ii]))*np.sum((radial_profiles_scaled_ic[ii]-chavas_profiles_scaled_alpha[ii])**2)) for ii in range(0,len(radial_profiles_scaled_ic))]

    #rmse_avg_prof_chavas_inner_core_gradient = [np.sqrt(1/np.float(len(radial_profiles_scaled_ic[ii]))*np.sum((np.gradient(radial_profiles_scaled_ic[ii])-np.gradient(chavas_profiles_scaled_alpha[ii]))**2)) for ii in range(0,len(radial_profiles_scaled_ic))]

    if plot_radial_profiles:
        grad_ic = np.array([np.mean(np.gradient(radial_profiles_scaled_ic[ii])) for ii in range(0,len(radial_profiles_scaled_ic))])
        
        for ii in range(0,len(radial_profiles_scaled)):
            fig = plt.figure(figsize=(5,5))
            plt.plot(radius_vectors_km_scaled[ii],radial_profiles_scaled[ii],c='k',lw=4)
            plt.plot(radius_vectors_km_scaled[ii],radial_profiles_scaled_ic[ii],c='y',lw=3,label='eyewall profile')
            plt.plot(radius_vectors_km_scaled[ii],radial_profiles_scaled_nc[ii],c='r',lw=3,label='near-core profile')
            plt.axvspan(0,radius_vectors_km_scaled[ii][radial_profiles_scaled_ic[ii].argmin()],color='b',alpha=0.3,label='eye area')
            plt.axvspan(radius_vectors_km_scaled[ii][radial_profiles_scaled_ic[ii].argmin()],radius_vectors_km_scaled[ii][radial_profiles_scaled_ic[ii].argmax()],color='y',alpha=0.3,label='eyewall area')
            plt.axvspan(radius_vectors_km_scaled[ii][radial_profiles_scaled[ii].argmax()],3*radius_vectors_km_scaled[ii][radial_profiles_scaled[ii].argmax()],color='r',alpha=0.3,label='near-core area')
            
            #plt.plot([r_eye_0[ii],r_eye_1[ii]],[V_eye_0[ii],V_eye_1[ii]],c='blue')
            
            #plt.plot([0,radius_vectors_km_scaled[ii][radial_profiles_scaled[ii].argmax()]],[0,np.max(radial_profiles_scaled[ii])],c='fuchsia',label='Rankine approx.')
            plt.legend(loc='lower right',fontsize='large')
            plt.xlim((0,3.2*radius_vectors_km_scaled[ii][radial_profiles_scaled[ii].argmax()]))
            plt.xlabel('Radius (km)')
            plt.ylabel('Azimuthally-averaged Wind Speed ($m.s^{-1}$)')
            plt.ylim((0,np.max(radial_profiles_scaled[ii])+5))
            plt.grid(True)
            safe = imgIDs[ii]
            sat_img = safe[0:2]
            if sat_img == 'S1':
                sat_img = 'S1'
            else:
                sat_img='RS2'
            path_img = path_out_proc+sat_img+'/plots/'+safe+'/'
            if not os.path.isdir(path_img):
                os.system('mkdir -p '+path_img)
            plt.savefig(path_img+'radial_profile_comp_chavas_'+safe+'.png',dpi=200)
            plt.close(fig)


    #rmse_windspeed = 
    #,mean_rotation,np.abs(mean_rotation)

    #rmse_windspeed = 
    #,mean_rotation,np.abs(mean_rotation)

    neutral_var = windmaxs_bt*0+10
    random_val_0 = np.random.normal(size=len(windmaxs_bt))
    random_val_1 = np.random.normal(size=len(windmaxs_bt))
    random_val_2 = np.random.normal(size=len(windmaxs_bt))
    random_val_3 = np.random.normal(size=len(windmaxs_bt))
    variables = [imgIDs,neutral_var,cycnames,dates,years,basins,windmaxs_bt,lats_eye_bt,categories,
                 pmins_bt,rmws_bt,np.log(rmws_bt),trspds_bt,int_rate_3h,int_rate_6h,int_rate_9h,int_rate_12h,
                 int_rate_6h_6ha,int_rate_6h_12ha,int_rate_6h_18ha,int_rate_6h_24ha,
                 int_rate_12h_6ha,int_rate_12h_12ha,int_rate_12h_18ha,int_rate_12h_24ha,
                 int_rate_rate_6h,maturity,var_life_cycle,
                 #sst_100s,sst_200s,cw_100s,cw_200s,
                 lons_eye,lats_eye,np.abs(lats_eye),windmaxs_sar,V1,R1,
                 rmw_sar,np.log(R1),1/rmw_sar,yslp_mean_avg,1/yslp_mean_avg,np.log(yslp_mean_avg),
                 #rmse_avg_prof_chavas_inner_core/windmaxs_sar,rmse_avg_prof_chavas_inner_core_gradient,
                 #ck_cd_adjusted,adjustment_power_ic,adjustment_power_oc,
                 radial_prof_grads,grad_eyewall,grad_eyewall-V1/R1,grad_NC,
                 (windmaxs_sar-avg_eye_wind)/rmw_sar,
                 (windmaxs_sar-avg_eye_wind)/rmw_sar-yslp_max_1,(windmaxs_sar-avg_eye_wind)/rmw_sar-yslp_max_2,
                 np.log((windmaxs_sar-avg_eye_wind)/rmw_sar),
                 resiliency,mean_grad_nc_2,mean_grad_nc_3,mean_grad_nc_2/windmaxs_sar,mean_grad_nc_3/windmaxs_sar,mean_secder_nc_2,mean_secder_nc_3,
                 hetero_ratio,int_shp,int_rmw,int_r34,int_mw,int_yslp1,
                 var_shp,var_rmw,var_r34,var_mw,var_yslp1,
                 1/(var_shp),1/(var_rmw),1/(var_r34),1/(var_mw),1/(var_yslp1),
                 np.log(var_shp),np.log(var_rmw),np.log(var_r34),np.log(var_mw),np.log(var_yslp1),var_exp_2D_wn1,var_exp_2D_wn2,
                 var_exp_2D_wn3,var_exp_2D_wn4,var_exp_2D_wn5,var_exp_2D_wn6,var_exp_2D_wn7,
                 var_exp_2D_wn8,var_exp_2D_wn9,var_exp_2D_wn10,mean_wn_2D, 
                 std_wn_2D,mean_nbcomp_expvar,std_nbcomp_expvar,
                 #shear_2days,np.abs(shear_2days),np.log(np.abs(shear_2days)),shear_1day,np.abs(shear_1day),np.log(np.abs(shear_1day)),
                 epks_shp[1],epks_shp[2],epks_shp[3],epks_shp[4],epks_shp[5],
                 epks_shp[6],epks_shp[7],epks_shp[8],epks_shp[9],epks_shp[10],
                 epks_shp[11],epks_shp[12],epks_shp[13],epks_shp[14],epks_shp[15],
                 epks_mw[1],epks_mw[2],epks_mw[3],epks_mw[4],epks_mw[5],
                 epks_mw[6],epks_mw[7],epks_mw[8],epks_mw[9],epks_mw[10],
                 epks_mw[11],epks_mw[12],epks_mw[13],epks_mw[14],epks_mw[15],
                 epks_rmw[1],epks_rmw[2],epks_rmw[3],epks_rmw[4],epks_rmw[5],
                 epks_rmw[6],epks_rmw[7],epks_rmw[8],epks_rmw[9],epks_rmw[10],
                 epks_rmw[11],epks_rmw[12],epks_rmw[13],epks_rmw[14],epks_rmw[15],
                 epks_yslp[1],epks_yslp[2],epks_yslp[3],epks_yslp[4],epks_yslp[5],
                 epks_yslp[6],epks_yslp[7],epks_yslp[8],epks_yslp[9],epks_yslp[10],
                 epks_yslp[11],epks_yslp[12],epks_yslp[13],epks_yslp[14],epks_yslp[15],
                 diff_wn1,
                 avg_eye_wind/windmaxs_sar,var_eye_wind,var_exp_shp_low,var_exp_shp_mid,var_exp_shp_high,var_exp_rmw_low,var_exp_rmw_mid,var_exp_rmw_high,
                 var_exp_mw_low,var_exp_mw_mid,var_exp_mw_high,var_exp_yslp_low,var_exp_yslp_mid,var_exp_yslp_high,random_val_0,random_val_1,random_val_2,random_val_3]
    
    variable_names = ['ID','NEUTRAL','EVENT','DATE','YEAR','BASIN','MAXWIND_BT','LAT_BT','CAT',
                      'PMIN_BT','RMW_BT','LOG_RMW_BT','TRSPD',
                      'INT_RATE_D3H','INT_RATE_D6H','INT_RATE_D9H','INT_RATE_D12H',
                      'INT_RATE_D6H_6HA','INT_RATE_D6H_12HA','INT_RATE_D6H_18HA','INT_RATE_D6H_24HA',
                      'INT_RATE_D12H_6HA','INT_RATE_D12H_12HA','INT_RATE_D12H_18HA','INT_RATE_D12H_24HA',
                      'DELTA_IR','MATURITY','VAR_LIFE_CYCLE',
                      #'SST_100','SST_200','CW_100','CW_200',
                      'LON','LAT','ABS_LAT',
                      'MAXWIND','MAXWIND_AZIM_AVG','RMW_AZIM_AVG',
                      'RMW','LOG_RMW','INV_RMW','YSLP','INV_YSLP','LOG_YSLP',
                      #'RMSE_CHAVAS_IC','RMSE_CHAVAS_GRAD_IC',
                      #'CK_CD_ADJUSTED','IC_ADJUST_POWER','OC_ADJUST_POWER',
                      'EYEWALL_GRAD_AVG','EYEWALL_GRAD','EYEWALL_GRAD_v_RK','NC_GRAD',
                      'MAXWND_%_RMW','RANKINE_DIST_1','RANKINE_DIST_2',
                      'LOG_MAXWND_%_RMW',
                      'RESILIENCY','MEAN_GRAD_NC_2','MEAN_GRAD_NC_3','MEAN_GRAD_NC_2_MAXWND','MEAN_GRAD_NC_3_MAXWND','MEAN_SECDER_NC_2','MEAN_SECDER_NC_3',
                      'HRATIO','INT_SHP','INT_RMW','INT_R34',
                      'INT_MW','INT_YSLP','VAR_SHP','VAR_RMW','VAR_R34',
                      'VAR_MW','VAR_YSLP','INV_VAR_SHP','INV_VAR_RMW','INV_VAR_R34',
                      'INV_VAR_MW','INV_VAR_YSLP','LOG_VAR_SHP','LOG_VAR_RMW','LOG_VAR_R34',
                      'LOG_VAR_MW','LOG_VAR_YSLP',
                      'VAR_EXP_WN1','VAR_EXP_WN2',
                      'VAR_EXP_WN3','VAR_EXP_WN4','VAR_EXP_WN5','VAR_EXP_WN6',
                      'VAR_EXP_WN7','VAR_EXP_WN8','VAR_EXP_WN9','VAR_EXP_WN10',
                      'MEAN_WN_2D','STD_WN_2D','MEAN_NBCMP_EXPVAR','STD_NBCMP_EXPVAR',
                      #'SHEAR_2DAYS','ABS_SHEAR_2DAYS','LOG_ABS_SHEAR_2DAYS','SHEAR_1DAY','ABS_SHEAR_1DAY','LOG_ABS_SHEAR_1DAY',
                      'SHP_WN1','SHP_WN2','SHP_WN3','SHP_WN4','SHP_WN5',
                      'SHP_WN6','SHP_WN7','SHP_WN8','SHP_WN9','SHP_WN10',
                      'SHP_WN11','SHP_WN12','SHP_WN13','SHP_WN14','SHP_WN15',
                      'MW_WN1','MW_WN2','MW_WN3','MW_WN4','MW_WN5',
                      'MW_WN6','MW_WN7','MW_WN8','MW_WN9','MW_WN10',
                      'MW_WN11','MW_WN12','MW_WN13','MW_WN14','MW_WN15',
                      'RMW_WN1','RMW_WN2','RMW_WN3','RMW_WN4','RMW_WN5',
                      'RMW_WN6','RMW_WN7','RMW_WN8','RMW_WN9','RMW_WN10',
                      'RMW_WN11','RMW_WN12','RMW_WN13','RMW_WN14','RMW_WN15',
                      'YSLP_WN1','YSLP_WN2','YSLP_WN3','YSLP_WN4','YSLP_WN5',
                      'YSLP_WN6','YSLP_WN7','YSLP_WN8','YSLP_WN9','YSLP_WN10',
                      'YSLP_WN11','YSLP_WN12','YSLP_WN13','YSLP_WN14','YSLP_WN15',
                      'MIN_MAX_WN1','FRACTION_EYE_WIND','VAR_EYE_WIND',
                      'VAR_EXP_SHP_LOW','VAR_EXP_SHP_MID','VAR_EXP_SHP_HIGH','VAR_EXP_RMW_LOW','VAR_EXP_RMW_MID','VAR_EXP_RMW_HIGH',
                      'VAR_EXP_MW_LOW','VAR_EXP_MW_MID','VAR_EXP_MW_HIGH','VAR_EXP_YSLP_LOW','VAR_EXP_YSLP_MID','VAR_EXP_YSLP_HIGH',
                      'RANDOM_0','RANDOM_1','RANDOM_2','RANDOM_3']
    
    variable_long_names = ['Image ID','Neutral','Event name','Event date','Year','Basin',
                           'Max. Wind Speed ($m.s^{-1}$, from b.-t.)','Latitude (from b.t.)',
                           'Category (Saffir-Simpson scale)','Minimum Pressure (hPa, from b.-t.)',
                           'Radius of Maximum Wind (km, from b.-t.)','Logarithm of Radius of Maximum Wind (km, from b.-t.)',
                           'Translation speed ($m.s^{-1}$, from b.-t.)',
                           'Intensification rate ($m.s^{-1}.day^{-1}, \delta6H$)','Intensification rate ($m.s^{-1}.day^{-1}, \delta12H$)',
                           'Intensification rate ($m.s^{-1}.day^{-1}, \delta18H$)','Intensification rate ($m.s^{-1}.day^{-1}, \delta24H$)',
                           'Intensification rate at t+6h ($m.s^{-1}.day^{-1}, \delta12H$$)','Intensification rate at t+12h ($m.s^{-1}.day^{-1}, \delta12H$)',
                           'Intensification rate at t+18h ($m.s^{-1}.day^{-1}, \delta12H$$)','Intensification rate at t+24h ($m.s^{-1}.day^{-1}, \delta12H$)',
                           'Intensification rate at t+6h ($m.s^{-1}.day^{-1}, \delta24H$$)','Intensification rate at t+12h ($m.s^{-1}.day^{-1}, \delta24H$)',
                           'Intensification rate at t+18h ($m.s^{-1}.day^{-1}, \delta24H$$)','Intensification rate at t+24h ($m.s^{-1}.day^{-1}, \delta24H$)',
                           '$\deltaIR$ ($m.s^{-1}.day^{-1})','TC maturity','Intensification Phase',
                           #'SST (100 km radius)','SST (200 km radius)','Cold Wake (100 km radius)','Cold Wake (200 km radius)',
                           'TC center longitude','TC center latitude','Absolute TC center latitude',
                           'Maximum wind ($m.s^{-1}$)','Azimuthally Averaged Maximum Wind ($m.s{-1}$)','Radius of Maximum Wind (km)',
                           'Radius of maximum wind (km)','Logarithm of Radius of maximum wind (km)','Inverse of Radius of maximum wind (km)',
                           'Average inner-core wind radial gradient (dV/dR, $m.s^{-1}.km^{-1}$)','Inverse of average inner-core wind radial gradient (dV/dR, $m.s^{-1}.km^{-1}$)',
                           'Logarithm of average inner-core wind radial gradient (dV/dR, $m.s^{-1}.km^{-1}$)',
                           #'RMSE between Chavas profile and average radial profile','RMSE between gradient of Chavas profile and gradient of average radial profile',
                           #'Ck/Cd value for adjustment to ER11','Adjustment power for inner-core radial model','Adjustment power for outer-core radial model',
                           'Eyewall radial gradient','Averaged eyewall radial gradient','Eyewall gradient - Rankine approx.','Near-core Wind Radial Gradient',
                           '(Max. Wind-central wind)/RMW',
                           'Difference between Rankine approx. and dV/dR (1)','Difference between Rankine approx. and dV/dR (2)',
                           'Logarithm of (Max. Wind-central wind)/RMW',
                           'Vortex Resiliency ($m.s^{-1}.km^{-1}$)','Average near-core gradient, R<2RMW','Average near-core gradient, R<3RMW',
                           'Scaled average near-core gradient, R<2RMW','Scaled average near-core gradient, R<3RMW',
                           'Average near-core second der., R<2RMW','Average near-core second der., R<3RMW',
                           'Heterogeneity ratio',
                           'Eye shape spectrum integral','RMW spectrum integral','R34 spectrum integral',
                           'Max. wind spectrum integral','dV/dR spectrum integral','Eye shape variance','RMW variance','R34 variance',
                           'Max. wind variance','dV/dR variance','Inverse ofEye Shape variance','Inverse of RMW variance','Inverse of R34 variance',
                           'Inverse of Max. wind variance','Inverse of dV/dR variance','Logarithm of Eye Shape variance','Logarithm of RMW variance','Logarithm of R34 variance',
                           'Logarithm of Max. wind variance','Logarithm of dV/dR variance',
                           'Wave-number 1 mean explained variance',
                           'Wave-number 2 mean explained variance','Wave-number 3 mean explained variance',
                           'Wave-number 4 mean explained variance','Wave-number 5 mean explained variance',
                           'Wave-number 6 mean explained variance','Wave-number 7 mean explained variance',
                           'Wave-number 8 mean explained variance','Wave-number 9 mean explained variance',
                           'Wave-number 10 mean explained variance','Average dominant wave number on the wind field',
                           'Standard deviation of dominant wavenumbers','Average number of components explaining 90% of the variance',
                           'Standard deviation of number of components exp. 90% of the variance',
    #                       'Vertical wind shear 2 days before TC passage','Absolute vertical wind shear 2 days before TC passage',
    #                       'Logarithm of Absolute vertical wind shear 2 days before TC passage','Vertical wind shear 1 day before TC passage',
    #                       'Absolute vertical wind shear 1 day before TC passage','Logarithm of Absolute vertical wind shear 1 day before TC passage',
                           'Eye Shape Wave-number 1 explained variance','Eye Shape Wave-number 2 explained variance',
                           'Eye Shape Wave-number 3 explained variance','Eye Shape Wave-number 4 explained variance',
                           'Eye Shape Wave-number 5 explained variance','Eye Shape Wave-number 6 explained variance',
                           'Eye Shape Wave-number 7 explained variance','Eye Shape Wave-number 8 explained variance',
                           'Eye Shape Wave-number 9 explained variance','Eye Shape Wave-number 10 explained variance',
                           'Eye Shape Wave-number 11 explained variance','Eye Shape Wave-number 12 explained variance',
                           'Eye Shape Wave-number 13 explained variance','Eye Shape Wave-number 14 explained variance',
                           'Eye Shape Wave-number 15 explained variance',
                           'Max. Wind Wave-number 1 explained variance','Max. Wind Wave-number 2 explained variance',
                           'Max. Wind Wave-number 3 explained variance','Max. Wind Wave-number 4 explained variance',
                           'Max. Wind Wave-number 5 explained variance','Max. Wind Wave-number 6 explained variance',
                           'Max. Wind Wave-number 7 explained variance','Max. Wind Wave-number 8 explained variance',
                           'Max. Wind Wave-number 9 explained variance','Max. Wind Wave-number 10 explained variance',
                           'Max. Wind Wave-number 11 explained variance','Max. Wind Wave-number 12 explained variance',
                           'Max. Wind Wave-number 13 explained variance','Max. Wind Wave-number 14 explained variance',
                           'Max. Wind Wave-number 15 explained variance',
                           'RMW Wave-number 1 explained variance','RMW Wave-number 2 explained variance',
                           'RMW Wave-number 3 explained variance','RMW Wave-number 4 explained variance',
                           'RMW Wave-number 5 explained variance','RMW Wave-number 6 explained variance',
                           'RMW Wave-number 7 explained variance','RMW Wave-number 8 explained variance',
                           'RMW Wave-number 9 explained variance','RMW Wave-number 10 explained variance',
                           'RMW Wave-number 11 explained variance','RMW Wave-number 12 explained variance',
                           'RMW Wave-number 13 explained variance','RMW Wave-number 14 explained variance',
                           'RMW Wave-number 15 explained variance',
                           'dV/dR Wave-number 1 explained variance','dV/dR Wave-number 2 explained variance',
                           'dV/dR Wave-number 3 explained variance','dV/dR Wave-number 4 explained variance',
                           'dV/dR Wave-number 5 explained variance','dV/dR Wave-number 6 explained variance',
                           'dV/dR Wave-number 7 explained variance','dV/dR Wave-number 8 explained variance',
                           'dV/dR Wave-number 9 explained variance','dV/dR Wave-number 10 explained variance',
                           'dV/dR Wave-number 11 explained variance','dV/dR Wave-number 12 explained variance',
                           'dV/dR Wave-number 13 explained variance','dV/dR Wave-number 14 explained variance',
                           'dV/dR Wave-number 15 explained variance','Wind range in WN 1 at RMW',
                           'Wind Speed in the eye w.r.t. Max. Wind','Variance of wind speed in the eye ($m.s^{-1}$)',
                           'Variance explained by WNs 0-2 forEye Shape','Variance explained by WNs 3-5 for Eye Shape','Variance explained by WNs 6-180 forEye Shape',
                           'Variance explained by WNs 0-2 for RMW','Variance explained by WNs 3-5 for RMW','Variance explained by WNs 6-180 for RMW',
                           'Variance explained by WNs 0-2 for Max. Wind','Variance explained by WNs 3-5 for Max. Wind','Variance explained by WNs 6-180 for Max. Wind',
                           'Variance explained by WNs 0-2 for dV/dR','Variance explained by WNs 3-5 for dV/dR','Variance explained by WNs 6-180 for dV/dR',
                           'Random 0','Random 1','Random 2','Random 4']
    
    for var in variables:
        var = np.ma.array(var)
        var.mask = np.arange(0,len(var))*0
        var.mask[var==np.nan]=True
    
    flattened_vars = []
    for i in range(0,np.shape(variables)[1]):
        props_i = [[i,variable_names[j],variable_long_names[j],variables[0][i],variables[4][i],variables[3][i],variables[8][i],variables[j][i]]\
                   for j in range(0,len(variables))]
        flattened_vars.extend(props_i)
    
    flattened_vars = np.array(flattened_vars)
    
    dict_data = {'VAR_INDEX':flattened_vars[:,0],'VAR_NAME':flattened_vars[:,1],'VAR_LONG_NAME':flattened_vars[:,2],\
                 'VAR_ID':flattened_vars[:,3],\
                 'BASIN':flattened_vars[:,4],'YEAR':flattened_vars[:,5],'CAT':flattened_vars[:,6],'VAR_VALUE':flattened_vars[:,7]}
    data = pds.DataFrame(data=dict_data)

    ###      images à enlever     ###
    
    img_names_delete = np.array(['S1A_IW_OWI_CM_20180421T063953_20180421T064029_021561_02528B',
                        'S1A_EW_OWIH_CM_20181005T192200_20181005T192500_024005_029F65',
                        'S1B_EW_OWIH_CM_20180208T001605_20180208T001805_009524_011249',
                        'S1A_IW_OWIH_CM_20181017T011247_20181017T011402_024169_02A4C5',
                        'S1A_EW_OWIH_CM_20160920T092323_20160920T092627_013134_014DC9',
                        'S1A_IW_OWIH_CM_20180107T021126_20180107T021241_020042_022264',
                        'S1A_IW_OWIH_CM_20180823T093905_20180823T093959_023372_028AED',
                        'S1A_EW_OWIH_CM_20180914T170504_20180914T170647_023697_029545',
                        'S1A_IW_OWIH_CM_20180806T011151_20180806T011245_023119_0282CD',
                        'S1B_IW_OWIH_CM_20180912T042156_20180912T042314_012677_017649',
                        'S1B_EW_OWIH_CM_20180120T020305_20180120T020607_009248_01093D',
                        'S1B_EW_OWIH_CM_20181004T093511_20181004T093712_013001_018034',
                        'S1A_EW_OWIH_CM_20180724T205502_20180724T205706_022941_027D46',
                        'S1A_EW_OWIH_CM_20160829T203410_20160829T203714_012820_01437E',
                        'S1A_IW_OWIH_CM_20180616T004702_20180616T004817_022375_026C31',
                        'S1B_IW_OWIH_CM_20180929T092801_20180929T092916_012928_017E09',
                        'S1B_EW_OWIH_CM_20180829T151110_20180829T151216_012479_01703D',
                        'S1B_EW_OWIH_CM_20181006T095207_20181006T095411_013030_01811B',
                        'S1A_EW_OWIH_CM_20180812T172848_20180812T173053_023216_0285E5',
                        'S1A_EW_OWIM_CM_20180905T034104_20180905T034309_023558_0290D7',
                        'S1A_IW_OWIH_CM_20191002T080415_20191002T080555_029277_0353A1',
                        'S1A_EW_OWIM_CM_20180819T032959_20180819T033303_023310_0288F7',
                        'S1A_IW_OWIH_CM_20191002T080415_20191002T080555_029277_0353A1',
                        'S1B_EW_OWIM_CM_20181005T215009_20181005T215213_013023_0180E1',
                        'S1A_IW_OWIH_CM_20180824T084311_20180824T084426_023386_028B5C',
                        'S1B_IW_OWIH_CM_20171015T184330_20171015T184511_007844_00DD96',
                        'S1A_EW_OWIM_CM_20160923T222132_20160923T222431_013186_014F7C',
                        'S1A_EW_OWIM_CM_20181005T100006_20181005T100311_023999_029F41',
                        'S1A_EW_OWIM_CM_20160926T093348_20160926T093714_013222_01509C',
                        'S1A_EW_OWIM_CM_20181025T203134_20181025T203308_024297_02A8D5',
                        'S1B_EW_OWIM_CM_20180120T020305_20180120T020607_009248_01093D',
                        'S1A_EW_OWIM_CM_20180925T211906_20180925T212211_023860_029AA3',
                        'S1B_EW_OWIM_CM_20181004T093407_20181004T093712_013001_018034',
                        'S1A_IW_OWIH_CM_20180807T203457_20180807T203609_023145_02839F',
                        'S1A_EW_OWIM_CM_20190308T142434_20190308T142620_026247_02EEA4',
                        'S1B_EW_OWIM_CM_20190309T141317_20190309T141622_015278_01C976',
                        'S1B_IW_OWIH_CM_20180912T042127_20180912T042314_012677_017649',
                        'S1A_IW_OWIH_CM_20190914T231126_20190914T231306_029024_034AF8',
                        'RS2__OWI_CM_20170727T201017_20170727T201126_50210_0240B',
                        'RS2__OWI_CM_20170802T185532_20170802T185648_50295_0B25E',
                        'RS2__OWI_CM_20180308T012408_20180308T012739_53400_9C4C8',
                        'RS2__OWI_CM_20150801T072303_20150801T072419_39827_E0BEB',
                        'RS2__OWI_CM_20150803T152928_20150803T153044_39860_E0BF0',
                        'RS2__OWI_CM_20160925T092440_20160925T092703_45845_28142',
                        'RS2__OWI_CM_20151023T124550_20151023T124825_41016_2D9AB',
                        'RS2__OWI_CM_20160825T093014_20160825T093130_45402_BDC5F',
                        'RS2__OWI_CM_20150510T215025_20150510T215141_38649_BDBE0'])

    exclude_IDs = [np.where(data.VAR_ID==ii)[0][0]/len(variable_names) for ii in img_names_delete if (len(np.where(data.VAR_ID==ii)[0])>0)]
    indices = []
    indices_pds = []
    for img in img_names_delete:
        if img in np.array(data.VAR_ID.tolist()):
            indices_pds.extend(np.where(np.array(data.VAR_ID.tolist())==img)[0])
            indices.append(np.where(np.array(imgIDs)==img)[0][0])
    data = data.drop(indices_pds)

    radial_profiles_scaled = np.delete(radial_profiles_scaled,indices,axis=0)
    radial_profiles_scaled_radius_wind = np.delete(radial_profiles_scaled_radius_wind,indices,axis=0)
    radius_vectors_km_scaled = np.delete(radius_vectors_km_scaled,indices,axis=0)
    

    return data,exclude_IDs,radius_scaled,radial_profiles_scaled,radial_profiles_scaled_radius_wind,radius_vectors_km_scaled,windmaxs_distrib,rmw_distrib,yslps_1,avg_eye_wind