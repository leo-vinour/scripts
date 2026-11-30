#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 26 14:03:25 2018

@author: stage-legos
"""

import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
import numpy as np
import datetime
import matplotlib as mpl
import netCDF4 as nc4
from basic_functions import tonan_outliers, smth_butter, haversine
from data_process_lib import harmonize_orientation, cmp_chavas_profile, cat_saff_simp
import pandas as pds
from stats_functions import remove_nan_samples,do_pca,draw_vector,make_classif
import scipy as scp
import os
import matplotlib.pyplot as plt
import glob
import seaborn as sb
import scipy.interpolate as interp
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import gc
from matplotlib.offsetbox import OffsetImage,AnnotationBbox
from data_plot_lib import set_limaxes, make_cmap
from scipy.stats import gaussian_kde
from mpl_toolkits.axes_grid1 import make_axes_locatable
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler

cm_cyc = make_cmap(['k','darkslategrey','teal','darkturquoise',
                    'turquoise','paleturquoise','lightcyan','azure','ivory','gold','darkorange','orangered','firebrick','m','magenta'])


""" 

This is the main script for statistical processing of SAR image extracted data. \n

1st section : definition of functions, reading the input file with image data and defining additional variables,
making control plots of comparison with best-track data

"""


processing_name = 'mean_div_signal_for_fft_allfiles_3km'
file_list_SAR = '/home/datawork-cersat-public/project/shoc/SAR_stat_analysis/'+processing_name+'/recap_SAR_data_from_img_selected.nc'
outpath = '/home/datawork-cersat-public/project/shoc/SAR_stat_analysis/'+processing_name+'/'
path_out_proc = '/home/datawork-cersat-public/project/shoc/SAR_processing_leo/'+processing_name+'/'

nc = nc4.Dataset(file_list_SAR,'r')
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

nc.close()

#
#relative_vorticity = np.mean(nc.variables['windspd_pol'][:]/np.array([haversine(lons_eye[ii],lats_eye[ii],nc.variables['lon_pol'][:][ii],nc.variables['lat_pol'][:][ii]) for ii in range(0,len(lons_eye))])+
#                             np.gradient(nc.variables['windspd_pol'][:],axis=1)/
#                             np.gradient(np.array([haversine(lons_eye[ii],lats_eye[ii],nc.variables['lon_pol'][:][ii],nc.variables['lat_pol'][:][ii]) for ii in range(0,len(lons_eye))]),axis=1),axis=2)


yslp_max_1 = [yslps_1[i][windmaxs_distrib[i].argmax()] for i in range(0,len(yslps_1))]
yslp_max_2 = [yslps_2[i][windmaxs_distrib[i].argmax()] for i in range(0,len(yslps_2))]

###           manips intensification           ###



int_rate_3h = []
int_rate_6h = []
int_rate_9h = []
int_rate_12h = []

int_rate_3h_3ha = []
int_rate_6h_6ha = []

int_rate_3h_3hb = []
int_rate_6h_6hb = []

int_rate_9h_p = []
int_rate_12h_p = []

maturity = []

for i in range(0,len(int_vec_bt)):

    spd = int_vec_bt[i][int_vec_bt[i].mask==False]
    if len(spd) > 6:
        order=min(1,len(spd)/3-1)
        spd_smth = smth_butter(spd,order,0.15,per_bool=False)
    else:
        spd_smth=spd
    date_acq = dates[i]

    time_bt = np.array([datetime.datetime.strptime(ii,'%Y/%m/%d, %H:%M:%S') for ii in times[i][int_vec_bt[i].mask==False]])
    spd_slp = np.gradient(spd)/np.gradient([ii.total_seconds() for ii in (time_bt-time_bt[0])])*3600*24
    spd_t = np.interp((date_acq-time_bt[0]).total_seconds(), [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd)
    hours_interp = np.array([3,6,9,12,15,18,21,24])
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

    int_rate_3h.append((spd_t_vect[time_stamps=='t+3H']-spd_t_vect[time_stamps=='t-3H'])[0]/(time_t_vect[time_stamps=='t+3H']-time_t_vect[time_stamps=='t-3H'])[0].total_seconds()*3600*24)
    int_rate_6h.append((spd_t_vect[time_stamps=='t+6H']-spd_t_vect[time_stamps=='t-6H'])[0]/(time_t_vect[time_stamps=='t+6H']-time_t_vect[time_stamps=='t-6H'])[0].total_seconds()*3600*24)
    int_rate_9h.append((spd_t_vect[time_stamps=='t+9H']-spd_t_vect[time_stamps=='t-9H'])[0]/(time_t_vect[time_stamps=='t+9H']-time_t_vect[time_stamps=='t-9H'])[0].total_seconds()*3600*24)
    int_rate_12h.append((spd_t_vect[time_stamps=='t+12H']-spd_t_vect[time_stamps=='t-12H'])[0]/(time_t_vect[time_stamps=='t+12H']-time_t_vect[time_stamps=='t-12H'])[0].total_seconds()*3600*24)
    int_rate_3h_3ha.append((spd_t_vect[time_stamps=='t+6H']-spd_t)[0]/(time_t_vect[time_stamps=='t+6H']-date_acq)[0].total_seconds()*3600*24)
    int_rate_6h_6ha.append((spd_t_vect[time_stamps=='t+12H']-spd_t)[0]/(time_t_vect[time_stamps=='t+12H']-date_acq)[0].total_seconds()*3600*24)
    int_rate_3h_3hb.append((spd_t_vect[time_stamps=='t-6H']-spd_t)[0]/(time_t_vect[time_stamps=='t-6H']-date_acq)[0].total_seconds()*3600*24)
    int_rate_6h_6hb.append((spd_t_vect[time_stamps=='t-12H']-spd_t)[0]/(time_t_vect[time_stamps=='t-12H']-date_acq)[0].total_seconds()*3600*24)

    if len(scp.signal.argrelextrema(spd_smth,np.greater)[0]) > 0:
        dt_windmax = (date-time_bt[scp.signal.argrelextrema(spd_smth,np.greater)[0]][np.argmin(np.abs(time_bt[scp.signal.argrelextrema\
                     (spd_smth,np.greater)[0]]-date))]).total_seconds()
    else:
        dt_windmax = None

    maturity.append((spd_t-np.min(spd))/(np.max(spd)-np.min(spd)))

var_life_cycle = np.array(maturity)*0
var_life_cycle[np.where((np.array(int_rate_6h_6ha)>=0) & (np.array(int_rate_6h_6hb)>=0))[0]] = 1.
var_life_cycle[np.where((np.array(int_rate_6h_6ha)<0) & (np.array(int_rate_6h_6hb)>=0))[0]] = 2.
var_life_cycle[np.where((np.array(int_rate_6h_6ha)>=0) & (np.array(int_rate_6h_6hb)<0))[0]] = 0.
var_life_cycle[np.where((np.array(int_rate_6h_6ha)<0) & (np.array(int_rate_6h_6hb)<0))[0]] = -1.


#ell_wr_angles = ell_wr_angles*180/np.pi
#ell_wr_angles = [harmonize_orientation(tau) for tau in ell_wr_angles]
#error_cumul_ell = (np.transpose([np.max(ell_wr_errors,1)])-ell_wr_errors)*(1-ell_wr_npts)
#outl = np.array([np.where(np.isnan(tonan_outliers(error_cumul_ell_i,m=10))==True)[0] for error_cumul_ell_i in error_cumul_ell])
#for i in range(0,len(error_cumul_ell)):
#    ell_wr_angles[i].mask[outl[i]] = True
#
#mean_rotation = [np.mean(np.gradient(diri)) for diri in ell_wr_angles]
#abs_mean_rotation = [np.mean(np.abs(np.gradient(diri))) for diri in ell_wr_angles]
#std_orientation_gradient = [np.std(np.gradient(diri)) for diri in ell_wr_angles]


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

epks_shp = np.asarray(epks_shp)
nb_comps_exp80var_shp = [np.min(np.where((np.cumsum(epks_shp[:,ii]))>80)[0]) for ii in range(0,np.shape(epks_shp)[1])]
nb_comps_exp90var_shp = [np.min(np.where((np.cumsum(epks_shp[:,ii]))>90)[0]) for ii in range(0,np.shape(epks_shp)[1])]
nb_comps_exp95var_shp = [np.min(np.where((np.cumsum(epks_shp[:,ii]))>95)[0]) for ii in range(0,np.shape(epks_shp)[1])]
nb_comps_exp99var_shp = [np.min(np.where((np.cumsum(epks_shp[:,ii]))>99)[0]) for ii in range(0,np.shape(epks_shp)[1])]
nb_comps_exp999var_shp = [np.min(np.where((np.cumsum(epks_shp[:,ii]))>99.9)[0]) for ii in range(0,np.shape(epks_shp)[1])]

mean_nbcomps_shp = np.mean([nb_comps_exp80var_shp,nb_comps_exp90var_shp,nb_comps_exp95var_shp,nb_comps_exp99var_shp,nb_comps_exp999var_shp],axis=0)

epks_yslp = np.asarray(epks_yslp)
nb_comps_exp80var_yslp = [np.min(np.where((np.cumsum(epks_yslp[:,ii]))>80)[0]) for ii in range(0,np.shape(epks_yslp)[1])]
nb_comps_exp90var_yslp = [np.min(np.where((np.cumsum(epks_yslp[:,ii]))>90)[0]) for ii in range(0,np.shape(epks_yslp)[1])]
nb_comps_exp95var_yslp = [np.min(np.where((np.cumsum(epks_yslp[:,ii]))>95)[0]) for ii in range(0,np.shape(epks_yslp)[1])]
nb_comps_exp99var_yslp = [np.min(np.where((np.cumsum(epks_yslp[:,ii]))>99)[0]) for ii in range(0,np.shape(epks_yslp)[1])]
nb_comps_exp999var_yslp = [np.min(np.where((np.cumsum(epks_yslp[:,ii]))>99.9)[0]) for ii in range(0,np.shape(epks_yslp)[1])]

mean_nbcomps_yslp = np.mean([nb_comps_exp80var_yslp,nb_comps_exp90var_yslp,nb_comps_exp95var_yslp,nb_comps_exp99var_yslp,nb_comps_exp999var_yslp],axis=0)

epks_rmw = np.asarray(epks_rmw)
nb_comps_exp80var_rmw = [np.min(np.where((np.cumsum(epks_rmw[:,ii]))>80)[0]) for ii in range(0,np.shape(epks_rmw)[1])]
nb_comps_exp90var_rmw = [np.min(np.where((np.cumsum(epks_rmw[:,ii]))>90)[0]) for ii in range(0,np.shape(epks_rmw)[1])]
nb_comps_exp95var_rmw = [np.min(np.where((np.cumsum(epks_rmw[:,ii]))>95)[0]) for ii in range(0,np.shape(epks_rmw)[1])]
nb_comps_exp99var_rmw = [np.min(np.where((np.cumsum(epks_rmw[:,ii]))>99)[0]) for ii in range(0,np.shape(epks_rmw)[1])]
nb_comps_exp999var_rmw = [np.min(np.where((np.cumsum(epks_rmw[:,ii]))>99.9)[0]) for ii in range(0,np.shape(epks_rmw)[1])]

mean_nbcomps_rmw = np.mean([nb_comps_exp80var_rmw,nb_comps_exp90var_rmw,nb_comps_exp95var_rmw,nb_comps_exp99var_rmw,nb_comps_exp999var_rmw],axis=0)

epks_mw = np.asarray(epks_mw)
nb_comps_exp80var_mw = [np.min(np.where((np.cumsum(epks_mw[:,ii]))>80)[0]) for ii in range(0,np.shape(epks_mw)[1])]
nb_comps_exp90var_mw = [np.min(np.where((np.cumsum(epks_mw[:,ii]))>90)[0]) for ii in range(0,np.shape(epks_mw)[1])]
nb_comps_exp95var_mw = [np.min(np.where((np.cumsum(epks_mw[:,ii]))>95)[0]) for ii in range(0,np.shape(epks_mw)[1])]
nb_comps_exp99var_mw = [np.min(np.where((np.cumsum(epks_mw[:,ii]))>99)[0]) for ii in range(0,np.shape(epks_mw)[1])]
nb_comps_exp999var_mw = [np.min(np.where((np.cumsum(epks_mw[:,ii]))>99.9)[0]) for ii in range(0,np.shape(epks_mw)[1])]

mean_nbcomps_mw = np.mean([nb_comps_exp80var_mw,nb_comps_exp90var_mw,nb_comps_exp95var_mw,nb_comps_exp99var_mw,nb_comps_exp999var_mw],axis=0)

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
#chavas_profiles_scaled_alpha = []
#chavas_profiles_scaled_ck_cd = []
#adjustment_power_ic = []
#ck_cd_adjusted = []
radial_prof_grads = []
r_eye_0 = []
r_eye_1 = []
V_eye_0 = []
V_eye_1 = []

V1 = []
R1 = []
V2 = []
for i in range(0,len(radial_profiles_scaled)):

    radial_prof_ic = np.ma.copy(radial_profiles_scaled[i])
    V1.append(np.max(radial_prof_ic))
    R1.append(radius_vectors_km_scaled[i][radial_prof_ic.argmax()])
    V2.append(interp.griddata(radius_scaled[radial_prof_ic.mask==False],radial_prof_ic[radial_prof_ic.mask==False],3.,'linear'))
    radial_prof_ic.mask[radial_prof_ic.argmax()::]=True
    radial_prof_ic.mask[np.gradient(radial_prof_ic)<0]=True
    radial_prof_ic.mask[np.gradient(radial_prof_ic)<np.ma.min(np.gradient(radial_prof_ic))+0.2*(np.ma.max(np.gradient(radial_prof_ic))-np.ma.min(np.gradient(radial_prof_ic)))]=True
    if len(np.where(radial_prof_ic[0:np.gradient(radial_prof_ic).argmax()].mask)[0])>0:
        radial_prof_ic.mask[0:np.max(np.where(radial_prof_ic[0:np.gradient(radial_prof_ic).argmax()].mask)[0])] = True
    radial_prof_ic.mask[np.isnan(radial_prof_ic)]=True
    radial_prof_ic.mask[radial_prof_ic.argmax()::]=True
    radial_profiles_scaled_ic.append(radial_prof_ic)
    radial_prof_grads.append(np.ma.mean(np.gradient(radial_prof_ic)/np.gradient(radius_vectors_km_scaled[i])))
    
    r_eye_0.append(radius_vectors_km_scaled[i][np.min(np.where(radial_prof_ic.mask==False)[0])])
    r_eye_1.append(radius_vectors_km_scaled[i][np.max(np.where(radial_prof_ic.mask==False)[0])])
    
    V_eye_0.append(radial_prof_ic[np.min(np.where(radial_prof_ic.mask==False)[0])])
    V_eye_1.append(radial_prof_ic[np.max(np.where(radial_prof_ic.mask==False)[0])])
    
    alphas=np.arange(0,2,0.02)
    profiles_chavas = []
    radius_chavas_s = []
    rmses = []
    ck_cds = np.arange(0,4.,0.01)
#
#    for alpha in alphas:
#
#        profile_chavas = cmp_chavas_profile(radius_vectors_km_scaled[i][np.where(radial_profiles_scaled[i]==np.nanmax(radial_profiles_scaled[i]))[0][0]],\
#                                                              np.nanmax(radial_profiles_scaled[i]),lats_eye[i],alpha=alpha)[0]
#        radius_chavas = cmp_chavas_profile(radius_vectors_km_scaled[i][np.where(radial_profiles_scaled[i]==np.nanmax(radial_profiles_scaled[i]))[0][0]],\
#                                                              np.nanmax(radial_profiles_scaled[i]),lats_eye[i],alpha=alpha)[1]
#        profile_chavas_scaled = interp.griddata(radius_chavas,profile_chavas,radius_vectors_km_scaled[i])
#        profiles_chavas.append(profile_chavas_scaled)
#        radius_chavas_s.append(radius_chavas)
#        rmses.append(np.sqrt(1/np.float(len(radial_prof_ic))*np.sum((radial_prof_ic-profile_chavas_scaled)**2)))
#    adjustment_power_ic.append(alphas[np.array(rmses).argmin()])
#    chavas_profiles_scaled_alpha.append(profiles_chavas[np.abs(np.gradient(np.array(rmses))).argmin()])
#
#
#    rmses = []
#
#    for ck_cd in ck_cds:
#        
#        profile_chavas = cmp_chavas_profile(radius_vectors_km_scaled[i][np.where(radial_profiles_scaled[i]==np.nanmax(radial_profiles_scaled[i]))[0][0]],\
#                                                              np.nanmax(radial_profiles_scaled[i]),lats_eye[i],ck_cd = ck_cd)[0]
#        radius_chavas = cmp_chavas_profile(radius_vectors_km_scaled[i][np.where(radial_profiles_scaled[i]==np.nanmax(radial_profiles_scaled[i]))[0][0]],\
#                                                              np.nanmax(radial_profiles_scaled[i]),lats_eye[i],ck_cd = ck_cd)[1]
#        profile_chavas_scaled = interp.griddata(radius_chavas,profile_chavas,radius_vectors_km_scaled[i])
#        profiles_chavas.append(profile_chavas_scaled)
#        radius_chavas_s.append(radius_chavas)
#        rmses.append(np.sqrt(1/np.float(len(radial_prof_ic))*np.sum((radial_prof_ic-profile_chavas_scaled)**2)))
#
#    ck_cd_adjusted.append(ck_cds[np.abs(np.gradient(np.array(rmses))).argmin()])
#    chavas_profiles_scaled_ck_cd.append(profiles_chavas[np.abs(np.gradient(np.array(rmses))).argmin()])

V1 = np.array(V1)
R1 = np.array(R1)
V2 = np.array(V2)

r_eye_0 = np.array(r_eye_0)
r_eye_1 = np.array(r_eye_1)
V_eye_0 = np.array(V_eye_0)
V_eye_1 = np.array(V_eye_1)

grad_NC = (V1-V2)/(2*R1)
#adjustment_power_oc = np.log(V1/V2)/np.log(3.)
#ck_cd_adjusted = np.array(ck_cd_adjusted)
radial_prof_grads = np.array(radial_prof_grads)
grad_eyewall = (V_eye_1-V_eye_0)/(r_eye_1-r_eye_0)

# adjustment power OC formula LATEX :  \overline{V_{1}}/\overline{V_{2}} = (r_{2}/r_{1})^{\alpha}

#diff_model_obs = chavas_profiles_scaled_alpha-radial_profiles_scaled
#rmse_avg_prof_chavas = [np.sqrt(1/np.float(len(radial_profiles_scaled[ii]))*np.sum((radial_profiles_scaled[ii]-chavas_profiles_scaled_alpha[ii])**2)) for ii in range(0,len(radial_profiles_scaled))]

#rmse_avg_prof_chavas_inner_core = [np.sqrt(1/np.float(len(radial_profiles_scaled_ic[ii]))*np.sum((radial_profiles_scaled_ic[ii]-chavas_profiles_scaled_alpha[ii])**2)) for ii in range(0,len(radial_profiles_scaled_ic))]

#rmse_avg_prof_chavas_inner_core_gradient = [np.sqrt(1/np.float(len(radial_profiles_scaled_ic[ii]))*np.sum((np.gradient(radial_profiles_scaled_ic[ii])-np.gradient(chavas_profiles_scaled_alpha[ii]))**2)) for ii in range(0,len(radial_profiles_scaled_ic))]

grad_ic = np.array([np.mean(np.gradient(radial_profiles_scaled_ic[ii])) for ii in range(0,len(radial_profiles_scaled_ic))])

for ii in range(0,len(radial_profiles_scaled)):
    fig = plt.figure(figsize=(4,4))
    plt.plot(radius_vectors_km_scaled[ii],radial_profiles_scaled[ii],c='k',lw=4,label='SAR average azimuthal profile')
    plt.plot(radius_vectors_km_scaled[ii],radial_profiles_scaled_ic[ii],c='y',lw=3,label='SAR inner-core profile')
    plt.plot([r_eye_0[ii],r_eye_1[ii]],[V_eye_0[ii],V_eye_1[ii]],c='blue')
    plt.plot([0,radius_vectors_km_scaled[ii][radial_profiles_scaled[ii].argmax()]],[0,np.max(radial_profiles_scaled[ii])],c='fuchsia',label='Rankine approx.')
    plt.legend(loc='lower right')
    plt.xlim((0,radius_vectors_km_scaled[ii][radial_profiles_scaled_ic[ii].argmax()]*3))    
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
    plt.savefig(path_img+'radial_profile_comp_chavas_'+safe+'.png')
    plt.close(fig)

    
#rmse_windspeed = 
#,mean_rotation,np.abs(mean_rotation)

neutral_var = windmaxs_bt*0+10
random_val = np.random.normal(size=len(windmaxs_bt))
variables = [imgIDs,neutral_var,cycnames,dates,years,basins,windmaxs_bt,lats_eye_bt,categories,
             pmins_bt,rmws_bt,np.log(rmws_bt),trspds_bt,int_rate_3h,int_rate_6h,int_rate_12h,int_rate_3h_3ha,int_rate_6h_6ha,maturity,var_life_cycle,
             #sst_100s,sst_200s,cw_100s,cw_200s,
             lons_eye,lats_eye,np.abs(lats_eye),windmaxs_sar,V1,R1,
             rmw_sar,np.log(rmw_sar),1/rmw_sar,yslp_mean_avg,1/yslp_mean_avg,np.log(yslp_mean_avg),
             #rmse_avg_prof_chavas_inner_core/windmaxs_sar,rmse_avg_prof_chavas_inner_core_gradient,
             #ck_cd_adjusted,adjustment_power_ic,adjustment_power_oc,
             radial_prof_grads,grad_eyewall,grad_eyewall-V1/R1,grad_NC,
             (windmaxs_sar-avg_eye_wind)/rmw_sar,
             (windmaxs_sar-avg_eye_wind)/rmw_sar-yslp_max_1,(windmaxs_sar-avg_eye_wind)/rmw_sar-yslp_max_2,
             np.log((windmaxs_sar-avg_eye_wind)/rmw_sar),
             hetero_ratio,int_shp,int_rmw,int_r34,int_mw,int_yslp1,
             var_shp,var_rmw,var_r34,var_mw,var_yslp1,
             1/(var_shp),1/(var_rmw),1/(var_r34),1/(var_mw),1/(var_yslp1),
             np.log(var_shp),np.log(var_rmw),np.log(var_r34),np.log(var_mw),np.log(var_yslp1),var_exp_2D_wn1,var_exp_2D_wn2,
             var_exp_2D_wn3,var_exp_2D_wn4,var_exp_2D_wn5,var_exp_2D_wn6,var_exp_2D_wn7,
             var_exp_2D_wn8,var_exp_2D_wn9,var_exp_2D_wn10,mean_wn_2D, 
             std_wn_2D,mean_nbcomp_expvar,std_nbcomp_expvar,
             #shear_2days,np.abs(shear_2days),np.log(np.abs(shear_2days)),shear_1day,np.abs(shear_1day),np.log(np.abs(shear_1day)),
             epks_shp[1],epks_shp[2],epks_shp[3],epks_shp[4],epks_shp[5],epks_mw[1],epks_mw[2],epks_mw[3],epks_mw[4],epks_mw[5],
             epks_rmw[1],epks_rmw[2],epks_rmw[3],epks_rmw[4],epks_rmw[5],
             epks_yslp[1],epks_yslp[2],epks_yslp[3],epks_yslp[4],epks_yslp[5],diff_wn1,
             avg_eye_wind/windmaxs_sar,var_eye_wind,var_exp_shp_low,var_exp_shp_mid,var_exp_shp_high,var_exp_rmw_low,var_exp_rmw_mid,var_exp_rmw_high,
             var_exp_mw_low,var_exp_mw_mid,var_exp_mw_high,var_exp_yslp_low,var_exp_yslp_mid,var_exp_yslp_high,random_val]

variable_names = ['ID','NEUTRAL','EVENT','DATE','YEAR','BASIN','MAXWIND_BT','LAT_BT','CAT',
                  'PMIN_BT','RMW_BT','LOG_RMW_BT','TRSPD','INT_RATE_D3H','INT_RATE_D6H','INT_RATE_D12H','INT_RATE_D3H_3HA','INT_RATE_D6H_6HA','MATURITY','VAR_LIFE_CYCLE',
                  #'SST_100','SST_200','CW_100','CW_200',
                  'LON','LAT','ABS_LAT',
                  'MAXWIND','MAXWIND_AZIM_AVG','RMW_AZIM_AVG',
                  'RMW','LOG_RMW','INV_RMW','YSLP','INV_YSLP','LOG_YSLP',
                  #'RMSE_CHAVAS_IC','RMSE_CHAVAS_GRAD_IC',
                  #'CK_CD_ADJUSTED','IC_ADJUST_POWER','OC_ADJUST_POWER',
                  'EYEWALL_GRAD_AVG','EYEWALL_GRAD','EYEWALL_GRAD_v_RK','NC_GRAD',
                  'MAXWND_%_RMW','RANKINE_DIST_1','RANKINE_DIST_2',
                  'LOG_MAXWND_%_RMW','HRATIO','INT_SHP','INT_RMW','INT_R34',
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
                  'MW_WN1','MW_WN2','MW_WN3','MW_WN4','MW_WN5','RMW_WN1','RMW_WN2','RMW_WN3','RMW_WN4','RMW_WN5',
                  'YSLP_WN1','YSLP_WN2','YSLP_WN3','YSLP_WN4','YSLP_WN5','MIN_MAX_WN1','FRACTION_EYE_WIND','VAR_EYE_WIND',
                  'VAR_EXP_SHP_LOW','VAR_EXP_SHP_MID','VAR_EXP_SHP_HIGH','VAR_EXP_RMW_LOW','VAR_EXP_RMW_MID','VAR_EXP_RMW_HIGH',
                  'VAR_EXP_MW_LOW','VAR_EXP_MW_MID','VAR_EXP_MW_HIGH','VAR_EXP_YSLP_LOW','VAR_EXP_YSLP_MID','VAR_EXP_YSLP_HIGH','RANDOM']

variable_long_names = ['Image ID','Neutral','Event name','Event date','Year','Basin',
                       'Max. Wind Speed ($m.s^{-1}$, from b.-t.)','Latitude (from b.t.)',
                       'Category (Saffir-Simpson scale)','Minimum Pressure (hPa, from b.-t.)',
                       'Radius of Maximum Wind (km, from b.-t.)','Logarithm of Radius of Maximum Wind (km, from b.-t.)',
                       'Translation speed ($m.s^{-1}$, from b.-t.)','Intensification rate ($m.s^{-1}.day^{-1}$)','Intensification rate ($m.s^{-1}.day^{-1}$)',
                       'Intensification rate ($m.s^{-1}.day^{-1}$)','Intensification rate at t+3h ($m.s^{-1}.day^{-1}$)','Intensification rate at t+6h($m.s^{-1}.day^{-1}$)',
                       'TC maturity','Intensification Phase',
                       #'SST (100 km radius)','SST (200 km radius)','Cold Wake (100 km radius)','Cold Wake (200 km radius)',
                       'TC center longitude','TC center latitude','Absolute TC center latitude',
                       'Maximum wind ($m.s^{-1}$)','Azimuthally Averaged Maximum Wind ($m.s{-1}$)','Azimuthally Averaged Radius of Maximum Wind (km)',
                       'Radius of maximum wind (km)','Logarithm of Radius of maximum wind (km)','Inverse of Radius of maximum wind (km)',
                       'Average inner-core wind radial gradient (dV/dR, $m.s^{-1}.km^{-1}$)','Inverse of average inner-core wind radial gradient (dV/dR, $m.s^{-1}.km^{-1}$)',
                       'Logarithm of average inner-core wind radial gradient (dV/dR, $m.s^{-1}.km^{-1}$)',
                       #'RMSE between Chavas profile and average radial profile','RMSE between gradient of Chavas profile and gradient of average radial profile',
                       #'Ck/Cd value for adjustment to ER11','Adjustment power for inner-core radial model','Adjustment power for outer-core radial model',
                       'Eyewall radial gradient','Averaged eyewall radial gradient','Eyewall gradient - Rankine approx.','Near-core Wind Radial Gradient',
                       '(Max. Wind-central wind)/RMW',
                       'Difference between Rankine approx. and dV/dR (1)','Difference between Rankine approx. and dV/dR (2)','Logarithm of (Max. Wind-central wind)/RMW',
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
                       'Eye Shape Wave-number 5 explained variance','Max. Wind Wave-number 1 explained variance','Max. Wind Wave-number 2 explained variance',
                       'Max. Wind Wave-number 3 explained variance','Max. Wind Wave-number 4 explained variance',
                       'Max. Wind Wave-number 5 explained variance','RMW Wave-number 1 explained variance','RMW Wave-number 2 explained variance',
                       'RMW Wave-number 3 explained variance','RMW Wave-number 4 explained variance',
                       'RMW Wave-number 5 explained variance','dV/dR Wave-number 1 explained variance','dV/dR Wave-number 2 explained variance',
                       'dV/dR Wave-number 3 explained variance','dV/dR Wave-number 4 explained variance',
                       'dV/dR Wave-number 5 explained variance','Wind range in WN 1 at RMW',
                       'Wind Speed in the eye w.r.t. Max. Wind','Variance of wind speed in the eye ($m.s^{-1}$)',
                       'Variance explained by WNs 0-2 forEye Shape','Variance explained by WNs 3-5 for Eye Shape','Variance explained by WNs 6-180 forEye Shape',
                       'Variance explained by WNs 0-2 for RMW','Variance explained by WNs 3-5 for RMW','Variance explained by WNs 6-180 for RMW',
                       'Variance explained by WNs 0-2 for Max. Wind','Variance explained by WNs 3-5 for Max. Wind','Variance explained by WNs 6-180 for Max. Wind',
                       'Variance explained by WNs 0-2 for dV/dR','Variance explained by WNs 3-5 for dV/dR','Variance explained by WNs 6-180 for dV/dR','Random values']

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

#%% First PCA on all components

deal_outl=1

var_labels = ['MAXWIND','RMW','TRSPD','MAXWIND_BT','RMW_BT']#,'OC_ADJUST_POWER']
#var_labels = ['MAXWND','RMW','TRSPD','INT_RATE_B','INT_PHASE','INT_SHP','INT_R34','INT_RMW','INT_MW','INT_EYE_SLP','MEAN_EYE_SLP','SHEAR_2D','DSHEAR_1D_2D','SST','CW','MAX_PKS_SHP','MAX_PKS_RMW','MAX_PKS_R34', \
              #'MAX_PKS_YSLP','MAX_PKS_MW','NB_PKS_50PC_SHP','NB_PKS_50PC_RMW','NB_PKS_50PC_R34','NB_PKS_50PC_MW','NB_PKS_50PC_YSLP','NB_PKS_60PC_SHP','NB_PKS_60PC_RMW','NB_PKS_60PC_R34','NB_PKS_60PC_MW', \
              #'NB_PKS_60PC_YSLP','NB_PKS_70PC_SHP','NB_PKS_70PC_RMW','NB_PKS_70PC_R34','NB_PKS_70PC_MW','NB_PKS_70PC_YSLP']

varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in var_labels]

nan_ind,varlist = remove_nan_samples(varlist)
imgIDs_nonan = imgIDs[nan_ind==0]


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



varlist = np.array(varlist)

if deal_outl == 1:
    varlist = np.delete(varlist,exclude_IDs,1)



#%%

variables_plots = np.array(['VAR_LIFE_CYCLE','INT_RATE_D6H','VAR_YSLP','VAR_SHP','VAR_RMW','VAR_MW',
                            'VAR_EXP_YSLP_LOW','VAR_EXP_SHP_LOW','VAR_EXP_RMW_LOW','VAR_EXP_MW_LOW','VAR_EXP_YSLP_MID','VAR_EXP_SHP_MID','VAR_EXP_RMW_MID','VAR_EXP_MW_MID',
                            'VAR_EXP_YSLP_HIGH','VAR_EXP_SHP_HIGH','VAR_EXP_RMW_HIGH','VAR_EXP_MW_HIGH','EYEWALL_GRAD','MAXWIND_AZIM_AVG','RMW_AZIM_AVG','NC_GRAD','MATURITY'])

varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in variables_plots]
varnames_plot = [np.array(data.VAR_LONG_NAME[data.VAR_NAME == i])[0] for i in variables_plots]
varlist = np.array(varlist)
rad_scaled = radius_scaled.copy()
radial_prof_scaled = radial_profiles_scaled.copy()
radial_prof_scaled_radius_wind = radial_profiles_scaled_radius_wind.copy()
radius_vect_km_scaled = radius_vectors_km_scaled.copy()

IDs_not_mature = np.where(varlist[22]<0.25)[0]

vars_normalize = ['VAR_YSLP','VAR_SHP','VAR_RMW','VAR_MW']
# Standardize data
for ii in np.array([np.where(variables_plots==iii)[0][0] for iii in vars_normalize]):
    varlist[ii] = varlist[ii]/np.max(varlist[ii])
    
if deal_outl == 1:
    varlist = np.delete(varlist,list(set(np.concatenate((IDs_not_mature,exclude_IDs)))),1)
    radial_prof_scaled = np.delete(radial_prof_scaled,list(set(np.concatenate((IDs_not_mature,exclude_IDs)))),0)
    radial_prof_scaled_radius_wind = np.delete(radial_prof_scaled_radius_wind,list(set(np.concatenate((IDs_not_mature,exclude_IDs)))),0)
    radius_vect_km_scaled = np.delete(radius_vect_km_scaled,list(set(np.concatenate((IDs_not_mature,exclude_IDs)))),0)


"""Plots for intensification rate"""

if variables_plots[0] == 'VAR_LIFE_CYCLE':
    " intensity categories "
    cats = [-1.,0.,1.,2.]
    labels_cats = np.array(['Declining','Trough','Intensifying','Peak'])
    cat_name = 'life_cycle_phase'
    legend = 'Life Cycle Phase'

if (variables_plots[1] == 'INT_RATE_D6H') | (variables_plots[2] == 'INT_RATE_D6H_6HA'):
    " Intensification Rate Categories "
    cats_ir = np.array([np.nanmin(varlist[1]),-10.,-3.,3.,10.])
    labels_cats_ir = np.array(['<-10','-10 to -3','-3 to 3','3 to 10','>10'])
    cmap_ir = mpl.cm.get_cmap('RdYlBu_r')
    colors_ir = np.array([cmap_ir((float(ii)/(len(labels_cats_ir)))/(float(len(labels_cats_ir)-1)/len(labels_cats_ir))) for ii in range(0,(len(labels_cats_ir)))])
    cat_name_ir = 'INT_RATE_D6H'
    legend_ir = 'Intensification Rate (m/s/day)'



inds_sec = np.array([np.where(varlist[0]==ii)[0] for ii in cats])

names_inds_sec = labels_cats

inds_cat_ir = []
inds_cat_ir_subcats = []
labs_cat_ir = []
for i in range(0,len(cats_ir)):
    if i < len(cats_ir)-1:
        if len(np.where((varlist[1] > cats_ir[i]) & (varlist[1] <= cats_ir[i+1]))[0])>0:
            inds_cat_ir.append(np.where((varlist[1] > cats_ir[i]) & (varlist[1] <= cats_ir[i+1]))[0])
            inds_cat_ir_subcats.append([np.where((varlist[1] > cats_ir[i]) & (varlist[1] <= cats_ir[i+1]) & 
                                                 ([ii in inds_sec[iii] for ii in np.arange(0,len(varlist[1]))]))[0] for iii in range(0,len(inds_sec))])
            labs_cat_ir.append(labels_cats_ir[i])
    else:
        if len(np.where(varlist[1] > cats_ir[i])[0])>0:
            inds_cat_ir.append(np.where(varlist[1] > cats_ir[i])[0])
            inds_cat_ir_subcats.append([np.where((varlist[1] > cats_ir[i]) & ([ii in inds_sec[iii] for ii in np.arange(0,len(varlist[1]))]))[0] for iii in range(0,len(inds_sec))])
            labs_cat_ir.append(labels_cats_ir[i])

nb_samples_cats = [len(inds) for inds in inds_sec if len(inds)>0]
labels_cats = names_inds_sec

nb_smp_4sig_cats_subcats = np.array([[len(inds) for inds in inds_cat_ir_subcats[iii]] for iii in range(0,len(inds_cat_ir_subcats))])
mean_variances_4sig_cats_subcats = np.array([[np.nanmean(varlist[2:6][:,inds],axis=1) for inds in inds_cat_ir_subcats[iii]] for iii in range(0,len(inds_cat_ir_subcats))])
qrt1_variances_4sig_cats_subcats = np.array([[np.nanquantile(varlist[2:6][:,inds],0.25,axis=1) for inds in inds_cat_ir_subcats[iii]] for iii in range(0,len(inds_cat_ir_subcats))])
qrt2_variances_4sig_cats_subcats = np.array([[np.nanquantile(varlist[2:6][:,inds],0.75,axis=1) for inds in inds_cat_ir_subcats[iii]] for iii in range(0,len(inds_cat_ir_subcats))])

nb_smp_4sig_cats = np.array([len(inds) for inds in inds_cat_ir])
mean_variances_4sig_cats = np.array([np.nanmean(varlist[2:6][:,inds],axis=1) for inds in inds_cat_ir])
qrt1_variances_4sig_cats = np.array([np.nanquantile(varlist[2:6][:,inds],0.25,axis=1) for inds in inds_cat_ir])
qrt2_variances_4sig_cats = np.array([np.nanquantile(varlist[2:6][:,inds],0.75,axis=1) for inds in inds_cat_ir])

for i in range(0,len(inds_sec)):

    fig,ax = plt.subplots(figsize=(10,6))
    widths = 1./(len(mean_variances_4sig_cats_subcats)+2)
    for ii in range(0,len(mean_variances_4sig_cats_subcats)):
        if nb_smp_4sig_cats_subcats[ii,i]>3:
            ax.bar(np.arange(0,len(mean_variances_4sig_cats_subcats[0,i]))+float(ii)/(len(mean_variances_4sig_cats_subcats)+1)+1./(2*(len(mean_variances_4sig_cats_subcats)+1)),
                   mean_variances_4sig_cats_subcats[ii,i,:],widths,yerr=np.c_[qrt1_variances_4sig_cats_subcats[ii,i,:],qrt2_variances_4sig_cats_subcats[ii,i,:]].transpose(),
                   color=colors_ir[ii],label=labels_cats_ir[ii]+', #'+str(nb_smp_4sig_cats_subcats[ii,i]))

    legend = ax.legend(fontsize='large',loc='upper right',ncol=3,title=legend_ir,frameon=True,fancybox=True)
    plt.setp(legend.get_title(),fontsize='large',horizontalalignment='left')
    ax.set_ylabel('Normalized Variance of Azimuthal Signal',fontsize=15)
    ax.set_title(names_inds_sec[i],fontsize=20)
    ax.tick_params(axis = 'both', which = 'major', labelsize = 15)
    ax.set_xticks(np.arange(0,len(mean_variances_4sig_cats[0])+1))
    ax.set_xticklabels(['                  '+' '.join(iii.split(' ')[0:-1]) for iii in varnames_plot[2:6]])
    fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/new_data/hist_side_variances_'+variables_plots[1]+'_subcat_'+str(i)
    plt.tight_layout()
    plt.savefig(fl_out+'.png')
    plt.close(fig)
    

fig,ax = plt.subplots(figsize=(10,6))
widths = 1./(len(mean_variances_4sig_cats)+2)
for ii in range(0,len(mean_variances_4sig_cats)):
    ax.bar(np.arange(0,len(mean_variances_4sig_cats[0]))+float(ii)/(len(mean_variances_4sig_cats)+1)+1./(2*(len(mean_variances_4sig_cats)+1)),
           mean_variances_4sig_cats[ii,:],widths,yerr=np.c_[qrt1_variances_4sig_cats[ii,:],qrt2_variances_4sig_cats[ii,:]].transpose(),
           color=colors_ir[ii],label=labels_cats_ir[ii]+', #'+str(nb_smp_4sig_cats[ii]))

legend = ax.legend(fontsize='large',loc='upper right',ncol=3,title=legend_ir,frameon=True,fancybox=True)
plt.setp(legend.get_title(),fontsize='large',horizontalalignment='left')
ax.set_ylabel('Normalized Variance of Azimuthal Signal',fontsize=15)
ax.tick_params(axis = 'both', which = 'major', labelsize = 15)
ax.set_xticks(np.arange(0,len(mean_variances_4sig_cats[0])+1))
ax.set_xticklabels(['                  '+' '.join(iii.split(' ')[0:-1]) for iii in varnames_plot[2:6]])
fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/new_data/hist_side_variances_'+variables_plots[1]
plt.tight_layout()
plt.savefig(fl_out+'.png')
plt.close(fig)

mean_ir_cats = np.array([np.nanmean(varlist[1][inds],axis=0) for inds in inds_cat_ir])
mean_ir_cats_subcats = np.array([[np.nanmean(varlist[1][inds],axis=0) for inds in inds_cat_ir_subcats[i]] for i in range(0,len(inds_cat_ir_subcats))])

mean_wns02_4sig_cats_subcats = np.array([[np.nanmean(varlist[6:10][:,inds],axis=1) for inds in inds_cat_ir_subcats[iii]] for iii in range(0,len(inds_cat_ir_subcats))])
qrt1_wns02_4sig_cats_subcats = np.array([[np.nanquantile(varlist[6:10][:,inds],0.25,axis=1) for inds in inds_cat_ir_subcats[iii]] for iii in range(0,len(inds_cat_ir_subcats))])
qrt2_wns02_4sig_cats_subcats = np.array([[np.nanquantile(varlist[6:10][:,inds],0.75,axis=1) for inds in inds_cat_ir_subcats[iii]] for iii in range(0,len(inds_cat_ir_subcats))])

mean_wns02_4sig_cats = np.array([np.nanmean(varlist[6:10][:,inds],axis=1) for inds in inds_cat_ir])
qrt1_wns02_4sig_cats = np.array([np.nanquantile(varlist[6:10][:,inds],0.25,axis=1) for inds in inds_cat_ir])
qrt2_wns02_4sig_cats = np.array([np.nanquantile(varlist[6:10][:,inds],0.75,axis=1) for inds in inds_cat_ir])

mean_wns310_4sig_cats_subcats = np.array([[np.nanmean(varlist[11:15][:,inds],axis=1) for inds in inds_cat_ir_subcats[iii]] for iii in range(0,len(inds_cat_ir_subcats))])
qrt1_wns310_4sig_cats_subcats = np.array([[np.nanquantile(varlist[11:15][:,inds],0.25,axis=1) for inds in inds_cat_ir_subcats[iii]] for iii in range(0,len(inds_cat_ir_subcats))])
qrt2_wns310_4sig_cats_subcats = np.array([[np.nanquantile(varlist[11:15][:,inds],0.75,axis=1) for inds in inds_cat_ir_subcats[iii]] for iii in range(0,len(inds_cat_ir_subcats))])

mean_wns310_4sig_cats = np.array([np.nanmean(varlist[11:15][:,inds],axis=1) for inds in inds_cat_ir])
qrt1_wns310_4sig_cats = np.array([np.nanquantile(varlist[11:15][:,inds],0.25,axis=1) for inds in inds_cat_ir])
qrt2_wns310_4sig_cats = np.array([np.nanquantile(varlist[11:15][:,inds],0.75,axis=1) for inds in inds_cat_ir])

mean_wns10_4sig_cats_subcats = np.array([[np.nanmean(varlist[15:19][:,inds],axis=1) for inds in inds_cat_ir_subcats[iii]] for iii in range(0,len(inds_cat_ir_subcats))])
qrt1_wns10_4sig_cats_subcats = np.array([[np.nanquantile(varlist[15:19][:,inds],0.25,axis=1) for inds in inds_cat_ir_subcats[iii]] for iii in range(0,len(inds_cat_ir_subcats))])
qrt2_wns10_4sig_cats_subcats = np.array([[np.nanquantile(varlist[15:19][:,inds],0.75,axis=1) for inds in inds_cat_ir_subcats[iii]] for iii in range(0,len(inds_cat_ir_subcats))])

mean_wns10_4sig_cats = np.array([np.nanmean(varlist[15:19][:,inds],axis=1) for inds in inds_cat_ir])
qrt1_wns10_4sig_cats = np.array([np.nanquantile(varlist[15:19][:,inds],0.25,axis=1) for inds in inds_cat_ir])
qrt2_wns10_4sig_cats = np.array([np.nanquantile(varlist[15:19][:,inds],0.75,axis=1) for inds in inds_cat_ir])

mean_wns02_4sig_cats_subcats[nb_smp_4sig_cats_subcats<5]*=np.nan
qrt1_wns02_4sig_cats_subcats[nb_smp_4sig_cats_subcats<5]*=np.nan
qrt2_wns02_4sig_cats_subcats[nb_smp_4sig_cats_subcats<5]*=np.nan

mean_wns310_4sig_cats_subcats[nb_smp_4sig_cats_subcats<5]*=np.nan
qrt1_wns310_4sig_cats_subcats[nb_smp_4sig_cats_subcats<5]*=np.nan
qrt2_wns310_4sig_cats_subcats[nb_smp_4sig_cats_subcats<5]*=np.nan

mean_wns10_4sig_cats_subcats[nb_smp_4sig_cats_subcats<5]*=np.nan
qrt1_wns10_4sig_cats_subcats[nb_smp_4sig_cats_subcats<5]*=np.nan
qrt2_wns10_4sig_cats_subcats[nb_smp_4sig_cats_subcats<5]*=np.nan

fig,ax = plt.subplots(figsize=(10,10))
colors=['darkblue','darkgreen','darkred']
gs = mpl.gridspec.GridSpec(nrows=2, ncols=len(mean_wns02_4sig_cats[0])/2)
plt.axis('off')
for i in range(0,len(mean_wns02_4sig_cats[0])):

    ax = fig.add_subplot(gs[i])
    ax.set_title(' '.join(varnames_plot[6:10][i].split(' ')[6::]),fontsize=18)
    ax.plot(mean_ir_cats,mean_wns02_4sig_cats[:,i],'-^',color=colors[0],label=' '.join(varnames_plot[6:10][i].split(' ')[3:5]))
    ax.plot(mean_ir_cats,qrt1_wns02_4sig_cats[:,i],':',color=colors[0],alpha=0.7)
    ax.plot(mean_ir_cats,qrt2_wns02_4sig_cats[:,i],':',color=colors[0],alpha=0.7)
    ax.fill_between(mean_ir_cats,qrt1_wns02_4sig_cats[:,i],qrt2_wns02_4sig_cats[:,i],color=colors[0],alpha=0.3)

    ax.plot(mean_ir_cats,mean_wns310_4sig_cats[:,i],'-^',color=colors[1],label=' '.join(varnames_plot[10:14][i].split(' ')[3:5]))
    ax.plot(mean_ir_cats,qrt1_wns310_4sig_cats[:,i],':',color=colors[1],alpha=0.7)
    ax.plot(mean_ir_cats,qrt2_wns310_4sig_cats[:,i],':',color=colors[1],alpha=0.7)
    ax.fill_between(mean_ir_cats,qrt1_wns310_4sig_cats[:,i],qrt2_wns310_4sig_cats[:,i],color=colors[1],alpha=0.3)

    ax.plot(mean_ir_cats,mean_wns10_4sig_cats[:,i],'-^',color=colors[2],label=' '.join(varnames_plot[14:18][i].split(' ')[3:5]))
    ax.plot(mean_ir_cats,qrt1_wns10_4sig_cats[:,i],':',color=colors[2],alpha=0.7)
    ax.plot(mean_ir_cats,qrt2_wns10_4sig_cats[:,i],':',color=colors[2],alpha=0.7)
    ax.fill_between(mean_ir_cats,qrt1_wns10_4sig_cats[:,i],qrt2_wns10_4sig_cats[:,i],color=colors[2],alpha=0.3)
    
    if (i==0) | (i==2):
        ax.set_ylabel('Normalized percentage of \nexplained variance (%)',fontsize=15)

    ax.tick_params(axis = 'both', which = 'major', labelsize = 12)

    plt.grid(True)
    legend = ax.legend(fontsize='large',loc='upper left',frameon=True,fancybox=True)
    ax.set_xlabel(varnames_plot[1],fontsize=15)

plt.tight_layout()

plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/new_data/distrib_wns_v_'+variables_plots[2]+'.png')
plt.close(fig)

for ii in range(0,len(mean_wns02_4sig_cats_subcats[0])):
    fig,ax = plt.subplots(figsize=(10,10))
    colors=['darkblue','darkgreen','darkred']
    gs = mpl.gridspec.GridSpec(nrows=2, ncols=len(mean_wns02_4sig_cats_subcats[0,0])/2)
    plt.axis('off')
    for i in range(0,len(mean_wns02_4sig_cats_subcats[0,0])):
    
        ax = fig.add_subplot(gs[i])
        ax.set_title(' '.join(varnames_plot[6:10][i].split(' ')[6::]),fontsize=18)
        ax.plot(mean_ir_cats_subcats[:,ii],mean_wns02_4sig_cats_subcats[:,ii,i],'-^',color=colors[0],label=' '.join(varnames_plot[6:10][ii].split(' ')[3:5]))
        ax.plot(mean_ir_cats_subcats[:,ii],qrt1_wns02_4sig_cats_subcats[:,ii,i],':',color=colors[0],alpha=0.7)
        ax.plot(mean_ir_cats_subcats[:,ii],qrt2_wns02_4sig_cats_subcats[:,ii,i],':',color=colors[0],alpha=0.7)
        ax.fill_between(mean_ir_cats_subcats[:,ii],qrt1_wns02_4sig_cats_subcats[:,ii,i],qrt2_wns02_4sig_cats_subcats[:,ii,i],color=colors[0],alpha=0.3)
    
        ax.plot(mean_ir_cats_subcats[:,ii],mean_wns310_4sig_cats_subcats[:,ii,i],'-^',color=colors[1],label=' '.join(varnames_plot[10:14][ii].split(' ')[3:5]))
        ax.plot(mean_ir_cats_subcats[:,ii],qrt1_wns310_4sig_cats_subcats[:,ii,i],':',color=colors[1],alpha=0.7)
        ax.plot(mean_ir_cats_subcats[:,ii],qrt2_wns310_4sig_cats_subcats[:,ii,i],':',color=colors[1],alpha=0.7)
        ax.fill_between(mean_ir_cats_subcats[:,ii],qrt1_wns310_4sig_cats_subcats[:,ii,i],qrt2_wns310_4sig_cats_subcats[:,ii,i],color=colors[1],alpha=0.3)
    
        ax.plot(mean_ir_cats_subcats[:,ii],mean_wns10_4sig_cats_subcats[:,ii,i],'-^',color=colors[2],label=' '.join(varnames_plot[14:18][ii].split(' ')[3:5]))
        ax.plot(mean_ir_cats_subcats[:,ii],qrt1_wns10_4sig_cats_subcats[:,ii,i],':',color=colors[2],alpha=0.7)
        ax.plot(mean_ir_cats_subcats[:,ii],qrt2_wns10_4sig_cats_subcats[:,ii,i],':',color=colors[2],alpha=0.7)
        ax.fill_between(mean_ir_cats_subcats[:,ii],qrt1_wns10_4sig_cats_subcats[:,ii,i],qrt2_wns10_4sig_cats_subcats[:,ii,i],color=colors[2],alpha=0.3)
        
        if (i==0) | (i==2):
            ax.set_ylabel('Normalized percentage of \nexplained variance (%)',fontsize=15)
    
        ax.tick_params(axis = 'both', which = 'major', labelsize = 12)

        plt.grid(True)
        legend = ax.legend(fontsize='large',loc='upper left',frameon=True,fancybox=True)
        ax.set_xlabel(varnames_plot[1],fontsize=15)
    
    plt.tight_layout()
    
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/new_data/distrib_wns_v_'+variables_plots[2]+'_subcat_'+str(ii)+'.png')
    plt.close(fig)

    fig,ax = plt.subplots(figsize=(10,10))
    colors=['darkblue','darkgreen','darkred','goldenrod']

    ax.set_title(' '.join(varnames_plot[6:10][0].split(' ')[3:5]),fontsize=18)
    for i in range(0,len(mean_wns02_4sig_cats_subcats[0,0])):
        ax.plot(mean_ir_cats_subcats[:,ii],mean_wns02_4sig_cats_subcats[:,ii,i],'-^',color=colors[i],label=' '.join(varnames_plot[6:10][i].split(' ')[6::]))
        ax.plot(mean_ir_cats_subcats[:,ii],qrt1_wns02_4sig_cats_subcats[:,ii,i],':',color=colors[i],alpha=0.7)
        ax.plot(mean_ir_cats_subcats[:,ii],qrt2_wns02_4sig_cats_subcats[:,ii,i],':',color=colors[i],alpha=0.7)
        ax.fill_between(mean_ir_cats_subcats[:,ii],qrt1_wns02_4sig_cats_subcats[:,ii,i],qrt2_wns02_4sig_cats_subcats[:,ii,i],color=colors[i],alpha=0.3)

    ax.set_ylabel('Percentage of \nexplained variance (%)',fontsize=15)
    
    ax.tick_params(axis = 'both', which = 'major', labelsize = 15)
    plt.grid(True)
    legend = ax.legend(fontsize='xx-large',loc='upper left',frameon=True,fancybox=True)
    ax.set_xlabel(varnames_plot[1],fontsize=15)
    plt.tight_layout()
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/new_data/distrib_WN_'+variables_plots[7].split('_')[-1]+'_v_'+variables_plots[2]+'_subcat_'+str(ii)+'.png')
    plt.close(fig)    


    fig,ax = plt.subplots(figsize=(10,10))
    colors=['darkblue','darkgreen','darkred','goldenrod']

    ax.set_title(' '.join(varnames_plot[10:14][0].split(' ')[3:5]),fontsize=18)
    for i in range(0,len(mean_wns310_4sig_cats_subcats[0,0])):
        ax.plot(mean_ir_cats_subcats[:,ii],mean_wns310_4sig_cats_subcats[:,ii,i],'-^',color=colors[i],label=' '.join(varnames_plot[10:14][i].split(' ')[6::]))
        ax.plot(mean_ir_cats_subcats[:,ii],qrt1_wns310_4sig_cats_subcats[:,ii,i],':',color=colors[i],alpha=0.7)
        ax.plot(mean_ir_cats_subcats[:,ii],qrt2_wns310_4sig_cats_subcats[:,ii,i],':',color=colors[i],alpha=0.7)
        ax.fill_between(mean_ir_cats_subcats[:,ii],qrt1_wns310_4sig_cats_subcats[:,ii,i],qrt2_wns310_4sig_cats_subcats[:,ii,i],color=colors[i],alpha=0.3)

    ax.set_ylabel('Percentage of \nexplained variance (%)',fontsize=15)
    
    ax.tick_params(axis = 'both', which = 'major', labelsize = 15)
    plt.grid(True)
    legend = ax.legend(fontsize='xx-large',loc='upper left',frameon=True,fancybox=True)
    ax.set_xlabel(varnames_plot[1],fontsize=15)
    plt.tight_layout()
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/new_data/distrib_WN_'+variables_plots[11].split('_')[-1]+'_v_'+variables_plots[2]+'_subcat_'+str(ii)+'.png')
    plt.close(fig)    

    fig,ax = plt.subplots(figsize=(10,10))
    colors=['darkblue','darkgreen','darkred','goldenrod']

    ax.set_title(' '.join(varnames_plot[14:18][0].split(' ')[3:5]),fontsize=18)
    for i in range(0,len(mean_wns310_4sig_cats_subcats[0,0])):
        ax.plot(mean_ir_cats_subcats[:,ii],mean_wns10_4sig_cats_subcats[:,ii,i],'-^',color=colors[i],label=' '.join(varnames_plot[14:18][i].split(' ')[6::]))
        ax.plot(mean_ir_cats_subcats[:,ii],qrt1_wns10_4sig_cats_subcats[:,ii,i],':',color=colors[i],alpha=0.7)
        ax.plot(mean_ir_cats_subcats[:,ii],qrt2_wns10_4sig_cats_subcats[:,ii,i],':',color=colors[i],alpha=0.7)
        ax.fill_between(mean_ir_cats_subcats[:,ii],qrt1_wns10_4sig_cats_subcats[:,ii,i],qrt2_wns10_4sig_cats_subcats[:,ii,i],color=colors[i],alpha=0.3)

    ax.set_ylabel('Percentage of \nexplained variance (%)',fontsize=15)
    
    ax.tick_params(axis = 'both', which = 'major', labelsize = 15)
    plt.grid(True)
    legend = ax.legend(fontsize='xx-large',loc='upper left',frameon=True,fancybox=True)
    ax.set_xlabel(varnames_plot[1],fontsize=15)
    plt.tight_layout()
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/new_data/distrib_WN_'+variables_plots[15].split('_')[-1]+'_v_'+variables_plots[2]+'_subcat_'+str(ii)+'.png')
    plt.close(fig)      


mean_comps_cats_subcats = np.array([[np.nanmean((varlist[19]-varlist[20]/varlist[21])[inds],axis=0) for inds in inds_cat_ir_subcats[iii] if len(inds)>0] for iii in range(0,len(inds_cat_ir_subcats))])
median_comps_cats_subcats = np.array([[np.nanmedian((varlist[19]-varlist[20]/varlist[21])[inds],axis=0) for inds in inds_cat_ir_subcats[iii] if len(inds)>0] for iii in range(0,len(inds_cat_ir_subcats))])
qrt1_comps_cats_subcats = np.array([[np.nanquantile((varlist[19]-varlist[20]/varlist[21])[inds],0.25) for inds in inds_cat_ir_subcats[iii] if len(inds)>0] for iii in range(0,len(inds_cat_ir_subcats))])
qrt2_comps_cats_subcats = np.array([[np.nanquantile((varlist[19]-varlist[20]/varlist[21])[inds],0.75) for inds in inds_cat_ir_subcats[iii] if len(inds)>0] for iii in range(0,len(inds_cat_ir_subcats))])

mean_comps_cats = np.array([np.nanmean((varlist[19]-varlist[20]/varlist[21])[inds]) for inds in inds_cat_ir if len(inds)>0])
qrt1_comps_cats = np.array([np.nanquantile((varlist[19]-varlist[20]/varlist[21])[inds],0.25) for inds in inds_cat_ir if len(inds)>0])
qrt2_comps_cats = np.array([np.nanquantile((varlist[19]-varlist[20]/varlist[21])[inds],0.75) for inds in inds_cat_ir if len(inds)>0])

mean_comps_cats_subcats[nb_smp_4sig_cats_subcats<5] = np.nan
median_comps_cats_subcats[nb_smp_4sig_cats_subcats<5] = np.nan
qrt1_comps_cats_subcats[nb_smp_4sig_cats_subcats<5] = np.nan
qrt2_comps_cats_subcats[nb_smp_4sig_cats_subcats<5] = np.nan
colors=['darkblue','darkred','goldenrod']
for i in range(0,len(mean_comps_cats_subcats[0])):
    
    fig,ax = plt.subplots(figsize=(10,10))    
    ax.bar(np.arange(0,len(mean_ir_cats_subcats[:,i])),mean_comps_cats_subcats[:,i],1/2.,yerr=np.c_[np.abs(median_comps_cats_subcats[:,i]-qrt1_comps_cats_subcats[:,i]),
           np.abs(median_comps_cats_subcats[:,i]-qrt2_comps_cats_subcats[:,i])].transpose(),
           color=colors_ir)
    ax.set_xticks(np.arange(0,len(mean_ir_cats_subcats[:,i])))
    ax.set_xticklabels([labels_cats_ir[ii]+', #'+str(nb_smp_4sig_cats_subcats[ii,i]) for ii in range(0,len(labels_cats_ir))])
    ax.tick_params(axis = 'both', which = 'major', labelsize = 15)
    ax.set_ylabel('$dV/dR - V_{MAX}/RMW$',fontsize=15)
    ax.set_xlabel(varnames_plot[2],fontsize=15)
    ax.set_title(names_inds_sec[i],fontsize=20)
    
    plt.grid(True)
    plt.tight_layout()
    
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/new_data/distrib_comprk_v_'+variables_plots[2]+'_subcat_'+str(i)+'.png')
    plt.close(fig)


fig,ax = plt.subplots(figsize=(10,10))
widths = 1./(len(mean_ir_cats_subcats[0])+2)
for i in range(0,len(mean_comps_cats_subcats[0])):
    ax.bar(np.arange(0,len(mean_ir_cats_subcats[:,i]))+float(i)/(len(mean_ir_cats_subcats[0])+0.5)+1./(2*(len(mean_ir_cats_subcats[0])+1)),
           mean_comps_cats_subcats[:,i],widths,yerr=np.c_[np.abs(median_comps_cats_subcats[:,i]-qrt1_comps_cats_subcats[:,i]),
           np.abs(median_comps_cats_subcats[:,i]-qrt2_comps_cats_subcats[:,i])].transpose(),
           color=colors[i],label=names_inds_sec[i]+', #'+str(len(inds_sec[i])))
ax.set_xticks(np.arange(0,len(mean_ir_cats_subcats[:,i])))
ax.set_xticklabels(['                        '+labels_cats_ir[ii] for ii in range(0,len(labels_cats_ir))])
ax.tick_params(axis = 'both', which = 'major', labelsize = 15)
ax.set_ylabel('$dV/dR - V_{MAX}/RMW$',fontsize=15)
ax.set_xlabel(varnames_plot[2],fontsize=15)
legend = ax.legend(fontsize='large',loc='upper left',frameon=True,fancybox=True)

plt.grid(True)
plt.tight_layout()

plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/new_data/distrib_comprk_v_'+variables_plots[2]+'.png')
plt.close(fig)




mean_nc_cats_subcats = np.array([[np.nanmean((varlist[22])[inds],axis=0) for inds in inds_cat_ir_subcats[iii] if len(inds)>0] for iii in range(0,len(inds_cat_ir_subcats))])
median_nc_cats_subcats = np.array([[np.nanmedian((varlist[22])[inds],axis=0) for inds in inds_cat_ir_subcats[iii] if len(inds)>0] for iii in range(0,len(inds_cat_ir_subcats))])
qrt1_nc_cats_subcats = np.array([[np.nanquantile((varlist[22])[inds],0.25) for inds in inds_cat_ir_subcats[iii] if len(inds)>0] for iii in range(0,len(inds_cat_ir_subcats))])
qrt2_nc_cats_subcats = np.array([[np.nanquantile((varlist[22])[inds],0.75) for inds in inds_cat_ir_subcats[iii] if len(inds)>0] for iii in range(0,len(inds_cat_ir_subcats))])

mean_nc_cats = np.array([np.nanmean((varlist[22])[inds]) for inds in inds_cat_ir if len(inds)>0])
qrt1_nc_cats = np.array([np.nanquantile((varlist[22])[inds],0.25) for inds in inds_cat_ir if len(inds)>0])
qrt2_nc_cats = np.array([np.nanquantile((varlist[22])[inds],0.75) for inds in inds_cat_ir if len(inds)>0])

mean_nc_cats_subcats[nb_smp_4sig_cats_subcats<5] = np.nan
median_nc_cats_subcats[nb_smp_4sig_cats_subcats<5] = np.nan
qrt1_nc_cats_subcats[nb_smp_4sig_cats_subcats<5] = np.nan
qrt2_nc_cats_subcats[nb_smp_4sig_cats_subcats<5] = np.nan
colors=['darkblue','darkred','goldenrod']
for i in range(0,len(mean_nc_cats_subcats[0])):
    
    fig,ax = plt.subplots(figsize=(10,10))    
    ax.bar(np.arange(0,len(mean_ir_cats_subcats[:,i])),mean_nc_cats_subcats[:,i],1/2.,yerr=np.c_[np.abs(median_nc_cats_subcats[:,i]-qrt1_nc_cats_subcats[:,i]),
           np.abs(median_nc_cats_subcats[:,i]-qrt2_nc_cats_subcats[:,i])].transpose(),
           color=colors_ir)
    ax.set_xticks(np.arange(0,len(mean_ir_cats_subcats[:,i])))
    ax.set_xticklabels([labels_cats_ir[ii]+', #'+str(nb_smp_4sig_cats_subcats[ii,i]) for ii in range(0,len(labels_cats_ir))])
    ax.tick_params(axis = 'both', which = 'major', labelsize = 15)
    ax.set_ylabel(varnames_plot[22],fontsize=15)
    ax.set_xlabel(varnames_plot[2],fontsize=15)
    ax.set_title(names_inds_sec[i],fontsize=20)
    
    plt.grid(True)
    plt.tight_layout()
    
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/new_data/distrib_'+variables_plots[22]+'_v_'+variables_plots[2]+'_subcat_'+str(i)+'.png')
    plt.close(fig)


fig,ax = plt.subplots(figsize=(10,10))
widths = 1./(len(mean_ir_cats_subcats[0])+2)
for i in range(0,len(mean_nc_cats_subcats[0])):
    ax.bar(np.arange(0,len(mean_ir_cats_subcats[:,i]))+float(i)/(len(mean_ir_cats_subcats[0])+0.5)+1./(2*(len(mean_ir_cats_subcats[0])+1)),
           mean_nc_cats_subcats[:,i],widths,yerr=np.c_[np.abs(median_nc_cats_subcats[:,i]-qrt1_nc_cats_subcats[:,i]),
           np.abs(median_nc_cats_subcats[:,i]-qrt2_nc_cats_subcats[:,i])].transpose(),
           color=colors[i],label=names_inds_sec[i]+', #'+str(len(inds_sec[i])))
ax.set_xticks(np.arange(0,len(mean_ir_cats_subcats[:,i])))
ax.set_xticklabels(['                        '+labels_cats_ir[ii] for ii in range(0,len(labels_cats_ir))])
ax.tick_params(axis = 'both', which = 'major', labelsize = 15)
ax.set_ylabel(varnames_plot[22],fontsize=15)
ax.set_xlabel(varnames_plot[2],fontsize=15)
legend = ax.legend(fontsize='large',loc='upper left',frameon=True,fancybox=True)

plt.grid(True)
plt.tight_layout()

plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/new_data/distrib_'+variables_plots[22]+'_v_'+variables_plots[2]+'.png')
plt.close(fig)


fig,ax = plt.subplots(figsize=(10,10))
colors=['darkblue','darkgreen','darkred','goldenrod']

#ax.set_title(' '.join(varnames_plot[7:11].split(' ')[6::]),fontsize=18)
#ax.plot(varlist[2],varlist[19]-varlist[20]/varlist[21],'+')
ax.plot(mean_ir_cats,mean_comps_cats,'-^',color=colors[0],label='all data')
ax.plot(mean_ir_cats,qrt1_comps_cats,':',color=colors[0],alpha=0.7)
ax.plot(mean_ir_cats,qrt2_comps_cats,':',color=colors[0],alpha=0.7)
ax.fill_between(mean_ir_cats,qrt1_comps_cats,qrt2_comps_cats,color=colors[0],alpha=0.3)

for i in range(0,len(mean_comps_cats_subcats[0])):
    ax.plot(varlist[2][inds_sec[i]],(varlist[19]-varlist[20]/varlist[21])[inds_sec[i]],'+',color=colors[i+1])
    ax.plot(mean_ir_cats_subcats[:,i],mean_comps_cats_subcats[:,i],'-^',color=colors[i+1],label=names_inds_sec[i])
    ax.plot(mean_ir_cats_subcats[:,i],qrt1_comps_cats_subcats[:,i],':',color=colors[i+1],alpha=0.7)
    ax.plot(mean_ir_cats_subcats[:,i],qrt2_comps_cats_subcats[:,i],':',color=colors[i+1],alpha=0.7)
    ax.fill_between(mean_ir_cats_subcats[:,i],qrt1_comps_cats_subcats[:,i],qrt2_comps_cats_subcats[:,i],color=colors[i+1],alpha=0.3)
    

ax.set_ylabel('$dV/dR - V_{MAX}/RMW$',fontsize=15)
ax.set_xlabel(varnames_plot[2],fontsize=15)
ax.tick_params(axis = 'both', which = 'major', labelsize = 15)

plt.grid(True)
legend = ax.legend(fontsize='large',loc='upper left',frameon=True,fancybox=True)
plt.tight_layout()

plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/new_data/distrib_comprk_v_'+variables_plots[2]+'_scatter.png')
plt.close(fig)

fig,ax = plt.subplots(figsize=(10,10))
colors=['darkblue','darkgreen','darkred','goldenrod']

#ax.set_title(' '.join(varnames_plot[7:11].split(' ')[6::]),fontsize=18)
#ax.plot(varlist[2],varlist[19]-varlist[20]/varlist[21],'+')
ax.plot(mean_ir_cats,mean_nc_cats,'-^',color=colors[0],label='all data')
ax.plot(mean_ir_cats,qrt1_nc_cats,':',color=colors[0],alpha=0.7)
ax.plot(mean_ir_cats,qrt2_nc_cats,':',color=colors[0],alpha=0.7)
ax.fill_between(mean_ir_cats,qrt1_nc_cats,qrt2_nc_cats,color=colors[0],alpha=0.3)

for i in range(0,len(mean_nc_cats_subcats[0])):
    ax.plot(varlist[2][inds_sec[i]],varlist[22][inds_sec[i]],'+',color=colors[i+1])
    ax.plot(mean_ir_cats_subcats[:,i],mean_nc_cats_subcats[:,i],'-^',color=colors[i+1],label=names_inds_sec[i])
    ax.plot(mean_ir_cats_subcats[:,i],qrt1_nc_cats_subcats[:,i],':',color=colors[i+1],alpha=0.7)
    ax.plot(mean_ir_cats_subcats[:,i],qrt2_nc_cats_subcats[:,i],':',color=colors[i+1],alpha=0.7)
    ax.fill_between(mean_ir_cats_subcats[:,i],qrt1_nc_cats_subcats[:,i],qrt2_nc_cats_subcats[:,i],color=colors[i+1],alpha=0.3)
    

ax.set_ylabel(varnames_plot[22],fontsize=15)
ax.set_xlabel(varnames_plot[2],fontsize=15)
ax.tick_params(axis = 'both', which = 'major', labelsize = 15)

plt.grid(True)
legend = ax.legend(fontsize='large',loc='upper left',frameon=True,fancybox=True)
plt.tight_layout()

plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/new_data/distrib_'+variables_plots[22]+'_v_'+variables_plots[2]+'_scatter.png')
plt.close(fig)


#%%


variables_plots = np.array(['MAXWIND','RMW_AZIM_AVG','EYEWALL_GRAD','MAXWIND_AZIM_AVG','RMW_AZIM_AVG','NC_GRAD','VAR_YSLP','VAR_SHP','VAR_MW','VAR_RMW',
                            'VAR_EXP_YSLP_LOW','VAR_EXP_SHP_LOW','VAR_EXP_MW_LOW','VAR_EXP_RMW_LOW','VAR_EXP_YSLP_MID','VAR_EXP_SHP_MID','VAR_EXP_MW_MID','VAR_EXP_RMW_MID',
                            'VAR_EXP_YSLP_HIGH','VAR_EXP_SHP_HIGH','VAR_EXP_MW_HIGH','VAR_EXP_RMW_HIGH'])


varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in variables_plots]
varnames_plot = [np.array(data.VAR_LONG_NAME[data.VAR_NAME == i])[0] for i in variables_plots]
varlist = np.array(varlist)
rad_scaled = radius_scaled.copy()
radial_prof_scaled = radial_profiles_scaled.copy()
radial_prof_scaled_radius_wind = radial_profiles_scaled_radius_wind.copy()
radius_vect_km_scaled = radius_vectors_km_scaled.copy()


vars_normalize = ['VAR_YSLP','VAR_SHP','VAR_RMW','VAR_MW']
# Standardize data
for ii in np.array([np.where(variables_plots==iii)[0][0] for iii in vars_normalize]):
    varlist[ii] = varlist[ii]/np.max(varlist[ii])


" Plots for average values of Inner-core radial gradient "

if deal_outl == 1:
    varlist = np.delete(varlist,exclude_IDs,1)
    radial_prof_scaled = np.delete(radial_prof_scaled,exclude_IDs,0)
    radial_prof_scaled_radius_wind = np.delete(radial_prof_scaled_radius_wind,exclude_IDs,0)
    radius_vect_km_scaled = np.delete(radius_vect_km_scaled,exclude_IDs,0)

if (variables_plots[0] == 'MAXWIND')|(variables_plots[0] == 'MAXWIND_AZIM_AVG'):
    " intensity categories "
    cats = np.array([0,17,32,42,49,58,70])
    labels_cats = np.array(['TD','TS','Cat. 1','Cat. 2','Cat. 3','Cat. 4', 'Cat. 5'])
    colors = np.array(['deepskyblue','aqua','lightblue','gold','darkorange','orangered','firebrick'])
    cat_name = 'intensity'
    legend = 'Category \n(Saffir-Simpson)'
elif variables_plots[0] == 'RMW':
    " RMW categories "
    cats = np.array([0,20,30,40])
    labels_cats = np.array(['0-20km','20-30km','30-40km','>40km'])
    cmap = mpl.cm.get_cmap('Paired')
    colors = np.array([cmap(float(ii)/len(cats)) for ii in range(0,len(cats))])
    cat_name = 'rmw'
    legend = 'RMW categories'
elif variables_plots[0] == 'INT_RATE':
    " Intensification Rate Categories "
    cats = np.array([np.nanmin(varlist[0]),-10.,-1.,1.,10.])
    labels_cats = np.array(['<-10','-10 to -1','-1 to 1','1 to 10','>10'])
    cmap = mpl.cm.get_cmap('RdYlBu')
    colors = np.array([cmap((float(ii)/(len(labels_cats)))/(float(len(labels_cats)-1)/len(labels_cats))) for ii in range(0,(len(labels_cats)))])
    cat_name = 'int_rate'
    legend = 'Intensification Rate \n(m/s/day)'
elif variables_plots[0] == 'INT_RATE_D6H':
    " Intensification Rate Categories "
    cats = np.array([np.nanmin(varlist[0]),-10.,-5.,-1.,1.,5.,10.])
    labels_cats = np.array(['<-10','-10 to -5','-5 to -1','-1 to 1','1 to 5','5 to 10','>10'])
    cmap = mpl.cm.get_cmap('RdYlBu')
    colors = np.array([cmap((float(ii)/(len(labels_cats)))/(float(len(labels_cats)-1)/len(labels_cats))) for ii in range(0,(len(labels_cats)))])
    cat_name = 'INT_RATE_D6H'
    legend = 'Smoothed Intensification Rate \n(m/s/day)'
elif variables_plots[0] == 'ABS_INT_RATE':
    " Absolute Intensification Rate Categories "
    cats = np.array([np.nanmin(varlist[0]),1.,10.])
    labels_cats = np.array(['<1','1 to 10','>10'])
    cmap = mpl.cm.get_cmap('bone_r')
    colors = np.array([cmap((float(ii)/(len(labels_cats)))/(float(len(labels_cats)-1)/len(labels_cats))) for ii in range(0,(len(labels_cats)))])
    cat_name = 'abs_int_rate'
    legend = 'Absolute Intensification Rate \n(m/s/day)'
elif variables_plots[0] == 'ABS_LAT':
    " Absolute Latitude Categories "
    cats = np.array([np.nanmin(varlist[0]),15.,20.,25.])
    labels_cats = np.array(['<15','15 to 20','20 to 25','>25'])
    cmap = mpl.cm.get_cmap('RdPu')
    colors = np.array([cmap((float(ii)/(len(labels_cats)))/(float(len(labels_cats)-1)/len(labels_cats))) for ii in range(0,(len(labels_cats)))])
    cat_name = 'abs_latitude'
    legend = 'Absolute Latitude \n(m/s/day)'

if variables_plots[1] == 'MAXWIND':
    " intensity categories "
    cats_sec = 50.
    labels_cats_sec = np.array(['$< Cat.3$','$\geqslant Cat.3$'])
    cat_name_sec = 'intensity'
    legend_sec = 'Category \n(Saffir-Simpson)'
elif (variables_plots[1] == 'RMW')|(variables_plots[1] == 'RMW_AZIM_AVG'):
    " RMW categories "
    cats_sec = 40.
    labels_cats_sec = np.array(['$<40km$','$\geqslant40km$'])
    cat_name_sec = 'rmw'
    legend_sec = 'RMW'
elif variables_plots[1] == 'ABS_LAT':
    " Absolute latitude categories "
    cats_sec = 20.
    labels_cats_sec = np.array(['< 20', '> 20'])
    cat_name_sec = 'abs_latitude'
    legend_sec = 'Absolute latitude (deg)'

inds_cat = []
labs_cat = []
for i in range(0,len(cats)):
    if i < len(cats)-1:
        if len(np.where((varlist[0] > cats[i]) & (varlist[0] <= cats[i+1]))[0])>0:
            inds_cat.append(np.where((varlist[0] > cats[i]) & (varlist[0] <= cats[i+1]))[0])
            labs_cat.append(labels_cats[i])
    else:
        if len(np.where(varlist[0] > cats[i])[0])>0:
            inds_cat.append(np.where(varlist[0] > cats[i])[0])
            labs_cat.append(labels_cats[i])

inds_sec = [np.where(varlist[1]<cats_sec)[0],np.where(varlist[1]>=cats_sec)[0]]
inds_sec = []
names_inds_sec = [variables_plots[1]+labels_cats_sec[0],variables_plots[1]+labels_cats_sec[1]]
#        names_inds_sec.extend([variables_plots[0]+' '+labs_cat[i]+', '+variables_plots[1]+labels_cats_sec[0],variables_plots[0]+' '+labs_cat[i]+', '+variables_plots[1]+labels_cats_sec[1]])
for i in range(0,len(inds_cat)):
    names_inds_sec.append([variables_plots[0]+' '+labs_cat[i]+', '+variables_plots[1]+labels_cats_sec[0],variables_plots[0]+' '+labs_cat[i]+', '+variables_plots[1]+labels_cats_sec[1]])
    inds_sec.append([np.where((varlist[1] < cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0],
                     np.where((varlist[1] >= cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0]])
inds_sec = np.array(inds_sec)

nb_smp_cats = np.array([len(inds) for inds in inds_cat])

mean_ywll_grd_cats = np.array([np.nanmean(varlist[2][inds],axis=0) for inds in inds_cat])
mean_maxwnds_cats = np.array([np.nanmean(varlist[0][inds],axis=0) for inds in inds_cat])
mean_rmws_cats = np.array([np.nanmean(varlist[4][inds],axis=0) for inds in inds_cat])

mean_comps_cats = np.array([np.nanmean((varlist[2]-varlist[3]/varlist[4])[inds],axis=0) for inds in inds_cat])
qrt1_comps_cats = np.array([np.nanquantile((varlist[2]-varlist[3]/varlist[4])[inds],0.25,axis=0) for inds in inds_cat])
qrt2_comps_cats = np.array([np.nanquantile((varlist[2]-varlist[3]/varlist[4])[inds],0.75,axis=0) for inds in inds_cat])

mean_ncgrd_cats = np.array([np.nanmean(varlist[5][inds],axis=0) for inds in inds_cat])
qrt1_ncgrd_cats = np.array([np.nanquantile(varlist[5][inds],0.25,axis=0) for inds in inds_cat])
qrt2_ncgrd_cats = np.array([np.nanquantile(varlist[5][inds],0.75,axis=0) for inds in inds_cat])

nb_smp_cats_subcats = np.array([[len(inds) for inds in inds_sec[:,i]] for i in range(0,len(inds_sec[0]))])

mean_ywll_grd_cats_subcats = np.array([[np.nanmean(varlist[2][inds],axis=0) for inds in inds_sec[:,i]] for i in range(0,len(inds_sec[0]))])
mean_maxwnds_cats_subcats = np.array([[np.nanmean(varlist[0][inds],axis=0) for inds in inds_sec[:,i]] for i in range(0,len(inds_sec[0]))])
mean_rmws_cats_subcats = np.array([[np.nanmean(varlist[4][inds],axis=0) for inds in inds_sec[:,i]] for i in range(0,len(inds_sec[0]))])

mean_comps_cats_subcats = np.array([[np.nanmean((varlist[2]-varlist[3]/varlist[4])[inds],axis=0) for inds in inds_sec[:,i]] for i in range(0,len(inds_sec[0]))])
qrt1_comps_cats_subcats = np.array([[np.nanquantile((varlist[2]-varlist[3]/varlist[4])[inds],0.25,axis=0) for inds in inds_sec[:,i]] for i in range(0,len(inds_sec[0]))])
qrt2_comps_cats_subcats = np.array([[np.nanquantile((varlist[2]-varlist[3]/varlist[4])[inds],0.75,axis=0) for inds in inds_sec[:,i]] for i in range(0,len(inds_sec[0]))])

mean_ncgrd_cats_subcats = np.array([[np.nanmean(varlist[5][inds],axis=0) for inds in inds_sec[:,i]] for i in range(0,len(inds_sec[0]))])
qrt1_ncgrd_cats_subcats = np.array([[np.nanquantile(varlist[5][inds],0.25,axis=0) for inds in inds_sec[:,i]] for i in range(0,len(inds_sec[0]))])
qrt2_ncgrd_cats_subcats = np.array([[np.nanquantile(varlist[5][inds],0.75,axis=0) for inds in inds_sec[:,i]] for i in range(0,len(inds_sec[0]))])



fig,ax = plt.subplots(figsize=(10,10))

colors = ['orangered','purple']

for i in range(0,len(mean_comps_cats_subcats)):
    
    
    mean_comps_cats_subcats[i][nb_smp_cats_subcats[i]<5]*=np.nan
    qrt1_comps_cats_subcats[i][nb_smp_cats_subcats[i]<5]*=np.nan
    qrt2_comps_cats_subcats[i][nb_smp_cats_subcats[i]<5]*=np.nan
    plt.plot(varlist[0][np.concatenate(inds_sec[:,i])],(varlist[2]-varlist[3]/varlist[4])[np.concatenate(inds_sec[:,i])],'+',c=colors[i],label=legend_sec+labels_cats_sec[i])
    plt.plot(mean_maxwnds_cats_subcats[i],mean_comps_cats_subcats[i],'-o',c=colors[i],label = 'binned mean values, '+legend_sec+labels_cats_sec[i])
    plt.fill_between(mean_maxwnds_cats_subcats[i], qrt1_comps_cats_subcats[i], qrt2_comps_cats_subcats[i],color=colors[i],alpha=0.3)

plt.xlabel(varnames_plot[0],fontsize=20)
plt.ylabel('$dV/dR - V_{MAX}/RMW$',fontsize=20)
plt.grid(True)
legend = ax.legend(fontsize='xx-large',loc='upper left',frameon=True,fancybox=True)

ax2 = ax.twiny()
# Decide the ticklabel position in the new x-axis,
# then convert them to the position in the old x-axis
newlabel = ['          TD','                    TS','             1','          2', '           3', '               4', '               5'] # labels of the xticklabels: the position in the new x-axis
newpos   = [0,17,32,42,49,58,70]   # position of the xticklabels in the old x-axis
ax2.set_xticks(newpos)
ax2.set_xticklabels(newlabel)

for label in ax2.xaxis.get_ticklabels():
    label.set_horizontalalignment('right')

ax2.xaxis.set_ticks_position('bottom') # set the position of the second x-axis to bottom
ax2.xaxis.set_label_position('bottom') # set the position of the second x-axis to bottom
ax2.spines['bottom'].set_position(('outward', 70))
ax2.set_xlabel('Category (Saffir-Simpson scale)',fontsize=20,color='crimson')
ax2.tick_params(axis = 'both', which = 'major', labelsize = 20, color='crimson', labelcolor='crimson')
ax2.set_xlim(ax.get_xlim())
plt.grid(True,color='crimson')
plt.tight_layout()
plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/new_data/distrib_'+variables_plots[2]+'_v_'+variables_plots[0]+'_2groups.png')
plt.close(fig)



fig,ax = plt.subplots(figsize=(10,10))

for i in range(0,len(mean_comps_cats_subcats)):
    
    
    mean_ncgrd_cats_subcats[i][nb_smp_cats_subcats[i]<5]*=np.nan
    qrt1_ncgrd_cats_subcats[i][nb_smp_cats_subcats[i]<5]*=np.nan
    qrt2_ncgrd_cats_subcats[i][nb_smp_cats_subcats[i]<5]*=np.nan
    plt.plot(varlist[0][np.concatenate(inds_sec[:,i])],(varlist[5])[np.concatenate(inds_sec[:,i])],'+',c=colors[i],label=legend_sec+labels_cats_sec[i])
    plt.plot(mean_maxwnds_cats_subcats[i],mean_ncgrd_cats_subcats[i],'-o',c=colors[i],label = 'binned mean values, '+legend_sec+labels_cats_sec[i])
    plt.fill_between(mean_maxwnds_cats_subcats[i], qrt1_ncgrd_cats_subcats[i], qrt2_ncgrd_cats_subcats[i],color=colors[i],alpha=0.3)

plt.xlabel(varnames_plot[0],fontsize=20)
plt.ylabel('$(dV/dR)_{NC}$',fontsize=20)
plt.grid(True)
legend = ax.legend(fontsize='xx-large',loc='upper left',frameon=True,fancybox=True)

ax2 = ax.twiny()
# Decide the ticklabel position in the new x-axis,
# then convert them to the position in the old x-axis
newlabel = ['          TD','                    TS','             1','          2', '           3', '               4', '               5'] # labels of the xticklabels: the position in the new x-axis
newpos   = [0,17,32,42,49,58,70]   # position of the xticklabels in the old x-axis
ax2.set_xticks(newpos)
ax2.set_xticklabels(newlabel)

for label in ax2.xaxis.get_ticklabels():
    label.set_horizontalalignment('right')

ax2.xaxis.set_ticks_position('bottom') # set the position of the second x-axis to bottom
ax2.xaxis.set_label_position('bottom') # set the position of the second x-axis to bottom
ax2.spines['bottom'].set_position(('outward', 70))
ax2.set_xlabel('Category (Saffir-Simpson scale)',fontsize=20,color='crimson')
ax2.tick_params(axis = 'both', which = 'major', labelsize = 20, color='crimson', labelcolor='crimson')
ax2.set_xlim(ax.get_xlim())
plt.grid(True,color='crimson')
plt.tight_layout()
plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/new_data/distrib_'+variables_plots[5]+'_v_'+variables_plots[0]+'_2groups.png')
plt.close(fig)

mean_ywll_grd_cats = [np.nanmean(varlist[2][inds],axis=0) for inds in inds_cat if len(inds)>0]
mean_maxwnds_cats = [np.nanmean(varlist[0][inds],axis=0) for inds in inds_cat if len(inds)>0]
mean_rmws_cats = [np.nanmean(varlist[4][inds],axis=0) for inds in inds_cat if len(inds)>0]

mean_comps_cats = [np.nanmean((varlist[2]-varlist[3]/varlist[4])[inds],axis=0) for inds in inds_cat if len(inds)>0]
qrt1_comps_cats = [np.nanquantile((varlist[2]-varlist[3]/varlist[4])[inds],0.25,axis=0) for inds in inds_cat if len(inds)>0]
qrt2_comps_cats = [np.nanquantile((varlist[2]-varlist[3]/varlist[4])[inds],0.75,axis=0) for inds in inds_cat if len(inds)>0]

mean_ncgrd_cats = [np.nanmean(varlist[5][inds],axis=0) for inds in inds_cat if len(inds)>0]
qrt1_ncgrd_cats = [np.nanquantile(varlist[5][inds],0.25,axis=0) for inds in inds_cat if len(inds)>0]
qrt2_ncgrd_cats = [np.nanquantile(varlist[5][inds],0.75,axis=0) for inds in inds_cat if len(inds)>0]


fig,ax = plt.subplots(figsize=(10,10))

plt.plot(varlist[0],(varlist[2]-varlist[3]/varlist[4]),'+',c='gray',label='samples')
plt.plot(mean_maxwnds_cats,mean_comps_cats,'-o',c='k',label='average values by category')
plt.fill_between(mean_maxwnds_cats, qrt1_comps_cats, qrt2_comps_cats,color='gray',alpha=0.3,label='quartiles by category')
plt.xlabel(varnames_plot[0],fontsize=20)
plt.ylabel('$dV/dR - V_{MAX}/RMW$',fontsize=20)
plt.grid(True)
legend = ax.legend(fontsize='xx-large',loc='upper left',frameon=True,fancybox=True)

ax2 = ax.twiny()
# Decide the ticklabel position in the new x-axis,
# then convert them to the position in the old x-axis
newlabel = ['          TD','                    TS','             1','          2', '           3', '               4', '               5'] # labels of the xticklabels: the position in the new x-axis
newpos   = [0,17,32,42,49,58,70]   # position of the xticklabels in the old x-axis
ax2.set_xticks(newpos)
ax2.set_xticklabels(newlabel)

for label in ax2.xaxis.get_ticklabels():
    label.set_horizontalalignment('right')

ax2.xaxis.set_ticks_position('bottom') # set the position of the second x-axis to bottom
ax2.xaxis.set_label_position('bottom') # set the position of the second x-axis to bottom
ax2.spines['bottom'].set_position(('outward', 70))
ax2.set_xlabel('Category (Saffir-Simpson scale)',fontsize=20,color='crimson')
ax2.tick_params(axis = 'both', which = 'major', labelsize = 20, color='crimson', labelcolor='crimson')
ax2.set_xlim(ax.get_xlim())
plt.grid(True,color='crimson')
plt.tight_layout()
plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/new_data/distrib_'+variables_plots[2]+'_v_'+variables_plots[0]+'.png')
plt.close(fig)



fig,ax = plt.subplots(figsize=(10,10))

plt.plot(varlist[0],varlist[5],'+',c='gray',label='samples')
plt.plot(mean_maxwnds_cats,mean_ncgrd_cats,'-o',c='k',label='average values by category')
plt.fill_between(mean_maxwnds_cats, qrt1_ncgrd_cats, qrt2_ncgrd_cats,color='gray',alpha=0.3,label='quartiles by category')
plt.xlabel(varnames_plot[0],fontsize=20)
plt.ylabel('$(dV/dR)_{NC}$',fontsize=20)
plt.grid(True)
legend = ax.legend(fontsize='xx-large',loc='upper left',frameon=True,fancybox=True)

ax2 = ax.twiny()
# Decide the ticklabel position in the new x-axis,
# then convert them to the position in the old x-axis
newlabel = ['          TD','                    TS','             1','          2', '           3', '               4', '               5'] # labels of the xticklabels: the position in the new x-axis
newpos   = [0,17,32,42,49,58,70]   # position of the xticklabels in the old x-axis
ax2.set_xticks(newpos)
ax2.set_xticklabels(newlabel)

for label in ax2.xaxis.get_ticklabels():
    label.set_horizontalalignment('right')

ax2.xaxis.set_ticks_position('bottom') # set the position of the second x-axis to bottom
ax2.xaxis.set_label_position('bottom') # set the position of the second x-axis to bottom
ax2.spines['bottom'].set_position(('outward', 70))
ax2.set_xlabel('Category (Saffir-Simpson scale)',fontsize=20,color='crimson')
ax2.tick_params(axis = 'both', which = 'major', labelsize = 20, color='crimson', labelcolor='crimson')
ax2.set_xlim(ax.get_xlim())
plt.grid(True,color='crimson')
plt.tight_layout()

plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/new_data/distrib_'+variables_plots[5]+'_v_'+variables_plots[0]+'.png')
plt.close(fig)


mean_variances_4sig_cats = np.array([np.nanmean(varlist[6:10][:,inds],axis=1) for inds in inds_cat if len(inds)>0])
qrt1_variances_4sig_cats = np.array([np.nanquantile(varlist[6:10][:,inds],0.25,axis=1) for inds in inds_cat if len(inds)>0])
qrt2_variances_4sig_cats = np.array([np.nanquantile(varlist[6:10][:,inds],0.75,axis=1) for inds in inds_cat if len(inds)>0])

mean_variances_4sig_cats_subcats = np.array([[np.nanmean(varlist[6:10][:,inds],axis=1) for inds in inds_sec[:,i]] for i in range(0,len(inds_sec[0]))])
qrt1_variances_4sig_cats_subcats = np.array([[np.nanquantile(varlist[6:10][:,inds],0.25,axis=1) for inds in inds_sec[:,i]] for i in range(0,len(inds_sec[0]))])
qrt2_variances_4sig_cats_subcats = np.array([[np.nanquantile(varlist[6:10][:,inds],0.75,axis=1) for inds in inds_sec[:,i]] for i in range(0,len(inds_sec[0]))])#mean_maxwnds_cats = [np.nanmean(varlist[0][inds],axis=0) for inds in inds_cat if len(inds)>0]
#mean_rmws_cats = [np.nanmean(varlist[4][inds],axis=0) for inds in inds_cat if len(inds)>0]




fig,ax = plt.subplots(figsize=(10,10))
colors=['darkcyan','goldenrod']
gs = mpl.gridspec.GridSpec(nrows=2, ncols=len(mean_variances_4sig_cats[0])/2)
plt.axis('off')
for i in range(0,len(mean_variances_4sig_cats_subcats[0,0])):
    ax = fig.add_subplot(gs[i])
    ax.set_title(' '.join(varnames_plot[10:14][i].split(' ')[6::]),fontsize=18)
    for ii in range(0,len(mean_variances_4sig_cats_subcats)):
        mean_variances_4sig_cats_subcats[ii,:,i][nb_smp_cats_subcats[ii]<5]*=np.nan
        qrt1_variances_4sig_cats_subcats[ii,:,i][nb_smp_cats_subcats[ii]<5]*=np.nan
        qrt2_variances_4sig_cats_subcats[ii,:,i][nb_smp_cats_subcats[ii]<5]*=np.nan
        ax.plot(varlist[0][np.concatenate(inds_sec[:,ii])],varlist[6:10][i][np.concatenate(inds_sec[:,ii])],'+',color=colors[ii],label=legend_sec+labels_cats_sec[ii])
        ax.plot(mean_maxwnds_cats_subcats[ii],mean_variances_4sig_cats_subcats[ii,:,i],'-^',color=colors[ii],label='binned mean values, '+legend_sec+labels_cats_sec[ii])
        ax.plot(mean_maxwnds_cats_subcats[ii],qrt1_variances_4sig_cats_subcats[ii,:,i],'--',color=colors[ii],alpha=0.7)
        ax.plot(mean_maxwnds_cats_subcats[ii],qrt2_variances_4sig_cats_subcats[ii,:,i],'--',color=colors[ii],alpha=0.7)
        ax.fill_between(mean_maxwnds_cats_subcats[ii],qrt1_variances_4sig_cats_subcats[ii,:,i],qrt2_variances_4sig_cats_subcats[ii,:,i],color=colors[ii],alpha=0.3)

    if (i==0) | (i==2):
        ax.set_ylabel('Normalized explained variance (%)',fontsize=15)

    ax.tick_params(axis = 'both', which = 'major', labelsize = 12)
    ax2 = ax.twiny()
    # Decide the ticklabel position in the new x-axis,
    # then convert them to the position in the old x-axis
    newlabel = ['        TD','                 TS','              1','         2', '          3', '             4', '            5'] # labels of the xticklabels: the position in the new x-axis
    newpos   = [0,17,32,42,49,58,70]   # position of the xticklabels in the old x-axis
    ax2.set_xticks(newpos)
    ax2.set_xticklabels(newlabel)
    
    for label in ax2.xaxis.get_ticklabels():
        label.set_horizontalalignment('right')
    
    ax2.xaxis.set_ticks_position('bottom') # set the position of the second x-axis to bottom
    ax2.xaxis.set_label_position('bottom') # set the position of the second x-axis to bottom
    ax2.spines['bottom'].set_position(('outward', 30))
    ax2.set_xlabel('Category (Saffir-Simpson scale)',fontsize=14,color='crimson')
    ax2.tick_params(axis = 'both', which = 'major', labelsize = 14, color='crimson', labelcolor='crimson')
    ax2.set_xlim(ax.get_xlim())
    plt.grid(True,color='crimson')
    legend = ax.legend(fontsize='large',loc='upper right',frameon=True,fancybox=True)
    plt.xlabel(varnames_plot[0],fontsize=15)

plt.tight_layout()

plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/new_data/distrib_variances_v_'+variables_plots[0]+'.png')
plt.close(fig)


fig,ax = plt.subplots(figsize=(15,15))
colors=['darkcyan','goldenrod']
gs = mpl.gridspec.GridSpec(nrows=2, ncols=len(mean_variances_4sig_cats[0])/2)
plt.axis('off')
for i in range(0,len(mean_variances_4sig_cats_subcats[0,0])):
    ax = fig.add_subplot(gs[i])
    ax.set_title(' '.join(varnames_plot[10:14][i].split(' ')[6::]),fontsize=18)
    for ii in range(0,len(mean_variances_4sig_cats_subcats)):
        mean_variances_4sig_cats_subcats[ii,:,i][nb_smp_cats_subcats[ii]<5]*=np.nan
        qrt1_variances_4sig_cats_subcats[ii,:,i][nb_smp_cats_subcats[ii]<5]*=np.nan
        qrt2_variances_4sig_cats_subcats[ii,:,i][nb_smp_cats_subcats[ii]<5]*=np.nan
        ax.plot(varlist[0][np.concatenate(inds_sec[:,ii])],varlist[6:10][i][np.concatenate(inds_sec[:,ii])],'+',color=colors[ii],label=legend_sec+labels_cats_sec[ii])
        ax.plot(mean_maxwnds_cats_subcats[ii],mean_variances_4sig_cats_subcats[ii,:,i],'-^',color=colors[ii],label='binned mean values, '+legend_sec+labels_cats_sec[ii])
        ax.plot(mean_maxwnds_cats_subcats[ii],qrt1_variances_4sig_cats_subcats[ii,:,i],'--',color=colors[ii],alpha=0.7)
        ax.plot(mean_maxwnds_cats_subcats[ii],qrt2_variances_4sig_cats_subcats[ii,:,i],'--',color=colors[ii],alpha=0.7)
        ax.fill_between(mean_maxwnds_cats_subcats[ii],qrt1_variances_4sig_cats_subcats[ii,:,i],qrt2_variances_4sig_cats_subcats[ii,:,i],color=colors[ii],alpha=0.3)

    if (i==0) | (i==2):
        ax.set_ylabel('Normalized explained variance (%)',fontsize=15)

    ax.set_yscale('log')
    ax.tick_params(axis = 'both', which = 'major', labelsize = 12)
    ax2 = ax.twiny()
    # Decide the ticklabel position in the new x-axis,
    # then convert them to the position in the old x-axis
    newlabel = ['        TD','                 TS','              1','         2', '          3', '             4', '            5'] # labels of the xticklabels: the position in the new x-axis
    newpos   = [0,17,32,42,49,58,70]   # position of the xticklabels in the old x-axis
    ax2.set_xticks(newpos)
    ax2.set_xticklabels(newlabel)
    
    for label in ax2.xaxis.get_ticklabels():
        label.set_horizontalalignment('right')
    
    ax2.xaxis.set_ticks_position('bottom') # set the position of the second x-axis to bottom
    ax2.xaxis.set_label_position('bottom') # set the position of the second x-axis to bottom
    ax2.spines['bottom'].set_position(('outward', 30))
    ax2.set_xlabel('Category (Saffir-Simpson scale)',fontsize=14,color='crimson')
    ax2.tick_params(axis = 'both', which = 'major', labelsize = 14, color='crimson', labelcolor='crimson')
    ax2.set_xlim(ax.get_xlim())
    plt.grid(True,color='crimson')
    legend = ax.legend(fontsize='x-large',loc='lower left',frameon=True,fancybox=True)
    plt.xlabel(varnames_plot[0],fontsize=15)

plt.tight_layout()

plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/new_data/distrib_logvar_v_'+variables_plots[0]+'.png')
plt.close(fig)

mean_wns02_4sig_cats = np.array([np.nanmean(varlist[10:14][:,inds],axis=1) for inds in inds_cat if len(inds)>0])
qrt1_wns02_4sig_cats = np.array([np.nanquantile(varlist[10:14][:,inds],0.25,axis=1) for inds in inds_cat if len(inds)>0])
qrt2_wns02_4sig_cats = np.array([np.nanquantile(varlist[10:14][:,inds],0.75,axis=1) for inds in inds_cat if len(inds)>0])
#mean_maxwnds_cats = [np.nanmean(varlist[0][inds],axis=0) for inds in inds_cat if len(inds)>0]
#mean_rmws_cats = [np.nanmean(varlist[4][inds],axis=0) for inds in inds_cat if len(inds)>0]


fig,ax = plt.subplots(figsize=(10,10))
colors=['darkblue','darkgreen','firebrick','darkgoldenrod']
for i in range(0,len(mean_wns02_4sig_cats[0])):
    plt.plot(mean_maxwnds_cats,mean_wns02_4sig_cats[:,i],'-^',color=colors[i],label=' '.join(varnames_plot[10:14][i].split(' ')[6::]))
    plt.plot(mean_maxwnds_cats,qrt1_wns02_4sig_cats[:,i],':',color=colors[i],alpha=0.7)
    plt.plot(mean_maxwnds_cats,qrt2_wns02_4sig_cats[:,i],':',color=colors[i],alpha=0.7)
    plt.fill_between(mean_maxwnds_cats,qrt1_wns02_4sig_cats[:,i],qrt2_wns02_4sig_cats[:,i],color=colors[i],alpha=0.3)
plt.xlabel(varnames_plot[0],fontsize=20)
plt.ylabel('Average Normalized Signal Variance',fontsize=20)
#plt.grid(True)

ax2 = ax.twiny()
# Decide the ticklabel position in the new x-axis,
# then convert them to the position in the old x-axis
newlabel = ['              TD','                       TS','                    1','              2', '                3', '                   4', '                  5'] # labels of the xticklabels: the position in the new x-axis
newpos   = [0,17,32,42,49,58,70]   # position of the xticklabels in the old x-axis
ax2.set_xticks(newpos)
ax2.set_xticklabels(newlabel)

for label in ax2.xaxis.get_ticklabels():
    label.set_horizontalalignment('right')

ax2.xaxis.set_ticks_position('bottom') # set the position of the second x-axis to bottom
ax2.xaxis.set_label_position('bottom') # set the position of the second x-axis to bottom
ax2.spines['bottom'].set_position(('outward', 70))
ax2.set_xlabel('Category (Saffir-Simpson scale)',fontsize=20,color='crimson')
ax2.tick_params(axis = 'both', which = 'major', labelsize = 20, color='crimson', labelcolor='crimson')
ax2.set_xlim(ax.get_xlim())
plt.grid(True,color='crimson')
legend = ax.legend(fontsize='xx-large',loc='upper right',frameon=True,fancybox=True)
plt.tight_layout()

plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/new_data/distrib_wns_02_v_'+variables_plots[0]+'.png')
plt.close(fig)


mean_wns310_4sig_cats = np.array([np.nanmean(varlist[14:18][:,inds],axis=1) for inds in inds_cat if len(inds)>0])
qrt1_wns310_4sig_cats = np.array([np.nanquantile(varlist[14:18][:,inds],0.25,axis=1) for inds in inds_cat if len(inds)>0])
qrt2_wns310_4sig_cats = np.array([np.nanquantile(varlist[14:18][:,inds],0.75,axis=1) for inds in inds_cat if len(inds)>0])
#mean_maxwnds_cats = [np.nanmean(varlist[0][inds],axis=0) for inds in inds_cat if len(inds)>0]
#mean_rmws_cats = [np.nanmean(varlist[4][inds],axis=0) for inds in inds_cat if len(inds)>0]


fig,ax = plt.subplots(figsize=(10,10))
colors=['darkblue','darkgreen','firebrick','darkgoldenrod']
for i in range(0,len(mean_wns310_4sig_cats[0])):
    plt.plot(mean_maxwnds_cats,mean_wns310_4sig_cats[:,i],'-^',color=colors[i],label=' '.join(varnames_plot[14:18][i].split(' ')[6::]))
    plt.plot(mean_maxwnds_cats,qrt1_wns310_4sig_cats[:,i],':',color=colors[i],alpha=0.7)
    plt.plot(mean_maxwnds_cats,qrt2_wns310_4sig_cats[:,i],':',color=colors[i],alpha=0.7)
    plt.fill_between(mean_maxwnds_cats,qrt1_wns310_4sig_cats[:,i],qrt2_wns310_4sig_cats[:,i],color=colors[i],alpha=0.3)
plt.xlabel(varnames_plot[0],fontsize=20)
plt.ylabel('Average Normalized Signal Variance',fontsize=20)
#plt.grid(True)

ax2 = ax.twiny()
# Decide the ticklabel position in the new x-axis,
# then convert them to the position in the old x-axis
newlabel = ['              TD','                       TS','                    1','              2', '                3', '                   4', '                  5'] # labels of the xticklabels: the position in the new x-axis
newpos   = [0,17,32,42,49,58,70]   # position of the xticklabels in the old x-axis
ax2.set_xticks(newpos)
ax2.set_xticklabels(newlabel)

for label in ax2.xaxis.get_ticklabels():
    label.set_horizontalalignment('right')

ax2.xaxis.set_ticks_position('bottom') # set the position of the second x-axis to bottom
ax2.xaxis.set_label_position('bottom') # set the position of the second x-axis to bottom
ax2.spines['bottom'].set_position(('outward', 70))
ax2.set_xlabel('Category (Saffir-Simpson scale)',fontsize=20,color='crimson')
ax2.tick_params(axis = 'both', which = 'major', labelsize = 20, color='crimson', labelcolor='crimson')
ax2.set_xlim(ax.get_xlim())
plt.grid(True,color='crimson')
legend = ax.legend(fontsize='xx-large',loc='upper right',frameon=True,fancybox=True)
plt.tight_layout()

plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/new_data/distrib_wns_310_v_'+variables_plots[0]+'.png')
plt.close(fig)


mean_wns10_4sig_cats = np.array([np.nanmean(varlist[18:22][:,inds],axis=1) for inds in inds_cat if len(inds)>0])
qrt1_wns10_4sig_cats = np.array([np.nanquantile(varlist[18:22][:,inds],0.25,axis=1) for inds in inds_cat if len(inds)>0])
qrt2_wns10_4sig_cats = np.array([np.nanquantile(varlist[18:22][:,inds],0.75,axis=1) for inds in inds_cat if len(inds)>0])
#mean_maxwnds_cats = [np.nanmean(varlist[0][inds],axis=0) for inds in inds_cat if len(inds)>0]
#mean_rmws_cats = [np.nanmean(varlist[4][inds],axis=0) for inds in inds_cat if len(inds)>0]


fig,ax = plt.subplots(figsize=(10,10))
colors=['darkblue','darkgreen','firebrick','darkgoldenrod']
for i in range(0,len(mean_wns10_4sig_cats[0])):
    plt.plot(mean_maxwnds_cats,mean_wns10_4sig_cats[:,i],'-^',color=colors[i],label=' '.join(varnames_plot[18:22][i].split(' ')[6::]))
    plt.plot(mean_maxwnds_cats,qrt1_wns10_4sig_cats[:,i],':',color=colors[i],alpha=0.7)
    plt.plot(mean_maxwnds_cats,qrt2_wns10_4sig_cats[:,i],':',color=colors[i],alpha=0.7)
    plt.fill_between(mean_maxwnds_cats,qrt1_wns10_4sig_cats[:,i],qrt2_wns10_4sig_cats[:,i],color=colors[i],alpha=0.3)
plt.xlabel(varnames_plot[0],fontsize=20)
plt.ylabel('Average Normalized Signal Variance',fontsize=20)
#plt.grid(True)

ax2 = ax.twiny()
# Decide the ticklabel position in the new x-axis,
# then convert them to the position in the old x-axis
newlabel = ['              TD','                       TS','                    1','              2', '                3', '                   4', '                  5'] # labels of the xticklabels: the position in the new x-axis
newpos   = [0,17,32,42,49,58,70]   # position of the xticklabels in the old x-axis
ax2.set_xticks(newpos)
ax2.set_xticklabels(newlabel)

for label in ax2.xaxis.get_ticklabels():
    label.set_horizontalalignment('right')

ax2.xaxis.set_ticks_position('bottom') # set the position of the second x-axis to bottom
ax2.xaxis.set_label_position('bottom') # set the position of the second x-axis to bottom
ax2.spines['bottom'].set_position(('outward', 70))
ax2.set_xlabel('Category (Saffir-Simpson scale)',fontsize=20,color='crimson')
ax2.tick_params(axis = 'both', which = 'major', labelsize = 20, color='crimson', labelcolor='crimson')
ax2.set_xlim(ax.get_xlim())
plt.grid(True,color='crimson')
legend = ax.legend(fontsize='xx-large',loc='upper right',frameon=True,fancybox=True)
plt.tight_layout()

plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/new_data/distrib_wns_10_v_'+variables_plots[0]+'.png')
plt.close(fig)


#%%

variables_plots = np.array(['MAXWIND','RMW_AZIM_AVG','VAR_YSLP','VAR_SHP','VAR_RMW','VAR_MW'])

varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in variables_plots]
varnames_plot = [np.array(data.VAR_LONG_NAME[data.VAR_NAME == i])[0] for i in variables_plots]
varlist = np.array(varlist)
rad_scaled = radius_scaled.copy()
radial_prof_scaled = radial_profiles_scaled.copy()
radial_prof_scaled_radius_wind = radial_profiles_scaled_radius_wind.copy()
radius_vect_km_scaled = radius_vectors_km_scaled.copy()


# Standardize data
for ii in range(2,len(varlist)):
    varlist[ii] = varlist[ii]/np.max(varlist[ii])

if deal_outl == 1:
    varlist = np.delete(varlist,exclude_IDs,1)
    radial_prof_scaled = np.delete(radial_prof_scaled,exclude_IDs,0)
    radial_prof_scaled_radius_wind = np.delete(radial_prof_scaled_radius_wind,exclude_IDs,0)
    radius_vect_km_scaled = np.delete(radius_vect_km_scaled,exclude_IDs,0)


"""Plots for average radial profiles"""

if deal_outl == 1:
    varlist = np.delete(varlist,exclude_IDs,1)
    radial_prof_scaled = np.delete(radial_prof_scaled,exclude_IDs,0)
    radial_prof_scaled_radius_wind = np.delete(radial_prof_scaled_radius_wind,exclude_IDs,0)
    radius_vect_km_scaled = np.delete(radius_vect_km_scaled,exclude_IDs,0)

if variables_plots[0] == 'MAXWIND':
    " intensity categories "
    cats = 50.
    labels_cats = np.array(['$< Cat.3$','$\geqslant Cat.3$'])
    cat_name = 'intensity'
    legend = 'Category \n(Saffir-Simpson)'

if (variables_plots[1] == 'RMW') | (variables_plots[1] == 'RMW_AZIM_AVG'):
    " RMW categories "
    cats_sec = 40.
    labels_cats_sec = np.array(['$\geqslant40km$','$<40km$'])
    cat_name_sec = 'rmw'
    legend_sec = 'RMW categories'
    variables_plots[1] = 'RMW'

inds_cat = []
labs_cat = []
inds_cat = np.array([np.where(varlist[0] < cats)[0], np.where(varlist[0] >= cats)[0]])
labs_cat = labels_cats

inds_sec = []
names_inds_sec = []
for i in range(0,len(inds_cat)):
    if ((len(np.where((varlist[1] < cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0])>10) & 
        (len(np.where((varlist[1] > cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0])>10)) :
        names_inds_sec.extend([variables_plots[0]+' '+labs_cat[i]+', '+variables_plots[1]+labels_cats_sec[0],variables_plots[0]+' '+labs_cat[i]+', '+variables_plots[1]+labels_cats_sec[1]])
        inds_sec.extend([np.where((varlist[1] >= cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0],
                     np.where((varlist[1] < cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0]])
    elif (len(np.where((varlist[1] >= cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0])>10):
        names_inds_sec.extend([variables_plots[0]+' '+labs_cat[i]+', '+variables_plots[1]+labels_cats_sec[0]])
        inds_sec.extend([np.where((varlist[1] >= cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0]])
    elif (len(np.where((varlist[1] < cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0])>10) :
        names_inds_sec.extend([variables_plots[0]+' '+labs_cat[i]+', '+variables_plots[1]+labels_cats_sec[1]])
        inds_sec.extend([np.where((varlist[1] < cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0]])

nb_samples_cats = [len(inds) for inds in inds_sec if len(inds)>0]  
lats_cats = [np.nanmean([lats_eye[ii] for ii in inds],axis=0) for inds in inds_sec if len(inds)>0]
V_chav_cats_mean = [cmp_chavas_profile(mean_rmws_cats[ii],mean_mws_cats[ii],lats_cats[ii])[0] for ii in range(0,len([ind for ind in inds_sec if len(ind)>0]))]
radius_cats_mean = [cmp_chavas_profile(mean_rmws_cats[ii],mean_mws_cats[ii],lats_cats[ii])[1] for ii in range(0,len([ind for ind in inds_sec if len(ind)>0]))]
median_profiles_cats = [np.nanmedian(radial_prof_scaled_radius_wind[inds],axis=0) for inds in inds_sec if len(inds)>0]
median_profiles_qrt_1 = [np.nanquantile(radial_prof_scaled_radius_wind[inds],0.25,axis=0) for inds in inds_sec if len(inds)>0]
median_profiles_qrt_2 = [np.nanquantile(radial_prof_scaled_radius_wind[inds],0.75,axis=0) for inds in inds_sec if len(inds)>0]
stds_profiles_cats = [np.nanstd(radial_prof_scaled_radius_wind[inds],axis=0) for inds in inds_sec if len(inds)>0]
median_rmws_cats = [np.nanmedian([radius_vect_km_scaled[ii][np.where(radial_prof_scaled_radius_wind[ii]==np.nanmax(radial_prof_scaled_radius_wind[ii]))[0][0]] for ii in inds],axis=0) for inds in inds_sec if len(inds)>0]
median_mws_cats = [np.nanmedian([np.nanmax(radial_prof_scaled_radius_wind[ii]) for ii in inds],axis=0) for inds in inds_sec if len(inds)>0]
lats_cats = [np.nanmedian([lats_eye[ii] for ii in inds],axis=0) for inds in inds_sec if len(inds)>0]
V_chav_cats_median = [cmp_chavas_profile(median_rmws_cats[ii],median_mws_cats[ii],lats_cats[ii])[0] for ii in range(0,len([ind for ind in inds_sec if len(ind)>0]))]
radius_cats_median = [cmp_chavas_profile(median_rmws_cats[ii],median_mws_cats[ii],lats_cats[ii])[1] for ii in range(0,len([ind for ind in inds_sec if len(ind)>0]))]
labels_cats = names_inds_sec
colors = ['red','blue','green']

mean_variances_4sig_cats = np.array([np.nanmean(varlist[2:6][:,inds],axis=1) for inds in inds_sec if len(inds)>0])
qrt1_variances_4sig_cats = np.array([np.nanquantile(varlist[2:6][:,inds],0.25,axis=1) for inds in inds_sec if len(inds)>0])
qrt2_variances_4sig_cats = np.array([np.nanquantile(varlist[2:6][:,inds],0.75,axis=1) for inds in inds_sec if len(inds)>0])

fig,ax = plt.subplots(figsize=(8,5))
widths = 1./(len(mean_variances_4sig_cats)+2)
for i in range(0,len(mean_variances_4sig_cats)):
    ax.bar(np.arange(0,len(mean_variances_4sig_cats[0]))+float(i)/(len(mean_variances_4sig_cats)+1)+1./(2*(len(mean_variances_4sig_cats)+1)),mean_variances_4sig_cats[i],widths,
            yerr=np.c_[qrt1_variances_4sig_cats[i],qrt2_variances_4sig_cats[i]].transpose(),color=colors[i],label=names_inds_sec[i])

legend = ax.legend(fontsize='x-large',loc='upper right',frameon=True,fancybox=True)       
ax.set_ylabel('Normalized Variance of Azimuthal Signal',fontsize=15)
ax.tick_params(axis = 'both', which = 'major', labelsize = 15)
ax.set_xticks(np.arange(0,len(mean_variances_4sig_cats[0])+1))
ax.set_xticklabels(['                  '+' '.join(iii.split(' ')[0:-1]) for iii in varnames_plot[2:6]])
fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/new_data/hist_side_variances_'+variables_plots[0]
plt.tight_layout()
plt.savefig(fl_out+'.png')
plt.close(fig)


#%%
from scipy.stats import linregress

variables_plots = np.array(['MAXWND','YSLP'])
varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in variables_plots]
varnames_plot = [np.array(data.VAR_LONG_NAME[data.VAR_NAME == i])[0] for i in variables_plots]
varlist = np.array(varlist)


var_reg = np.array(data.VAR_VALUE[data.VAR_NAME == 'RMW'].tolist())
var_reg_qts = [np.quantile(var_reg,np.float(ii)/10) for ii in range(0,10)]
var_reg_qts.append(np.max(var_reg))

if deal_outl == 1:
    varlist = np.delete(varlist,exclude_IDs,1)
    var_reg = np.delete(var_reg,exclude_IDs)
# Evaluate a gaussian kde on a regular grid of nbins x nbins over data extents
fig,ax = plt.subplots(figsize=(5,5))

x, y = np.array(varlist[0]), np.array(varlist[1])


nbins=300
k = gaussian_kde([x,y])
ax.plot(x,y,'o',c='crimson',mec='k',zorder=2,alpha=0.8)
lims_x = ax.get_xlim()
lims_y = ax.get_ylim()
xi, yi = np.mgrid[lims_x[0]:lims_x[1]:nbins*1j, lims_y[0]:lims_y[1]:nbins*1j]  #np.mgrid[x.min():x.max():nbins*1j, y.min():y.max():nbins*1j]
zi = k(np.vstack([xi.flatten(), yi.flatten()]))

cmap = plt.get_cmap('BuPu')

for ii in range(0,len(var_reg_qts)-1):
    inds_qts = np.where((var_reg >= var_reg_qts[ii]) & (var_reg <= var_reg_qts[ii+1]))
    ax.plot(x[inds_qts],y[inds_qts],'o',c=cmap(float(ii)/len(var_reg_qts)),mec='k',zorder=2,alpha=0.8)
    params = linregress(x[inds_qts],y[inds_qts])
    plt.plot(x,params.intercept+x*params.slope,label = 'quantile '+str(ii)+' (R**2='+'%.2f' %(params.rvalue**2)+\
                                            ', p='+'%.5f' %(params.pvalue)+')',c=cmap(float(ii)/len(var_reg_qts)))
plt.legend(fontsize='small')
# Make the plot
ax.contourf(xi, yi, zi.reshape(xi.shape), cmap = 'YlOrBr')
plt.grid(True)
ax.set_xlabel(varnames_plot[0])
ax.set_ylabel(varnames_plot[1])
#plt.xlim((0,((x.max()+10)-(x.max()+10)%10)))
#plt.ylim((0,((y.max()+10)-(y.max()+10)%10)))
plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/new_data/scatter_plots/'+variables_plots[0]+'_'+variables_plots[1]+'_reg_10qts.png')
plt.close(fig)



#%%
# make control plots to check variables relevance 
#variables to check :

variables_plots = np.array(['SHP_WN1','SHP_WN2','MW_WN1','MW_WN2'])
varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in variables_plots]
var_labels = [np.array(data.VAR_NAME[data.VAR_NAME == i])[0] for i in variables_plots]
varnames_plot = [np.array(data.VAR_LONG_NAME[data.VAR_NAME == i])[0] for i in variables_plots]

shps_checking = ['SHP','SHP','MAXWND','MAXWND']
cl_1_2 = 1./5.
cl_2_3 = 4./5.

for ind in range(0,len(variables_plots)):
    var_label = var_labels[ind]
    var = varlist[ind]    
    if not os.path.isdir(outpath+'plots/'+'Variable_Assessment/'+var_label+'_'+'%.2f' %(cl_1_2)+'_'+'%.2f' %(cl_2_3)+'/'):
        os.system('mkdir -p '+outpath+'plots/'+'Variable_Assessment/'+var_label+'_'+'%.2f' %(cl_1_2)+'_'+'%.2f' %(cl_2_3)+'/')
    cl_1 = np.where(var < np.quantile(var,cl_1_2))[0]
    cl_2 = np.where((var >= np.quantile(var,cl_1_2)) & (var < np.quantile(var,cl_2_3)))[0]
    cl_3 = np.where(var >= np.quantile(var,cl_2_3))[0]
    spc = shps_checking[ind]
    
    mpl.rc('xtick', labelsize=6) 
    mpl.rc('ytick', labelsize=6)
    
    fig = plt.figure(figsize=(10,12))
    fig.suptitle('Variable assessment : '+var_label,y=0.99)
    gs = mpl.gridspec.GridSpec(nrows=min(min(min(len(cl_1),len(cl_2)),len(cl_3)),11)+1, ncols=9)
    for i in range(1,min(min(min(len(cl_1),len(cl_2)),len(cl_3)),11)):
        ax = fig.add_subplot(gs[i,0:2])
        ax.set_title(imgIDs_nonan[cl_1[i]],fontsize=6)
        ax.stem(np.arange(0,len(spc[cl_1[i]])),spc[cl_1[i]],'gray',markerfmt='r',zorder=0)
        ax.plot(np.arange(0,len(spc[cl_1[i]])),spc[cl_1[i]],'-o',c='r',markeredgecolor='k',zorder=2)
        ax.annotate('%.3f' %(var[cl_1[i]]),xy=(0.98,0.06),xycoords='axes fraction',ha='right',va='bottom',fontsize=8, \
            bbox=dict(boxstyle="round",ec='c',fc='w'),size=8),
        ax.set_xlim(-0.1,12),
        ax = fig.add_subplot(gs[i,2])
        img_eye = glob.glob(path_out_proc+'*/plots/'+imgIDs_nonan[cl_1[i]]+'/recap_*.png')[0]
        arr_zoom_eye = plt.imread(img_eye, format='png')[430:1300,500:1500]
        ax.imshow(arr_zoom_eye)
        ax = fig.add_subplot(gs[i,3:5])
        ax.set_title(imgIDs_nonan[cl_2[i]],fontsize=6)
        ax.stem(np.arange(0,len(spc[cl_2[i]])),spc[cl_2[i]],'gray',markerfmt='gold',zorder=0)
        ax.plot(np.arange(0,len(spc[cl_2[i]])),spc[cl_2[i]],'-o',c='gold',markeredgecolor='k',zorder=2)
        ax.annotate('%.3f' %(var[cl_2[i]]),xy=(0.98,0.06),xycoords='axes fraction',ha='right',va='bottom',fontsize=8, \
            bbox=dict(boxstyle="round",ec='c',fc='w'),size=8),
        ax.set_xlim(-0.1,12),
        ax = fig.add_subplot(gs[i,5])
        img_eye = glob.glob(path_out_proc+'*/plots/'+imgIDs_nonan[cl_2[i]]+'/recap_*.png')[0]
        arr_zoom_eye = plt.imread(img_eye, format='png')[430:1300,500:1500]
        ax.imshow(arr_zoom_eye)
        ax = fig.add_subplot(gs[i,6:8])
        ax.set_title(imgIDs_nonan[cl_3[i]],fontsize=6)
        ax.stem(np.arange(0,len(spc[cl_3[i]])),spc[cl_3[i]],'gray',markerfmt='g',zorder=0)
        ax.plot(np.arange(0,len(spc[cl_3[i]])),spc[cl_3[i]],'-o',c='g',markeredgecolor='k',zorder=2)
        ax.annotate('%.3f' %(var[cl_3[i]]),xy=(0.98,0.06),xycoords='axes fraction',ha='right',va='bottom',fontsize=8, \
            bbox=dict(boxstyle="round",ec='c',fc='w'),size=8),
        ax.set_xlim(-0.1,12),
        ax = fig.add_subplot(gs[i,8])
        img_eye = glob.glob(path_out_proc+'*/plots/'+imgIDs_nonan[cl_3[i]]+'/recap_*.png')[0]
        arr_zoom_eye = plt.imread(img_eye, format='png')[430:1300,500:1500]
        ax.imshow(arr_zoom_eye)
    plt.tight_layout()
    plt.savefig(outpath+'plots/'+'Variable_Assessment/'+var_label+'_'+'%.2f' %(cl_1_2)+'_'+'%.2f' %(cl_2_3)+'/'+'spectra_'+var_label+'_'+'%.2f' %(cl_1_2)+'_'+'%.2f' %(cl_2_3)+'.png',dpi=500)
    plt.close(fig)
    for ii in range(0,len(varlist)):
        fig = plt.figure()
        nbins = min(min(int(len(varlist[ii][cl_1])*0.75),int(len(varlist[ii][cl_2])*0.75)),int(len(varlist[ii][cl_3])*0.75))
        n, bins, patches = plt.hist(varlist[ii][cl_1], nbins, facecolor='r', edgecolor='k', alpha=0.5)        

        n, bins, patches = plt.hist(varlist[ii][cl_2], nbins, facecolor='gold', edgecolor='k', alpha=0.5)        

        n, bins, patches = plt.hist(varlist[ii][cl_3], nbins, facecolor='g', edgecolor='k', alpha=0.5)        
        
        plt.xlabel(var_labels[ii])
        plt.ylabel('Probability')
        plt.title('Histogram of '+var_labels[ii] +' w.r.t. '+var_label+' classes')
        plt.grid(True)
        plt.savefig(outpath+'plots/'+'Variable_Assessment/'+var_label+'_'+'%.2f' %(cl_1_2)+'_'+'%.2f' %(cl_2_3)+'/'+'hist_'+var_labels[ii]+'_'+var_label+'%.2f' %(cl_1_2)+'_'+'%.2f' %(cl_2_3)+'.png')
        plt.close(fig)

#%%

if deal_outl == 0:
    outpath_plots = outpath+'plots/'+'PCA/'+'-'.join(var_labels)+'/'
else:
    outpath_plots = outpath+'plots/'+'PCA/'+'-'.join(var_labels)+'_excluded_outliers'+'/'

if not os.path.isdir(outpath_plots):
    os.system('mkdir -p '+outpath_plots)
    os.system('mkdir '+outpath_plots+'histograms/')
    os.system('mkdir '+outpath_plots+'scatter_plots/')
    os.system('mkdir '+outpath_plots+'proj_samples/')

#%%
# plot covariance matrix to assess variables interdependencies

sc = MinMaxScaler()
X = sc.fit_transform(varlist.transpose()) # Scale data between 0 and 1
sc = StandardScaler()
X = sc.fit_transform(X) # Scale data between 0 and 1

covX = np.cov(X.transpose())
covX = np.ma.array(covX)
covX.mask = covX*0
covX.mask[np.triu_indices_from(covX.mask)] = True
fig, ax = plt.subplots(figsize=(10,10))
#im = ax.pcolormesh(covX)
im = sb.heatmap(covX,mask=covX.mask,ax=ax,annot=True,linewidths=0.5,cmap='PRGn',cbar=False)
# We want to show all ticks...
ax.set_xticks(np.arange(len(covX))+0.5)
ax.set_yticks(np.arange(len(covX))+0.5)
# ... and label them with the respective list entries
ax.set_xticklabels(var_labels)
ax.set_yticklabels(var_labels)

# Rotate the tick labels and set their alignment.
plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
         rotation_mode="anchor")
plt.setp(ax.get_yticklabels(), rotation=45, ha="right",
         rotation_mode="anchor")

# Loop over data dimensions and create text annotations.
#for i in range(len(covX)):
#    for j in range(len(covX)):
#        text = ax.text(i+0.5, j+0.5, '%.2f' %(covX[i, j]),ha="center", va="center", color="w")

ax.set_title("Covariance Matrix")
fig.tight_layout()
plt.savefig(outpath_plots+'covariance_matrix_all_variables.png')
plt.close(fig)


""" Preliminary variable study :  histograms """

for i in range(0,len(varlist)):
    fig = plt.figure()
    var = varlist[i]
    # the histogram of the data
    mu,sigma = np.mean(var),np.std(var)
    n, bins, patches = plt.hist(var, 30, Normalized=1, facecolor='green', edgecolor='k', alpha=0.75)
    
    # add a 'best fit' line
    y = mpl.mlab.normpdf( bins, mu, sigma)
    l = plt.plot(bins, y, 'r--', linewidth=1)
    
    plt.xlabel(var_labels[i])
    plt.ylabel('Probability')
    plt.title(r'$\mathrm{Histogram\ of\ '+var_labels[i]+':}\ \mu='+'%.3f' %(mu)+',\ \sigma='+'%.3f' %(sigma)+'$')
    #plt.axis([40, 160, 0, 0.03])
    plt.grid(True)
    plt.savefig(outpath_plots+'histograms/'+var_labels[i]+'_hist.png')
    plt.close(fig)

""" Preliminary variable study :  Scatter plots """

label_vars_1 = ['MAXWND','RMW']
label_vars_2 = ['MAXWND_BT','RMW_BT']

var_values_ax_1 = [data.VAR_VALUE[data.VAR_NAME==i].tolist() for i in label_vars_1] #var_labels
var_values_ax_2 = [data.VAR_VALUE[data.VAR_NAME==i].tolist() for i in label_vars_2] #var_labels

var_longnames_ax1 = [data.VAR_LONG_NAME[data.VAR_NAME==i].tolist() for i in label_vars_1] #var_labels
var_longnames_ax2 = [data.VAR_LONG_NAME[data.VAR_NAME==i].tolist() for i in label_vars_2] #var_labels


redo_plots=True

cpls = []
for ii in range(0,len(label_vars_1)):
    var_i = np.array(var_values_ax_1[ii])
    for jj in range(0,len(label_vars_2)):
        var_j = np.array(var_values_ax_2[ii])
#        if (not np.sort([i,j]).tolist() in cpls):
#            cpls.append(np.sort([i,j]).tolist())
        if (redo_plots == True) | (not os.path.isfile(outpath_plots+'scatter_plots/'+label_vars_1[ii]+'_'+label_vars_2[jj]+\
           '_vignettes.png')):    
            #ax.set_xlabel(var_labels_ax_1[ii])
            #ax.set_ylabel(var_labels_ax_2[jj])
            limsx,limsy = set_limaxes(var_i,var_j,dbound=0.3)
            a = sb.jointplot(var_i,var_j,kind='reg',marginal_kws=dict(bins=15,kde_kws={"color": "k", "lw": 0.3, "ls": '--', \
            },hist_kws={"linewidth": 1.,"edgecolor":'k',"alpha": 0.6, "color": "darkgreen"}),joint_kws=dict(order=2,\
            color='darkcyan',marker='o',line_kws={'color':'darkcyan'},scatter_kws={'color':'gold','edgecolors':'k','s':30,'zorder':7})\
            ,stat_func=None,size=10,xlim=limsx,ylim=limsy)
            a.set_axis_labels(xlabel=var_longnames_ax1[ii][0],ylabel=var_longnames_ax2[jj][0])
            iii_plotted = []
            imgs_add = []
            for iii in range(len(var_i)):
                #a.ax_joint.annotate(str(iii),(var_i[iii],var_j[iii]),zorder=20)
                if (iii==0) | (len(np.where((np.sqrt((var_i[iii]-var_i[iii_plotted])**2) < 0.15*np.sqrt((np.max(var_i)-np.min(var_i))**2)) & \
                                  (np.sqrt((var_j[iii]-var_j[iii_plotted])**2) < 0.15*np.sqrt((np.max(var_j)-np.min(var_j))**2)))[0])==0):
                    iii_plotted.append(iii)
                    imgs_add.append(glob.glob(path_out_proc+'*/plots/'+imgIDs_nonan[iii]+'/recap_extractions*.png')[0])

            for iii in range(0,len(iii_plotted)):
                    arr_zoom_eye = plt.imread(imgs_add[iii],format='png')[150:1100,20:1100]
                    imagebox = OffsetImage(arr_zoom_eye, zoom=0.08)
                    imagebox.set_alpha(0.5)
                    #imagebox.image.axes = ax
                    del arr_zoom_eye

                    ab = AnnotationBbox(imagebox,(var_i[iii_plotted[iii]],var_j[iii_plotted[iii]]),xybox=(-60., 60.),xycoords='data',boxcoords="offset points",pad=0.5,arrowprops=dict(arrowstyle="->, head_width=0.05", \
                                        connectionstyle="angle,angleA=0,angleB=90,rad=3",zorder=10))
                    ab.set_alpha(0.5)
                    img = a.ax_joint.add_artist(ab)
                    img.set_zorder(1)
                    img.set_alpha(0.5)
                    del imagebox
                    del ab
            #var_classed = make_classes(var_i,np.quantile(var_i,0.1)-np.min(var_i))
            #scat = plt.scatter(varlist[i],varlist[j],alpha=0.5,s=40,color='navy',zorder=6)
#                scat = sb.regplot(varlist[i],varlist[j],fit_reg=False)
            #bp = sb.boxplot(var_classed,varlist[j])
            #swm = sb.swarmplot(var_classed,varlist[j],color='dimgrey')
            plt.grid(True,zorder=0)
            plt.tight_layout()
            plt.savefig(outpath_plots+'scatter_plots/'+label_vars_1[ii]+'_'+label_vars_2[jj]+'_vignettes.png',dpi=500)
            plt.close('all')
        gc.collect()


redo_plots=True

cpls = []
for ii in range(0,len(label_vars_1)):
    var_i = np.array(var_values_ax_1[ii])
    for jj in range(0,len(label_vars_2)):
        var_j = np.array(var_values_ax_2[ii])
#        if (not np.sort([i,j]).tolist() in cpls):
#            cpls.append(np.sort([i,j]).tolist())
        if (redo_plots == True) | (not os.path.isfile(outpath_plots+'scatter_plots/'+label_vars_1[ii]+'_'+label_vars_2[jj]+\
           '_vignettes.png')):    
            #ax.set_xlabel(var_labels_ax_1[ii])
            #ax.set_ylabel(var_labels_ax_2[jj])
            fig,ax = plt.subplots(figsize=(10,10))
            plt.grid(True,zorder=0)
            #limsx,limsy = set_limaxes(var_i,var_j,dbound=0.3)
            scat = ax.scatter(var_i,var_j,s=20,c='gold',edgecolors='midnightblue',zorder=10)
            line = plt.plot([0,max(np.max(var_i),np.max(var_j))],[0,max(np.max(var_i),np.max(var_j))],zorder=11)
            ax.set_xlabel(var_longnames_ax1[ii][0])
            ax.set_ylabel(var_longnames_ax2[jj][0])
            iii_plotted = []
            imgs_add = []
            for iii in range(len(var_i)):
                #a.ax_joint.annotate(str(iii),(var_i[iii],var_j[iii]),zorder=20)
                if (iii==0) | (len(np.where((np.sqrt((var_i[iii]-var_i[iii_plotted])**2) < 0.15*np.sqrt((np.max(var_i)-np.min(var_i))**2)) & \
                                  (np.sqrt((var_j[iii]-var_j[iii_plotted])**2) < 0.15*np.sqrt((np.max(var_j)-np.min(var_j))**2)))[0])==0):
                    iii_plotted.append(iii)
                    imgs_add.append(glob.glob(path_out_proc+'*/plots/'+imgIDs_nonan[iii]+'/recap_extractions*.png')[0])

            for iii in range(0,len(iii_plotted)):
                    arr_zoom_eye = plt.imread(imgs_add[iii],format='png')[150:1100,20:1100]
                    imagebox = OffsetImage(arr_zoom_eye, zoom=0.08)
                    imagebox.set_alpha(0.5)
                    #imagebox.image.axes = ax
                    del arr_zoom_eye

                    ab = AnnotationBbox(imagebox,(var_i[iii_plotted[iii]],var_j[iii_plotted[iii]]),xybox=(-60., 60.),xycoords='data',boxcoords="offset points",\
                                        pad=0.5,arrowprops=dict(arrowstyle="->, head_width=0.05", \
                                        connectionstyle="angle,angleA=0,angleB=90,rad=3",zorder=12))
                    ab.set_alpha(0.5)
                    img = ax.add_artist(ab)
                    img.set_zorder(1)
                    img.set_alpha(0.5)
                    del imagebox
                    del ab
            plt.tight_layout()
            plt.axis('equal')
            plt.savefig(outpath_plots+'scatter_plots/'+label_vars_1[ii]+'_'+label_vars_2[jj]+'_vignettes.png',dpi=500)
            plt.close('all')
        gc.collect()


cpls = []

for i in range(0,len(varlist)):
    for j in range(0,len(varlist)):
        if (j!=i) & (not np.sort([i,j]).tolist() in cpls):
            dat_plot = pds.DataFrame(data={var_labels[i]: varlist[i],var_labels[j]: varlist[j]})
            cpls.append(np.sort([i,j]).tolist())
            jp = sb.jointplot(x=var_labels[i],y=var_labels[j],data=dat_plot,kind="kde",stat_func=None,joint_kde=dict(n_levels=60,shade=True));
            jp.plot_joint(plt.scatter,c="w",s=30,edgecolors='k',linewidth=1, marker="o")
            #ax.plot(varlist[i],varlist[j],'o',markersize=16)
#            ii_plotted = []
#            for ii in range(len(varlist[0])):
#                ax.annotate(str(ii),(varlist[i][ii],varlist[j][ii]),fontsize=20)
            plt.grid(True)
            plt.savefig(outpath_plots+'scatter_plots/'+var_labels[i]+'_'+var_labels[j]+'.png')
            plt.close('all')


#%%
""" PCA : Principal Component Analysis """

var_groups = [['MAXWIND','RMW','ABS_LAT','TRSPD'],['YSLP','RMSE_CHAVAS_IC','CHAVAS_IC_ADJUST_POWER'],
              ['VAR_YSLP','VAR_SHP','VAR_MW',
              'VAR_RMW'],['SHP_WN1','SHP_WN2','SHP_WN3','SHP_WN4','SHP_WN5',
              'MW_WN1','MW_WN2','MW_WN3','MW_WN4','MW_WN5',
              'RMW_WN1','RMW_WN2','RMW_WN3','RMW_WN4','RMW_WN5',
              'YSLP_WN1','YSLP_WN2','YSLP_WN3','YSLP_WN4','YSLP_WN5']]

var_groups.append(np.sum(var_groups))

for var_labels in var_groups:
#var_labels = ['MAXWND','RMW','TRSPD','INT_RATE_B','INT_PHASE','INT_SHP','INT_R34','INT_RMW','INT_MW','INT_EYE_SLP','MEAN_EYE_SLP','SHEAR_2D','DSHEAR_1D_2D','SST','CW','MAX_PKS_SHP','MAX_PKS_RMW','MAX_PKS_R34', \
              #'MAX_PKS_YSLP','MAX_PKS_MW','NB_PKS_50PC_SHP','NB_PKS_50PC_RMW','NB_PKS_50PC_R34','NB_PKS_50PC_MW','NB_PKS_50PC_YSLP','NB_PKS_60PC_SHP','NB_PKS_60PC_RMW','NB_PKS_60PC_R34','NB_PKS_60PC_MW', \
              #'NB_PKS_60PC_YSLP','NB_PKS_70PC_SHP','NB_PKS_70PC_RMW','NB_PKS_70PC_R34','NB_PKS_70PC_MW','NB_PKS_70PC_YSLP']
    
    if var_labels != var_groups[-1]:
        outpath_plots = outpath+'plots/'+'PCA/'+'-'.join(var_labels)+'/'
    else:
        outpath_plots = outpath+'plots/'+'PCA/all_variables/'
    if not os.path.isdir(outpath_plots):
        os.system('mkdir -p '+outpath_plots)
        os.system('mkdir '+outpath_plots+'histograms/')
        os.system('mkdir '+outpath_plots+'scatter_plots/')
        os.system('mkdir '+outpath_plots+'proj_samples/')

    varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in var_labels]
    
    nan_ind,varlist = remove_nan_samples(varlist)
    imgIDs_nonan = imgIDs[nan_ind==0]
    
    ###      images à enlever     ###
    #img_names_delete = ['RS2__OWI_CC_20150803T152928_20150803T153044_39860_E0BF0']
    exclude_IDs = [np.where(data.VAR_ID==ii)[0][0]/len(variable_names) for ii in img_names_delete if (len(np.where(data.VAR_ID==ii)[0])>0)]
    
    
    varlist = np.array(varlist)
    
    if deal_outl == 1:
        varlist = np.delete(varlist,exclude_IDs,1)
    
    
    var_labels_plots = [data.VAR_LONG_NAME[data.VAR_NAME == i].tolist()[0] for i in var_labels]
    
    varlist_pca = np.transpose(varlist)
    
    varlist_pca_std,pca = do_pca(varlist_pca)

    
    X = varlist_pca_std
    
    """ plot Cumulative Explained Variance """
    
    fig = plt.figure()
    plt.bar(np.arange(0,len(pca.components_)),pca.explained_variance_ratio_*100,color='y',label = 'Individual')
    plt.plot(np.arange(0,len(pca.components_)),np.cumsum(pca.explained_variance_ratio_)*100,label = 'Cumulative')
    plt.xticks(np.arange(0,len(pca.components_)),[str(i) for i in np.arange(0,len(pca.components_))])
    plt.xlabel('Components')
    plt.ylabel('Explained Variance (percentage)')
    plt.legend()
    plt.savefig(outpath_plots+'var_exp_pca.png')
    plt.close(fig)
    
    fig, ax = plt.subplots(1, 2, figsize=(16, 6))
    fig.subplots_adjust(left=0.0625, right=0.95, wspace=0.1)
    
    """ plot data """
    
    vars = [0,1]
    ax[0].scatter(X[:, vars[0]], X[:, vars[1]], alpha=0.2)
    for length, vector in zip(pca.explained_variance_[0:2], pca.components_[0:2]):
        v = vector * 3 * np.sqrt(length)
        draw_vector([pca.mean_[vars[0]],pca.mean_[vars[1]]],[(pca.mean_ + v)[vars[0]],(pca.mean_ + v)[vars[1]]],ax=ax[0])
    ax[0].axis('equal');
    ax[0].set(xlabel='x', ylabel='y', title='input')
    
    """ plot principal components """
    
    X_pca = pca.transform(X)
    ax[1].scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.2)
    draw_vector([0, 0], [0, 3], ax=ax[1])
    draw_vector([0, 0], [3, 0], ax=ax[1])
    ax[1].axis('equal')
    ax[1].set(xlabel='component 1', ylabel='component 2',
              title='principal components',
              xlim=(-5, 5), ylim=(-3, 3.1))
    
    plt.savefig(outpath_plots+'main_CP_pca.png')
    plt.close(fig)
    
    """ plot variable distribution with respect to first 2 components """
    
    projected = pca.fit_transform(X)
    
    for i_color in range(0,len(varlist_pca[0,:])):
    
        fig, axes = plt.subplots(figsize=(12,12))
        minx,maxx = np.floor(min(np.min(projected[:,0]),np.min(projected[:,1]))),np.floor(max(np.max(projected[:,0]),np.max(projected[:,1]))+1)
        axes.set_xlim(minx,maxx) #même limites en abscisse
        axes.set_ylim(minx,maxx) #et en ordonnée
    
        plt.scatter(projected[:, 0], projected[:, 1],c=varlist_pca[:,i_color],edgecolor='none', alpha=0.5,cmap='jet',label=var_labels[i_color])
        for i in range(len(varlist_pca[:,0])):
            plt.annotate(str(i),(projected[i,0],projected[i,1]))
        plt.xlabel('component 1')
        plt.ylabel('component 2')
        plt.plot([minx,maxx],[0,0],color='silver',linestyle='-',linewidth=1)
        plt.plot([0,0],[minx,maxx],color='silver',linestyle='-',linewidth=1)
        plt.grid(True)
        plt.savefig(outpath_plots+'proj_samples/'+var_labels[i_color]+'_samples_projected_pca.png')
        plt.close(fig)
    
    """ correlation circle """
    
    fig,ax = plt.subplots(figsize=(10,10))
    minx,maxx = np.floor(min(np.min(pca.components_[0]),np.min(pca.components_[1]))),np.floor(max(np.max(pca.components_[0]),np.max(pca.components_[1]))+1)
    axes.set_xlim(minx,maxx) #même limites en abscisse
    axes.set_ylim(minx,maxx) #et en ordonnée
    plt.scatter(pca.components_[0],pca.components_[1],edgecolor='none', alpha=0.5,cmap='jet')
    for i in range(len(varlist_pca[0])):
        plt.annotate(var_labels[i],(pca.components_[0,i],pca.components_[1,i]),size=8.)
    plt.xlabel('Component 1')
    plt.ylabel('Component 2')
    plt.plot([minx,maxx],[0,0],color='silver',linestyle='-',linewidth=1)
    plt.plot([0,0],[minx,maxx],color='silver',linestyle='-',linewidth=1)
    circle = plt.Circle((0,0),1.,color='k',fill=False)
    ax.add_artist(circle)
    plt.savefig(outpath_plots+'correl_circle_pca.png')
    plt.close(fig)
    
    covX = np.cov(X.transpose())
    covX = np.ma.array(covX)
    covX.mask = covX*0
    covX.mask[np.triu_indices_from(covX.mask)] = True
    fig, ax = plt.subplots(figsize=(10,10))
    #im = ax.pcolormesh(covX)
    im = sb.heatmap(covX,mask=covX.mask,ax=ax,annot=True,linewidths=0.5,cmap='PRGn',cbar=False)
    # We want to show all ticks...
    ax.set_xticks(np.arange(len(covX))+0.5)
    ax.set_yticks(np.arange(len(covX))+0.5)
    # ... and label them with the respective list entries
    ax.set_xticklabels(var_labels)
    ax.set_yticklabels(var_labels)
    
    # Rotate the tick labels and set their alignment.
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
             rotation_mode="anchor")
    plt.setp(ax.get_yticklabels(), rotation=45, ha="right",
             rotation_mode="anchor")
    
    # Loop over data dimensions and create text annotations.
    #for i in range(len(covX)):
    #    for j in range(len(covX)):
    #        text = ax.text(i+0.5, j+0.5, '%.2f' %(covX[i, j]),ha="center", va="center", color="w")
    
    ax.set_title("Covariance Matrix")
    fig.tight_layout()
    plt.savefig(outpath_plots+'covariance_matrix_all_variables.png')
    plt.close(fig)
    
    

#%% Classification of SAR images with respect to int_shp value (i.e. asymetry) %%#
# Goal : try several classifiers and several groups of variables in order to determine the
# optimal classifier and the optimal group of variables in relation with the asymetry

#pre_desintensification
grp1 = ['RS2__OWI_CC_20150601T015945_20150601T020101_38952_BDBF8',
'S1A_EW_OWI_CC_20160827T205258_20160827T205454_012791_014285',
'RS2__OWI_CC_20150516T203538_20150516T203654_38734_BDBFF',
'S1A_IW_OWI_CC_20170908T220242_20170908T220357_018290_01EC26',
'RS2__OWI_CC_20180822T042043_20180822T042200_55789_117D9',
'RS2__OWI_CC_20150803T202943_20150803T203347_39863_BDBFE',
'S1B_EW_OWI_CC_20180810T165606_20180810T165822_012203_0167B7',
'S1A_EW_OWI_CC_20180905T020104_20180905T020308_023557_0290CC',
'S1A_EW_OWI_CC_20181006T140456_20181006T140700_024016_029FBE',
'S1B_EW_OWI_CC_20180727T082211_20180727T082414_011994_016145',
'RS2__OWI_CC_20161006T223232_20161006T223348_46010_E08E4',
'RS2__OWI_CC_20151023T124550_20151023T124825_41016_2D9AB',
'S1A_EW_OWI_CC_20180831T203802_20180831T204009_023495_028EDA',
'S1B_IW_OWI_CC_20171014T193906_20171014T194021_007830_00DD36']

#pre_reintensification
grp2 = ['S1B_EW_OWI_CC_20180818T204359_20180818T204703_012322_016B56',
'S1A_EW_OWI_CC_20180808T041303_20180808T041507_023150_0283BF',
'RS2__OWI_CC_20180912T091024_20180912T091140_56092_202A6',
'S1A_EW_OWI_CC_20160830T144512_20160830T144658_012831_0143DB',
'RS2__OWI_CC_20150805T211211_20150805T211327_39892_90948',
'RS2__OWI_CC_20150514T195522_20150514T195638_38705_E0BD7',
'S1B_EW_OWI_CC_20180911T204751_20180911T204937_012672_017624',
'S1B_EW_OWI_CC_20180818T083657_20180818T083901_012315_016B1D',
'RS2__OWI_CC_20160825T093014_20160825T093130_45402_BDC5F',
'S1A_EW_OWI_CC_20180929T020104_20180929T020308_023907_029C16',
'RS2__OWI_CC_20180807T154512_20180807T154628_55581_07134',
'S1A_EW_OWI_CC_20180819T032959_20180819T033303_023310_0288F7',
'S1A_EW_OWI_CC_20180908T093806_20180908T094010_023605_029263',
'S1A_IW_OWI_CC_20170504T071401_20170504T071505_016428_01B35C']

#stable intensification phase
grp3 = ['S1B_EW_OWI_CC_20180907T041406_20180907T041610_012604_017415',
'RS2__OWI_CC_20160708T024536_20160708T024652_44712_E08D0',
'RS2__OWI_CC_20150621T104002_20150621T104109_39243_2081D',
'RS2__OWI_CC_20180913T105836_20180913T110059_56107_212E5',
'RS2__OWI_CC_20170730T080121_20170730T080401_50246_BDC5F',
'RS2__OWI_CC_20160829T022730_20160829T023009_45455_82CF2',
'S1B_EW_OWI_CC_20180829T075408_20180829T075612_012475_017011',
'S1A_EW_OWI_CC_20181009T234410_20181009T234610_024066_02A153',
'S1B_EW_OWI_CC_20180725T204505_20180725T204709_011972_016099',
'S1A_IW_OWI_CC_20180823T043733_20180823T043848_023369_028AD1',
'RS2__OWI_CC_20180805T150354_20180805T150510_55552_05A2E']


deal_outl=1


var_labels = ['INT_RATE','ABS_INT_RATE','INT_RATE_RATE','INT_RATE_D6H','ABS_INT_RATE_D6H','INT_RATE_RATE_SMTH',
              'INT_RATE_+2H','INT_RATE_D6H_+2H',
              'MAXWIND','RMW','ABS_LAT','TRSPD','YSLP','IC_ADJUST_POWER','OC_ADJUST_POWER',
              'VAR_YSLP','VAR_SHP','VAR_MW','VAR_RMW',
              'SHP_WN1','MW_WN1','RMW_WN1','YSLP_WN1',
              'SHP_WN2','MW_WN2','RMW_WN2','YSLP_WN2',
              'SHP_WN3','MW_WN3','RMW_WN3','YSLP_WN3',
              'SHP_WN4','MW_WN4','RMW_WN4','YSLP_WN4',
              'SHP_WN5','MW_WN5','RMW_WN5','YSLP_WN5','RANDOM']

#var_labels = ['MAXWND','RMW','TRSPD','INT_RATE_B','INT_PHASE','INT_SHP','INT_R34','INT_RMW','INT_MW','INT_EYE_SLP','MEAN_EYE_SLP','SHEAR_2D','DSHEAR_1D_2D','SST','CW','MAX_PKS_SHP','MAX_PKS_RMW','MAX_PKS_R34', \
              #'MAX_PKS_YSLP','MAX_PKS_MW','NB_PKS_50PC_SHP','NB_PKS_50PC_RMW','NB_PKS_50PC_R34','NB_PKS_50PC_MW','NB_PKS_50PC_YSLP','NB_PKS_60PC_SHP','NB_PKS_60PC_RMW','NB_PKS_60PC_R34','NB_PKS_60PC_MW', \
              #'NB_PKS_60PC_YSLP','NB_PKS_70PC_SHP','NB_PKS_70PC_RMW','NB_PKS_70PC_R34','NB_PKS_70PC_MW','NB_PKS_70PC_YSLP']

varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in var_labels]

nan_ind,varlist = remove_nan_samples(varlist)
imgIDs_nonan = imgIDs[nan_ind==0]

###      images à enlever     ###
#img_names_delete = ['RS2__OWI_CC_20150803T152928_20150803T153044_39860_E0BF0']
exclude_IDs = [np.where(data.VAR_ID==ii)[0][0]/len(variable_names) for ii in img_names_delete if (len(np.where(data.VAR_ID==ii)[0])>0)]


varlist = np.array(varlist)

if deal_outl == 1:
    varlist = np.delete(varlist,exclude_IDs,1)


varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in var_labels]
var_labels_plots = [data.VAR_LONG_NAME[data.VAR_NAME == i].tolist()[0] for i in var_labels]

' inds_vars_classif : numbers of variables to be classed '

inds_vars_classif = [0,1,2,3,4,5,6,7]
#inds_vars_classif = [5,7,10,12,15,17,20,22,23,24]
' inds_vars_delete : for each variable, variables to be ignored for classification '
i_end = 40

inds_vars_classifiers = [np.delete(np.arange(8,i_end),3),np.delete(np.arange(8,i_end),3),np.delete(np.arange(8,i_end),3),
                         np.delete(np.arange(8,i_end),3),np.delete(np.arange(8,i_end),3),np.delete(np.arange(8,i_end),3),
                         np.delete(np.arange(8,i_end),3),np.delete(np.arange(8,i_end),3)]
        #inds_vars_classifiers = [[26,27,28,29,30,31,32,33,34,35],[26,27,28,29,30,31,32,33,34,35],[26,27,28,29,30,31,32,33,34,35],
#                         [26,27,28,29,30,31,32,33,34,35],[26,27,28,29,30,31,32,33,34,35],[26,27,28,29,30,31,32,33,34,35],
#                         [26,27,28,29,30,31,32,33,34,35],[26,27,28,29,30,31,32,33,34,35],[26,27,28,29,30,31,32,33,34,35],
#                         [26,27,28,29,30,31,32,33,34,35]]
#inds_vars_classifiers = [[26,27,28,29,30],[26,27,28,29,30],[26,27,28,29,30],
#                         [26,27,28,29,30],[26,27,28,29,30],[26,27,28,29,30],
#                         [26,27,28,29,30],[26,27,28,29,30],[26,27,28,29,30],
#                         [26,27,28,29,30]]

#file_out='all_img_vars_vs_intens_cats',
make_classif(varlist,var_labels,var_labels_plots,imgIDs,outpath,inds_vars_classif,inds_vars_classifiers,deal_outl=False,classif_groups='amplitude',\
             model_names=['Linear','Gaussian'],cmap_classes='coolwarm',rmv_center_classes=True,file_out='all_img_vars_vs_intens_cats+rd',n_classes=3,fracs=[0.,0.33,0.66,1.])

#make_classif(varlist,var_labels,var_labels_plots,imgIDs,outpath,inds_vars_classif,inds_vars_delete,deal_outl=False,classif_groups='amplitude',\
#             model_names=['Linear','Gaussian'],n_classes=3,cmap_classes='coolwarm',rmv_center_classes=False)

