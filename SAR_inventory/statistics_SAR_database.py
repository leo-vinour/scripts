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


processing_name = 'mean_div_signal_for_fft'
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
dates_shear_allvalues = np.squeeze(nc.variables['shear_dates'][:])
shear_allvalues = np.squeeze(nc.variables['shear_values'][:])
sst_100s = np.squeeze(nc.variables['SST_R100km'][:])
sst_200s = np.squeeze(nc.variables['SST_R200km'][:])
cw_100s  = np.squeeze(nc.variables['CW_R100km'][:])
cw_200s = np.squeeze(nc.variables['CW_R200km'][:])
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



int_rate_bt = []
int_rate_smth_bt = []
int_rate_rate_bt = []
int_rate_rate_smth_bt = []
int_rate_bt_6ha = []
int_rate_bt_6hp = []
int_rate_smth_bt_6ha = []
int_rate_smth_bt_6hp = []
int_rate_rate_bt_6ha = []
int_rate_rate_bt_6hp = []
int_rate_rate_smth_bt_6ha = []
int_rate_rate_smth_bt_6hp = []
int_rate_bt_12ha = []
int_rate_bt_12hp = []
int_rate_smth_bt_12ha = []
int_rate_smth_bt_12hp = []
int_rate_rate_bt_12ha = []
int_rate_rate_bt_12hp = []
int_rate_rate_smth_bt_12ha = []
int_rate_rate_smth_bt_12hp = []
mean_int_rate_var = []
mean_int_rate_smth_var = []
dtime_windpeak_bt = []
int_phase_bt = []

for i in range(0,len(int_vec_bt)):
    spd = int_vec_bt[i][int_vec_bt[i].mask==False]
    if len(spd) > 6:
        order=min(1,len(spd)/3-1)
        spd_smth = smth_butter(spd,order,0.15,per_bool=False)
    else:
        spd_smth=spd
    date_acq = dates[i]

    time_bt = np.array([datetime.datetime.strptime(ii,'%Y/%m/%d, %H:%M:%S') for ii in times[i][int_vec_bt[i].mask==False]])
    spd_slp = np.gradient(spd)/np.gradient([i.total_seconds() for i in (time_bt-time_bt[0])])*3600*24
    spd_slp_slp = np.gradient(spd_slp)/np.gradient([i.total_seconds() for i in (time_bt-time_bt[0])])*3600*24
    spd_slp_smth = np.gradient(spd_smth)/np.gradient([i.total_seconds() for i in (time_bt-time_bt[0])])*3600*24
    spd_slp_slp_smth = np.gradient(spd_slp_smth)/np.gradient([i.total_seconds() for i in (time_bt-time_bt[0])])*3600*24
    spd_slp_t = np.interp((date_acq-time_bt[0]).total_seconds(), [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd_slp)
    spd_slp_smth_t = np.interp((date_acq-time_bt[0]).total_seconds(), [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd_slp_smth)
    spd_slp_slp_t = np.interp((date_acq-time_bt[0]).total_seconds(), [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd_slp_slp)
    spd_slp_slp_smth_t = np.interp((date_acq-time_bt[0]).total_seconds(), [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd_slp_slp_smth)
    spd_slp_t_6ha = np.interp((date_acq-datetime.timedelta(hours=6)-time_bt[0]).total_seconds(), [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd_slp)
    spd_slp_t_6hp = np.interp((date_acq+datetime.timedelta(hours=6)-time_bt[0]).total_seconds(), [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd_slp)
    spd_slp_slp_t_6ha = np.interp((date_acq-datetime.timedelta(hours=6)-time_bt[0]).total_seconds(), [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd_slp_slp)
    spd_slp_slp_t_6hp = np.interp((date_acq+datetime.timedelta(hours=6)-time_bt[0]).total_seconds(), [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd_slp_slp)
    spd_slp_smth_t_6ha = np.interp((date_acq-datetime.timedelta(hours=6)-time_bt[0]).total_seconds(), [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd_slp_smth)
    spd_slp_smth_t_6hp = np.interp((date_acq+datetime.timedelta(hours=6)-time_bt[0]).total_seconds(), [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd_slp_smth)
    spd_slp_slp_smth_t_6ha = np.interp((date_acq-datetime.timedelta(hours=6)-time_bt[0]).total_seconds(), [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd_slp_slp_smth)
    spd_slp_slp_smth_t_6hp = np.interp((date_acq+datetime.timedelta(hours=6)-time_bt[0]).total_seconds(), [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd_slp_slp_smth)
    spd_slp_t_12ha = np.interp((date_acq-datetime.timedelta(hours=12)-time_bt[0]).total_seconds(), [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd_slp)
    spd_slp_t_12hp = np.interp((date_acq+datetime.timedelta(hours=12)-time_bt[0]).total_seconds(), [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd_slp)
    spd_slp_slp_t_12ha = np.interp((date_acq-datetime.timedelta(hours=12)-time_bt[0]).total_seconds(), [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd_slp_slp)
    spd_slp_slp_t_12hp = np.interp((date_acq+datetime.timedelta(hours=12)-time_bt[0]).total_seconds(), [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd_slp_slp)
    spd_slp_smth_t_12ha = np.interp((date_acq-datetime.timedelta(hours=12)-time_bt[0]).total_seconds(), [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd_slp_smth)
    spd_slp_smth_t_12hp = np.interp((date_acq+datetime.timedelta(hours=12)-time_bt[0]).total_seconds(), [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd_slp_smth)
    spd_slp_slp_smth_t_12ha = np.interp((date_acq-datetime.timedelta(hours=12)-time_bt[0]).total_seconds(), [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd_slp_slp_smth)
    spd_slp_slp_smth_t_12hp = np.interp((date_acq+datetime.timedelta(hours=12)-time_bt[0]).total_seconds(), [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd_slp_slp_smth)
    spd_slp_mean_ha_t = np.mean(np.interp([(date_acq+datetime.timedelta(hours=tt)-time_bt[0]).total_seconds() for tt \
                                in range(-24,0)], [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd_slp))
    spd_slp_mean_hp_t = np.mean(np.interp([(date_acq+datetime.timedelta(hours=tt)-time_bt[0]).total_seconds() for tt \
                                in range(1,25)], [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd_slp))
    spd_slp_mean_t = np.sign(spd_slp_mean_ha_t)*np.sign(spd_slp_mean_hp_t)*np.mean([np.abs(spd_slp_mean_ha_t),np.abs(spd_slp_mean_hp_t)])
    
    spd_slp_smth_mean_ha_t = np.mean(np.interp([(date_acq+datetime.timedelta(hours=tt)-time_bt[0]).total_seconds() for tt \
                                in range(-24,0)], [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd_slp_smth))
    spd_slp_smth_mean_hp_t = np.mean(np.interp([(date_acq+datetime.timedelta(hours=tt)-time_bt[0]).total_seconds() for tt \
                                in range(1,25)], [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd_slp_smth))
    spd_slp_smth_mean_t = np.sign(spd_slp_smth_mean_ha_t)*np.sign(spd_slp_smth_mean_hp_t)*np.mean([np.abs(spd_slp_smth_mean_ha_t),np.abs(spd_slp_smth_mean_hp_t)])
    
    if len(scp.signal.argrelextrema(spd_smth,np.greater)[0]) > 0:
        dt_windmax = (date-time_bt[scp.signal.argrelextrema(spd_smth,np.greater)[0]][np.argmin(np.abs(time_bt[scp.signal.argrelextrema\
                     (spd_smth,np.greater)[0]]-date))]).total_seconds()
    else:
        dt_windmax = None

    "Life cycle phase (fraction of Tacq/Life_span)"
    ndays_t = (date-time_bt[0]).total_seconds()/(time_bt[-1]-time_bt[0]).total_seconds()
    
#    " pressure intensification rate "
#    pres_slp = np.gradient(pres)/np.gradient([i.total_seconds() for i in (time-time[0])])*3600*24
#    "Translation Acceleration"
#    trspd_slp = np.gradient(trspd)/np.gradient([i.total_seconds() for i in (time-time[0])])*3600*24
    
    int_rate_bt.append(spd_slp_t)
    int_rate_smth_bt.append(spd_slp_smth_t)
    int_rate_rate_smth_bt.append(spd_slp_slp_smth_t)
    int_rate_rate_bt.append(spd_slp_slp_t)
    int_rate_bt_6ha.append(spd_slp_t_6ha)
    int_rate_bt_6hp.append(spd_slp_t_6hp)
    int_rate_rate_bt_6ha.append(spd_slp_slp_t_6ha)
    int_rate_rate_bt_6hp.append(spd_slp_slp_t_6hp)
    int_rate_smth_bt_6ha.append(spd_slp_smth_t_6ha)
    int_rate_smth_bt_6hp.append(spd_slp_smth_t_6hp)
    int_rate_rate_smth_bt_6ha.append(spd_slp_slp_smth_t_6ha)
    int_rate_rate_smth_bt_6hp.append(spd_slp_slp_smth_t_6hp)
    int_rate_bt_12ha.append(spd_slp_t_12ha)
    int_rate_bt_12hp.append(spd_slp_t_12hp)
    int_rate_rate_bt_12ha.append(spd_slp_slp_t_12ha)
    int_rate_rate_bt_12hp.append(spd_slp_slp_t_12hp)
    int_rate_smth_bt_12ha.append(spd_slp_smth_t_12ha)
    int_rate_smth_bt_12hp.append(spd_slp_smth_t_12hp)
    int_rate_rate_smth_bt_12ha.append(spd_slp_slp_smth_t_12ha)
    int_rate_rate_smth_bt_12hp.append(spd_slp_slp_smth_t_12hp)
    mean_int_rate_var.append(spd_slp_mean_t)
    mean_int_rate_smth_var.append(spd_slp_smth_mean_t)
    dtime_windpeak_bt.append(dt_windmax)
    int_phase_bt.append(ndays_t)
#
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

shear_day = np.array([])
shear_1day = np.array([])
shear_2days = np.array([])

for i in range(0,len(dates)):
    date = dates[i]
    dates_shear_allvalues[i] = np.array([datetime.datetime.strptime(ii,'%Y/%m/%d, %H:%M:%S') for ii in dates_shear_allvalues[i]])
    i_day = np.abs(dates_shear_allvalues[i]-date).argmin()
    i_1day = np.abs(dates_shear_allvalues[i]-(date-datetime.timedelta(days=1.))).argmin()
    i_2days = np.abs(dates_shear_allvalues[i]-(date-datetime.timedelta(days=2.))).argmin()
    shear_day = np.hstack((shear_day,shear_allvalues[i][i_day]))
    shear_1day = np.hstack((shear_1day,shear_allvalues[i][i_1day]))
    shear_2days = np.hstack((shear_2days,shear_allvalues[i][i_2days]))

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

var_exp_shp_even = np.sum(epks_shp[0::2],axis=0)
var_exp_shp_odd = np.sum(epks_shp[1::2],axis=0)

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

#for ii in range(0,len(chavas_profiles_scaled_alpha)):
#    fig = plt.figure(figsize=(4,4))
#    plt.plot(radius_vectors_km_scaled[ii],radial_profiles_scaled[ii],c='k',lw=4,label='SAR average azimuthal profile')
#    plt.plot(radius_vectors_km_scaled[ii],radial_profiles_scaled_ic[ii],c='y',lw=3,label='SAR inner-core profile')
#    plt.plot(radius_vectors_km_scaled[ii],chavas_profiles_scaled_alpha[ii],c='r',lw=3,ls='--',label='Chavas profile')
#    plt.legend(loc='lower right')
#    plt.xlim((0,radius_vectors_km_scaled[ii][radial_profiles_scaled_ic[ii].argmax()]*5))    
#    plt.ylim((0,np.max(radial_profiles_scaled[ii])+5))
#    plt.grid(True)
#    safe = imgIDs[ii]
#    sat_img = safe[0:2]
#    if sat_img == 'S1':
#        sat_img = 'S1'
#    else:
#        sat_img='RS2'
#    path_img = path_out_proc+sat_img+'/plots/'+safe+'/'
#    if not os.path.isdir(path_img):
#        os.system('mkdir -p '+path_img)
#    plt.savefig(path_img+'radial_profile_comp_chavas_'+safe+'.png')
#    plt.close(fig)

    
#rmse_windspeed = 
#,mean_rotation,np.abs(mean_rotation)

neutral_var = windmaxs_bt*0+10
random_val = np.random.normal(size=len(windmaxs_bt))
variables = [imgIDs,neutral_var,cycnames,dates,years,basins,windmaxs_bt,lats_eye_bt,categories,
             pmins_bt,rmws_bt,np.log(rmws_bt),trspds_bt,int_rate_bt,np.abs(int_rate_bt),int_rate_bt_12ha,int_rate_bt_12hp,
             int_rate_bt_6ha,int_rate_bt_6hp,int_rate_rate_bt,int_rate_rate_bt_12ha,
             int_rate_rate_bt_12hp,int_rate_rate_bt_6ha,
             int_rate_rate_bt_6hp,int_rate_smth_bt,int_rate_smth_bt_12ha,int_rate_smth_bt_12hp,
             int_rate_smth_bt_6ha,int_rate_smth_bt_6hp,
             int_rate_rate_smth_bt,int_rate_rate_smth_bt_6ha,
             int_rate_rate_smth_bt_6hp,np.abs(int_rate_bt_6ha),
             int_rate_rate_smth_bt_12ha,int_rate_rate_smth_bt_12hp,np.abs(int_rate_bt_12ha),
             np.abs(int_rate_smth_bt),np.abs(int_rate_rate_smth_bt),
             mean_int_rate_var,mean_int_rate_smth_var,dtime_windpeak_bt,
             int_phase_bt,sst_100s,sst_200s,cw_100s,cw_200s,lons_eye,lats_eye,np.abs(lats_eye),windmaxs_sar,V1,R1,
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
             std_wn_2D,mean_nbcomp_expvar,std_nbcomp_expvar,shear_2days,
             np.abs(shear_2days),np.log(np.abs(shear_2days)),shear_1day,np.abs(shear_1day),np.log(np.abs(shear_1day)),epks_shp[1],
             epks_shp[2],epks_shp[3],epks_shp[4],epks_shp[5],epks_mw[1],epks_mw[2],epks_mw[3],epks_mw[4],epks_mw[5],
             epks_rmw[1],epks_rmw[2],epks_rmw[3],epks_rmw[4],epks_rmw[5],
             epks_yslp[1],epks_yslp[2],epks_yslp[3],epks_yslp[4],epks_yslp[5],diff_wn1,
             avg_eye_wind/windmaxs_sar,var_eye_wind,random_val]

variable_names = ['ID','NEUTRAL','EVENT','DATE','YEAR','BASIN','MAXWIND_BT','LAT_BT','CAT',
                  'PMIN_BT','RMW_BT','LOG_RMW_BT','TRSPD','INT_RATE','ABS_INT_RATE',
                  'INT_RATE_-2H','INT_RATE_+2H','INT_RATE_-6H','INT_RATE_+6H',
                  'INT_RATE_RATE','INT_RATE_RATE_-2H','INT_RATE_RATE_+2H','INT_RATE_RATE_-6H','INT_RATE_RATE_+6H',
                  'INT_RATE_SMTH','INT_RATE_SMTH_-2H','INT_RATE_SMTH_+2H','INT_RATE_SMTH_-6H','INT_RATE_SMTH_+6H',
                  'INT_RATE_RATE_SMTH',
                  'INT_RATE_RATE_SMTH_-2H','INT_RATE_RATE_SMTH_+2H','ABS_INT_RATE_-2H',
                  'INT_RATE_RATE_SMTH_-6H','INT_RATE_RATE_SMTH_+6H','ABS_INT_RATE_-6H',
                  'ABS_INT_RATE_SMTH','ABS_INT_RATE_RATE_SMTH',
                  'MEAN_INT_RATE_VAR','MEAN_INT_RATE_SMTH_VAR',
                  'DTIME_WINDPK','INT_PHASE','SST_100',
                  'SST_200','CW_100','CW_200','LON','LAT','ABS_LAT',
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
                  'SHEAR_2DAYS','ABS_SHEAR_2DAYS','LOG_ABS_SHEAR_2DAYS','SHEAR_1DAY',
                  'ABS_SHEAR_1DAY','LOG_ABS_SHEAR_1DAY','SHP_WN1','SHP_WN2','SHP_WN3','SHP_WN4','SHP_WN5',
                  'MW_WN1','MW_WN2','MW_WN3','MW_WN4','MW_WN5','RMW_WN1','RMW_WN2','RMW_WN3','RMW_WN4','RMW_WN5',
                  'YSLP_WN1','YSLP_WN2','YSLP_WN3','YSLP_WN4','YSLP_WN5','MIN_MAX_WN1','FRACTION_EYE_WIND','VAR_EYE_WIND','RANDOM']

variable_long_names = ['Image ID','Neutral','Event name','Event date','Year','Basin',
                       'Max. Wind Speed ($m.s^{-1}$, from b.-t.)','Latitude (from b.t.)',
                       'Category (Saffir-Simpson scale)','Minimum Pressure (hPa, from b.-t.)',
                       'Radius of Maximum Wind (km, from b.-t.)','Logarithm of Radius of Maximum Wind (km, from b.-t.)',
                       'Translation speed ($m.s^{-1}$, from b.-t.)','Intensification rate ($m.s^{-1}.day^{-1}$)','Absolute Intensification rate ($m.s^{-1}.day^{-1}$)',
                       'Intensification rate at d-12h ($m.s^{-1}.day^{-1}$)','Intensification rate at d+12h ($m.s^{-1}.day^{-1}$)',
                       'Intensification rate at d-6h ($m.s^{-1}.day^{-1}$)','Intensification rate at d+6h ($m.s^{-1}.day^{-1}$)',
                       'Intensification second derivative','Intensification second derivative at d-12h','Intensification second derivative at d+12h',
                       'Intensification second derivative at d-6h','Intensification second derivative at d+6h',
                       'Smoothed intensification rate ($m.s^{-1}.day^{-1}$)','Smoothed intensification rate at d-12h ($m.s^{-1}.day^{-1}$)','Smoothed intensification rate at d+12h ($m.s^{-1}.day^{-1}$)',
                       'Smoothed intensification rate at d-6h ($m.s^{-1}.day^{-1}$)','Smoothed intensification rate at d+6h ($m.s^{-1}.day^{-1}$)',
                       'Smoothed intensification second derivative','Smoothed intensification second derivative at d-12h','Smoothed intensification second derivative at d+12h',
                       'Absolute Intensification rate at d-12h','Smoothed intensification second derivative at d-6h','Smoothed intensification second derivative at d+6h',
                       'Absolute Intensification rate at d-6h',
                       'Absolute Smoothed intensification rate ($m.s^{-1}.day^{-1}$)','Absolute Smoothed intensification second derivative',
                       'Intensification Rate Variation Around Acquisition','Smoothed Intensification Rate Variation Around Acquisition',
                       'Time between acquisition and closest intensity peak (s)',
                       'Fraction of life cycle','SST (100 km radius)','SST (200 km radius)',
                       'Cold Wake (100 km radius)','Cold Wake (200 km radius)','TC center longitude','TC center latitude','Absolute TC center latitude',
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
                       'Max. wind variance','dV/dR variance','Inverse of eye shape variance','Inverse of RMW variance','Inverse of R34 variance',
                       'Inverse of Max. wind variance','Inverse of dV/dR variance','Logarithm of eye shape variance','Logarithm of RMW variance','Logarithm of R34 variance',
                       'Logarithm of Max. wind variance','Logarithm of dV/dR variance',
                       'Wave-number 1 mean explained variance',
                       'Wave-number 2 mean explained variance','Wave-number 3 mean explained variance',
                       'Wave-number 4 mean explained variance','Wave-number 5 mean explained variance',
                       'Wave-number 6 mean explained variance','Wave-number 7 mean explained variance',
                       'Wave-number 8 mean explained variance','Wave-number 9 mean explained variance',
                       'Wave-number 10 mean explained variance','Average dominant wave number on the wind field',
                       'Standard deviation of dominant wavenumbers','Average number of components explaining 90% of the variance',
                       'Standard deviation of number of components exp. 90% of the variance',
                       'Vertical wind shear 2 days before TC passage','Absolute vertical wind shear 2 days before TC passage',
                       'Logarithm of Absolute vertical wind shear 2 days before TC passage','Vertical wind shear 1 day before TC passage',
                       'Absolute vertical wind shear 1 day before TC passage','Logarithm of Absolute vertical wind shear 1 day before TC passage',
                       'Eye Shape Wave-number 1 explained variance','Eye Shape Wave-number 2 explained variance',
                       'Eye Shape Wave-number 3 explained variance','Eye Shape Wave-number 4 explained variance',
                       'Eye Shape Wave-number 5 explained variance','Max. Wind Wave-number 1 explained variance','Max. Wind Wave-number 2 explained variance',
                       'Max. Wind Wave-number 3 explained variance','Max. Wind Wave-number 4 explained variance',
                       'Max. Wind Wave-number 5 explained variance','RMW Wave-number 1 explained variance','RMW Wave-number 2 explained variance',
                       'RMW Wave-number 3 explained variance','RMW Wave-number 4 explained variance',
                       'RMW Wave-number 5 explained variance','dV/dR Wave-number 1 explained variance','dV/dR Wave-number 2 explained variance',
                       'dV/dR Wave-number 3 explained variance','dV/dR Wave-number 4 explained variance',
                       'dV/dR Wave-number 5 explained variance','Wind range in WN 1 at RMW',
                       'Wind Speed in the eye w.r.t. Max. Wind','Variance of wind speed in the eye ($m.s^{-1}$)','Random values']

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

img_names_delete = np.array(['S1A_IW_OWIH_CC_20180421T063953_20180421T064029_021561_02528B',
                    'S1A_EW_OWIH_CC_20181005T192200_20181005T192500_024005_029F65',
                    'S1B_EW_OWIH_CC_20180208T001605_20180208T001805_009524_011249',
                    'S1A_IW_OWIH_CC_20181017T011247_20181017T011402_024169_02A4C5',
                    'S1A_EW_OWIH_CC_20160920T092323_20160920T092627_013134_014DC9',
                    'S1A_IW_OWIH_CC_20180107T021126_20180107T021241_020042_022264',
                    'S1A_IW_OWIH_CC_20180823T093905_20180823T093959_023372_028AED',
                    'S1A_EW_OWIH_CC_20180914T170504_20180914T170647_023697_029545',
                    'S1A_IW_OWIH_CC_20180806T011151_20180806T011245_023119_0282CD',
                    'S1B_IW_OWIH_CC_20180912T042156_20180912T042314_012677_017649',
                    'S1B_EW_OWIH_CC_20180120T020305_20180120T020607_009248_01093D',
                    'S1B_EW_OWIH_CC_20181004T093511_20181004T093712_013001_018034',
                    'S1A_EW_OWIH_CC_20180724T205502_20180724T205706_022941_027D46',
                    'S1A_EW_OWIH_CC_20160923T222132_20160923T222431_013186_014F7C',
                    'S1A_EW_OWIH_CC_20160829T203410_20160829T203714_012820_01437E',
                    'S1A_IW_OWIH_CC_20180616T004702_20180616T004817_022375_026C31',
                    'S1B_IW_OWIH_CC_20180929T092801_20180929T092916_012928_017E09',
                    'S1B_EW_OWIH_CC_20180829T151110_20180829T151216_012479_01703D',
                    'S1B_EW_OWIH_CC_20181006T095207_20181006T095411_013030_01811B',
                    'S1A_EW_OWIH_CC_20180812T172848_20180812T173053_023216_0285E5',
                    'RS2__OWI_CC_20180308T012408_20180308T012739_53400_9C4C8',
                    'RS2__OWI_CC_20150801T072303_20150801T072419_39827_E0BEB',
                    'RS2__OWI_CC_20150803T152928_20150803T153044_39860_E0BF0',
                    'RS2__OWI_CC_20160925T092440_20160925T092703_45845_28142',
                    'RS2__OWI_CC_20151023T124550_20151023T124825_41016_2D9AB',
                    'RS2__OWI_CC_20160825T093014_20160825T093130_45402_BDC5F',
                    'RS2__OWI_CC_20150510T215025_20150510T215141_38649_BDBE0'])


exclude_IDs = [np.where(data.VAR_ID==ii)[0][0]/len(variable_names) for ii in img_names_delete if (len(np.where(data.VAR_ID==ii)[0])>0)]



varlist = np.array(varlist)

if deal_outl == 1:
    varlist = np.delete(varlist,exclude_IDs,1)

#%%
from scipy.stats import linregress

# make plots for article

variables_plots = np.array(['LOG_MAXWND_%_RMW','LOG_YSLP'])
varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in variables_plots]
varnames_plot = [np.array(data.VAR_LONG_NAME[data.VAR_NAME == i])[0] for i in variables_plots]
varlist = np.array(varlist)

if deal_outl == 1:
    varlist = np.delete(varlist,exclude_IDs,1)
#    
## Evaluate a gaussian kde on a regular grid of nbins x nbins over data extents
#fig,ax = plt.subplots(figsize=(5,5))
#
#x, y = np.array(varlist[0]), np.array(varlist[1])
#ax.plot(x,y,'o',c='crimson',mec='k',zorder=2,alpha=0.8)
#lims_x = ax.get_xlim()
#lims_y = ax.get_ylim()
#nbins=300
#k = kde.gaussian_kde([x,y])
#xi, yi = np.mgrid[min(lims_x[0],lims_y[0]):max(lims_x[1],lims_y[1]):nbins*1j, min(lims_x[0],lims_y[0]):max(lims_x[1],lims_y[1]):nbins*1j]
##0:((x.max()+10)-(x.max()+10)%10):nbins*1j, 0:((y.max()+10)-(y.max()+10)%10):nbins*1j]  #np.mgrid[x.min():x.max():nbins*1j, y.min():y.max():nbins*1j]
#zi = k(np.vstack([xi.flatten(), yi.flatten()]))
#
#plt.axis('equal')
## Make the plot
#ax.contourf(xi, yi, zi.reshape(xi.shape), cmap = 'pink_r')
#ax.plot([min(lims_x[0],lims_y[0]),max(lims_x[1],lims_y[1])],[min(lims_x[0],lims_y[0]),max(lims_x[1],lims_y[1])],'k',zorder=1)
#plt.grid(True)
#ax.set_xlabel(varnames_plot[0])
#ax.set_ylabel(varnames_plot[1])
#plt.xlim((xi.min(),xi.max()))
#plt.ylim((yi.min(),yi.max()))
##plt.ylim((0,((y.max()+10)-(y.max()+10)%10)))
#plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/scatter_plots/'+variables_plots[0]+'_'+variables_plots[1]+'.png')
#plt.close(fig)

log_x = True
log_y = True
linreg=True
variables_plots = np.array(['YSLP','VAR_MW'])
varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in variables_plots]
varnames_plot = [np.array(data.VAR_LONG_NAME[data.VAR_NAME == i])[0] for i in variables_plots]
varlist = np.array(varlist)

if deal_outl == 1:
    varlist = np.delete(varlist,exclude_IDs,1)

# Evaluate a gaussian kde on a regular grid of nbins x nbins over data extents
fig,ax = plt.subplots(figsize=(6,5.5))

x, y = np.array(varlist[0]), np.array(varlist[1])
var_color = []
if len(variables_plots)>2:
    var_color = varlist[2]
nbins=300

# Make the plot
if (not log_x) & (not log_y):
    k = gaussian_kde([x,y])
    ax.plot(x,y,'o',c='crimson',mec='k',zorder=2,alpha=0.8)
    lims_x = ax.get_xlim()
    lims_y = ax.get_ylim()
    xi, yi = np.mgrid[lims_x[0]:lims_x[1]:nbins*1j, lims_y[0]:lims_y[1]:nbins*1j]  #np.mgrid[x.min():x.max():nbins*1j, y.min():y.max():nbins*1j]
    zi = k(np.vstack([xi.flatten(), yi.flatten()]))
    ax.contourf(xi, yi, zi.reshape(xi.shape), cmap = 'pink_r')
if log_x & log_y:
    k = gaussian_kde([np.log(x),np.log(y)])
    if var_color == []:
        ax.scatter(x,y,c='gold',edgecolors='k',s=30,zorder=2,alpha=0.8)
    else:
        ax.scatter(x,y,c=var_color,s=30,edgecolors='k',alpha=0.8,cmap='gray')
    ax.set_xscale('log')
    ax.set_yscale('log')
    lims_x = ax.get_xlim()
    lims_y = ax.get_ylim()
    lims_x = (np.min(x)-np.min(x)/20,np.max(x)+np.max(x)/20)
    lims_y = (np.min(y)-np.min(y)/20,np.max(y)+np.max(y)/20)
    xi, yi = np.mgrid[lims_x[0]:lims_x[1]:nbins*1j, lims_y[0]:lims_y[1]:nbins*1j]  #np.mgrid[x.min():x.max():nbins*1j, y.min():y.max():nbins*1j]
    zi = k(np.vstack([np.log(xi.flatten()), np.log(yi.flatten())]))
    params = linregress(np.log(x),np.log(y))
    ax.contourf(xi, yi, zi.reshape(xi.shape), levels=np.linspace(np.min(zi.reshape(xi.shape)),np.max(zi.reshape(xi.shape)),20),cmap = 'BuGn',zorder=0)
    if linreg:
        ax.plot(x,np.exp(params.intercept+np.log(x)*params.slope),'k',lw=1,label='$R^{2}=%f$' % params.rvalue**2,zorder=10)
elif log_x:
    k = gaussian_kde([np.log(x),y])
    if var_color == []:
        ax.scatter(x,y,c='gold',edgecolors='k',s=30,zorder=2,alpha=0.8)
    else:
        ax.scatter(x,y,c=var_color,s=30,edgecolors='k',alpha=0.8,cmap='gray')
    ax.set_xscale('log')
    lims_x = (np.min(x)-np.min(x)/20*(np.max(x)-np.min(x)),np.max(x)+np.max(x)/20*(np.max(x)-np.min(x)))
    lims_y = ax.get_ylim()
    xi, yi = np.mgrid[lims_x[0]:lims_x[1]:nbins*1j, lims_y[0]:lims_y[1]:nbins*1j]  #np.mgrid[x.min():x.max():nbins*1j, y.min():y.max():nbins*1j]
    zi = k(np.vstack([np.log(xi.flatten()), yi.flatten()]))
    params = linregress(np.log(x),y)
    ax.contourf(xi, yi, zi.reshape(xi.shape), levels=np.linspace(np.min(zi.reshape(xi.shape)),np.max(zi.reshape(xi.shape)),20),cmap = 'BuGn',zorder=0)
    if linreg:
        ax.plot(x,params.intercept+np.log(x)*params.slope,'k',lw=1,label='$R^{2}=%f$' % params.rvalue**2,zorder=10)
elif log_y:
    k = gaussian_kde([x,np.log(y)])
    if var_color == []:
        ax.scatter(x,y,c='gold',edgecolors='k',s=30,zorder=2,alpha=0.8)
    else:
        ax.scatter(x,y,c=var_color,s=30,edgecolors='k',alpha=0.8,cmap='gray')
    ax.set_yscale('log')
    lims_x = ax.get_xlim()
    lims_y = (np.min(y)-np.min(y)/20*(np.max(y)-np.min(y)),np.max(y)+np.max(y)/20*(np.max(y)-np.min(y)))
    xi, yi = np.mgrid[lims_x[0]:lims_x[1]:nbins*1j, lims_y[0]:lims_y[1]:nbins*1j]  #np.mgrid[x.min():x.max():nbins*1j, y.min():y.max():nbins*1j]
    zi = k(np.vstack([xi.flatten(), np.log(yi.flatten())]))
    params = linregress(x,np.log(y))
    ax.contourf(xi, yi, zi.reshape(xi.shape), levels=np.linspace(np.min(zi.reshape(xi.shape)),np.max(zi.reshape(xi.shape)),20),cmap = 'BuGn',zorder=0)
    if linreg:
        ax.plot(x,np.exp(params.intercept+x*params.slope),'k',lw=1,label='$R^{2}=%f$' % params.rvalue**2,zorder=10)
plt.grid(True)
#plt.legend(fontsize=20,loc='upper right')
ax.set_xlabel(varnames_plot[0],fontsize=20)
ax.set_ylabel(varnames_plot[1],fontsize=20)
ax.tick_params(axis = 'both', which = 'major', labelsize = 22)
plt.tight_layout()
#plt.xlim((lims_x[0],lims_x[1]))
#plt.ylim((lims_y[0],lims_y[1]))
if len(variables_plots)==2:
    fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/scatter_plots/'+variables_plots[0]+'_'+variables_plots[1]
else:
    fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/scatter_plots/'+variables_plots[0]+'_'+variables_plots[1]+'_color_'+variables_plots[2]

if log_x:
    fl_out+='_log_x'
if log_y:
    fl_out+='_log_y'
if linreg:
    fl_out+='_linreg'
plt.savefig(fl_out+'.png')
plt.close(fig)

#%%


log_x = False
log_y = False
linreg=False
error_bars = True
saffsimp = True
variables_plots = np.array(['MAXWIND','RMW_AZIM_AVG'])
varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in variables_plots]
varnames_plot = [np.array(data.VAR_LONG_NAME[data.VAR_NAME == i])[0] for i in variables_plots]
varlist = np.array(varlist)

if deal_outl == 1:
    varlist = np.delete(varlist,exclude_IDs,1)
    nan_ind,varlist = remove_nan_samples(varlist)

varlist = np.array(varlist)

# Evaluate a gaussian kde on a regular grid of nbins x nbins over data extents
fig,ax = plt.subplots(figsize=(10,10))

x, y = np.array(varlist[0]), np.array(varlist[1])
var_color = []
if len(variables_plots)>2:
    var_color = np.abs(varlist[2])
nbins=300

# Make the plot
if (not log_x) & (not log_y):
    k = gaussian_kde([x,y])
    if var_color == []:
        ax.scatter(x,y,c='gold',edgecolors='k',s=30,zorder=2,alpha=0.8)
    else:
        ax.scatter(x,y,c=var_color,s=30,edgecolors='k',alpha=0.8,cmap='gray')
    lims_x = ax.get_xlim()
    lims_y = ax.get_ylim()
    xi, yi = np.mgrid[lims_x[0]:lims_x[1]:nbins*1j, lims_y[0]:lims_y[1]:nbins*1j]  #np.mgrid[x.min():x.max():nbins*1j, y.min():y.max():nbins*1j]
    zi = k.pdf(np.vstack([xi.flatten(), yi.flatten()]))
    if not error_bars:
        ax.contourf(xi, yi, zi.reshape(xi.shape), levels=np.linspace(zi.min(),zi.max(),20),cmap = 'YlGnBu')
    else:
        binned_mean = scp.stats.binned_statistic(x,y,'mean',10)
        binned_std = scp.stats.binned_statistic(x,y,'std',10)
        x_bin = (binned_mean.bin_edges[:-1]+binned_mean.bin_edges[1:])/2
        y_bin = binned_mean.statistic
        ax.plot(x_bin,y_bin,c='k')
        plt.fill_between(x_bin, y_bin-binned_std.statistic, y_bin+binned_std.statistic,color='gray',alpha=0.3)
if log_x & log_y:
    k = gaussian_kde([np.log(x),np.log(y)])
    if var_color == []:
        ax.scatter(x,y,c='gold',edgecolors='k',s=30,zorder=2,alpha=0.8)
    else:
        ax.scatter(x,y,c=var_color,s=30,edgecolors='k',alpha=0.8,cmap='gray')
    ax.set_xscale('log')
    ax.set_yscale('log')
    lims_x = (np.min(x)-np.min(x)/20,np.max(x)+np.max(x)/20)
    lims_y = (np.min(y)-np.min(y)/20,np.max(y)+np.max(y)/20)
    xi, yi = np.mgrid[lims_x[0]:lims_x[1]:nbins*1j, lims_y[0]:lims_y[1]:nbins*1j]  #np.mgrid[x.min():x.max():nbins*1j, y.min():y.max():nbins*1j]
    zi = k(np.vstack([np.log(xi.flatten()), np.log(yi.flatten())]))
    params = linregress(np.log(x),np.log(y))
    ax.contourf(xi, yi, zi.reshape(xi.shape), levels=np.linspace(np.min(zi.reshape(xi.shape)),np.max(zi.reshape(xi.shape)),20),cmap = 'BuGn',zorder=0)
    if linreg:
        ax.plot(x,np.exp(params.intercept+np.log(x)*params.slope),'k',lw=1,label='$R^{2}=%f$' % params.rvalue**2,zorder=10)
elif log_x:
    k = gaussian_kde([np.log(x),y])
    if var_color == []:
        ax.scatter(x,y,c='gold',edgecolors='k',s=30,zorder=2,alpha=0.8)
    else:
        ax.scatter(x,y,c=var_color,s=30,edgecolors='k',alpha=0.8,cmap='gray')
    ax.set_xscale('log')
    lims_x = (np.min(x)-np.min(x)/20*(np.max(x)-np.min(x)),np.max(x)+np.max(x)/20*(np.max(x)-np.min(x)))
    lims_y = ax.get_ylim()
    xi, yi = np.mgrid[lims_x[0]:lims_x[1]:nbins*1j, lims_y[0]:lims_y[1]:nbins*1j]  #np.mgrid[x.min():x.max():nbins*1j, y.min():y.max():nbins*1j]
    zi = k(np.vstack([np.log(xi.flatten()), yi.flatten()]))
    ax.contourf(xi, yi, zi.reshape(xi.shape), levels=np.linspace(np.min(zi.reshape(xi.shape)),np.max(zi.reshape(xi.shape)),20),cmap = 'BuGn',zorder=0)
    if linreg:
        params = linregress(np.log(x),y)
        ax.plot(x,params.intercept+np.log(x)*params.slope,'k',lw=1,label='$R^{2}=%f$' % params.rvalue**2,zorder=10)
elif log_y:
    k = gaussian_kde([x,np.log(y)])
    if var_color == []:
        ax.scatter(x,y,c='gold',edgecolors='k',s=30,zorder=2,alpha=0.8)
    else:
        ax.scatter(x,y,c=var_color,s=30,edgecolors='k',alpha=0.8,cmap='gray')
    ax.set_yscale('log')
    lims_x = ax.get_xlim()
    lims_y = (np.min(y)-np.min(y)/100,np.max(y)+np.max(y)/100)
    xi, yi = np.mgrid[lims_x[0]:lims_x[1]:nbins*1j, lims_y[0]:lims_y[1]:nbins*1j]  #np.mgrid[x.min():x.max():nbins*1j, y.min():y.max():nbins*1j]
    zi = k(np.vstack([xi.flatten(), np.log(yi.flatten())]))
    ax.contourf(xi, yi, zi.reshape(xi.shape), levels=np.linspace(np.min(zi.reshape(xi.shape)),np.max(zi.reshape(xi.shape)),20),cmap = 'BuGn',zorder=0)
    if linreg:
        params = linregress(x,np.log(y))
        ax.plot(x,np.exp(params.intercept+x*params.slope),'k',lw=1,label='$R^{2}=%f$' % params.rvalue**2,zorder=10)
plt.grid(True)
if saffsimp:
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

#plt.legend(fontsize=20,loc='upper right')
ax.set_xlabel(varnames_plot[0],fontsize=20)
ax.set_ylabel(varnames_plot[1],fontsize=20)
ax.tick_params(axis = 'both', which = 'major', labelsize = 22)
plt.tight_layout()
#plt.xlim((lims_x[0],lims_x[1]))
#plt.xlim((-20,20))
#plt.ylim((lims_y[0],lims_y[1]))
if len(variables_plots)==2:
    fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/scatter_plots/'+variables_plots[0]+'_'+variables_plots[1]
else:
    fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/scatter_plots/'+variables_plots[0]+'_'+variables_plots[1]+'_color_'+variables_plots[2]

if log_x:
    fl_out+='_log_x'
if log_y:
    fl_out+='_log_y'
if linreg:
    fl_out+='_linreg'
if error_bars:
    fl_out+='_error-bars'
plt.savefig(fl_out+'.png')
plt.close(fig)


#%%

variables_plots = np.array(['MAXWIND','OC_ADJUST_POWER','RMW'])
varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in variables_plots]
varnames_plot = [np.array(data.VAR_LONG_NAME[data.VAR_NAME == i])[0] for i in variables_plots]
varlist = np.array(varlist)

if deal_outl == 1:
    varlist = np.delete(varlist,exclude_IDs,1)
    nan_ind,varlist = remove_nan_samples(varlist)

varlist = np.array(varlist)

var_secondary = variables_plots[2]

if var_secondary=='MAXWIND':
    saffsimp_sec=True
    cats_sec = 50.
    labels_cats_sec = np.array(['< Cat. 3','> Cat.3'])
    colors_vars_sec = np.array(['lightyellow','firebrick'])
elif var_secondary=='RMW':
    saffsimp_sec=False
    cats_sec = 30.
    labels_cats_sec = np.array(['< 30','> 30'])
    cmap_sec = mpl.cm.get_cmap('YlOrBr')
    colors_vars_sec = np.array([cmap_sec((float(ii)/(len(labels_cats_sec)))/(float(len(labels_cats_sec)-1)/len(labels_cats_sec))) for ii in range(0,(len(labels_cats_sec)))])
    colors_vars_sec = np.array(['turquoise','red'])

inds_0 = np.where(varlist[2]<cats_sec)
inds_1 = np.where(varlist[2]>=cats_sec)

labels = ['log','linear','quadratic','third order']


x = varlist[0]
y = varlist[1]
x_0 = varlist[0][inds_0]
y_0 = varlist[1][inds_0]
x_1 = varlist[0][inds_1]
y_1 = varlist[1][inds_1]


def fct_log(t,a,b,c):
    return a*np.log(b*t)+c

def fct_lin(t,a,b):
    return a*t+b

def fct_quad(t,a,b,c):
    return a*t**2+b*t+c

def fct_thrd(t,a,b,c,d):
    return a*t**3+b*t**2+c*t+d

fcts = [fct_log,fct_lin,fct_quad,fct_thrd]

def app_func(fct,x,p,label):
    if label == 'log':
        return(fct(x,p[0],p[1],p[2]))
    elif label == 'linear':
        return(fct(x,p[0],p[1]))
    elif label == 'quadratic':
        return(fct(x,p[0],p[1],p[2]))
    elif label == 'third order':
        return(fct(x,p[0],p[1],p[2],p[3]))

for i in range(0,len(labels)):

    popt,pcov = scp.optimize.curve_fit(fcts[i],x,y)  
    popt_0,pcov_0 = scp.optimize.curve_fit(fcts[i],x_0,y_0)
    popt_1,pcov_1 = scp.optimize.curve_fit(fcts[i],x_1,y_1)
    perr = np.sqrt(np.diag(pcov))

    fig = plt.figure()
    x_vect = np.linspace(np.min(x),np.max(x),100)
    plt.plot(x,y,'o',ms=4,c='k',\
    label='Total : '+','.join(['p'+str(ii)+'='+'%.3f' %(popt[ii]) for ii in range(0,len(popt_1))]))
    plt.plot(x_vect,app_func(fcts[i],x_vect,popt,labels[i]),c='k')
    x_vect_0 = np.linspace(np.min(x_0),np.max(x_0),100)
    plt.plot(x_0,y_0,'o',ms=2,c=colors_vars_sec[0],\
    label=variables_plots[2]+labels_cats_sec[0]+' : '+','.join(['p'+str(ii)+'='+'%.3f' %(popt_0[ii]) for ii in range(0,len(popt_0))]))
    plt.plot(x_vect_0,app_func(fcts[i],x_vect_0,popt_0,labels[i]),c=colors_vars_sec[0])
    x_vect_1 = np.linspace(np.min(x_1),np.max(x_1),100)
    plt.plot(x_1,y_1,'o',ms=2,c=colors_vars_sec[-1],\
    label=variables_plots[2]+labels_cats_sec[1]+' : '+','.join(['p'+str(ii)+'='+'%.3f' %(popt_1[ii]) for ii in range(0,len(popt_1))]))
    plt.plot(x_vect_1,app_func(fcts[i],x_vect_1,popt_1,labels[i]),c=colors_vars_sec[-1])
    plt.title(labels[i])
    plt.legend()
    

#%%




groups_variables_variances = [['VAR_YSLP','VAR_SHP','VAR_RMW','VAR_MW'],['YSLP_WN1','SHP_WN1','RMW_WN1','MW_WN1'],['YSLP_WN2','SHP_WN2','RMW_WN2','MW_WN2'],\
                       ['YSLP_WN3','SHP_WN3','RMW_WN3','MW_WN3'],['YSLP_WN4','SHP_WN4','RMW_WN4','MW_WN4'],['YSLP_WN5','SHP_WN5','RMW_WN5','MW_WN5']]
names_groups = ['variances','wn1','wn2','wn3','wn4','wn5']
vars_absc = ['MAXWIND','RMW','INT_RATE_SMTH','INT_RATE_SMTH','ABS_INT_RATE','ABS_INT_RATE']
vars_secondary = ['RMW','MAXWIND','MAXWIND','RMW','MAXWIND','RMW']
for variables_variances in groups_variables_variances:
    for i in range(0,len(vars_absc)):
        var_absc = vars_absc[i]
        var_secondary = vars_secondary[i]
        if var_absc=='MAXWIND':
            saffsimp=True
            cats = np.array([32,42,49,58,70])
            labels_cats = np.array(['TS','Cat. 1','Cat. 2','Cat. 3','Cat. 4','Cat. 5'])
            colors_vars = np.array(['aqua','lightyellow','gold','darkorange','orangered','firebrick'])
        elif var_absc=='RMW':
            saffsimp=False
            cats = np.array([20,30,40])
            labels_cats = np.array(['0-20','20-30','30-40','>40'])
            cmap = mpl.cm.get_cmap('YlOrBr')
            colors_vars = np.array([cmap((float(ii)/(len(labels_cats)))/(float(len(labels_cats)-1)/len(labels_cats))) for ii in range(0,(len(labels_cats)))])
        elif var_absc=='INT_RATE_SMTH':
            saffsimp=False
            cats = [-10,-5,-1,1,5,10]
            labels_cats = ['<-10','-10 to -5','-5 to -1','-1 to 1','1 to 5','5 to 10','>10']
            cmap = mpl.cm.get_cmap('RdYlBu_r')
            colors_vars = np.array([cmap((float(ii)/(len(labels_cats)))/(float(len(labels_cats)-1)/len(labels_cats))) for ii in range(0,(len(labels_cats)))])
        elif var_absc=='ABS_INT_RATE':
            saffsimp=False
            cats = [1,5,10]
            labels_cats = ['<1','1 to 5','5 to 10','>10']
            cmap = mpl.cm.get_cmap('summer_r')
            colors_vars = np.array([cmap((float(ii)/(len(labels_cats)))/(float(len(labels_cats)-1)/len(labels_cats))) for ii in range(0,(len(labels_cats)))])
        error_bars = True
    
        if var_secondary=='MAXWIND':
            saffsimp_sec=True
            cats_sec = 50.
            labels_cats_sec = np.array(['< Cat. 3','> Cat.3'])
            colors_vars_sec = np.array(['lightyellow','firebrick'])
        elif var_secondary=='RMW':
            saffsimp_sec=False
            cats_sec = 30.
            labels_cats_sec = np.array(['< 30 km','> 30 km'])
            cmap_sec = mpl.cm.get_cmap('YlOrBr')
            colors_vars_sec = np.array([cmap_sec((float(ii)/(len(labels_cats_sec)))/(float(len(labels_cats_sec)-1)/len(labels_cats_sec))) for ii in range(0,(len(labels_cats_sec)))])

        error_bars = True
        variables_plots = [var_absc,var_secondary]
        [variables_plots.extend(variables_variances)]
        varlist = [data.VAR_VALUE[data.VAR_NAME == ii].tolist() for ii in variables_plots]
        varnames_plot = [np.array(data.VAR_LONG_NAME[data.VAR_NAME == ii])[0] for ii in variables_plots]
        varlist = np.array(varlist)
    
        if deal_outl == 1:
            varlist = np.delete(varlist,exclude_IDs,1)
        medians = []
        means = []
        stds = []
        x = varlist[0]
        inds_cats = []
        pc25s = []
        pc75s = []
        for iii in range(0,len(labels_cats)):
            if iii==0:
                indices = np.where(x<cats[iii])[0]
            elif iii == len(labels_cats)-1:
                indices = np.where(x>=cats[iii-1])[0]
            else:
                indices = np.where((x<cats[iii]) & (x>=cats[iii-1]))[0]
            inds_cats.append(indices)
            median_var = []
            mean_var = []
            std_var = []
            pc25 = []
            pc75 = []
            for var in varlist[2::]:
                y = np.array(var)
                median = np.nanmedian(y[indices])
                mean = np.nanmean(y[indices])
                std = np.nanstd(y[indices])
                percent_25 = np.percentile(y[indices],25)
                percent_75 = np.percentile(y[indices],75)
                median_var.append(median)
                mean_var.append(mean)
                std_var.append(std)
                pc25.append(percent_25)
                pc75.append(percent_75)
            medians.append(median_var)
            means.append(mean_var)
            stds.append(std_var)
            pc25s.append(pc25)
            pc75s.append(pc75)
    
        medians = np.array(medians)
        means = np.array(means)
        stds=np.array(stds)
        pc25s = np.array(pc25s)
        pc75s = np.array(pc75s)

        means_sec = []
        medians_sec = []
        stds_sec = []
        x = varlist[0]
        x_sec = varlist[1]
        inds_cats_sec = []
        pc25s_sec = []
        pc75s_sec = []
        for iii in range(0,len(labels_cats)):
            if iii==0:
                indices = [np.where((x<cats[iii]) & (x_sec<cats_sec))[0],np.where((x<cats[iii]) & (x_sec>=cats_sec))[0]]
            elif iii == len(labels_cats)-1:
                indices = [np.where((x>=cats[iii-1]) & (x_sec<cats_sec))[0],np.where((x>=cats[iii-1]) & (x_sec>=cats_sec))[0]]
            else:
                indices = [np.where((x<cats[iii]) & (x>=cats[iii-1]) & (x_sec<cats_sec))[0],np.where((x<cats[iii]) & (x>=cats[iii-1]) & (x_sec>=cats_sec))[0]]
            inds_cats_sec.append(indices)
            mean_wn = []
            median_wn = []
            std_wn = []
            pc25 = []
            pc75 = []
            for var in varlist[2::]:
                y = np.array(var)
                if len(indices[0])==0:
                    mean = [np.nan,np.nanmean(y[indices[1]])]
                    median = [np.nan,np.nanmedian(y[indices[1]])]
                    std = [np.nan,np.nanstd(y[indices[1]])]
                    percent_25 = [np.nan,np.percentile(y[indices[1]],25)]
                    percent_75 = [np.nan,np.percentile(y[indices[1]],75)]
                elif len(indices[1])==0:
                    mean = [np.nanmean(y[indices[0]]),np.nan]
                    median = [np.nanmedian(y[indices[0]]),np.nan]
                    std = [np.nanstd(y[indices[0]]),np.nan]
                    percent_25 = [np.percentile(y[indices[0]],25),np.nan]
                    percent_75 = [np.percentile(y[indices[0]],75),np.nan]
                else:
                    mean = [np.nanmean(y[indices[0]]),np.nanmean(y[indices[1]])]
                    median = [np.nanmedian(y[indices[0]]),np.nanmedian(y[indices[1]])]
                    std = [np.nanstd(y[indices[0]]),np.nanstd(y[indices[1]])]
                    percent_25 = [np.percentile(y[indices[0]],25),np.percentile(y[indices[1]],25)]
                    percent_75 = [np.percentile(y[indices[0]],75),np.percentile(y[indices[1]],75)]
                mean_wn.append(mean)
                median_wn.append(median)
                std_wn.append(std)
                pc25.append(percent_25)
                pc75.append(percent_75)
            means_sec.append(mean_wn)
            medians_sec.append(median_wn)
            stds_sec.append(std_wn)
            pc25s_sec.append(pc25)
            pc75s_sec.append(pc75)

        means_sec = np.array(means_sec)
        medians_sec = np.array(medians_sec)
        stds_sec=np.array(stds_sec)
        pc25s_sec = np.array(pc25s_sec)
        pc75s_sec = np.array(pc75s_sec)
        
        fig = plt.figure(figsize=(15,5)) #constrained_layout=True,
        gs = mpl.gridspec.GridSpec(nrows=1, ncols=len(medians[0]))
        widths = 1./len(medians)
        for ii in range(0,len(medians[0])):
            ax = fig.add_subplot(gs[0:1,ii:ii+1])
            ax.bar(np.arange(0,len(medians)),medians[:,ii],yerr=np.c_[medians[:,ii]-pc25s[:,ii],pc75s[:,ii]-medians[:,ii]].transpose(),\
                   color=colors_vars,edgecolor='k')#,label=labels_cats)
#            
#            if var_absc == 'MAXWIND':
#                legend = ax.legend(title = 'Max. Wind Speed (Saffir-Simpson scale)',fontsize='xx-large',loc='upper right',ncol=2,frameon=True,fancybox=True)    
#            else:
#                legend = ax.legend(title = varnames_plot[0],fontsize='xx-large',loc='upper right',ncol=2,frameon=True,fancybox=True)    
#            plt.setp(legend.get_title(),fontsize='xx-large',horizontalalignment='left')    
            #ax.vlines(x=np.arange(0,len(medians)),ymin=-100,ymax=100,lw=1,zorder=0)
            ax.tick_params(axis = 'both', which = 'major', labelsize = 15)
            if var_absc=='INT_RATE_SMTH':
                ax.set_xticks(np.arange(0,len(medians)))
            else:
                ax.set_xticks(np.arange(0,len(medians)))    
            if np.array(names_groups)[np.where(np.array(variables_variances)==np.array(groups_variables_variances))[0][0]]=='variances':
                if ii==0:
                    ax.set_ylabel('Variance of normed \nazimuthal signal',fontsize=20)
                #    ax.set_xlabel('                                                  '+varnames_plot[0],fontsize=20)
                ax.set_xticklabels(labels_cats,rotation=45)
                title = ax.set_title(' '.join(varnames_plot[ii+2].split(' ')[0:-1]),fontsize=20)
            else:
                if ii==0:
                    ax.set_ylabel('Percentage of WN'+varnames_plot[ii+2].split(' ')[-3]+'\nexplained variance (%)',fontsize=20)
                #    ax.set_xlabel('                                                      '+varnames_plot[0],fontsize=20)
                ax.set_xticklabels(labels_cats,rotation=45)
                title = ax.set_title(' '.join(varnames_plot[ii+2].split(' ')[0:-4]),fontsize=20)
            ax.grid(True)
            #ax.set_xlim((np.min(x),np.max(x)))
        plt.suptitle(varnames_plot[0],y=0.05,va='bottom',fontsize=20)
        plt.tight_layout()
        plt.subplots_adjust(bottom=0.3,left=0.11)
        fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/hist_side_varsabsc_'+variables_plots[0]+'_'+\
        np.array(names_groups)[np.where(np.array(variables_variances)==np.array(groups_variables_variances))[0][0]]+'_distrib_mean'
        plt.savefig(fl_out+'.png')
        plt.close(fig)
        

        fig = plt.figure(figsize=(15,5)) #constrained_layout=True,
        gs = mpl.gridspec.GridSpec(nrows=1, ncols=len(medians_sec[0]))
        widths = 1./len(medians_sec)
        for ii in range(0,len(medians_sec[0])):
            ax = fig.add_subplot(gs[0:1,ii:ii+1])
            ax.bar(np.arange(0,len(medians_sec)),medians_sec[:,ii,0],yerr=np.c_[medians_sec[:,ii,0]-pc25s_sec[:,ii,0],pc75s_sec[:,ii,0]-medians_sec[:,ii,0]].transpose(),\
                   color=colors_vars,edgecolor='k')
            ax.tick_params(axis = 'both', which = 'major', labelsize = 15)
        
            if var_absc=='INT_RATE_SMTH':
                ax.set_xticks(np.arange(0,len(medians_sec)))
            else:
                ax.set_xticks(np.arange(0,len(medians_sec)))
    
            if np.array(names_groups)[np.where(np.array(variables_variances)==np.array(groups_variables_variances))[0][0]]=='variances':
                if ii==0:
                    ax.set_ylabel('Variance of normed \nazimuthal signal',fontsize=20)
                ax.set_xticklabels(labels_cats,rotation=45)
                title = ax.set_title(' '.join(varnames_plot[ii+2].split(' ')[0:-1]),fontsize=20)
            else:
                if ii==0:
                    ax.set_ylabel('Percentage of WN'+varnames_plot[ii+1].split(' ')[-3]+'\nexplained variance (%)',fontsize=20)
                ax.set_xticklabels(labels_cats,rotation=45)
                title = ax.set_title(' '.join(varnames_plot[ii+2].split(' ')[0:-4]),fontsize=20)
            ax.grid(True)
        plt.suptitle(varnames_plot[0],y=0.05,va='bottom',fontsize=20)
        plt.tight_layout()
        plt.subplots_adjust(bottom=0.3,left=0.11)
        fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/hist_side_varsabsc_'+variables_plots[0]+'_'+\
        np.array(names_groups)[np.where(np.array(variables_variances)==np.array(groups_variables_variances))[0][0]]+'_distrib_mean_varsec_'+var_secondary+str(0)
        plt.savefig(fl_out+'.png')
        plt.close(fig)
        
        
        fig = plt.figure(figsize=(15,5)) #constrained_layout=True,
        gs = mpl.gridspec.GridSpec(nrows=1, ncols=len(medians_sec[0]))
        widths = 1./len(medians_sec)
        for ii in range(0,len(medians_sec[0])):
            ax = fig.add_subplot(gs[0:1,ii:ii+1])
            ax.bar(np.arange(0,len(medians_sec)),medians_sec[:,ii,1],yerr=np.c_[medians_sec[:,ii,1]-pc25s_sec[:,ii,1],pc75s_sec[:,ii,1]-medians_sec[:,ii,1]].transpose(),\
                   color=colors_vars,edgecolor='k')
            ax.tick_params(axis = 'both', which = 'major', labelsize = 15)
            if var_absc=='INT_RATE_SMTH':
                ax.set_xticks(np.arange(0,len(medians_sec)))
            else:
                ax.set_xticks(np.arange(0,len(medians_sec)))    
            if np.array(names_groups)[np.where(np.array(variables_variances)==np.array(groups_variables_variances))[0][0]]=='variances':
                if ii==0:
                    ax.set_ylabel('Variance of normed \nazimuthal signal',fontsize=20)
                ax.set_xticklabels(labels_cats,rotation=45)
                title = ax.set_title(' '.join(varnames_plot[ii+2].split(' ')[0:-1]),fontsize=20)
            else:
                if ii==0:
                    ax.set_ylabel('Percentage of WN'+varnames_plot[ii+2].split(' ')[-3]+'\nexplained variance (%)',fontsize=20)
                ax.set_xticklabels(labels_cats,rotation=45)
                title = ax.set_title(' '.join(varnames_plot[ii+2].split(' ')[0:-4]),fontsize=20)
            ax.grid(True)
        plt.suptitle(varnames_plot[0],y=0.05,va='bottom',fontsize=20)
        plt.tight_layout()
        plt.subplots_adjust(bottom=0.3,left=0.11)
        fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/hist_side_varsabsc_'+variables_plots[0]+'_'+\
        np.array(names_groups)[np.where(np.array(variables_variances)==np.array(groups_variables_variances))[0][0]]+'_distrib_mean_varsec_'+var_secondary+str(1)
        plt.savefig(fl_out+'.png')
        plt.close(fig)
        

variables_wns = ['YSLP','SHP','RMW','MW']
vars_absc = ['MAXWIND','RMW','INT_RATE_SMTH','INT_RATE_SMTH','ABS_INT_RATE','ABS_INT_RATE']
vars_secondary = ['RMW','MAXWIND','MAXWIND','RMW','MAXWIND','RMW']
for i in range(0,len(vars_absc)):
    var_absc = vars_absc[i]
    var_secondary = vars_secondary[i]
    if var_absc=='MAXWIND':
        saffsimp=True
        cats = np.array([32,42,49,58,70])
        labels_cats = np.array(['TS','Cat. 1','Cat. 2','Cat. 3','Cat. 4','Cat. 5'])
        colors_vars = np.array(['aqua','lightyellow','gold','darkorange','orangered','firebrick'])
    elif var_absc=='RMW':
        saffsimp=False
        cats = np.array([20,30,40])
        labels_cats = np.array(['0-20','20-30','30-40','>40'])
        cmap = mpl.cm.get_cmap('YlOrBr')
        colors_vars = np.array([cmap((float(ii)/(len(labels_cats)))/(float(len(labels_cats)-1)/len(labels_cats))) for ii in range(0,(len(labels_cats)))])
    elif var_absc=='INT_RATE_SMTH':
        saffsimp=False
        cats = [-10,-5,-1,1,5,10]
        labels_cats = ['<-10','-10 to -5','-5 to -1','-1 to 1','1 to 5','5 to 10','>10']
        cmap = mpl.cm.get_cmap('RdYlBu_r')
        colors_vars = np.array([cmap((float(ii)/(len(labels_cats)))/(float(len(labels_cats)-1)/len(labels_cats))) for ii in range(0,(len(labels_cats)))])
    elif var_absc=='ABS_INT_RATE':
        saffsimp=False
        cats = [1,5,10]
        labels_cats = ['<1','1 to 5','5 to 10','>10']
        cmap = mpl.cm.get_cmap('summer_r')
        colors_vars = np.array([cmap((float(ii)/(len(labels_cats)))/(float(len(labels_cats)-1)/len(labels_cats))) for ii in range(0,(len(labels_cats)))])
        

    if var_secondary=='MAXWIND':
        saffsimp_sec=True
        cats_sec = 50.
        labels_cats_sec = np.array(['< Cat. 3','> Cat.3'])
        colors_vars_sec = np.array(['lightyellow','firebrick'])
    elif var_secondary=='RMW':
        saffsimp_sec=False
        cats_sec = 30.
        labels_cats_sec = np.array(['< 30 km','> 30 km'])
        cmap_sec = mpl.cm.get_cmap('YlOrBr')
        colors_vars_sec = np.array([cmap_sec((float(ii)/(len(labels_cats_sec)))/(float(len(labels_cats_sec)-1)/len(labels_cats_sec))) for ii in range(0,(len(labels_cats_sec)))])


    suffx = ['_WN1','_WN2','_WN3','_WN4','_WN5','_WNs6-180']
    for var_wns in variables_wns:
        error_bars = True
        variables_plots = [var_absc,var_secondary]
        [variables_plots.extend([var_wns+suffx[ii]]) for ii in range(0,len(suffx)-1)]
        varlist = [data.VAR_VALUE[data.VAR_NAME == ii].tolist() for ii in variables_plots]
        varnames_plot = [np.array(data.VAR_LONG_NAME[data.VAR_NAME == ii])[0] for ii in variables_plots]
        varlist = np.concatenate((varlist,[100.-np.sum(varlist[2::],axis=0)]))
        variables_plots.extend([var_wns+'_WNs6-180'])
        varnames_plot.extend([' '.join(np.array(data.VAR_LONG_NAME[data.VAR_NAME == variables_plots[2]])[0].split(' ')[0:-4])+' WNs 6-180 exp. variance'])
        varlist = np.array(varlist)
    
        if deal_outl == 1:
            varlist = np.delete(varlist,exclude_IDs,1)
        means = []
        medians = []
        stds = []
        x = varlist[0]
        inds_cats = []
        pc25s = []
        pc75s = []
        for iii in range(0,len(labels_cats)):
            if iii==0:
                indices = np.where(x<cats[iii])[0]
            elif iii == len(labels_cats)-1:
                indices = np.where(x>=cats[iii-1])[0]
            else:
                indices = np.where((x<cats[iii]) & (x>=cats[iii-1]))[0]
            print(labels_cats[iii]+' : '+str(len(indices)))
            inds_cats.append(indices)
            mean_wn = []
            median_wn = []
            std_wn = []
            pc25 = []
            pc75 = []
            for var in varlist[2::]:
                y = np.array(var)
                mean = np.nanmean(y[indices])
                median = np.nanmedian(y[indices])
                std = np.nanstd(y[indices])
                percent_25 = np.percentile(y[indices],25)
                percent_75 = np.percentile(y[indices],75)
                mean_wn.append(mean)
                median_wn.append(median)
                std_wn.append(std)
                pc25.append(percent_25)
                pc75.append(percent_75)
            means.append(mean_wn)
            medians.append(median_wn)
            stds.append(std_wn)
            pc25s.append(pc25)
            pc75s.append(pc75)
    
        means = np.array(means)
        medians = np.array(medians)
        stds=np.array(stds)
        pc25s = np.array(pc25s)
        pc75s = np.array(pc75s)

        means_sec = []
        medians_sec = []
        stds_sec = []
        x = varlist[0]
        x_sec = varlist[1]
        inds_cats_sec = []
        pc25s_sec = []
        pc75s_sec = []
        for iii in range(0,len(labels_cats)):
            if iii==0:
                indices = [np.where((x<cats[iii]) & (x_sec<cats_sec))[0],np.where((x<cats[iii]) & (x_sec>=cats_sec))[0]]
            elif iii == len(labels_cats)-1:
                indices = [np.where((x>=cats[iii-1]) & (x_sec<cats_sec))[0],np.where((x>=cats[iii-1]) & (x_sec>=cats_sec))[0]]
            else:
                indices = [np.where((x<cats[iii]) & (x>=cats[iii-1]) & (x_sec<cats_sec))[0],np.where((x<cats[iii]) & (x>=cats[iii-1]) & (x_sec>=cats_sec))[0]]
            inds_cats_sec.append(indices)
            print(labels_cats[iii]+' '+var_secondary+' : '+str(len(indices[0]))+';'+str(len(indices[1])))

            mean_wn = []
            median_wn = []
            std_wn = []
            pc25 = []
            pc75 = []
            for var in varlist[2::]:
                y = np.array(var)
                if len(indices[0])==0:
                    mean = [np.nan,np.nanmean(y[indices[1]])]
                    median = [np.nan,np.nanmedian(y[indices[1]])]
                    std = [np.nan,np.nanstd(y[indices[1]])]
                    percent_25 = [np.nan,np.percentile(y[indices[1]],25)]
                    percent_75 = [np.nan,np.percentile(y[indices[1]],75)]
                elif len(indices[1])==0:
                    mean = [np.nanmean(y[indices[0]]),np.nan]
                    median = [np.nanmedian(y[indices[0]]),np.nan]
                    std = [np.nanstd(y[indices[0]]),np.nan]
                    percent_25 = [np.percentile(y[indices[0]],25),np.nan]
                    percent_75 = [np.percentile(y[indices[0]],75),np.nan]
                else:
                    mean = [np.nanmean(y[indices[0]]),np.nanmean(y[indices[1]])]
                    median = [np.nanmedian(y[indices[0]]),np.nanmedian(y[indices[1]])]
                    std = [np.nanstd(y[indices[0]]),np.nanstd(y[indices[1]])]
                    percent_25 = [np.percentile(y[indices[0]],25),np.percentile(y[indices[1]],25)]
                    percent_75 = [np.percentile(y[indices[0]],75),np.percentile(y[indices[1]],75)]
                mean_wn.append(mean)
                median_wn.append(median)
                std_wn.append(std)
                pc25.append(percent_25)
                pc75.append(percent_75)
            means_sec.append(mean_wn)
            medians_sec.append(median_wn)
            stds_sec.append(std_wn)
            pc25s_sec.append(pc25)
            pc75s_sec.append(pc75)

        means_sec = np.array(means_sec)
        medians_sec = np.array(medians_sec)
        stds_sec=np.array(stds_sec)
        pc25s_sec = np.array(pc25s_sec)
        pc75s_sec = np.array(pc75s_sec)

        #print(var_absc+)

        fig,ax = plt.subplots(figsize=(8,5))
        widths = 1./len(medians)
        for ii in range(0,len(medians)):
            ax.bar(np.arange(0,len(medians[0]))+2*(ii)*widths/2+widths/2,medians[ii,:],widths,yerr=np.c_[medians[ii,:]-pc25s[ii,:],pc75s[ii,:]-medians[ii,:]].transpose(),\
                   color=colors_vars[ii],label=labels_cats[ii])
        #ax.vlines(x=np.arange(0,len(medians)),ymin=-100,ymax=100,lw=1,zorder=0)
        ax.tick_params(axis = 'both', which = 'major', labelsize = 15)
        ax.set_xticks(np.arange(0,len(medians[0])+1))
        ax.set_xticklabels(['              '+iii[1::] for iii in suffx])
        ax.grid(True)
        #ax.set_xlim((np.min(x),np.max(x)))
        title = ax.set_title('Wave Number Distribution for '+' '.join(varnames_plot[-1].split(' ')[0:np.where(np.array(varnames_plot[-1].split(' '))=='WNs')[0][0]]),fontsize=20)    
        if var_absc == 'MAXWIND':
            legend = ax.legend(fontsize='x-large',loc='upper right',ncol=3,frameon=True,fancybox=True,title='Max. Wind Speed (Saffir-Simpson scale)')        
        else:
            legend = ax.legend(fontsize='x-large',loc='upper right',ncol=3,frameon=True,fancybox=True,title=varnames_plot[0])
        plt.setp(legend.get_title(),fontsize='x-large',horizontalalignment='left')
        fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/hist_side_wnsabsc_'+variables_plots[0]+'_wavenumber_distrib_'+var_wns
        plt.tight_layout()
        plt.savefig(fl_out+'.png')
        plt.close(fig)
        
        
        fig,ax = plt.subplots(figsize=(8,5))
        widths = 1./len(medians_sec)
        for ii in range(0,len(medians_sec)):
            ax.bar(np.arange(0,len(medians_sec[0]))+2*(ii)*widths/2+widths/2,medians_sec[ii,:,0],widths,yerr=np.c_[medians_sec[ii,:,0]-pc25s_sec[ii,:,0],pc75s_sec[ii,:,0]-medians_sec[ii,:,0]].transpose(),\
                   color=colors_vars[ii],label=labels_cats[ii])
        #ax.vlines(x=np.arange(0,len(means)),ymin=-100,ymax=100,lw=1,zorder=0)
        ax.tick_params(axis = 'both', which = 'major', labelsize = 15)
        ax.set_xticks(np.arange(0,len(medians_sec[0])+1))
        ax.set_xticklabels(['              '+iii[1::] for iii in suffx])
        ax.grid(True)
        #ax.set_xlim((np.min(x),np.max(x)))
        title = ax.set_title('Wave Number Distribution for '+' '.join(varnames_plot[-1].split(' ')[0:np.where(np.array(varnames_plot[-1].split(' '))=='WNs')[0][0]])+', '+var_secondary+' '+labels_cats_sec[0],fontsize=16)    
        if var_absc == 'MAXWIND':
            legend = ax.legend(fontsize='x-large',loc='upper right',ncol=3,frameon=True,fancybox=True,title='Max. Wind Speed (Saffir-Simpson scale)')        
        else:
            legend = ax.legend(fontsize='x-large',loc='upper right',ncol=3,frameon=True,fancybox=True,title=varnames_plot[0])
        plt.setp(legend.get_title(),fontsize='x-large',horizontalalignment='left')
        fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/hist_side_wnsabsc_'+variables_plots[0]+'_wavenumber_distrib_'+var_wns+'_varsec_'+var_secondary+str(0)
        plt.tight_layout()
        plt.savefig(fl_out+'.png')
        plt.close(fig)


        fig,ax = plt.subplots(figsize=(8,5))
        widths = 1./len(medians_sec)
        for ii in range(0,len(medians_sec)):
            ax.bar(np.arange(0,len(medians_sec[0]))+2*(ii)*widths/2+widths/2,medians_sec[ii,:,1],widths,yerr=np.c_[medians_sec[ii,:,1]-pc25s_sec[ii,:,1],pc75s_sec[ii,:,1]-medians_sec[ii,:,1]].transpose(),\
                   color=colors_vars[ii],label=labels_cats[ii])
        #ax.vlines(x=np.arange(0,len(means)),ymin=-100,ymax=100,lw=1,zorder=0)
        ax.tick_params(axis = 'both', which = 'major', labelsize = 15)
        ax.set_xticks(np.arange(0,len(medians_sec[0])+1))
        ax.set_xticklabels(['              '+iii[1::] for iii in suffx])
        ax.grid(True)
        #ax.set_xlim((np.min(x),np.max(x)))
        title = ax.set_title('Wave Number Distribution for '+' '.join(varnames_plot[-1].split(' ')[0:np.where(np.array(varnames_plot[-1].split(' '))=='WNs')[0][0]])+', '+var_secondary+' '+labels_cats_sec[1],fontsize=16)    
        if var_absc == 'MAXWIND':
            legend = ax.legend(fontsize='x-large',loc='upper right',ncol=3,frameon=True,fancybox=True,title='Max. Wind Speed (Saffir-Simpson scale)')        
        else:
            legend = ax.legend(fontsize='x-large',loc='upper right',ncol=3,frameon=True,fancybox=True,title=varnames_plot[0])
        plt.setp(legend.get_title(),fontsize='x-large',horizontalalignment='left')
        fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/hist_side_wnsabsc_'+variables_plots[0]+'_wavenumber_distrib_'+var_wns+'_varsec_'+var_secondary+str(1)
        plt.tight_layout()
        plt.savefig(fl_out+'.png')
        plt.close(fig)
        
        
#%%
groups_variables_variances = [['YSLP_WN1','YSLP_WN2','YSLP_WN3','YSLP_WN4','YSLP_WN5'],['SHP_WN1','SHP_WN2','SHP_WN3','SHP_WN4','SHP_WN5'],
                              ['RMW_WN1','RMW_WN2','RMW_WN3','RMW_WN4','RMW_WN5'],['MW_WN1','MW_WN2','MW_WN3','MW_WN4','MW_WN5']]
names_groups = ['Eyewall_gradient','Eye_shape','RMW','Maximum Wind']
vars_absc = ['MAXWIND','RMW','INT_RATE_SMTH','ABS_INT_RATE']
for variables_variances in groups_variables_variances:
    for var_absc in vars_absc:
        if var_absc=='MAXWIND':
            saffsimp=True
            cats = np.array([32,42,49,58,70])
            labels_cats = np.array(['TS','Cat. 1','Cat. 2','Cat. 3','Cat. 4','Cat. 5'])
            colors_vars = np.array(['aqua','lightyellow','gold','darkorange','orangered','firebrick'])
        elif var_absc=='RMW':
            saffsimp=False
            cats = np.array([20,30,40])
            labels_cats = np.array(['0-20','20-30','30-40','>40'])
            cmap = mpl.cm.get_cmap('YlOrBr')
            colors_vars = np.array([cmap((float(ii)/(len(labels_cats)))/(float(len(labels_cats)-1)/len(labels_cats))) for ii in range(0,(len(labels_cats)))])
        elif var_absc=='INT_RATE_SMTH':
            saffsimp=False
            cats = [-10,-5,-1,1,5,10]
            labels_cats = ['<-10','-10 to -5','-5 to -1','-1 to 1','1 to 5','5 to 10','>10']
            cmap = mpl.cm.get_cmap('PiYG')
            colors_vars = np.array([cmap((float(ii)/(len(labels_cats)))/(float(len(labels_cats)-1)/len(labels_cats))) for ii in range(0,(len(labels_cats)))])
        elif var_absc=='ABS_INT_RATE':
            saffsimp=False
            cats = [1,5,10]
            labels_cats = ['<1','1 to 5','5 to 10','>10']
            cmap = mpl.cm.get_cmap('copper_r')
            colors_vars = np.array([cmap((float(ii)/(len(labels_cats)))/(float(len(labels_cats)-1)/len(labels_cats))) for ii in range(0,(len(labels_cats)))])
        error_bars = True
        variables_plots = [var_absc]
        [variables_plots.extend(variables_variances)]
        varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in variables_plots]
        varnames_plot = [np.array(data.VAR_LONG_NAME[data.VAR_NAME == i])[0] for i in variables_plots]
        varlist = np.array(varlist)

        if deal_outl == 1:
            varlist = np.delete(varlist,exclude_IDs,1)
        medians = []
        means = []
        stds = []
        x = varlist[0]
        inds_cats = []
        pc25s = []
        pc75s = []
        print var_absc
        for iii in range(0,len(labels_cats)):
            if iii==0:
                indices = np.where(x<cats[iii])[0]
            elif iii == len(labels_cats)-1:
                indices = np.where(x>=cats[iii-1])[0]
            else:
                indices = np.where((x<cats[iii]) & (x>=cats[iii-1]))[0]
            inds_cats.append(indices)
            print(labels_cats[iii]+' : '+str(len(indices)))
            median_var = []
            mean_var = []
            std_var = []
            pc25 = []
            pc75 = []
            for var in varlist[1::]:
                y = np.array(var)
                median = np.nanmedian(y[indices])
                mean = np.nanmean(y[indices])
                std = np.nanstd(y[indices])
                percent_25 = np.percentile(y[indices],25)
                percent_75 = np.percentile(y[indices],75)
                median_var.append(median)
                mean_var.append(mean)
                std_var.append(std)
                pc25.append(percent_25)
                pc75.append(percent_75)
            medians.append(median_var)
            means.append(mean_var)
            stds.append(std_var)
            pc25s.append(pc25)
            pc75s.append(pc75)
        
        medians = np.array(medians)
        means = np.array(means)
        stds=np.array(stds)
        pc25s = np.array(pc25s)
        pc75s = np.array(pc75s)

        colors_cats = np.array(['forestgreen','gold','c','crimson'])

        ii=0

#        def func(pct, allvals):
#            mean = pct
#            std = allvals[1][np.argmin(np.abs(allvals[0]-pct))]
#            if std != None:
#                return '%.1f%%' %(mean)+'\n STD='+'%.1f' %(std)
#            else:
#                return '%.1f%%' %(mean)
#            
#        for ii in range(0,len(means)):
#            fig,ax = plt.subplots(figsize=(4,4))
#            texts_pct = ['1','2','3','4','5','5-180']
#            colors_pct = ['gold', 'yellowgreen', 'lightcoral', 'lightskyblue','turquoise','lightgrey']
#            means_pct = np.concatenate((means[ii],[100-np.sum(means[ii])]))
#            stds_pct = np.concatenate((stds[ii],[None]))
#            wedges, texts, autotexts = ax.pie(means_pct, autopct=lambda pct: func(pct, [means_pct,stds_pct]),colors=colors_pct,shadow=True,startangle=90,
#                                              wedgeprops={'linewidth':1,'edgecolor':'w'},textprops={'fontsize':14,'weight':'bold'})
#            #legend = ax.legend(wedges, texts_pct,loc="center left",bbox_to_anchor=(1, 0, 0.5, 1),fontsize='x-large',title = 'Wave Number')
#            #plt.setp(legend.get_title(),fontsize='x-large',horizontalalignment='left')
#            fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/pie_'+variables_plots[0]+'_'+str(ii)+'_'+\
#            np.array(names_groups)[np.where(np.array(variables_variances)==np.array(groups_variables_variances))[0][0]]
#            plt.tight_layout()
#            plt.savefig(fl_out+'.png',transparent=True)
#            plt.close(fig)
#            ax.pie(np.concatenate((means[ii],[100-np.sum(means[ii])])),autopct=['%.3f' %(means[ii][iii])+', STD='+'%.3f' %(stds[ii][iii]) for ii in range(0,len(means[ii]))])
#%%

variables_stats = ['IC_ADJUST_POWER','OC_ADJUST_POWER']
vars_absc = ['MAXWIND','RMW','INT_RATE_SMTH','ABS_INT_RATE']
for var_absc in vars_absc:
    if var_absc=='MAXWIND':
#        saffsimp=True
#        cats = np.array([30,50])
#        labels_cats = np.array(['Prehurricane storm','Minimal Hurricane','Major Hurricane','All Storms'])
#        colors_vars = np.array(['aqua','gold','orangered','g'])
        saffsimp=True
        cats = np.array([32,42,49,58,70])
        labels_cats = np.array(['TS','Cat. 1','Cat. 2','Cat. 3','Cat. 4','Cat. 5'])
        colors_vars = np.array(['aqua','lightyellow','gold','darkorange','orangered','firebrick'])
    elif var_absc=='RMW':
        saffsimp=False
        cats = np.array([20,30,40])
        labels_cats = np.array(['0-20','20-30','30-40','>40'])
        cmap = mpl.cm.get_cmap('YlOrBr')
        colors_vars = np.array([cmap((float(ii)/(len(labels_cats)))/(float(len(labels_cats)-1)/len(labels_cats))) for ii in range(0,(len(labels_cats)))])
    elif var_absc=='INT_RATE_SMTH':
        saffsimp=False
        cats = [-10,-5,-1,1,5,10]
        labels_cats = ['<-10','-10 to -5','-5 to -1','-1 to 1','1 to 5','5 to 10','>10']
        cmap = mpl.cm.get_cmap('RdYlBu_r')
        colors_vars = np.array([cmap((float(ii)/(len(labels_cats)))/(float(len(labels_cats)-1)/len(labels_cats))) for ii in range(0,(len(labels_cats)))])
    elif var_absc=='ABS_INT_RATE':
        saffsimp=False
        cats = [1,5,10]
        labels_cats = ['<1','1 to 5','5 to 10','>10']
        cmap = mpl.cm.get_cmap('summer_r')
        colors_vars = np.array([cmap((float(ii)/(len(labels_cats)))/(float(len(labels_cats)-1)/len(labels_cats))) for ii in range(0,(len(labels_cats)))])
    error_bars = True
    variables_plots = [var_absc]
    [variables_plots.extend(variables_stats)]
    varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in variables_plots]
    varnames_plot = [np.array(data.VAR_LONG_NAME[data.VAR_NAME == i])[0] for i in variables_plots]
    varlist = np.array(varlist)

    if deal_outl == 1:
        varlist = np.delete(varlist,exclude_IDs,1)
        nan_inds,varlist = remove_nan_samples(varlist)
    varlist = np.array(varlist)

    medians = []
    means = []
    stds = []
    x = varlist[0]
    inds_cats = []
    mins = []
    maxs = []
    for iii in range(0,len(labels_cats)):
        if iii==0:
            indices = np.where(x<cats[iii])[0]
        elif iii == len(labels_cats)-2:
            indices = np.where(x>=cats[iii-1])[0]
        elif iii == len(labels_cats)-1:
            indices = np.indices(np.shape(x))[0]
        else:
            indices = np.where((x<cats[iii]) & (x>=cats[iii-1]))[0]
        inds_cats.append(indices)
        median_var = []
        mean_var = []
        std_var = []
        minimum_var = []
        maximum_var = []
        for var in varlist[1::]:
            y = np.array(var)
            median = np.nanmedian(y[indices])
            mean = np.nanmean(y[indices])
            std = np.nanstd(y[indices])
            minimum = np.nanmin(y[indices])
            maximum = np.nanmax(y[indices])
            median_var.append(median)
            mean_var.append(mean)
            std_var.append(std)
            minimum_var.append(minimum)
            maximum_var.append(maximum)
        medians.append(median_var)
        means.append(mean_var)
        stds.append(std_var)
        mins.append(minimum_var)
        maxs.append(maximum_var)

    medians = np.array(medians)
    means = np.array(means)
    stds=np.array(stds)
    mins=np.array(mins)
    maxs=np.array(maxs)

    fig = plt.figure()
    plt.title('Dataset distribution w.r.t. '+varnames_plot[0])
    cellText = np.column_stack((['%.3f' %(ii) for ii in means[:,0]],['%.3f' %(ii) for ii in medians[:,0]],['%.3f' %(ii) for ii in stds[:,0]],['-'.join(('%.3f' %(mins[:,0][ii]), '%.3f' %(maxs[:,0][ii]))) for ii in range(0,len(maxs[:,0]))]))
    colLabels = np.array(['Mean $\\alpha_{IC}$','Median $\\alpha_{IC}$','Std dev $\\alpha_{IC}$','Range $\\alpha_{IC}$'])
    mpl_table = plt.table(cellText=cellText, bbox=[0, 0, 1, 1],
                          colLabels=colLabels,rowLabels=labels_cats,
                          rowColours=colors_vars,colColours=np.repeat('lightgray',len(colLabels)))
    fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/var_distrib_'+variables_plots[1]+'_vs_'+variables_plots[0]
    plt.axis('off')
    plt.grid('off')
    # draw canvas once
    plt.gcf().canvas.draw()
    # get bounding box of table
    points = mpl_table.get_window_extent(plt.gcf()._cachedRenderer).get_points()
#    # add 10 pixel spacing
    points[0,:] -= 10; points[1,:] += 20
    # get new bounding box in inches
    nbbox = mpl.transforms.Bbox.from_extents(points/plt.gcf().dpi)
    # save and clip by new bounding box
    plt.savefig(fl_out+'.png',bbox_inches=nbbox,dpi=200)
    plt.close(fig)


    fig = plt.figure()
    plt.title('Dataset distribution w.r.t. '+varnames_plot[0])
    cellText = np.column_stack((['%.3f' %(ii) for ii in means[:,1]],['%.3f' %(ii) for ii in medians[:,1]],['%.3f' %(ii) for ii in stds[:,1]],['-'.join(('%.3f' %(mins[:,1][ii]), '%.3f' %(maxs[:,1][ii]))) for ii in range(0,len(maxs[:,1]))]))
    colLabels = np.array(['Mean $\\alpha_{OC}$','Median $\\alpha_{OC}$','Std dev $\\alpha_{OC}$','Range $\\alpha_{OC}$'])
    mpl_table = plt.table(cellText=cellText, bbox=[0, 0, 1, 1],
                          colLabels=colLabels,rowLabels=labels_cats,
                          rowColours=colors_vars,colColours=np.repeat('lightgray',len(colLabels)))
    fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/var_distrib_'+variables_plots[2]+'_vs_'+variables_plots[0]
    plt.axis('off')
    plt.grid('off')
    # draw canvas once
    plt.gcf().canvas.draw()
    # get bounding box of table
    points = mpl_table.get_window_extent(plt.gcf()._cachedRenderer).get_points()
#    # add 10 pixel spacing
    points[0,:] -= 10; points[1,:] += 20
    # get new bounding box in inches
    nbbox = mpl.transforms.Bbox.from_extents(points/plt.gcf().dpi)
    # save and clip by new bounding box
    plt.savefig(fl_out+'.png',bbox_inches=nbbox,dpi=200)
    plt.close(fig)

#%%


variables_stats = ['IC_ADJUST_POWER','OC_ADJUST_POWER']
vars_absc = ['MAXWIND','RMW','INT_RATE_SMTH','INT_RATE_SMTH']
vars_secondary = ['RMW','MAXWIND','MAXWIND','RMW']
for i in range(0,len(vars_absc)):
    var_absc = vars_absc[i]
    var_secondary = vars_secondary[i]

    if var_absc=='MAXWIND':
        saffsimp=True
        cats = np.array([32,42,49,58,70])
        labels_cats = np.array(['TS','Cat. 1','Cat. 2','Cat. 3','Cat. 4','Cat. 5','Total'])
        colors_vars = np.array(['aqua','lightyellow','gold','darkorange','orangered','firebrick','grey'])
    elif var_absc=='RMW':
        saffsimp=False
        cats = np.array([20,30,40])
        labels_cats = np.array(['0-20','20-30','30-40','>40','Total'])
        cmap = mpl.cm.get_cmap('YlOrBr')
        colors_vars = np.array([cmap((float(ii)/(len(labels_cats)))/(float(len(labels_cats)-1)/len(labels_cats))) for ii in range(0,(len(labels_cats)))])
    elif var_absc=='INT_RATE_SMTH':
        saffsimp=False
        cats = [-10,-5,-1,1,5,10]
        labels_cats = ['<-10','-10 to -5','-5 to -1','-1 to 1','1 to 5','5 to 10','>10']
        cmap = mpl.cm.get_cmap('RdYlBu_r')
        colors_vars = np.array([cmap((float(ii)/(len(labels_cats)))/(float(len(labels_cats)-1)/len(labels_cats))) for ii in range(0,(len(labels_cats)))])
    elif var_absc=='ABS_INT_RATE':
        saffsimp=False
        cats = [1,5,10]
        labels_cats = ['<1','1 to 5','5 to 10','>10','Total']
        cmap = mpl.cm.get_cmap('summer_r')
        colors_vars = np.array([cmap((float(ii)/(len(labels_cats)))/(float(len(labels_cats)-1)/len(labels_cats))) for ii in range(0,(len(labels_cats)))])

    if var_secondary=='MAXWIND':
        saffsimp_sec=True
        cats_sec = 50.
        labels_cats_sec = np.array(['< Cat. 3','> Cat.3','Total'])
        colors_vars_sec = np.array(['lightyellow','firebrick'])
    elif var_secondary=='RMW':
        saffsimp_sec=False
        cats_sec = 30.
        labels_cats_sec = np.array(['< 30','> 30'])
        cmap_sec = mpl.cm.get_cmap('YlOrBr')
        colors_vars_sec = np.array([cmap((float(ii)/(len(labels_cats_sec)))/(float(len(labels_cats_sec)-1)/len(labels_cats_sec))) for ii in range(0,(len(labels_cats_sec)))])

    error_bars = True
    variables_plots = [var_absc,var_secondary]
    [variables_plots.extend(variables_stats)]
    varlist = [data.VAR_VALUE[data.VAR_NAME == ii].tolist() for ii in variables_plots]
    varnames_plot = [np.array(data.VAR_LONG_NAME[data.VAR_NAME == ii])[0] for ii in variables_plots]
    varlist = np.array(varlist)

    if deal_outl == 1:
        varlist = np.delete(varlist,exclude_IDs,1)
        nan_inds,varlist = remove_nan_samples(varlist)
    varlist = np.array(varlist)

    medians = []
    medians_sec = []
    means = []
    means_sec = []
    stds = []
    stds_sec = []
    x = varlist[0]
    x_sec = varlist[1]
    inds_cats = []
    mins = []
    mins_sec = []
    maxs = []
    maxs_sec = []
    for iii in range(0,len(labels_cats)):
        if iii==0:
            indices = np.where(x<cats[iii])[0]
        elif iii == len(labels_cats)-2:
            indices = np.where(x>=cats[iii-1])[0]
        elif iii == len(labels_cats)-1:
            indices = np.indices(np.shape(x))[0]
        else:
            indices = np.where((x<cats[iii]) & (x>=cats[iii-1]))[0]
        indices_sec = [np.where(x_sec<cats_sec)[0],np.where(x_sec>=cats_sec)[0]]
        inds_cats.append(indices)
        median_var = []
        median_sec_var = []
        mean_var = []
        mean_sec_var = []
        std_var = []
        std_sec_var = []
        minimum_var = []
        minimum_sec_var = []
        maximum_var = []
        maximum_sec_var = []
        for var in varlist[2::]:
            y = np.array(var)
#            median = np.nanmedian(y[indices])
#            median_sec = [np.nanmedian(y[indices[np.where([ii in indices_sec[0] for ii in indices])[0]]]),
#                          np.nanmedian(y[indices[np.where([ii in indices_sec[1] for ii in indices])[0]]])]
            
            inds_subcat0 = indices[np.where([ii in indices_sec[0] for ii in indices])[0]]
            inds_subcat1 = indices[np.where([ii in indices_sec[1] for ii in indices])[0]]
            
            if len(inds_subcat0)>0:
                mean_0 = np.nanmean(y[inds_subcat0])
                min_0 = np.nanmin(y[inds_subcat0])
                max_0 = np.nanmax(y[inds_subcat0])
            else:
                mean_0 = np.nan
                min_0 = np.nan
                max_0 = np.nan

            if len(inds_subcat1)>0:
                mean_1 = np.nanmean(y[inds_subcat1])
                min_1 = np.nanmin(y[inds_subcat1])
                max_1 = np.nanmax(y[inds_subcat1])
            else:
                mean_1 = np.nan
                min_1 = np.nan
                max_1 = np.nan

            mean_sec = [mean_0,mean_1]
            min_sec = [min_0,min_1]
            max_sec = [max_0,max_1]
            mean = np.nanmean(y[indices])
#            mean_sec = [np.nanmean(y[indices[np.where([ii in indices_sec[0] for ii in indices])[0]]]),
#                          np.nanmean(y[indices[np.where([ii in indices_sec[1] for ii in indices])[0]]])]
#            std = np.nanstd(y[indices])
#            std_sec = [np.nanstd(y[indices[np.where([ii in indices_sec[0] for ii in indices])[0]]]),
#                          np.nanstd(y[indices[np.where([ii in indices_sec[1] for ii in indices])[0]]])]
            minimum = np.nanmin(y[indices])
#            minimum_sec = [np.nanmin(y[indices[np.where([ii in indices_sec[0] for ii in indices])[0]]]),
#                          np.nanmin(y[indices[np.where([ii in indices_sec[1] for ii in indices])[0]]])]
            maximum = np.nanmax(y[indices])
#            maximum_sec = [np.nanmax(y[indices[np.where([ii in indices_sec[0] for ii in indices])[0]]]),
#                          np.nanmax(y[indices[np.where([ii in indices_sec[1] for ii in indices])[0]]])]
            median_var.append(median)
            mean_var.append(mean)
            std_var.append(std)
            minimum_var.append(minimum)
            maximum_var.append(maximum)
            #median_sec_var.append(median_sec)
            mean_sec_var.append(mean_sec)
            #std_sec_var.append(std_sec)
#            minimum_sec_var.append(minimum_sec)
#            maximum_sec_var.append(maximum_sec)
        medians.append(median_var)
        means.append(mean_var)
        stds.append(std_var)
        mins.append(minimum_var)
        maxs.append(maximum_var)
        medians_sec.append(median_sec_var)
        means_sec.append(mean_sec_var)
        stds_sec.append(std_sec_var)
        mins_sec.append(minimum_sec_var)
        maxs_sec.append(maximum_sec_var)

    medians = np.array(medians)
    means = np.array(means)
    stds=np.array(stds)
    mins=np.array(mins)
    maxs=np.array(maxs)
    medians_sec = np.array(medians_sec)
    means_sec = np.array(means_sec)
    stds_sec=np.array(stds_sec)
    mins_sec=np.array(mins_sec)
    maxs_sec=np.array(maxs_sec)

    fig = plt.figure()
    plt.title('Dataset distribution w.r.t. '+varnames_plot[0])
    cellText = np.column_stack((['%.3f' %(ii) for ii in means[:,0]],['%.2f' %(ii[0]) +'\n'+ '%.2f' %(ii[1]) for ii in means_sec[:,0]],
                                 ['-'.join(('%.2f' %(mins[:,0][ii]), '%.2f' %(maxs[:,0][ii]))) for ii in range(0,len(maxs[:,0]))])) #['%.3f' %(ii) for ii in medians[:,0]],['%.2f' %(ii[0]) +'\n'+ '%.2f' %(ii[1]) for ii in medians_sec[:,0]],
                                 #['%.3f' %(ii) for ii in stds[:,0]],['%.2f' %(ii[0]) +'\n'+ '%.2f' %(ii[1]) for ii in stds_sec[:,0]],
    colLabels = np.array(['Mean $\\alpha_{IC}$',var_secondary+'\n'+labels_cats_sec[0]+'\n'+labels_cats_sec[1],
                          'Range $\\alpha_{IC}$']) #'Median $\\alpha_{IC}$',var_secondary+'\n'+labels_cats_sec[0]+'\n'+labels_cats_sec[1],
                          #'Std dev $\\alpha_{IC}$',var_secondary+'\n'+labels_cats_sec[0]+'\n'+labels_cats_sec[1],
    mpl_table = plt.table(cellText=cellText, fontsize = 20,bbox=[0, 0, 1, 1],
                          colLabels=colLabels,rowLabels=labels_cats,
                          rowColours=colors_vars,colColours=np.repeat('lightgray',len(colLabels)))
    fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/var_distrib_'+variables_plots[2]+'_vs_'+variables_plots[0]+'_subcat_'+variables_plots[1]
    plt.axis('off')
    plt.grid('off')
    # draw canvas once
    plt.gcf().canvas.draw()
    # get bounding box of table
    points = mpl_table.get_window_extent(plt.gcf()._cachedRenderer).get_points()
#    # add 10 pixel spacing
    points[0,:] -= 10; points[1,:] += 20
    # get new bounding box in inches
    nbbox = mpl.transforms.Bbox.from_extents(points/plt.gcf().dpi)
    # save and clip by new bounding box
    plt.savefig(fl_out+'.png',bbox_inches=nbbox,dpi=200)
    plt.close(fig)


    fig = plt.figure()
    plt.title('Dataset distribution w.r.t. '+varnames_plot[0])
    cellText = np.column_stack((['%.3f' %(ii) for ii in means[:,1]],['%.2f' %(ii[0]) +'\n'+ '%.2f' %(ii[1]) for ii in means_sec[:,1]],
                                 ['\n-'.join(('%.3f' %(mins[:,1][ii]), '%.3f' %(maxs[:,1][ii]))) for ii in range(0,len(maxs[:,1]))]))
    colLabels = np.array(['Mean $\\alpha_{OC}$',var_secondary+'\n'+labels_cats_sec[0]+'\n'+labels_cats_sec[1],
                          'Range $\\alpha_{OC}$'])
    mpl_table = plt.table(cellText=cellText, fontsize = 20,bbox=[0, 0, 1, 1],
                          colLabels=colLabels,rowLabels=labels_cats,
                          rowColours=colors_vars,colColours=np.repeat('lightgray',len(colLabels)))
    fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/var_distrib_'+variables_plots[3]+'_vs_'+variables_plots[0]+'_subcat_'+variables_plots[1]
    plt.axis('off')
    plt.grid('off')
    # draw canvas once
    plt.gcf().canvas.draw()
    # get bounding box of table
    points = mpl_table.get_window_extent(plt.gcf()._cachedRenderer).get_points()
#    # add 10 pixel spacing
    points[0,:] -= 10; points[1,:] += 20
    # get new bounding box in inches
    nbbox = mpl.transforms.Bbox.from_extents(points/plt.gcf().dpi)
    # save and clip by new bounding box
    plt.savefig(fl_out+'.png',bbox_inches=nbbox,dpi=200)
    plt.close(fig)
    
#%%

varlist_raw = [windmaxs_distrib,rmw_distrib,yslps_1,np.ma.expand_dims(avg_eye_wind,1)]
varlist = []
varlist_msk = []
for ii in range(0,len(varlist_raw)):
    varlist.append(np.delete(varlist_raw[ii],exclude_IDs,0))
    varlist_msk.append(np.delete(varlist_raw[ii].mask,exclude_IDs,0))
#varnames_plot = [np.array(data.VAR_LONG_NAME[data.VAR_NAME == i])[0] for i in variables_plots]
#varlist = np.array(varlist)
varlist = [np.ma.array(varlist[ii],mask=varlist_msk[ii]) for ii in range(0,len(varlist))]

wnds = varlist[0]
rmws = varlist[1]
eye_slps = varlist[2]
eye_avg_vals = varlist[3]

var_col = rmws
vmin = np.min([np.min(i) for i in var_col])
vmax = np.max([np.max(i) for i in var_col])

fig,ax = plt.subplots(figsize=(10,10))

ax.scatter(((wnds-eye_avg_vals)/rmws)[0],eye_slps[0],s=1,c=var_col[0],norm=mpl.colors.LogNorm(vmin=vmin,vmax=vmax),cmap='YlGnBu',alpha=0.3,label='all azimuths, color')
[ax.scatter(((wnds-eye_avg_vals)/rmws)[ii],eye_slps[ii],s=1,c=var_col[ii],norm=mpl.colors.LogNorm(vmin=vmin,vmax=vmax),cmap='YlGnBu',alpha=0.3) \
                            for ii in range(1,len(wnds))]
scat = ax.scatter([(np.max(wnds[ii])-eye_avg_vals[ii])/rmws[ii][wnds[ii].argmax()] for ii in range(0,len(wnds))],\
            [eye_slps[ii][wnds[ii].argmax()] for ii in range(0,len(wnds))],edgecolors='k',c=[var_col[ii][wnds[ii].argmax()] for ii in range(0,len(wnds))],\
            cmap='YlGnBu',s=30,norm=mpl.colors.LogNorm(vmin=vmin,vmax=vmax),label='azimuth of maximum wind')
ax.plot([0,7],[0,7],'-k')
ax.set_xlim((0,7))
ax.set_ylim((0,7))
plt.grid(True)
ax.set_xlabel('$(V_{Max}-V_{eye})/R_{V_{Max}}, (m.s^{-1}.km^{-1})$',fontsize=22)
ax.set_ylabel('$dV/dR, (m.s^{-1}.km^{-1})$',fontsize=22)

ax.tick_params(axis = 'both', which = 'major', labelsize = 22)
plt.legend(fontsize='xx-large')
divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size = "2%", pad=0.1)
cbar = plt.colorbar(scat,cax=cax)
cbar.ax.set_ylabel('RMW (km)',fontsize=22)
plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/comp_rankine_vortex_colrmw.png')
plt.close(fig)


fig,ax = plt.subplots(figsize=(10,10))

ax.scatter(wnds[0],eye_slps[0]-((wnds-eye_avg_vals)/rmws)[0],s=1,c=var_col[0],norm=mpl.colors.LogNorm(vmin=vmin,vmax=vmax),cmap='YlGnBu',alpha=0.3,label='all azimuths, color')
[ax.scatter(wnds[ii],eye_slps[ii]-((wnds-eye_avg_vals)/rmws)[ii],s=1,c=var_col[ii],norm=mpl.colors.LogNorm(vmin=vmin,vmax=vmax),cmap='YlGnBu',alpha=0.3) for ii in range(1,len(wnds))]
scat = ax.scatter(np.max(wnds,axis=1),np.array([eye_slps[ii][wnds[ii].argmax()] for ii in range(0,len(wnds))])-\
                  np.squeeze(np.array([(np.max(wnds[ii])-eye_avg_vals[ii])/rmws[ii][wnds[ii].argmax()] for ii in range(0,len(wnds))])),\
            edgecolors='k',c=[var_col[ii][wnds[ii].argmax()] for ii in range(0,len(wnds))],\
            cmap='YlGnBu',s=30,norm=mpl.colors.LogNorm(vmin=vmin,vmax=vmax),label='azimuth of maximum wind')
plt.grid(True)
ax.set_ylabel('$dV/dR - (V_{Max}-V_{eye})/R_{V_{Max}}, (m.s^{-1}.km^{-1})$',fontsize=22)
ax.set_xlabel('$V_{Max}$',fontsize=22)
ax.set_xlim((0,85))
ax.set_ylim((-0.5,12))
ax.tick_params(axis = 'both', which = 'major', labelsize = 22)
plt.legend(fontsize='xx-large')
divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size = "2%", pad=0.1)
cbar = plt.colorbar(scat,cax=cax)
cbar.ax.set_ylabel('RMW (km)',fontsize=22)
plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/rankdiff_col_rmw.png')
plt.close(fig)


fig,ax = plt.subplots(figsize=(10,10))

cmap = mpl.cm.get_cmap('Paired')
scat = ax.scatter([np.max(wnds[ii]) for ii in range(0,len(wnds))],[rmws[ii][wnds[ii].argmax()] for ii in range(0,len(wnds))],\
                   edgecolors='k',c='gold',s=30,label='azimuth of maximum wind',zorder=10)
#c=[cmap(float(ii)/len(wnds)) for ii in range(0,len(wnds))],
binned_mean = scp.stats.binned_statistic([np.max(wnds[ii]) for ii in range(0,len(wnds))],[rmws[ii][wnds[ii].argmax()] for ii in range(0,len(wnds))],'mean',10)
binned_std = scp.stats.binned_statistic([np.max(wnds[ii]) for ii in range(0,len(wnds))],[rmws[ii][wnds[ii].argmax()] for ii in range(0,len(wnds))],'std',10)

x_bin = (binned_mean.bin_edges[:-1]+binned_mean.bin_edges[1:])/2
y_bin = binned_mean.statistic
ax.plot(x_bin,y_bin,c='k')
plt.fill_between(x_bin, y_bin-binned_std.statistic, y_bin+binned_std.statistic,color='gray',alpha=0.3)
plt.grid(True)

# Set scond x-axis
ax2 = ax.twiny()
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
ax2.set_xlim(ax.get_xlim())
plt.grid(True,color='crimson')
ax.set_xlabel('$V_{Max} (m.s^{-1})$',fontsize=22)
ax.set_ylabel('$RMW (km)$',fontsize=22)
ax.tick_params(axis = 'both', which = 'major', labelsize = 22)
ax2.tick_params(axis = 'both', which = 'major', labelsize = 20, color='crimson', labelcolor='crimson')
plt.tight_layout()

plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/eye_contraction.png')
plt.close(fig)

#%%

variables_plots = np.array(['MAXWIND','RMW','INT_RATE','INT_RATE','INT_RATE','INT_RATE_SMTH','INT_RATE_SMTH','INT_RATE_SMTH','ABS_LAT'])
variables_secondary = np.array(['RMW','MAXWIND','MAXWIND','RMW','ABS_LAT','MAXWIND','RMW','ABS_LAT','MAXWIND'])

for k in range(0,len(variables_plots)):

    varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in [variables_plots[k],variables_secondary[k]]]
    varnames_plot = [np.array(data.VAR_LONG_NAME[data.VAR_NAME == i])[0] for i in [variables_plots[k],variables_secondary[k]]]
    varlist = np.array(varlist)
    rad_scaled = radius_scaled.copy()
    radial_prof_scaled = radial_profiles_scaled.copy()
    radial_prof_scaled_radius_wind = radial_profiles_scaled_radius_wind.copy()
    radius_vect_km_scaled = radius_vectors_km_scaled.copy()

    """Plots for average radial profiles"""

    if deal_outl == 1:
        varlist = np.delete(varlist,exclude_IDs,1)
        radial_prof_scaled = np.delete(radial_prof_scaled,exclude_IDs,0)
        radial_prof_scaled_radius_wind = np.delete(radial_prof_scaled_radius_wind,exclude_IDs,0)
        radius_vect_km_scaled = np.delete(radius_vect_km_scaled,exclude_IDs,0)


    if variables_plots[k] == 'MAXWIND':
        " intensity categories "
        cats = np.array([0,17,32,42,49,58,70])
        labels_cats = np.array(['TD','TS','Cat. 1','Cat. 2','Cat. 3','Cat. 4', 'Cat. 5'])
        colors = np.array(['deepskyblue','aqua','lightblue','gold','darkorange','orangered','firebrick'])
        cat_name = 'intensity'
        legend = 'Category \n(Saffir-Simpson)'
    elif variables_plots[k] == 'RMW':
        " RMW categories "
        cats = np.array([0,20,30,40])
        labels_cats = np.array(['0-20km','20-30km','30-40km','>40km'])
        cmap = mpl.cm.get_cmap('Paired')
        colors = np.array([cmap(float(ii)/len(cats)) for ii in range(0,len(cats))])
        cat_name = 'rmw'
        legend = 'RMW categories'
    elif variables_plots[k] == 'INT_RATE':
        " Intensification Rate Categories "
        cats = np.array([np.nanmin(varlist[0]),-10.,-1.,1.,10.])
        labels_cats = np.array(['<-10','-10 to -1','-1 to 1','1 to 10','>10'])
        cmap = mpl.cm.get_cmap('RdYlBu')
        colors = np.array([cmap((float(ii)/(len(labels_cats)))/(float(len(labels_cats)-1)/len(labels_cats))) for ii in range(0,(len(labels_cats)))])
        cat_name = 'int_rate'
        legend = 'Intensification Rate \n(m/s/day)'
    elif variables_plots[k] == 'INT_RATE_SMTH':
        " Intensification Rate Categories "
        cats = np.array([np.nanmin(varlist[0]),-10.,-5.,-1.,1.,5.,10.])
        labels_cats = np.array(['<-10','-10 to -5','-5 to -1','-1 to 1','1 to 5','5 to 10','>10'])
        cmap = mpl.cm.get_cmap('RdYlBu')
        colors = np.array([cmap((float(ii)/(len(labels_cats)))/(float(len(labels_cats)-1)/len(labels_cats))) for ii in range(0,(len(labels_cats)))])
        cat_name = 'int_rate_smth'
        legend = 'Smoothed Intensification Rate \n(m/s/day)'
    elif variables_plots[k] == 'ABS_INT_RATE':
        " Absolute Intensification Rate Categories "
        cats = np.array([np.nanmin(varlist[0]),1.,10.])
        labels_cats = np.array(['<1','1 to 10','>10'])
        cmap = mpl.cm.get_cmap('bone_r')
        colors = np.array([cmap((float(ii)/(len(labels_cats)))/(float(len(labels_cats)-1)/len(labels_cats))) for ii in range(0,(len(labels_cats)))])
        cat_name = 'abs_int_rate'
        legend = 'Absolute Intensification Rate \n(m/s/day)'
    elif variables_plots[k] == 'ABS_LAT':
        " Absolute Latitude Categories "
        cats = np.array([np.nanmin(varlist[0]),15.,20.,25.])
        labels_cats = np.array(['<15','15 to 20','20 to 25','>25'])
        cmap = mpl.cm.get_cmap('RdPu')
        colors = np.array([cmap((float(ii)/(len(labels_cats)))/(float(len(labels_cats)-1)/len(labels_cats))) for ii in range(0,(len(labels_cats)))])
        cat_name = 'abs_latitude'
        legend = 'Absolute Latitude \n(m/s/day)'


    if variables_secondary[k] == 'MAXWIND':
        " intensity categories "
        cats_sec = 50.
        labels_cats_sec = np.array(['< Cat.3','> Cat.3'])
        cat_name_sec = 'intensity'
        legend_sec = 'Category \n(Saffir-Simpson)'
    elif variables_secondary[k] == 'RMW':
        " RMW categories "
        cats_sec = 30.
        labels_cats_sec = np.array(['<30km','>30km'])
        cat_name_sec = 'rmw'
        legend_sec = 'RMW categories'
    elif variables_secondary[k] == 'ABS_LAT':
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

    inds_sec = []
    for i in range(0,len(inds_cat)):
        if len(np.where((varlist[1] < cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0])<5:
            inds_sec.append([np.where((varlist[1] < cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0],
                         np.where((varlist[1] > cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0]])

    inds_sec = []
    names_inds_sec = []
    for i in range(0,len(inds_cat)):
        if ((len(np.where((varlist[1] < cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0])>5) & 
            (len(np.where((varlist[1] > cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0])>5)) :
            names_inds_sec.extend([variables_plots[k]+' '+labs_cat[i]+', '+variables_secondary[k]+' '+labels_cats_sec[0],variables_plots[k]+' '+labs_cat[i]+', '+variables_secondary[k]+labels_cats_sec[1]])
            inds_sec.extend([np.where((varlist[1] < cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0],
                         np.where((varlist[1] > cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0]])
        elif (len(np.where((varlist[1] < cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0])>5):
            names_inds_sec.extend([variables_plots[k]+' '+labs_cat[i]+', '+variables_secondary[k]+' '+labels_cats_sec[0]])
            inds_sec.extend([np.where((varlist[1] < cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0]])
        elif (len(np.where((varlist[1] > cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0])>5) :
            names_inds_sec.extend([variables_plots[k]+' '+labs_cat[i]+', '+variables_secondary[k]+labels_cats_sec[1]])
            inds_sec.extend([np.where((varlist[1] > cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0]])

    mean_profiles_cats = [np.nanmean(radial_prof_scaled[inds],axis=0) for inds in inds_cat if len(inds)>0]
    mean_rmws_cats = [np.nanmean([radius_vect_km_scaled[ii][np.where(radial_prof_scaled[ii]==np.nanmax(radial_prof_scaled[ii]))[0][0]] for ii in inds],axis=0) for inds in inds_cat if len(inds)>0]
    mean_mws_cats = [np.nanmean([np.nanmax(radial_prof_scaled[ii]) for ii in inds],axis=0) for inds in inds_cat if len(inds)>0]
#    mean_diff_model_obs_cats =[np.nanmean(diff_model_obs[inds],axis=0) for inds in inds_cat if len(inds)>0] 
#    diff_model_obs_quartile_1 = [np.nanquantile(diff_model_obs[inds],0.25,axis=0) for inds in inds_cat if len(inds)>0]
#    diff_model_obs_quartile_2 = [np.nanquantile(diff_model_obs[inds],0.75,axis=0) for inds in inds_cat if len(inds)>0]    
    lats_cats = [np.nanmean([lats_eye[ii] for ii in inds],axis=0) for inds in inds_cat if len(inds)>0]
    V_chav_cats_mean = [cmp_chavas_profile(mean_rmws_cats[ii],mean_mws_cats[ii],lats_cats[ii])[0] for ii in range(0,len([ind for ind in inds_cat if len(ind)>0]))]
    radius_cats_mean = [cmp_chavas_profile(mean_rmws_cats[ii],mean_mws_cats[ii],lats_cats[ii])[1] for ii in range(0,len([ind for ind in inds_cat if len(ind)>0]))]
    median_profiles_cats = [np.nanmedian(radial_prof_scaled[inds],axis=0) for inds in inds_cat if len(inds)>0]
    median_profiles_qrt_1 = [np.nanquantile(radial_prof_scaled[inds],0.25,axis=0) for inds in inds_cat if len(inds)>0]
    median_profiles_qrt_2 = [np.nanquantile(radial_prof_scaled[inds],0.75,axis=0) for inds in inds_cat if len(inds)>0]
    stds_profiles_cats = [np.nanstd(radial_prof_scaled[inds],axis=0) for inds in inds_cat if len(inds)>0]
    median_rmws_cats = [np.nanmedian([radius_vect_km_scaled[ii][np.where(radial_prof_scaled[ii]==np.nanmax(radial_prof_scaled[ii]))[0][0]] for ii in inds],axis=0) for inds in inds_cat if len(inds)>0]
    median_mws_cats = [np.nanmedian([np.nanmax(radial_prof_scaled[ii]) for ii in inds],axis=0) for inds in inds_cat if len(inds)>0]
#    median_diff_model_obs_cats =[np.nanmedian(diff_model_obs[inds],axis=0) for inds in inds_cat if len(inds)>0] 
    lats_cats = [np.nanmedian([lats_eye[ii] for ii in inds],axis=0) for inds in inds_cat if len(inds)>0]
    V_chav_cats_median = [cmp_chavas_profile(median_rmws_cats[ii],median_mws_cats[ii],lats_cats[ii])[0] for ii in range(0,len([ind for ind in inds_cat if len(ind)>0]))]
    radius_cats_median = [cmp_chavas_profile(median_rmws_cats[ii],median_mws_cats[ii],lats_cats[ii])[1] for ii in range(0,len([ind for ind in inds_cat if len(ind)>0]))]
    inds_nodata = np.where(np.array([ii in labs_cat for ii in labels_cats]))[0]
    labels_cats = labels_cats[inds_nodata]
    colors = colors[inds_nodata]


    avg_grad_cats = []
    for ii in range(0,len(inds_cat)):

        radial_prof_ic = np.ma.array(mean_profiles_cats[ii],mask = np.isnan(mean_profiles_cats[ii]))
        radial_prof_ic.mask[radial_prof_ic.argmax()::]=True
        radial_prof_ic.mask[np.gradient(radial_prof_ic)<0]=True
        radial_prof_ic.mask[np.gradient(radial_prof_ic)<np.ma.min(np.gradient(radial_prof_ic))+0.2*(np.ma.max(np.gradient(radial_prof_ic))-np.ma.min(np.gradient(radial_prof_ic)))]=True
        radial_prof_ic.mask[np.gradient(radial_prof_ic).argmax()::]=False
        if len(np.where(radial_prof_ic.mask)[0])>0:
            radial_prof_ic.mask[0:np.max(np.where(radial_prof_ic.mask)[0])] = True
        radial_prof_ic.mask[np.isnan(radial_prof_ic)]=True
        radial_prof_ic.mask[radial_prof_ic.argmax()::]=True
        argmin_ic = np.min(np.where(radial_prof_ic.mask==False)[0])
        argmax_ic = np.max(np.where(radial_prof_ic.mask==False)[0])
        
        avg_grad_cats.append(np.mean(np.gradient(radial_prof_ic)))

    fig, ax = plt.subplots(figsize=(10,10))

    for ii in range(0,len(inds_cat)):
        
        radial_prof_ic = np.ma.array(mean_profiles_cats[ii],mask = np.isnan(mean_profiles_cats[ii]))
        radial_prof_ic.mask[radial_prof_ic.argmax()::]=True
        radial_prof_ic.mask[np.gradient(radial_prof_ic)<0]=True
        radial_prof_ic.mask[np.gradient(radial_prof_ic)<np.ma.min(np.gradient(radial_prof_ic))+0.2*(np.ma.max(np.gradient(radial_prof_ic))-np.ma.min(np.gradient(radial_prof_ic)))]=True
        radial_prof_ic.mask[np.gradient(radial_prof_ic).argmax()::]=False
        if len(np.where(radial_prof_ic.mask)[0])>0:
            radial_prof_ic.mask[0:np.max(np.where(radial_prof_ic.mask)[0])] = True
        radial_prof_ic.mask[np.isnan(radial_prof_ic)]=True
        radial_prof_ic.mask[radial_prof_ic.argmax()::]=True
        argmin_ic = np.min(np.where(radial_prof_ic.mask==False)[0])
        argmax_ic = np.max(np.where(radial_prof_ic.mask==False)[0])

        #[ax.plot(radius_scaled,radial_prof_scaled[inds_cat[ii][iii]],c=colors[ii],alpha=0.4,lw=0.2) for iii in range(0,len(inds_cat[ii]))]
        ax.plot(radius_scaled,mean_profiles_cats[ii],c='k',lw=3,zorder=2)
        ax.plot(radius_scaled,mean_profiles_cats[ii],c=colors[ii],label=labels_cats[ii],lw=2,zorder=2)
        ax.plot(radius_scaled,median_profiles_qrt_1[ii],c=colors[ii],lw=1,ls='-.',zorder=2)
        ax.plot(radius_scaled,median_profiles_qrt_2[ii],c=colors[ii],lw=1,ls='-.',zorder=2)        
        ax.fill_between(radius_scaled,median_profiles_qrt_1[ii],median_profiles_qrt_2[ii],color=colors[ii],alpha=0.3,zorder=1)
        #ax.plot(radius_scaled,radial_prof_ic,c='k',lw=5,zorder=0,ls='--')
        if ii==len(inds_cat)-1:
            ax.plot(radius_scaled[argmin_ic],radial_prof_ic[argmin_ic],'X',mfc='w',ms=15,mec='k',mew=3,zorder=5,label='eye boundary')
        else:
            ax.plot(radius_scaled[argmin_ic],radial_prof_ic[argmin_ic],'X',mfc='w',ms=15,mec='k',mew=3,zorder=5)
#        if ii==len(inds_cat)-1:
#            ax.plot(radius_scaled[[np.abs(radius_scaled-1.).argmin(),np.abs(radius_scaled-3.).argmin()]],mean_profiles_cats[ii][[np.abs(radius_scaled-1.).argmin(),np.abs(radius_scaled-3.).argmin()]],'^',mfc='r',ms=12,mec='k',mew=3,zorder=5,label='near-core area')
#        else:
#            ax.plot(radius_scaled[[np.abs(radius_scaled-1.).argmin(),np.abs(radius_scaled-3.).argmin()]],mean_profiles_cats[ii][[np.abs(radius_scaled-1.).argmin(),np.abs(radius_scaled-3.).argmin()]],'^',mfc='r',ms=12,mec='k',mew=3,zorder=5)
    
    legend = ax.legend(fontsize='xx-large',loc='upper right',frameon=True,fancybox=True)
    plt.setp(legend.get_title(),fontsize='xx-large',horizontalalignment='left')
    plt.grid(True)
    plt.xlabel('R/RMW',fontsize=22)
    plt.xlim((0,1))
    plt.ylim((0,70))
    plt.ylabel('Azimuthally Averaged Wind Speed (m/s)',fontsize=22)
    ax.tick_params(axis = 'both', which = 'major', labelsize = 22)
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/avg_profile_cat_'+cat_name+'_xlim_'+str(int(ax.get_xlim()[1]))+'.png')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10,10))

    for ii in range(0,len(inds_cat)):
        
        radial_prof_ic = np.ma.array(mean_profiles_cats[ii],mask = np.isnan(mean_profiles_cats[ii]))
        radial_prof_ic.mask[radial_prof_ic.argmax()::]=True
        radial_prof_ic.mask[np.gradient(radial_prof_ic)<0]=True
        radial_prof_ic.mask[np.gradient(radial_prof_ic)<np.ma.min(np.gradient(radial_prof_ic))+0.2*(np.ma.max(np.gradient(radial_prof_ic))-np.ma.min(np.gradient(radial_prof_ic)))]=True
        radial_prof_ic.mask[np.gradient(radial_prof_ic).argmax()::]=False
        if len(np.where(radial_prof_ic.mask)[0])>0:
            radial_prof_ic.mask[0:np.max(np.where(radial_prof_ic.mask)[0])] = True
        radial_prof_ic.mask[np.isnan(radial_prof_ic)]=True
        radial_prof_ic.mask[radial_prof_ic.argmax()::]=True
        argmin_ic = np.min(np.where(radial_prof_ic.mask==False)[0])
        argmax_ic = np.max(np.where(radial_prof_ic.mask==False)[0])

        [ax.plot(radius_scaled,radial_prof_scaled[inds_cat[ii][iii]],c=colors[ii],alpha=0.4,lw=0.2) for iii in range(0,len(inds_cat[ii]))]
        ax.plot(radius_scaled,mean_profiles_cats[ii],c='k',lw=3,zorder=2)
        ax.plot(radius_scaled,mean_profiles_cats[ii],c=colors[ii],label=labels_cats[ii],lw=2,zorder=2)
        ax.plot(radius_scaled,radial_prof_ic,c='k',lw=5,zorder=0,ls='--')
        if ii==len(inds_cat)-1:
            ax.plot(radius_scaled[[argmin_ic,argmax_ic]],radial_prof_ic[[argmin_ic,argmax_ic]],'X',mfc='w',ms=15,mec='k',mew=3,zorder=5,label='eyewall area')
        else:
            ax.plot(radius_scaled[[argmin_ic,argmax_ic]],radial_prof_ic[[argmin_ic,argmax_ic]],'X',mfc='w',ms=15,mec='k',mew=3,zorder=5)
        
        #ax.plot(radius_scaled,mean_profiles_cats_ic[ii],c=colors[ii],label=labels_cats[ii],lw=2,zorder=2)
        #ax.plot(radius_scaled,mean_profiles_cats[ii],c=colors[ii],lw=3,ls='--',zorder=2)
        #ax.plot(radius_scaled,mean_profiles_cats[ii],c='k',lw=1,zorder=2)
        #ax.plot(radius_scaled,median_profiles_qrt_1[ii],c=colors[ii],lw=1,ls='-.',zorder=2)
        #ax.plot(radius_scaled,median_profiles_qrt_2[ii],c=colors[ii],lw=1,ls='-.',zorder=2)        
        #ax.fill_between(radius_scaled,median_profiles_qrt_1[ii],median_profiles_qrt_2[ii],color=colors[ii],alpha=0.3,zorder=1)
        #ax.plot(radius_cats[ii]/avg_rmws_cats[ii],V_chav_cats[ii],ls='--',c=colors[ii],lw=2,zorder=2)
    legend = ax.legend(title = legend,fontsize='xx-large',loc='upper left',frameon=True,fancybox=True)
    plt.setp(legend.get_title(),fontsize='xx-large',horizontalalignment='left')
    plt.grid(True)
    plt.xlabel('R/RMW',fontsize=22)
    plt.xlim((0,1.2))
    plt.ylim((0,70))
    plt.ylabel('Azimuthally Averaged Wind Speed (m/s)',fontsize=22)
    ax.tick_params(axis = 'both', which = 'major', labelsize = 22)
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/avg_profile_cat_'+cat_name+'_ic.png')
    plt.close(fig)

#    fig, ax = plt.subplots(figsize=(10,10))
#
#    for ii in range(0,len(inds_cat)):
#        ax.plot(radius_scaled,mean_diff_model_obs_cats[ii],c='k',lw=3,zorder=2)
#        ax.plot(radius_scaled[mean_diff_model_obs_cats[ii].argmax()],np.max(mean_diff_model_obs_cats[ii]),marker='o',c=colors[ii],ms=8,mec='k',zorder=3)
#        ax.plot(radius_scaled,mean_diff_model_obs_cats[ii],c=colors[ii],label=labels_cats[ii]+' ('+str(len(inds_cat[ii]))+' images)',lw=2,zorder=2)
#        ax.fill_between(radius_scaled,diff_model_obs_quartile_1[ii],diff_model_obs_quartile_2[ii],color=colors[ii],alpha=0.2,zorder=2)
#        ax.plot(radius_scaled,diff_model_obs_quartile_1[ii],c=colors[ii],ls='--',lw=1,zorder=2)
#        ax.plot(radius_scaled[np.where(diff_model_obs_quartile_1[ii]==np.nanmax(diff_model_obs_quartile_1[ii]))[0][0]],np.nanmax(diff_model_obs_quartile_1[ii]),marker='v',c=colors[ii],ms=5,mec='k',zorder=3)
#        ax.plot(radius_scaled,diff_model_obs_quartile_2[ii],c=colors[ii],ls='--',lw=1,zorder=2)
#        ax.plot(radius_scaled[np.where(diff_model_obs_quartile_2[ii]==np.nanmax(diff_model_obs_quartile_2[ii]))[0][0]],np.nanmax(diff_model_obs_quartile_2[ii]),marker='^',c=colors[ii],ms=5,mec='k',zorder=3)
#        #ax.plot(radius_scaled,diff_model_obs_quartile_2[ii],ls='--',c=colors[ii],lw=2,zorder=2)
#    legend = ax.legend(title = legend,fontsize='xx-large',loc='lower right',frameon=True,fancybox=True)
#    plt.setp(legend.get_title(),fontsize='xx-large',horizontalalignment='left')
#    plt.grid(True)
#    plt.xlabel('R/RMW',fontsize=22)
#    plt.xlim((0,1.5))
#    #plt.ylim((0,60))
#    plt.ylabel('Difference between Chavas model\n and observed wind speed (m/s)',fontsize=22)
#    ax.tick_params(axis = 'both', which = 'major', labelsize = 22)
#    plt.tight_layout()
#    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/avg_profile_cat_'+cat_name+'_difference.png',dpi=200)
#    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7,4))

    for ii in range(0,len(inds_cat)):
        ax.plot(radius_scaled,stds_profiles_cats[ii],c='k',lw=3,zorder=3)
        ax.plot(radius_scaled,stds_profiles_cats[ii],c=colors[ii],label=labels_cats[ii],lw=2,zorder=3) #+' ('+str(len(inds_cat[ii]))+' images)'
        #ax.plot(radius_scaled,mean_profiles_cats_windsc[ii],c=colors[ii],lw=3,ls='--',zorder=2)
        #ax.plot(radius_scaled,mean_profiles_cats_windsc[ii],c='k',lw=1,zorder=2)
#        ax.plot(radius_scaled,median_profiles_qrt_1_windsc[ii],c=colors[ii],lw=1.5,ls='-.',zorder=2,alpha=0.8)
#        ax.plot(radius_scaled,median_profiles_qrt_2_windsc[ii],c=colors[ii],lw=1.5,ls='-.',zorder=2,alpha=0.8)
#        ax.plot(radius_scaled,median_profiles_qrt_1_windsc[ii],c='k',lw=0.5,zorder=2)
#        ax.plot(radius_scaled,median_profiles_qrt_2_windsc[ii],c='k',lw=0.5,zorder=2)
        #ax.fill_between(radius_scaled,median_profiles_qrt_1[ii],median_profiles_qrt_2[ii],color=colors[ii],alpha=0.3,zorder=1)
        #ax.plot(radius_cats[ii]/avg_rmws_cats[ii],V_chav_cats[ii],ls='--',c=colors[ii],lw=2,zorder=2)
    #legend = ax.legend(title = legends[i],fontsize='xx-large',loc='upper right',frameon=True,fancybox=True)
    #plt.setp(legend.get_title(),fontsize='xx-large',horizontalalignment='left')
    plt.grid(True)
    plt.xlabel('R/RMW',fontsize=22)
    plt.xlim((0,1.1))
    #plt.ylim((0,np.nanmax(stds_profiles_cats_windsc)))
    plt.ylabel('Standard Deviation',fontsize=22)
    ax.tick_params(axis = 'both', which = 'major', labelsize = 22)
    plt.tight_layout()
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/std_profile_cat_'+cat_name+'_ic.png',dpi=200)
    plt.close(fig)

#%%
    mean_profiles_cats_windsc = [np.nanmean(radial_prof_scaled_radius_wind[inds],axis=0) for inds in inds_cat if len(inds)>0]
    mean_profiles_cats_windsc_low_varsec = [np.nanmean(radial_prof_scaled_radius_wind[inds_sec[ii][0]],axis=0) for ii in range(0,len(inds_sec)) if len(inds_cat[ii])>0]
    mean_profiles_cats_windsc_high_varsec = [np.nanmean(radial_prof_scaled_radius_wind[inds_sec[ii][1]],axis=0) for ii in range(0,len(inds_sec)) if len(inds_cat[ii])>0]
    stds_profiles_cats_windsc = [np.nanstd(radial_prof_scaled_radius_wind[inds],axis=0) for inds in inds_cat if len(inds)>0]
    mean_rmws_cats_windsc = [np.nanmean([radius_vect_km_scaled[ii][np.where(radial_prof_scaled_radius_wind[ii]==np.nanmax(radial_prof_scaled_radius_wind[ii]))[0][0]] for ii in inds],axis=0) for inds in inds_cat if len(inds)>0]
    mean_mws_cats_windsc = [np.nanmean([np.nanmax(radial_prof_scaled_radius_wind[ii]) for ii in inds],axis=0) for inds in inds_cat if len(inds)>0]
    lats_cats = [np.nanmean([lats_eye[ii] for ii in inds],axis=0) for inds in inds_cat if len(inds)>0]
    V_chav_cats_mean = [cmp_chavas_profile(mean_rmws_cats_windsc[ii],mean_mws_cats_windsc[ii],lats_cats[ii])[0] for ii in range(0,len([ind for ind in inds_cat if len(ind)>0]))]
    radius_cats_mean = [cmp_chavas_profile(mean_rmws_cats_windsc[ii],mean_mws_cats_windsc[ii],lats_cats[ii])[1] for ii in range(0,len([ind for ind in inds_cat if len(ind)>0]))]
    median_profiles_cats_windsc = [np.nanmedian(radial_prof_scaled_radius_wind[inds],axis=0) for inds in inds_cat if len(inds)>0]
    median_profiles_qrt_1_windsc = [np.nanquantile(radial_prof_scaled_radius_wind[inds],0.25,axis=0) for inds in inds_cat if len(inds)>0]
    median_profiles_qrt_2_windsc = [np.nanquantile(radial_prof_scaled_radius_wind[inds],0.75,axis=0) for inds in inds_cat if len(inds)>0]
    median_rmws_cats_windsc = [np.nanmedian([radius_vect_km_scaled[ii][np.where(radial_prof_scaled_radius_wind[ii]==np.nanmax(radial_prof_scaled_radius_wind[ii]))[0][0]] for ii in inds],axis=0) for inds in inds_cat if len(inds)>0]
    median_mws_cats_windsc = [np.nanmedian([np.nanmax(radial_prof_scaled_radius_wind[ii]) for ii in inds],axis=0) for inds in inds_cat if len(inds)>0]
    lats_cats = [np.nanmedian([lats_eye[ii] for ii in inds],axis=0) for inds in inds_cat if len(inds)>0]
    V_chav_cats_median = [cmp_chavas_profile(median_rmws_cats_windsc[ii],median_mws_cats_windsc[ii],lats_cats[ii])[0] for ii in range(0,len([ind for ind in inds_cat if len(ind)>0]))]
    radius_cats_median = [cmp_chavas_profile(median_rmws_cats_windsc[ii],median_mws_cats_windsc[ii],lats_cats[ii])[1] for ii in range(0,len([ind for ind in inds_cat if len(ind)>0]))]
    inds_nodata = np.where(np.array([len(ii) for ii in inds_cat])>0)[0]
    inds_cat = np.array(inds_cat)[inds_nodata]
    labels_cats = labels_cats[inds_nodata]
    colors = colors[inds_nodata]


    fig, ax = plt.subplots(figsize=(7,10))

    for ii in range(0,len(inds_cat)):

        radial_prof_ic = np.ma.array(mean_profiles_cats[ii],mask = np.isnan(mean_profiles_cats[ii]))
        radial_prof_ic.mask[radial_prof_ic.argmax()::]=True
        radial_prof_ic.mask[np.gradient(radial_prof_ic)<0]=True
        radial_prof_ic.mask[np.gradient(radial_prof_ic)<np.ma.min(np.gradient(radial_prof_ic))+0.2*(np.ma.max(np.gradient(radial_prof_ic))-np.ma.min(np.gradient(radial_prof_ic)))]=True
        radial_prof_ic.mask[np.gradient(radial_prof_ic).argmax()::]=False
        if len(np.where(radial_prof_ic.mask)[0])>0:
            radial_prof_ic.mask[0:np.max(np.where(radial_prof_ic.mask)[0])] = True
        radial_prof_ic.mask[np.isnan(radial_prof_ic)]=True
        radial_prof_ic.mask[radial_prof_ic.argmax()::]=True
        argmin_ic = np.min(np.where(radial_prof_ic.mask==False)[0])
        argmax_ic = np.max(np.where(radial_prof_ic.mask==False)[0])
        
        
        [ax.plot(radius_scaled,radial_prof_scaled_radius_wind[inds_cat[ii][iii]],c=colors[ii],alpha=0.8,lw=0.2) for iii in range(0,len(inds_cat[ii]))]
        ax.plot(radius_scaled,mean_profiles_cats_windsc[ii],c='k',lw=3,zorder=3)
        ax.plot(radius_scaled,mean_profiles_cats_windsc[ii],c=colors[ii],label=labels_cats[ii],lw=2,zorder=3) #+' ('+str(len(inds_cat[ii]))+' images)'
        #ax.plot(radius_scaled,mean_profiles_cats_windsc[ii],c=colors[ii],lw=3,ls='--',zorder=2)
        #ax.plot(radius_scaled,mean_profiles_cats_windsc[ii],c='k',lw=1,zorder=2)
#        ax.plot(radius_scaled,median_profiles_qrt_1_windsc[ii],c=colors[ii],lw=1.5,ls='-.',zorder=2,alpha=0.8)
#        ax.plot(radius_scaled,median_profiles_qrt_2_windsc[ii],c=colors[ii],lw=1.5,ls='-.',zorder=2,alpha=0.8)
#        ax.plot(radius_scaled,median_profiles_qrt_1_windsc[ii],c='k',lw=0.5,zorder=2)
#        ax.plot(radius_scaled,median_profiles_qrt_2_windsc[ii],c='k',lw=0.5,zorder=2)
        #ax.fill_between(radius_scaled,median_profiles_qrt_1[ii],median_profiles_qrt_2[ii],color=colors[ii],alpha=0.3,zorder=1)
        #ax.plot(radius_cats[ii]/avg_rmws_cats[ii],V_chav_cats[ii],ls='--',c=colors[ii],lw=2,zorder=2)
    legend = ax.legend(title = legend,fontsize='xx-large',loc='upper left',frameon=True,fancybox=True)
    plt.setp(legend.get_title(),fontsize='xx-large',horizontalalignment='left')
    plt.grid(True)
    plt.xlabel('R/RMW',fontsize=22)
    plt.xlim((0,1.1))
    plt.ylim((0,1.1))
    plt.ylabel('Azimuthally Averaged Wind Speed scaled by MW',fontsize=22)
    ax.tick_params(axis = 'both', which = 'major', labelsize = 22)
    plt.tight_layout()
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/avg_profile_cat_'+cat_name+'_windsc.png',dpi=200)
    plt.close(fig)
    
    
    fig, ax = plt.subplots(figsize=(10,10))

    for ii in range(0,len(inds_cat)):
        #[ax.plot(radius_scaled,radial_prof_scaled_radius_wind[inds_cat[ii][iii]],c=colors[ii],alpha=0.8,lw=0.2) for iii in range(0,len(inds_cat[ii]))]
        #ax.plot(radius_scaled,mean_profiles_cats_windsc[ii],c=colors[ii],lw=2,alpha=0.5,zorder=0)
        #ax.plot(radius_scaled,mean_profiles_cats_windsc[ii],c=colors[ii],label=labels_cats[ii],lw=2,zorder=3)
        if ii==0:
                    ax.plot(radius_scaled,mean_profiles_cats_windsc_low_varsec[ii],c='k',lw=1,ls=':',marker='8',mec='k',mfc = ((1,1,0,0)),markersize=8,zorder=3,label=variables_secondary[k]+labels_cats_sec[0])
                    ax.plot(radius_scaled,mean_profiles_cats_windsc_high_varsec[ii],c='k',lw=1,ls='--',marker='P',mfc=((1,1,0,0)),markersize=12,mec='k',zorder=3,label=variables_secondary[k]+labels_cats_sec[1])
        ax.plot(radius_scaled,mean_profiles_cats_windsc_low_varsec[ii],c='k',lw=1,ls=':',zorder=3)
        ax.plot(radius_scaled,mean_profiles_cats_windsc_low_varsec[ii],marker='8',markersize=8,markevery=1,mec='k',ls='',c=colors[ii],lw=3,alpha=0.8,label = labels_cats[ii],zorder=3)
        ax.plot(radius_scaled,mean_profiles_cats_windsc_high_varsec[ii],c='k',lw=1,ls='--',zorder=3)
        ax.plot(radius_scaled,mean_profiles_cats_windsc_high_varsec[ii],marker='P',markersize=12,markevery=1,mec='k',ls='',c=colors[ii],lw=3,alpha=0.8,zorder=3)

    legend = ax.legend(fontsize='xx-large',loc='upper left',frameon=True,fancybox=True)
    plt.setp(legend.get_title(),fontsize='xx-large',horizontalalignment='left')
    plt.grid(True)
    plt.xlabel('R/RMW',fontsize=22)
    plt.xlim((0.,1.))
#    plt.ylim((0,1.1))
    #plt.ylabel('Azimuthally Averaged Wind Speed scaled by MW',fontsize=22)
    ax.tick_params(axis = 'both', which = 'major', labelsize = 22)
    plt.tight_layout()
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/avg_profile_cat_'+cat_name+'_windsc_subcats_'+variables_secondary[k]+'.png',dpi=200)
    plt.close(fig)
    

    
    fig, ax = plt.subplots(figsize=(10,10))

    for ii in range(0,len(inds_cat)):
        #[ax.plot(radius_scaled,radial_prof_scaled_radius_wind[inds_cat[ii][iii]],c=colors[ii],alpha=0.8,lw=0.2) for iii in range(0,len(inds_cat[ii]))]
        #ax.plot(radius_scaled,mean_profiles_cats_windsc[ii],c=colors[ii],lw=2,alpha=0.5,zorder=0)
        #ax.plot(radius_scaled,mean_profiles_cats_windsc[ii],c=colors[ii],label=labels_cats[ii],lw=2,zorder=3)
        if ii==0:
                    ax.plot(radius_scaled,np.gradient(mean_profiles_cats_windsc_low_varsec[ii]),c='k',lw=1,ls=':',zorder=3,label=variables_secondary[k]+labels_cats_sec[0])
                    ax.plot(radius_scaled,np.gradient(mean_profiles_cats_windsc_high_varsec[ii]),c='k',lw=1,ls='--',zorder=3,label=variables_secondary[k]+labels_cats_sec[1])
        ax.plot(radius_scaled,np.gradient(mean_profiles_cats_windsc_low_varsec[ii]),ls=':',c=colors[ii],lw=2,alpha=0.8,label = labels_cats[ii],zorder=3)
        ax.plot(radius_scaled,np.gradient(mean_profiles_cats_windsc_high_varsec[ii]),ls='--',c=colors[ii],lw=2,alpha=0.8,zorder=3)

    legend = ax.legend(fontsize='xx-large',loc='upper left',frameon=True,fancybox=True)
    plt.setp(legend.get_title(),fontsize='xx-large',horizontalalignment='left')
    plt.grid(True)
    plt.xlabel('R/RMW',fontsize=22)
    plt.xlim((0.,1.))
#    plt.ylim((0,1.1))
    #plt.ylabel('Azimuthally Averaged Wind Speed scaled by MW',fontsize=22)
    ax.tick_params(axis = 'both', which = 'major', labelsize = 22)
    plt.tight_layout()
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/avg_profile_gradient_cat_'+cat_name+'_windsc_subcats_'+variables_secondary[k]+'.png',dpi=200)
    plt.close(fig)
    
    
    fig, ax = plt.subplots(figsize=(7,4))

    for ii in range(0,len(inds_cat)):
        ax.plot(radius_scaled,stds_profiles_cats_windsc[ii],c='k',lw=3,zorder=3)
        ax.plot(radius_scaled,stds_profiles_cats_windsc[ii],c=colors[ii],label=labels_cats[ii],lw=2,zorder=3) #+' ('+str(len(inds_cat[ii]))+' images)'
        #ax.plot(radius_scaled,mean_profiles_cats_windsc[ii],c=colors[ii],lw=3,ls='--',zorder=2)
        #ax.plot(radius_scaled,mean_profiles_cats_windsc[ii],c='k',lw=1,zorder=2)
#        ax.plot(radius_scaled,median_profiles_qrt_1_windsc[ii],c=colors[ii],lw=1.5,ls='-.',zorder=2,alpha=0.8)
#        ax.plot(radius_scaled,median_profiles_qrt_2_windsc[ii],c=colors[ii],lw=1.5,ls='-.',zorder=2,alpha=0.8)
#        ax.plot(radius_scaled,median_profiles_qrt_1_windsc[ii],c='k',lw=0.5,zorder=2)
#        ax.plot(radius_scaled,median_profiles_qrt_2_windsc[ii],c='k',lw=0.5,zorder=2)
        #ax.fill_between(radius_scaled,median_profiles_qrt_1[ii],median_profiles_qrt_2[ii],color=colors[ii],alpha=0.3,zorder=1)
        #ax.plot(radius_cats[ii]/avg_rmws_cats[ii],V_chav_cats[ii],ls='--',c=colors[ii],lw=2,zorder=2)
    #legend = ax.legend(title = legends[i],fontsize='xx-large',loc='upper right',frameon=True,fancybox=True)
    #plt.setp(legend.get_title(),fontsize='xx-large',horizontalalignment='left')
    plt.grid(True)
    plt.xlabel('R/RMW',fontsize=22)
    plt.xlim((0,1.1))
    #plt.ylim((0,np.nanmax(stds_profiles_cats_windsc)))
    plt.ylabel('Standard Deviation',fontsize=22)
    ax.tick_params(axis = 'both', which = 'major', labelsize = 22)
    plt.tight_layout()
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/std_profile_cat_'+cat_name+'_windsc.png',dpi=200)
    plt.close(fig)

    
    fig, ax = plt.subplots(figsize=(7,4))

    for ii in range(0,len(inds_cat)):
        ax.plot(radius_scaled,stds_profiles_cats_windsc[ii],c='k',lw=3,zorder=3)
        ax.plot(radius_scaled,stds_profiles_cats_windsc[ii],c=colors[ii],label=labels_cats[ii],lw=2,zorder=3) #+' ('+str(len(inds_cat[ii]))+' images)'
        #ax.plot(radius_scaled,mean_profiles_cats_windsc[ii],c=colors[ii],lw=3,ls='--',zorder=2)
        #ax.plot(radius_scaled,mean_profiles_cats_windsc[ii],c='k',lw=1,zorder=2)
#        ax.plot(radius_scaled,median_profiles_qrt_1_windsc[ii],c=colors[ii],lw=1.5,ls='-.',zorder=2,alpha=0.8)
#        ax.plot(radius_scaled,median_profiles_qrt_2_windsc[ii],c=colors[ii],lw=1.5,ls='-.',zorder=2,alpha=0.8)
#        ax.plot(radius_scaled,median_profiles_qrt_1_windsc[ii],c='k',lw=0.5,zorder=2)
#        ax.plot(radius_scaled,median_profiles_qrt_2_windsc[ii],c='k',lw=0.5,zorder=2)
        #ax.fill_between(radius_scaled,median_profiles_qrt_1[ii],median_profiles_qrt_2[ii],color=colors[ii],alpha=0.3,zorder=1)
        #ax.plot(radius_cats[ii]/avg_rmws_cats[ii],V_chav_cats[ii],ls='--',c=colors[ii],lw=2,zorder=2)
    #legend = ax.legend(title = legends[i],fontsize='xx-large',loc='upper right',frameon=True,fancybox=True)
    #plt.setp(legend.get_title(),fontsize='xx-large',horizontalalignment='left')
    plt.grid(True)
    plt.xlabel('R/RMW',fontsize=22)
    plt.xlim((0,1.1))
    #plt.ylim((0,np.nanmax(stds_profiles_cats_windsc)))
    plt.ylabel('Standard Deviation',fontsize=22)
    ax.tick_params(axis = 'both', which = 'major', labelsize = 22)
    plt.tight_layout()
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/std_profile_cat_'+cat_name+'_windsc.png',dpi=200)
    plt.close(fig)

#%%
    

variables_plots = np.array(['MAXWIND'])
variables_secondary = np.array(['RMW'])

for k in range(0,len(variables_plots)):

    varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in [variables_plots[k],variables_secondary[k]]]
    varnames_plot = [np.array(data.VAR_LONG_NAME[data.VAR_NAME == i])[0] for i in [variables_plots[k],variables_secondary[k]]]
    varlist = np.array(varlist)
    rad_scaled = radius_scaled.copy()
    radial_prof_scaled = radial_profiles_scaled.copy()
    radial_prof_scaled_radius_wind = radial_profiles_scaled_radius_wind.copy()
    radius_vect_km_scaled = radius_vectors_km_scaled.copy()

    """Plots for average radial profiles"""

    if deal_outl == 1:
        varlist = np.delete(varlist,exclude_IDs,1)
        radial_prof_scaled = np.delete(radial_prof_scaled,exclude_IDs,0)
        radial_prof_scaled_radius_wind = np.delete(radial_prof_scaled_radius_wind,exclude_IDs,0)
        radius_vect_km_scaled = np.delete(radius_vect_km_scaled,exclude_IDs,0)


    if variables_plots[k] == 'MAXWIND':
        " intensity categories "
        cats = 50.
        labels_cats = np.array(['$< Cat.3$','$\geqslant Cat.3$'])
        cat_name = 'intensity'
        legend = 'Category \n(Saffir-Simpson)'


    if variables_secondary[k] == 'RMW':
        " RMW categories "
        cats_sec = 40.
        labels_cats_sec = np.array(['$<40km$','$\geqslant40km$'])
        cat_name_sec = 'rmw'
        legend_sec = 'RMW categories'

    inds_cat = []
    labs_cat = []
    inds_cat = np.array([np.where(varlist[0] < cats)[0], np.where(varlist[0] >= cats)[0]])
    labs_cat = labels_cats

    inds_sec = []
    names_inds_sec = []
    for i in range(0,len(inds_cat)):
        if ((len(np.where((varlist[1] < cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0])>5) & 
            (len(np.where((varlist[1] > cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0])>5)) :
            names_inds_sec.extend([variables_plots[k]+' '+labs_cat[i]+', '+variables_secondary[k]+labels_cats_sec[0],variables_plots[k]+' '+labs_cat[i]+', '+variables_secondary[k]+labels_cats_sec[1]])
            inds_sec.extend([np.where((varlist[1] < cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0],
                         np.where((varlist[1] > cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0]])
        elif (len(np.where((varlist[1] < cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0])>5):
            names_inds_sec.extend([variables_plots[k]+' '+labs_cat[i]+', '+variables_secondary[k]+labels_cats_sec[0]])
            inds_sec.extend([np.where((varlist[1] < cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0]])
        elif (len(np.where((varlist[1] > cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0])>5) :
            names_inds_sec.extend([variables_plots[k]+' '+labs_cat[i]+', '+variables_secondary[k]+labels_cats_sec[1]])
            inds_sec.extend([np.where((varlist[1] > cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0]])

    
    mean_profiles_cats = [np.nanmean(radial_prof_scaled_radius_wind[inds],axis=0) for inds in inds_sec if len(inds)>0]
    mean_rmws_cats = [np.nanmean([radius_vect_km_scaled[ii][np.where(radial_prof_scaled_radius_wind[ii]==np.nanmax(radial_prof_scaled_radius_wind[ii]))[0][0]] for ii in inds],axis=0) for inds in inds_sec if len(inds)>0]
    mean_mws_cats = [np.nanmean([np.nanmax(radial_prof_scaled_radius_wind[ii]) for ii in inds],axis=0) for inds in inds_sec if len(inds)>0]
#    mean_diff_model_obs_cats =[np.nanmean(diff_model_obs[inds],axis=0) for inds in inds_sec if len(inds)>0] 
#    diff_model_obs_quartile_1 = [np.nanquantile(diff_model_obs[inds],0.25,axis=0) for inds in inds_sec if len(inds)>0]
#    diff_model_obs_quartile_2 = [np.nanquantile(diff_model_obs[inds],0.75,axis=0) for inds in inds_sec if len(inds)>0]    
    lats_cats = [np.nanmean([lats_eye[ii] for ii in inds],axis=0) for inds in inds_sec if len(inds)>0]
    V_chav_cats_mean = [cmp_chavas_profile(mean_rmws_cats[ii],mean_mws_cats[ii],lats_cats[ii])[0] for ii in range(0,len([ind for ind in inds_sec if len(ind)>0]))]
    radius_cats_mean = [cmp_chavas_profile(mean_rmws_cats[ii],mean_mws_cats[ii],lats_cats[ii])[1] for ii in range(0,len([ind for ind in inds_sec if len(ind)>0]))]
    median_profiles_cats = [np.nanmedian(radial_prof_scaled_radius_wind[inds],axis=0) for inds in inds_sec if len(inds)>0]
    median_profiles_qrt_1 = [np.nanquantile(radial_prof_scaled_radius_wind[inds],0.25,axis=0) for inds in inds_sec if len(inds)>0]
    median_profiles_qrt_2 = [np.nanquantile(radial_prof_scaled_radius_wind[inds],0.75,axis=0) for inds in inds_sec if len(inds)>0]
    stds_profiles_cats = [np.nanstd(radial_prof_scaled_radius_wind[inds],axis=0) for inds in inds_sec if len(inds)>0]
    median_rmws_cats = [np.nanmedian([radius_vect_km_scaled[ii][np.where(radial_prof_scaled_radius_wind[ii]==np.nanmax(radial_prof_scaled_radius_wind[ii]))[0][0]] for ii in inds],axis=0) for inds in inds_sec if len(inds)>0]
    median_mws_cats = [np.nanmedian([np.nanmax(radial_prof_scaled_radius_wind[ii]) for ii in inds],axis=0) for inds in inds_sec if len(inds)>0]
#    median_diff_model_obs_cats =[np.nanmedian(diff_model_obs[inds],axis=0) for inds in inds_sec if len(inds)>0] 
    lats_cats = [np.nanmedian([lats_eye[ii] for ii in inds],axis=0) for inds in inds_sec if len(inds)>0]
    V_chav_cats_median = [cmp_chavas_profile(median_rmws_cats[ii],median_mws_cats[ii],lats_cats[ii])[0] for ii in range(0,len([ind for ind in inds_sec if len(ind)>0]))]
    radius_cats_median = [cmp_chavas_profile(median_rmws_cats[ii],median_mws_cats[ii],lats_cats[ii])[1] for ii in range(0,len([ind for ind in inds_sec if len(ind)>0]))]
    labels_cats = names_inds_sec
    colors = ['red','blue','green']


    fig, ax = plt.subplots(figsize=(10,10))

    for ii in range(0,len(inds_sec)):
        
        radial_prof_ic = np.ma.array(mean_profiles_cats[ii],mask = np.isnan(mean_profiles_cats[ii]))
        radial_prof_ic.mask[radial_prof_ic.argmax()::]=True
        radial_prof_ic.mask[np.gradient(radial_prof_ic)<0]=True
        radial_prof_ic.mask[np.gradient(radial_prof_ic)<np.ma.min(np.gradient(radial_prof_ic))+0.2*(np.ma.max(np.gradient(radial_prof_ic))-np.ma.min(np.gradient(radial_prof_ic)))]=True
        radial_prof_ic.mask[np.gradient(radial_prof_ic).argmax()::]=False
        if len(np.where(radial_prof_ic.mask)[0])>0:
            radial_prof_ic.mask[0:np.max(np.where(radial_prof_ic.mask)[0])] = True
        radial_prof_ic.mask[np.isnan(radial_prof_ic)]=True
        radial_prof_ic.mask[radial_prof_ic.argmax()::]=True
        argmin_ic = np.min(np.where(radial_prof_ic.mask==False)[0])
        argmax_ic = np.max(np.where(radial_prof_ic.mask==False)[0])

        #[ax.plot(radius_scaled,radial_prof_scaled[inds_cat[ii][iii]],c=colors[ii],alpha=0.4,lw=0.2) for iii in range(0,len(inds_cat[ii]))]
        ax.plot(radius_scaled,mean_profiles_cats[ii],c='k',lw=3,zorder=2)
        ax.plot(radius_scaled,mean_profiles_cats[ii],c=colors[ii],label=labels_cats[ii],lw=2,zorder=2)
        ax.plot(radius_scaled,median_profiles_qrt_1[ii],c=colors[ii],lw=1,ls='-.',zorder=2)
        ax.plot(radius_scaled,median_profiles_qrt_2[ii],c=colors[ii],lw=1,ls='-.',zorder=2)        
        ax.fill_between(radius_scaled,median_profiles_qrt_1[ii],median_profiles_qrt_2[ii],color=colors[ii],alpha=0.3,zorder=1)
        #ax.plot(radius_scaled,radial_prof_ic,c='k',lw=5,zorder=0,ls='--')
        if ii==len(inds_sec)-1:
            ax.plot(radius_scaled[argmin_ic],radial_prof_ic[argmin_ic],'X',mfc='w',ms=15,mec='k',mew=3,zorder=5,label='eye boundary')
        else:
            ax.plot(radius_scaled[argmin_ic],radial_prof_ic[argmin_ic],'X',mfc='w',ms=15,mec='k',mew=3,zorder=5)
#        if ii==len(inds_cat)-1:
#            ax.plot(radius_scaled[[np.abs(radius_scaled-1.).argmin(),np.abs(radius_scaled-3.).argmin()]],mean_profiles_cats[ii][[np.abs(radius_scaled-1.).argmin(),np.abs(radius_scaled-3.).argmin()]],'^',mfc='r',ms=12,mec='k',mew=3,zorder=5,label='near-core area')
#        else:
#            ax.plot(radius_scaled[[np.abs(radius_scaled-1.).argmin(),np.abs(radius_scaled-3.).argmin()]],mean_profiles_cats[ii][[np.abs(radius_scaled-1.).argmin(),np.abs(radius_scaled-3.).argmin()]],'^',mfc='r',ms=12,mec='k',mew=3,zorder=5)
    
    legend = ax.legend(fontsize='xx-large',loc='upper left',frameon=True,fancybox=True)
    plt.setp(legend.get_title(),fontsize='xx-large',horizontalalignment='left')
    plt.grid(True)
    plt.xlabel('R/RMW',fontsize=22)
    plt.xlim((0,4))
    #plt.ylim((0,70))
    plt.ylabel('Azimuthally Averaged Wind Speed (m/s)',fontsize=22)
    ax.tick_params(axis = 'both', which = 'major', labelsize = 22)
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/avg_profile_3groups_xlim_'+str(int(ax.get_xlim()[1]))+'.png')
    plt.close(fig)
   
    
    
    
    
    
    
#%%
    

variables_plots = np.array(['MAXWIND','RMW_AZIM_AVG','EYEWALL_GRAD','MAXWIND_AZIM_AVG','RMW_AZIM_AVG','NC_GRAD','VAR_YSLP','VAR_SHP','VAR_RMW','VAR_MW'])


varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in variables_plots]
varnames_plot = [np.array(data.VAR_LONG_NAME[data.VAR_NAME == i])[0] for i in variables_plots]
varlist = np.array(varlist)
rad_scaled = radius_scaled.copy()
radial_prof_scaled = radial_profiles_scaled.copy()
radial_prof_scaled_radius_wind = radial_profiles_scaled_radius_wind.copy()
radius_vect_km_scaled = radius_vectors_km_scaled.copy()

# Standardize data
for ii in range(6,len(varlist)):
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
elif variables_plots[0] == 'INT_RATE_SMTH':
    " Intensification Rate Categories "
    cats = np.array([np.nanmin(varlist[0]),-10.,-5.,-1.,1.,5.,10.])
    labels_cats = np.array(['<-10','-10 to -5','-5 to -1','-1 to 1','1 to 5','5 to 10','>10'])
    cmap = mpl.cm.get_cmap('RdYlBu')
    colors = np.array([cmap((float(ii)/(len(labels_cats)))/(float(len(labels_cats)-1)/len(labels_cats))) for ii in range(0,(len(labels_cats)))])
    cat_name = 'int_rate_smth'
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
    legend_sec = 'RMW categories'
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

mean_ywll_grd_cats = [np.nanmean(varlist[2][inds],axis=0) for inds in inds_cat if len(inds)>0]
mean_maxwnds_cats = [np.nanmean(varlist[0][inds],axis=0) for inds in inds_cat if len(inds)>0]
mean_rmws_cats = [np.nanmean(varlist[4][inds],axis=0) for inds in inds_cat if len(inds)>0]

mean_comps_cats = [np.nanmean((varlist[2]-varlist[3]/varlist[4])[inds],axis=0) for inds in inds_cat if len(inds)>0]
qrt1_comps_cats = [np.nanquantile((varlist[2]-varlist[3]/varlist[4])[inds],0.25,axis=0) for inds in inds_cat if len(inds)>0]
qrt2_comps_cats = [np.nanquantile((varlist[2]-varlist[3]/varlist[4])[inds],0.75,axis=0) for inds in inds_cat if len(inds)>0]

mean_ncgrd_cats = [np.nanmean(varlist[5][inds],axis=0) for inds in inds_cat if len(inds)>0]
qrt1_ncgrd_cats = [np.nanquantile(varlist[5][inds],0.25,axis=0) for inds in inds_cat if len(inds)>0]
qrt2_ncgrd_cats = [np.nanquantile(varlist[5][inds],0.75,axis=0) for inds in inds_cat if len(inds)>0]


mean_ywll_grd_cats_0 = [np.nanmean(varlist[2][inds],axis=0) for inds in inds_sec[:,0] if len(inds)>5]
mean_maxwnds_cats_0 = [np.nanmean(varlist[0][inds],axis=0) for inds in inds_sec[:,0] if len(inds)>5]
mean_rmws_cats_0 = [np.nanmean(varlist[4][inds],axis=0) for inds in inds_sec[:,0] if len(inds)>5]

mean_comps_cats_0 = [np.nanmean((varlist[2]-varlist[3]/varlist[4])[inds],axis=0) for inds in inds_sec[:,0] if len(inds)>5]
qrt1_comps_cats_0 = [np.nanquantile((varlist[2]-varlist[3]/varlist[4])[inds],0.25,axis=0) for inds in inds_sec[:,0] if len(inds)>5]
qrt2_comps_cats_0 = [np.nanquantile((varlist[2]-varlist[3]/varlist[4])[inds],0.75,axis=0) for inds in inds_sec[:,0] if len(inds)>5]

mean_ncgrd_cats_0 = [np.nanmean(varlist[5][inds],axis=0) for inds in inds_sec[:,0] if len(inds)>5]
qrt1_ncgrd_cats_0 = [np.nanquantile(varlist[5][inds],0.25,axis=0) for inds in inds_sec[:,0] if len(inds)>5]
qrt2_ncgrd_cats_0 = [np.nanquantile(varlist[5][inds],0.75,axis=0) for inds in inds_sec[:,0] if len(inds)>5]


mean_ywll_grd_cats_1 = [np.nanmean(varlist[2][inds],axis=0) for inds in inds_sec[:,1] if len(inds)>5]
mean_maxwnds_cats_1 = [np.nanmean(varlist[0][inds],axis=0) for inds in inds_sec[:,1] if len(inds)>5]
mean_rmws_cats_1 = [np.nanmean(varlist[4][inds],axis=0) for inds in inds_sec[:,1] if len(inds)>5]

mean_comps_cats_1 = [np.nanmean((varlist[2]-varlist[3]/varlist[4])[inds],axis=0) for inds in inds_sec[:,1] if len(inds)>5]
qrt1_comps_cats_1 = [np.nanquantile((varlist[2]-varlist[3]/varlist[4])[inds],0.25,axis=0) for inds in inds_sec[:,1] if len(inds)>5]
qrt2_comps_cats_1 = [np.nanquantile((varlist[2]-varlist[3]/varlist[4])[inds],0.75,axis=0) for inds in inds_sec[:,1] if len(inds)>5]

mean_ncgrd_cats_1 = [np.nanmean(varlist[5][inds],axis=0) for inds in inds_sec[:,1] if len(inds)>5]
qrt1_ncgrd_cats_1 = [np.nanquantile(varlist[5][inds],0.25,axis=0) for inds in inds_sec[:,1] if len(inds)>5]
qrt2_ncgrd_cats_1 = [np.nanquantile(varlist[5][inds],0.75,axis=0) for inds in inds_sec[:,1] if len(inds)>5]


fig,ax = plt.subplots(figsize=(10,10))

plt.plot(varlist[0][varlist[1] < cats_sec],(varlist[2]-varlist[3]/varlist[4])[varlist[1] < cats_sec],'+',c='orangered',label=variables_plots[1]+labels_cats_sec[0])
plt.plot(varlist[0][varlist[1] >= cats_sec],(varlist[2]-varlist[3]/varlist[4])[varlist[1] >= cats_sec],'+',c='purple',label=variables_plots[1]+labels_cats_sec[1])
plt.plot(mean_maxwnds_cats_0,mean_comps_cats_0,'-o',c='orangered',label = 'binned mean values, '+variables_plots[1]+labels_cats_sec[0])
plt.plot(mean_maxwnds_cats_1,mean_comps_cats_1,'-o',c='purple',label = 'binned mean values, '+variables_plots[1]+labels_cats_sec[1])
plt.fill_between(mean_maxwnds_cats_0, qrt1_comps_cats_0, qrt2_comps_cats_0,color='orangered',alpha=0.3)
plt.fill_between(mean_maxwnds_cats_1, qrt1_comps_cats_1, qrt2_comps_cats_1,color='purple',alpha=0.3)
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
plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/distrib_'+variables_plots[2]+'_v_'+variables_plots[0]+'_2groups.png')
plt.close(fig)



fig,ax = plt.subplots(figsize=(10,10))

plt.plot(varlist[0][varlist[1] < cats_sec],varlist[5][varlist[1] < cats_sec],'+',c='orangered',label=variables_plots[1]+labels_cats_sec[0])
plt.plot(varlist[0][varlist[1] >= cats_sec],varlist[5][varlist[1] >= cats_sec],'+',c='purple',label=variables_plots[1]+labels_cats_sec[1])
plt.plot(mean_maxwnds_cats_0,mean_ncgrd_cats_0,'-o',c='orangered',label='binned mean values, '+variables_plots[1]+labels_cats_sec[0])
plt.plot(mean_maxwnds_cats_1,mean_ncgrd_cats_1,'-o',c='purple',label='binned mean values, '+variables_plots[1]+labels_cats_sec[1])
plt.fill_between(mean_maxwnds_cats_0, qrt1_ncgrd_cats_0, qrt2_ncgrd_cats_0,color='orangered',alpha=0.3)
plt.fill_between(mean_maxwnds_cats_1, qrt1_ncgrd_cats_1, qrt2_ncgrd_cats_1,color='purple',alpha=0.3)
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
plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/distrib_'+variables_plots[5]+'_v_'+variables_plots[0]+'_2groups.png')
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
plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/distrib_'+variables_plots[2]+'_v_'+variables_plots[0]+'.png')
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

plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/distrib_'+variables_plots[5]+'_v_'+variables_plots[0]+'.png')
plt.close(fig)


mean_variances_4sig_cats = np.array([np.nanmean(varlist[6::][:,inds],axis=1) for inds in inds_cat if len(inds)>0])
qrt1_variances_4sig_cats = np.array([np.nanquantile(varlist[6::][:,inds],0.25,axis=1) for inds in inds_cat if len(inds)>0])
qrt2_variances_4sig_cats = np.array([np.nanquantile(varlist[6::][:,inds],0.75,axis=1) for inds in inds_cat if len(inds)>0])
#mean_maxwnds_cats = [np.nanmean(varlist[0][inds],axis=0) for inds in inds_cat if len(inds)>0]
#mean_rmws_cats = [np.nanmean(varlist[4][inds],axis=0) for inds in inds_cat if len(inds)>0]


fig,ax = plt.subplots(figsize=(10,10))
colors=['darkblue','darkgreen','firebrick','darkgoldenrod']
for i in range(0,len(mean_variances_4sig_cats[0])):
    plt.plot(mean_maxwnds_cats,mean_variances_4sig_cats[:,i],'-^',color=colors[i],label=' '.join(varnames_plot[6::][i].split(' ')[:-1]))
    plt.plot(mean_maxwnds_cats,qrt1_variances_4sig_cats[:,i],':',color=colors[i],alpha=0.7)
    plt.plot(mean_maxwnds_cats,qrt2_variances_4sig_cats[:,i],':',color=colors[i],alpha=0.7)
plt.xlabel(varnames_plot[0],fontsize=20)
plt.ylabel('Average Normed Signal Variance',fontsize=20)
#plt.grid(True)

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
legend = ax.legend(fontsize='xx-large',loc='upper right',frameon=True,fancybox=True)
plt.tight_layout()

plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/distrib_'+variables_plots[5]+'_v_'+variables_plots[0]+'.png')
plt.close(fig)


#%%


variables_plots = np.array(['MAXWIND','RMW','VAR_YSLP','VAR_SHP','VAR_RMW','VAR_MW'])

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


if variables_plots[0] == 'MAXWIND':
    " intensity categories "
    cats = 50.
    labels_cats = np.array(['$< Cat.3$','$\geqslant Cat.3$'])
    cat_name = 'intensity'
    legend = 'Category \n(Saffir-Simpson)'


if variables_plots[1] == 'RMW':
    " RMW categories "
    cats_sec = 40.
    labels_cats_sec = np.array(['$\geqslant40km$','$<40km$'])
    cat_name_sec = 'rmw'
    legend_sec = 'RMW categories'

inds_cat = []
labs_cat = []
inds_cat = np.array([np.where(varlist[0] < cats)[0], np.where(varlist[0] >= cats)[0]])
labs_cat = labels_cats

inds_sec = []
names_inds_sec = []
for i in range(0,len(inds_cat)):
    if ((len(np.where((varlist[1] >= cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0])>5) & 
        (len(np.where((varlist[1] < cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0])>5)) :
        names_inds_sec.extend([variables_plots[0]+' '+labs_cat[i]+'\n'+variables_plots[1]+labels_cats_sec[0],variables_plots[0]+' '+labs_cat[i]+'\n'+variables_plots[1]+labels_cats_sec[1]])
        inds_sec.extend([np.where((varlist[1] >= cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0],
                     np.where((varlist[1] < cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0]])
    elif (len(np.where((varlist[1] >= cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0])>5):
        names_inds_sec.extend([variables_plots[0]+' '+labs_cat[i]+'\n'+variables_plots[1]+labels_cats_sec[0]])
        inds_sec.extend([np.where((varlist[1] >= cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0]])
    elif (len(np.where((varlist[1] < cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0])>5) :
        names_inds_sec.extend([variables_plots[0]+' '+labs_cat[i]+'\n'+variables_plots[1]+labels_cats_sec[1]])
        inds_sec.extend([np.where((varlist[1] < cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0]])

mean_variances_4sig_cats = np.array([np.nanmean(varlist[2::][:,inds],axis=1) for inds in inds_sec if len(inds)>0])
qrt1_variances_4sig_cats = np.array([np.nanquantile(varlist[2::][:,inds],0.25,axis=1) for inds in inds_sec if len(inds)>0])
qrt2_variances_4sig_cats = np.array([np.nanquantile(varlist[2::][:,inds],0.75,axis=1) for inds in inds_sec if len(inds)>0])
#mean_maxwnds_cats = [np.nanmean(varlist[0][inds],axis=0) for inds in inds_cat if len(inds)>0]
#mean_rmws_cats = [np.nanmean(varlist[4][inds],axis=0) for inds in inds_cat if len(inds)>0]


fig,ax = plt.subplots(figsize=(10,10))
colors=['darkblue','darkgreen','firebrick','darkgoldenrod']
for i in range(0,len(mean_variances_4sig_cats[0])):
    ax.plot(np.arange(0,len(mean_variances_4sig_cats)),mean_variances_4sig_cats[:,i],'-^',color=colors[i],label=' '.join(varnames_plot[2::][i].split(' ')[:-1]))
    ax.plot(np.arange(0,len(mean_variances_4sig_cats)),qrt1_variances_4sig_cats[:,i],':',lw=1.,color=colors[i])
    ax.plot(np.arange(0,len(mean_variances_4sig_cats)),qrt2_variances_4sig_cats[:,i],':',lw=1.,color=colors[i])
legend = ax.legend(fontsize='xx-large',loc='upper right',frameon=True,fancybox=True)
ax.set_xticks(np.arange(0,len(mean_variances_4sig_cats)))
ax.set_xticklabels(names_inds_sec,fontsize=15)


    #plt.fill_between(np.arange(0,len(mean_variances_4sig_cats)),qrt1_variances_4sig_cats[:,i],qrt2_variances_4sig_cats[:,i],color=colors[i],alpha=0.3)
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

plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/distrib_'+variables_plots[2]+'_v_'+variables_plots[0]+'.png')
plt.close(fig)


#%%

imgIDs_plot_profile = ['RS2__OWI_CC_20180913T105836_20180913T110059_56107_212E5',
                       'RS2__OWI_CC_20161006T223232_20161006T223348_46010_E08E4',
                       'S1B_EW_OWIH_CC_20180829T075408_20180829T075612_012475_017011',
                       'S1A_EW_OWIH_CC_20180808T041303_20180808T041507_023150_0283BF',
                       'S1A_EW_OWIH_CC_20181009T234410_20181009T234610_024066_02A153',
                       'S1A_IW_OWIH_CC_20170908T220242_20170908T220357_018290_01EC26']
#
#for i in range(0,len(imgIDs_plot_profile)):
#    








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
plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/scatter_plots/'+variables_plots[0]+'_'+variables_plots[1]+'_reg_10qts.png')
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
    n, bins, patches = plt.hist(var, 30, normed=1, facecolor='green', edgecolor='k', alpha=0.75)
    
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


var_labels = ['INT_RATE','ABS_INT_RATE','INT_RATE_RATE','INT_RATE_SMTH','ABS_INT_RATE_SMTH','INT_RATE_RATE_SMTH',
              'INT_RATE_+2H','INT_RATE_SMTH_+2H',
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

