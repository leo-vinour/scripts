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
from basic_functions import tonan_outliers, convert_str_array_to_num, smth_butter, haversine
from data_process_lib import harmonize_orientation
import pandas as pds

import dash
import dash_core_components as dcc
import dash_html_components as html
from dash.dependencies import Input, Output, State
import base64
import scipy as scp

import plotly.graph_objs as go


""" This is the main script for statistical processing of SAR image extracted data. \n \

1st section : definition of functions, reading the input file with image data and defining additional variables, \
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

ell = nc.groups['Ellipse_Fitting']
ell_wr_windval = ell.variables['ellipse_wr_values'][:]
ell_wr_angles = ell.variables['ellipse_angles_wr'][:]
ell_wr_npts = ell.variables['ellipse_npts_wr'][:]
ell_wr_errors = ell.variables['ellipse_errors_wr'][:]

bess = nc.groups['Bessel_Decomposition']
lons_bess = bess.variables['lon_bessel'][:]
lats_bess = bess.variables['lat_bessel'][:]
bess_powers = bess.variables['power_bessel_comp'][:]
diff_wn1 = bess.variables['diff_wn_1'][:]

nc.close()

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

ell_wr_angles = ell_wr_angles*180/np.pi
ell_wr_angles = [harmonize_orientation(tau) for tau in ell_wr_angles]
error_cumul_ell = (np.transpose([np.max(ell_wr_errors,1)])-ell_wr_errors)*(1-ell_wr_npts)
outl = np.array([np.where(np.isnan(tonan_outliers(error_cumul_ell_i,m=10))==True)[0] for error_cumul_ell_i in error_cumul_ell])
for i in range(0,len(error_cumul_ell)):
    ell_wr_angles[i].mask[outl[i]] = True

mean_rotation = [np.mean(np.gradient(diri)) for diri in ell_wr_angles]
abs_mean_rotation = [np.mean(np.abs(np.gradient(diri))) for diri in ell_wr_angles]
std_orientation_gradient = [np.std(np.gradient(diri)) for diri in ell_wr_angles]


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
    wns_sums = [len(np.where((np.cumsum(wns_sorted[::-1,ii])>95)==False)[0]) for ii in range(0,np.shape(wns_sorted)[1])]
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


variables = [imgIDs,cycnames,dates,years,basins,windmaxs_bt,lats_eye_bt,categories_bt,
             pmins_bt,rmws_bt,np.log(rmws_bt),trspds_bt,int_rate_bt,int_rate_bt_12ha,int_rate_bt_12hp,
             int_rate_bt_6ha,int_rate_bt_6hp,int_rate_rate_bt,int_rate_rate_bt_12ha,
             int_rate_rate_bt_12hp,int_rate_rate_bt_6ha,
             int_rate_rate_bt_6hp,int_rate_smth_bt,int_rate_smth_bt_12ha,int_rate_smth_bt_12hp,
             int_rate_smth_bt_6ha,int_rate_smth_bt_6hp,
             int_rate_rate_smth_bt,int_rate_rate_smth_bt_6ha,
             int_rate_rate_smth_bt_6hp,np.abs(int_rate_bt_6ha),
             int_rate_rate_smth_bt_12ha,int_rate_rate_smth_bt_12hp,np.abs(int_rate_bt_12ha),
             np.abs(int_rate_smth_bt),np.abs(int_rate_rate_smth_bt),
             mean_int_rate_var,mean_int_rate_smth_var,dtime_windpeak_bt,
             int_phase_bt,sst_100s,sst_200s,cw_100s,cw_200s,lons_eye,lats_eye,windmaxs_sar, 
             rmw_sar,np.log(rmw_sar),1/rmw_sar,yslp_mean_avg,1/yslp_mean_avg,np.log(yslp_mean_avg),(windmaxs_sar-avg_eye_wind)/rmw_sar,
             (windmaxs_sar-avg_eye_wind)/rmw_sar-yslp_max_1,(windmaxs_sar-avg_eye_wind)/rmw_sar-yslp_max_2,
             np.log((windmaxs_sar-avg_eye_wind)/rmw_sar),
             hetero_ratio,int_shp,int_rmw,int_r34,int_mw,int_yslp1,
             var_shp,var_rmw,var_r34,var_mw,var_yslp1,
             1/(var_shp),1/(var_rmw),1/(var_r34),1/(var_mw),1/(var_yslp1),
             np.log(var_shp),np.log(var_rmw),np.log(var_r34),np.log(var_mw),np.log(var_yslp1),mean_rotation,
             np.abs(mean_rotation),var_exp_2D_wn1,var_exp_2D_wn2,
             var_exp_2D_wn3,var_exp_2D_wn4,var_exp_2D_wn5,var_exp_2D_wn6,var_exp_2D_wn7,
             var_exp_2D_wn8,var_exp_2D_wn9,var_exp_2D_wn10,mean_wn_2D, 
             std_wn_2D,mean_nbcomp_expvar,std_nbcomp_expvar,shear_2days,
             np.abs(shear_2days),np.log(np.abs(shear_2days)),shear_1day,np.abs(shear_1day),np.log(np.abs(shear_1day)),epks_shp[1],
             epks_shp[2],epks_shp[3],epks_shp[4],epks_shp[5],epks_mw[1],epks_mw[2],epks_mw[3],epks_mw[4],epks_mw[5],
             epks_rmw[1],epks_rmw[2],epks_rmw[3],epks_rmw[4],epks_rmw[5],
             epks_yslp[1],epks_yslp[2],epks_yslp[3],epks_yslp[4],epks_yslp[5],diff_wn1,
             avg_eye_wind/windmaxs_sar,var_eye_wind]

variable_names = ['ID','EVENT','DATE','YEAR','BASIN','MAXWIND_BT','LAT_BT','CAT_BT',
                  'PMIN_BT','RMW_BT','LOG_RMW_BT','TRSPD','INT_RATE',
                  'INT_RATE_-2H','INT_RATE_+2H','INT_RATE_-6H','INT_RATE_+6H',
                  'INT_RATE_RATE','INT_RATE_RATE_-2H','INT_RATE_RATE_+2H','INT_RATE_RATE_-6H','INT_RATE_RATE_+6H',
                  'INT_RATE_SMTH','INT_RATE_SMTH_-2H','INT_RATE_SMTH_+2H','INT_RATE_SMTH_-6H','INT_RATE_SMTH_+6H',
                  'INT_RATE_RATE_SMTH',
                  'INT_RATE_RATE_SMTH_-2H','INT_RATE_RATE_SMTH_+2H','ABS_INT_RATE_-2H',
                  'INT_RATE_RATE_SMTH_-6H','INT_RATE_RATE_SMTH_+6H','ABS_INT_RATE_-6H',
                  'ABS_INT_RATE_SMTH','ABS_INT_RATE_RATE_SMTH',
                  'MEAN_INT_RATE_VAR','MEAN_INT_RATE_SMTH_VAR',
                  'DTIME_WINDPK','INT_PHASE','SST_100',
                  'SST_200','CW_100','CW_200','LON','LAT',
                  'MAXWIND','RMW','LOG_RMW','INV_RMW','YSLP','INV_YSLP','LOG_YSLP','MAXWND_%_RMW','RANKINE_DIST_1','RANKINE_DIST_1',
                  'LOG_MAXWND_%_RMW','HRATIO','INT_SHP','INT_RMW','INT_R34',
                  'INT_MW','INT_YSLP','VAR_SHP','VAR_RMW','VAR_R34',
                  'VAR_MW','VAR_YSLP','INV_VAR_SHP','INV_VAR_RMW','INV_VAR_R34',
                  'INV_VAR_MW','INV_VAR_YSLP','LOG_VAR_SHP','LOG_VAR_RMW','LOG_VAR_R34',
                  'LOG_VAR_MW','LOG_VAR_YSLP','MEAN_ROTATION','ABS_MEAN_ROTATION',
                  'VAR_EXP_WN1','VAR_EXP_WN2',
                  'VAR_EXP_WN3','VAR_EXP_WN4','VAR_EXP_WN5','VAR_EXP_WN6',
                  'VAR_EXP_WN7','VAR_EXP_WN8','VAR_EXP_WN9','VAR_EXP_WN10',
                  'MEAN_WN_2D','STD_WN_2D','MEAN_NBCMP_EXPVAR','STD_NBCMP_EXPVAR',
                  'SHEAR_2DAYS','ABS_SHEAR_2DAYS','LOG_ABS_SHEAR_2DAYS','SHEAR_1DAY',
                  'ABS_SHEAR_1DAY','LOG_ABS_SHEAR_1DAY','SHP_WN1','SHP_WN2','SHP_WN3','SHP_WN4','SHP_WN5',
                  'MW_WN1','MW_WN2','MW_WN3','MW_WN4','MW_WN5','RMW_WN1','RMW_WN2','RMW_WN3','RMW_WN4','RMW_WN5',
                  'YSLP_WN1','YSLP_WN2','YSLP_WN3','YSLP_WN4','YSLP_WN5','MIN_MAX_WN1','FRACTION_EYE_WIND','VAR_EYE_WIND']

variable_long_names = ['Image ID','Event name','Event date','Year','Basin',
                       'Max. Wind Speed ($m.s^{-1}$, from b.-t.)','Latitude (from b.t.)',
                       'Category (Saffir-Simpson scale)','Minimum Pressure (hPa, from b.-t.)',
                       'Radius of Maximum Wind (km, from b.-t.)','Logarithm of Radius of Maximum Wind (km, from b.-t.)',
                       'Translation speed ($m.s^{-1}$, from b.-t.)','Intensification rate ($m.s^{-1}.day^{-1}$)',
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
                       'Cold Wake (100 km radius)','Cold Wake (200 km radius)','TC center longitude','TC center latitude',
                       'Maximum wind ($m.s^{-1}$)','Radius of maximum wind (km)','Logarithm of Radius of maximum wind (km)','Inverse of Radius of maximum wind (km)',
                       'Average inner-core wind radial gradient (dV/dR, $m.s^{-1}.km^{-1}$)','Inverse of average inner-core wind radial gradient (dV/dR, $m.s^{-1}.km^{-1}$)',
                       'Logarithm of average inner-core wind radial gradient (dV/dR, $m.s^{-1}.km^{-1}$)','(Max. Wind-central wind)/RMW',
                       'Difference between Rankine approx. and dV/dR (1)','Difference between Rankine approx. and dV/dR (2)','Logarithm of (Max. Wind-central wind)/RMW',
                       'Heterogeneity ratio',
                       'Eye shape spectrum integral','RMW spectrum integral','R34 spectrum integral',
                       'Max. wind spectrum integral','dV/dR spectrum integral','Eye shape variance','RMW variance','R34 variance',
                       'Max. wind variance','dV/dR variance','Inverse of eye shape variance','Inverse of RMW variance','Inverse of R34 variance',
                       'Inverse of Max. wind variance','Inverse of dV/dR variance','Logarithm of eye shape variance','Logarithm of RMW variance','Logarithm of R34 variance',
                       'Logarithm of Max. wind variance','Logarithm of dV/dR variance','Average TC self-rotation','Absolute average self-rotation',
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
                       'Wind Speed in the eye w.r.t. Max. Wind','Variance of wind speed in the eye ($m.s^{-1}$)']


for var in variables:
    var = np.ma.array(var)
    var.mask = np.arange(0,len(var))*0
    var.mask[var==np.nan]=True

flattened_vars = []
for i in range(0,np.shape(variables)[1]):
    props_i = [[i,variable_names[j],variable_long_names[j],variables[0][i],variables[4][i],variables[3][i],variables[j][i]]\
               for j in range(0,len(variables))]
    flattened_vars.extend(props_i)

flattened_vars = np.array(flattened_vars)

dict_data = {'VAR_INDEX':flattened_vars[:,0],'VAR_NAME':flattened_vars[:,1],'VAR_LONG_NAME':flattened_vars[:,2],\
             'VAR_ID':flattened_vars[:,3],\
             'BASIN':flattened_vars[:,4],'YEAR':flattened_vars[:,5],'VAR_VALUE':flattened_vars[:,6]}
data = pds.DataFrame(data=dict_data)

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
                    'RS2__OWI_CC_20180308T012408_20180308T012739_53400_9C4C8',
                    'RS2__OWI_CC_20150801T072303_20150801T072419_39827_E0BEB',
                    'RS2__OWI_CC_20150803T152928_20150803T153044_39860_E0BF0',
                    'RS2__OWI_CC_20160925T092440_20160925T092703_45845_28142',
                    'RS2__OWI_CC_20151023T124550_20151023T124825_41016_2D9AB'])

exclude_IDs = np.ravel([np.where(data.VAR_ID==ii)[0] for ii in img_names_delete if (len(np.where(data.VAR_ID==ii)[0])>0)])

data = data.drop(index=exclude_IDs )

var_slider = 'YEAR'

path_img_0 = '/home/datawork-cersat-public/project/shoc/SAR_processing_leo/mean_div_signal_for_fft/S1/plots/S1B_EW_OWIH_CC_20180818T204359_20180818T204703_012322_016B56/polar_snap_S1B_EW_OWIH_CC_20180818T204359_20180818T204703_012322_016B56.png'
img = base64.b64encode(open(path_img_0, 'rb').read())

RANGE=[0, 1]


external_stylesheets = ['https://codepen.io/chriddyp/pen/bWLwgP.css']

app = dash.Dash(__name__, external_stylesheets=external_stylesheets)

var_names = data['VAR_LONG_NAME'].unique()

app.layout = html.Div([
    html.Div([
        html.Div([

        html.Div([
            dcc.Dropdown(
                id='xaxis-column',
                options=[{'label': i, 'value': i} for i in var_names],
                value=data['VAR_LONG_NAME'][5]
            )
        ],
        style={'width': '30%', 'display': 'inline-block','textAlign':'left'}),

        html.Div([
            dcc.Dropdown(
                id='yaxis-column',
                options=[{'label': i, 'value': i} for i in var_names],
                value=data['VAR_LONG_NAME'][13])
            ],
            style={'width': '30%', 'display': 'inline-block','textAlign':'left'}
            ),
            
        html.Div([
            dcc.Dropdown(
                id='marker-color',
                options=[{'label':i, 'value':i} for i in var_names],
                value=data['VAR_LONG_NAME'][6])
                ],
                style={'width':'30%','display':'inline-block','textAlign':'right'})
            ],
            style={'width':'50%','display':'inline-block','textAlign':'center'}),
        
        html.Div(id='img-snap-title',style={'width':'50%','display':'inline-block','textAlign':'center'})
    ]),

    html.Div([

        html.Div([dcc.Graph(id='main-graphic')],style={'width':'40%','height': '30em','display': 'inline-block'}),

        html.Div([dcc.Graph(id='image-snap')],style={'width':'30%','height': '30em','display':'inline-block'}),
        
        html.Div([dcc.Graph(id='bt-info')],style={'width':'30%','height': '30em','display':'inline-block'})

    ]),

    html.Div([dcc.Checklist(id='main--checklist',
                            options=[{'label':data.VAR_VALUE[data.VAR_NAME=='CAT_BT'].unique()[ii],'value':ii} for ii in range(0,len(data.VAR_VALUE[data.VAR_NAME=='CAT_BT'].unique()))],
                            values=np.arange(0,len(data.VAR_VALUE[data.VAR_NAME=='CAT_BT'].unique())),labelStyle={'display':'inline-block'})]),
            
#            dcc.RangeSlider(
#        id='main--slider',
#        value=[0,len(data['BASIN'].unique())],
#        max=len(data['BASIN'].unique())-1,
#        marks={ii: data['BASIN'].unique()[ii] for ii in range(0,len(data['BASIN'].unique()))},
#        step=None,
#        updatemode='mouseup'
#    )],style={'width':'60%','height': '10em','display':'inline-block'}),
    
#    html.Div([html.Button(id='subplot-1-make',n_clicks=0,children='Make 1st subplot',style={'width':'50%'}),
#              html.Button(id='subplot-2-make',n_clicks=0,children='Make 2nd subplot',style={'width':'50%'})],
#    style={'display':'inline-block'}),

#    html.Div([
#        html.Div([dcc.Dropdown(
#                id='xaxis-column-sub1',options=[{'label': i,'value': i} for i in var_names],value=data['VAR_LONG_NAME'][0])],
#        style={'width':'25%','display':'inline-block'}),
#        html.Div([dcc.Dropdown(
#                id='yaxis-column-sub1',options=[{'label': i,'value': i} for i in var_names],value=data['VAR_LONG_NAME'][1])],
#        style={'width':'25%','display':'inline-block'}),
#        html.Div([dcc.Dropdown(
#                id='xaxis-column-sub2',options=[{'label': i,'value': i} for i in var_names],value=data['VAR_LONG_NAME'][0])],
#        style={'width':'25%','display':'inline-block'}),
#        html.Div([dcc.Dropdown(
#                id='yaxis-column-sub2',options=[{'label': i,'value': i} for i in var_names],value=data['VAR_LONG_NAME'][1])],
#        style={'width':'25%','display':'inline-block'})
#    ],style={'height': '10em'}),

    html.Div([
            html.Div([dcc.Graph(id='subplot-1')],style={'width':'48%','display':'inline-block'}),
            html.Div([dcc.Graph(id='subplot-2')],style={'width':'48%','display':'inline-block'})])

    ])

@app.callback(
    Output('main-graphic', 'figure'),
    [Input('xaxis-column', 'value'),
     Input('yaxis-column', 'value'),
     Input('marker-color', 'value'),
     Input('main--checklist', 'values')])
def update_graph(xaxis_column_name, yaxis_column_name, marker_color, checklist_values):

    basin_ids = data['BASIN'].copy()

    for ii in range(0,len(data['BASIN'].unique())):
        basin_ids[data['BASIN']==data['BASIN'].unique()[ii]] = ii

    dff = data[[i in checklist_values for i in basin_ids]]

    return {
        'data': [go.Scatter(
            x=dff[dff['VAR_LONG_NAME'] == xaxis_column_name]['VAR_VALUE'],
            y=dff[dff['VAR_LONG_NAME'] == yaxis_column_name]['VAR_VALUE'],
            text=dff[dff['VAR_LONG_NAME'] == yaxis_column_name]['VAR_ID'],
            customdata=dff[dff['VAR_LONG_NAME'] == yaxis_column_name]['VAR_ID'],
            mode='markers',
            marker={
                'color': convert_str_array_to_num(np.array(dff[dff['VAR_LONG_NAME'] == marker_color]['VAR_VALUE'])),
                'colorscale':'Jet',
                'size': 15,
                'opacity': 0.5,
                'line': {'width': 2, 'color': 'rgb('+','.join([str(i) for i in np.array(mpl.colors.to_rgb('k'))*255])+')'}
            }
        )],
        'layout': go.Layout(
            xaxis={
                'title': xaxis_column_name,
            },
            yaxis={
                'title': yaxis_column_name,
            },
            margin={'l': 40, 'b': 40, 't': 10, 'r': 0},
            clickmode='event+select'
        )
    }


def create_snap(dff, path_out_proc):
    safe = dff.VAR_VALUE[dff['VAR_NAME']=='ID'].values[0]
    sat_img = safe[0:2]
    if sat_img == 'S1':
        sat_img = 'S1'
    else:
        sat_img='RS2'
    path_img = path_out_proc+sat_img+'/plots/'+safe+'/polar_snap_'+safe+'.png'
    img = base64.b64encode(open(path_img, 'rb').read())
    return {
            'data': [],
            'layout': go.Layout(
                
                xaxis = {
                    'showgrid': False,
                    'range': RANGE
                },
                yaxis = {
                    'showgrid': False,
                    'range': RANGE,
                    'scaleanchor': 'x',
                    'scaleratio': 1
                },
                height = 600,
                images = [{
                    'xref': 'x',
                    'yref': 'y',
                    'x': RANGE[0],
                    'y': RANGE[1],
                    'sizex': RANGE[1] - RANGE[0],
                    'sizey': RANGE[1] - RANGE[0],
                    'sizing': 'stretch',
                    'layer': 'below',
                    'source': 'data:image/png;base64,{}'.format(img)
                }],
            )
        }


def create_bt_recap(dff, path_out_proc):
    safe = dff.VAR_VALUE[dff['VAR_NAME']=='ID'].values[0]
    sat_img = safe[0:2]
    if sat_img == 'S1':
        sat_img = 'S1'
    else:
        sat_img='RS2'
    path_img = path_out_proc+sat_img+'/plots/'+safe+'/recap_life_cycle_'+safe+'.png'
    img = base64.b64encode(open(path_img, 'rb').read())
    return {
            'data': [],
            'layout': go.Layout(
                
                xaxis = {
                    'showgrid': False,
                    'range': RANGE
                },
                yaxis = {
                    'showgrid': False,
                    'range': RANGE,
                    'scaleanchor': 'x',
                    'scaleratio': 1
                },
                height = 600,
                images = [{
                    'xref': 'x',
                    'yref': 'y',
                    'x': RANGE[0],
                    'y': RANGE[1],
                    'sizex': RANGE[1] - RANGE[0],
                    'sizey': RANGE[1] - RANGE[0],
                    'layer': 'below',
                    'source': 'data:image/png;base64,{}'.format(img)
                }],
            )
        }


def modal_decomp(dff, path_out_proc):
    safe = dff.VAR_VALUE[dff['VAR_NAME']=='ID'].values[0]
    sat_img = safe[0:2]
    if sat_img == 'S1':
        sat_img = 'S1'
    else:
        sat_img='RS2'
    path_img = path_out_proc+sat_img+'/plots/'+safe+'/2D_field_decomp_fields_'+safe+'.png'
    img_bess = base64.b64encode(open(path_img, 'rb').read())
    path_img = path_out_proc+sat_img+'/plots/'+safe+'/2D_field_decomp_wn_percent_'+safe+'.png'
    img_energ = base64.b64encode(open(path_img, 'rb').read())
    path_img = path_out_proc+sat_img+'/plots/'+safe+'/2D_field_decomp_wn_angle_'+safe+'.png'
    img_phase = base64.b64encode(open(path_img, 'rb').read())    
    return {
            'data': [],
            'layout': go.Layout(
                
                xaxis = {
                    'showgrid': False,
                    'range': RANGE
                },
                yaxis = {
                    'showgrid': False,
                    'range': RANGE,
                    'scaleanchor': 'x',
                    'scaleratio': 1
                },
                height = 600,
                images = [{
                    'xref': 'x',
                    'yref': 'y',
                    'x': RANGE[0],
                    'y': RANGE[1],
                    'sizex': RANGE[1] - RANGE[0],
                    'sizey': 0.5*(RANGE[1] - RANGE[0]),
                    'layer': 'below',
                    'source': 'data:image/png;base64,{}'.format(img_bess)
                },
                {
                    'xref': 'x',
                    'yref': 'y',
                    'x': RANGE[0],
                    'y': float(RANGE[1])/2,
                    'sizex': RANGE[1] - RANGE[0],
                    'sizey': 0.25*(RANGE[1] - RANGE[0]),
                    'layer': 'below',
                    'source': 'data:image/png;base64,{}'.format(img_energ)
                },
                {
                    'xref': 'x',
                    'yref': 'y',
                    'x': RANGE[0],
                    'y': float(RANGE[1])/4,
                    'sizex': RANGE[1] - RANGE[0],
                    'sizey': 0.25*(RANGE[1] - RANGE[0]),
                    'layer': 'below',
                    'source': 'data:image/png;base64,{}'.format(img_phase)
                }],
            )
        }
            

def ellipses(dff, path_out_proc):
    safe = dff.VAR_VALUE[dff['VAR_NAME']=='ID'].values[0]
    sat_img = safe[0:2]
    if sat_img == 'S1':
        sat_img = 'S1'
    else:
        sat_img='RS2'
    path_img = path_out_proc+sat_img+'/plots/'+safe+'/ellipses_'+safe+'.png'
    img = base64.b64encode(open(path_img, 'rb').read())
    return {
            'data': [],
            'layout': go.Layout(
                
                xaxis = {
                    'showgrid': False,
                    'range': RANGE
                },
                yaxis = {
                    'showgrid': False,
                    'range': RANGE,
                    'scaleanchor': 'x',
                    'scaleratio': 1
                },
                height = 600,
                images = [{
                    'xref': 'x',
                    'yref': 'y',
                    'x': RANGE[0],
                    'y': RANGE[1],
                    'sizex': RANGE[1] - RANGE[0],
                    'sizey': RANGE[1] - RANGE[0],
                    'layer': 'below',
                    'source': 'data:image/png;base64,{}'.format(img)
                }],
            )
        }


@app.callback(
    Output('image-snap','figure'),
    [Input('main-graphic', 'clickData')])
def update_snap(clickData):
    print clickData['points'][0]['customdata']
    dff = data[data['VAR_ID']==clickData['points'][0]['customdata']]
    return create_snap(dff,path_out_proc)

@app.callback(
    Output('bt-info','figure'),
    [Input('main-graphic', 'clickData')])
def update_bt(clickData):
    print clickData['points'][0]['customdata']
    dff = data[data['VAR_ID']==clickData['points'][0]['customdata']]
    return create_bt_recap(dff,path_out_proc)


@app.callback(
    Output('subplot-1','figure'),
    [Input('main-graphic', 'clickData')])
def update_decomp(clickData):
    print clickData['points'][0]['customdata']
    dff = data[data['VAR_ID']==clickData['points'][0]['customdata']]
    return modal_decomp(dff,path_out_proc)

@app.callback(
    Output('subplot-2','figure'),
    [Input('main-graphic', 'clickData')])
def update_ell(clickData):
    print clickData['points'][0]['customdata']
    dff = data[data['VAR_ID']==clickData['points'][0]['customdata']]
    return ellipses(dff,path_out_proc)


@app.callback(
    Output('img-snap-title','children'),
    [Input('main-graphic', 'clickData')])
def update_snap_title(clickData):
    print clickData['points'][0]['customdata']
    dff = data[data['VAR_ID']==clickData['points'][0]['customdata']]
    safe = dff.VAR_VALUE[dff['VAR_NAME']=='ID'].values[0]
    return safe
#
#def create_subscatter(dff,xaxislabel,yaxislabel):
#    return {
#        'data': [go.Scatter(
#            x=dff[dff['VAR_LONG_NAME'] == xaxislabel]['VAR_VALUE'],
#            y=dff[dff['VAR_LONG_NAME'] == yaxislabel]['VAR_VALUE'],
#            text=dff[dff['VAR_LONG_NAME'] == yaxislabel]['VAR_ID'],
#            customdata=dff[dff['VAR_LONG_NAME'] == yaxislabel]['VAR_ID'],
#            mode='markers',
#            marker={
#                'color': 'darkorange',
#                'size': 15,
#                'opacity': 0.5,
#                'line': {'width': 2, 'color': 'rgb('+','.join([str(i) for i in np.array(mpl.colors.to_rgb('maroon'))*255])+')'}
#            }
#        )],
#        'layout': go.Layout(
#            xaxis={
#                'title': xaxislabel,
#            },
#            yaxis={
#                'title': yaxislabel,
#            },
#            margin={'l': 40, 'b': 40, 't': 10, 'r': 0},
#        )
#    }
#
#
#@app.callback(
#    Output('subplot-1','figure'),
#    [Input('subplot-1-make','n_clicks'),
#     Input('xaxis-column-sub1','value'),
#     Input('yaxis-column-sub1','value')],
#    [State('main-graphic','selectedData')])
#def update_sub1(make,xaxislabel1,yaxislabel1,selectedData):
#    safes = [p['customdata'] for p in selectedData['points']]
#    dff = data.iloc[np.hstack([np.where([data['VAR_ID']==i]) for i in safes])[1]]
#    return create_subscatter(dff,xaxislabel1,yaxislabel1)
#
#@app.callback(
#    Output('subplot-2','figure'),
#    [Input('subplot-2-make','n_clicks'),
#     Input('xaxis-column-sub2','value'),
#     Input('yaxis-column-sub2','value')],
#    [State('main-graphic','selectedData'),])
#def update_sub2(make,xaxislabel2,yaxislabel2,selectedData):
#    safes = [p['customdata'] for p in selectedData['points']]
#    dff = data.iloc[np.hstack([np.where([data['VAR_ID']==i]) for i in safes])[1]]
#    return create_subscatter(dff,xaxislabel2,yaxislabel2)
#



#@app.callback(
#    Output('image-snap','figure'),
#    [Input('subplot-1', 'clickData')])
#def update_snap_s1(clickData):
#    print clickData['points'][0]['customdata']
#    dff = data[data['VAR_ID']==clickData['points'][0]['customdata']]
#    return create_snap(dff,path_out_proc)
#
#@app.callback(
#    Output('bt-info','figure'),
#    [Input('subplot-1', 'clickData')])
#def update_bt_s1(clickData):
#    print clickData['points'][0]['customdata']
#    dff = data[data['VAR_ID']==clickData['points'][0]['customdata']]
#    return create_bt_recap(dff,path_out_proc)
#
#@app.callback(
#    Output('img-snap-title','children'),
#    [Input('subplot-1', 'clickData')])
#def update_snap_title_s1(clickData):
#    print clickData['points'][0]['customdata']
#    dff = data[data['VAR_ID']==clickData['points'][0]['customdata']]
#    safe = dff.VAR_VALUE[dff['VAR_NAME']=='ID'].values[0]
#    
#    return safe
#
#
#
#@app.callback(
#    Output('image-snap','figure'),
#    [Input('subplot-2', 'clickData')])
#def update_snap_s2(clickData):
#    print clickData['points'][0]['customdata']
#    dff = data[data['VAR_ID']==clickData['points'][0]['customdata']]
#    return create_snap(dff,path_out_proc)
#
#@app.callback(
#    Output('bt-info','figure'),
#    [Input('subplot-2', 'clickData')])
#def update_bt_s2(clickData):
#    print clickData['points'][0]['customdata']
#    dff = data[data['VAR_ID']==clickData['points'][0]['customdata']]
#    return create_bt_recap(dff,path_out_proc)
#
#@app.callback(
#    Output('img-snap-title','children'),
#    [Input('subplot-2', 'clickData')])
#def update_snap_title_s2(clickData):
#    print clickData['points'][0]['customdata']
#    dff = data[data['VAR_ID']==clickData['points'][0]['customdata']]
#    safe = dff.VAR_VALUE[dff['VAR_NAME']=='ID'].values[0]
#    
#    return safe


if __name__ == '__main__':
    app.run_server(debug=True)
