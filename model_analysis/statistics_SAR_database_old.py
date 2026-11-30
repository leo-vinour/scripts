#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 26 14:03:25 2018

@author: stage-legos
"""

import sys
import glob
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
import gc
import numpy as np
import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA   
import matplotlib.pyplot as plt
import matplotlib.mlab as mlab
import matplotlib.image as mpimg
import timeit
from pygam import LinearGAM
import os
import matplotlib as mpl
from matplotlib.offsetbox import (OffsetImage,
                                  AnnotationBbox)
import pandas as pd
import scipy as sp
import sklearn.svm as svm
import sklearn.model_selection as msl
import sklearn.discriminant_analysis as dan
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
import seaborn as sb
import netCDF4 as nc4
from basic_functions import tonan_outliers
from data_process_lib import harmonize_orientation



""" This is the main script for statistical processing of SAR image extracted data. \n \

1st section : definition of functions, reading the input file with image data and defining additional variables, \
making control plots of comparison with best-track data

"""

def remove_nan_samples(varlist):
    
    """ keep only samples where none variable is NaN """
    nan_ind = np.zeros(len(varlist[0]))
    for var in varlist:
        nan_ind[np.isnan(var)]=1
    varlist_out = [np.array(var)[nan_ind==0] for var in varlist]
    return nan_ind,varlist_out

def do_pca(varlist,var_ncomp=0):
    """ Standardize the data """
    varlist_std = StandardScaler().fit_transform(varlist)
    
    # fit PCA on standardized data
    if (var_ncomp == 0):
        pca = PCA()
    else:
        pca = PCA(n_components=var_ncomp)
    pca.fit(varlist_std)
    return varlist_std,pca
    
def draw_vector(v0, v1, ax=None):
    ax = ax or plt.gca()
    arrowprops=dict(arrowstyle='->',
                    linewidth=2,
                    shrinkA=0, shrinkB=0)
    ax.annotate('', v1, v0, arrowprops=arrowprops)


# make the classes

def make_classes(var,dvar):
    var_classed = np.copy(var)
    val = np.min(var)
    while val<=np.max(var):
        var_classed[(var>=val)&(var<val+dvar)]=np.floor(val+dvar/2)
        val+=dvar
    return var_classed
        


def make_meshgrid(x, y, h=.02):
    """Create a mesh of points to plot in

    Parameters
    ----------
    x: data to base x-axis meshgrid on
    y: data to base y-axis meshgrid on
    h: stepsize for meshgrid, optional

    Returns
    -------
    xx, yy : ndarray
    """
    x_min, x_max = x.min() - 1, x.max() + 1
    y_min, y_max = y.min() - 1, y.max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    return xx, yy


def plot_contours(ax, clf, xx, yy, **params):
    """Plot the decision boundaries for a classifier.

    Parameters
    ----------
    ax: matplotlib axes object
    clf: a classifier
    xx: meshgrid ndarray
    yy: meshgrid ndarray
    params: dictionary of params to pass to contourf, optional
    """
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    out = ax.contourf(xx, yy, Z, **params)
    return out

processing_name = 'mean_div_signal_for_fft'
file_list_SAR = '/home/datawork-cersat-public/project/shoc/SAR_stat_analysis/'+processing_name+'/recap_SAR_data_from_img_selected.nc'
outpath = '/home/datawork-cersat-public/project/shoc/SAR_stat_analysis/'+processing_name+'/'
path_out_proc = '/home/datawork-cersat-public/project/shoc/SAR_processing_leo/'+processing_name+'/'

nc = nc4.Dataset(file_list_SAR,'r')
imgIDs = np.squeeze(nc.variables['ID'][:])
cycnames = np.squeeze(nc.variables['cycname'][:])
dates = np.array([datetime.datetime.strptime(str(dt[0]),'%Y/%m/%d, %H:%M:%S') for dt in nc.variables['date'][:]])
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
int_rate_bt = np.squeeze(nc.variables['int_rate'][:])
int_rate_b_bt = np.squeeze(nc.variables['atcp_int_rate'][:])
pminslps_bt = np.squeeze(nc.variables['int_rate_pres'][:])
trspdslps_bt = np.squeeze(nc.variables['trspd_rate'][:])
int_phase_bt = np.squeeze(nc.variables['life_cycle_phase'][:])
dates_shear_allvalues = np.squeeze(nc.variables['shear_dates'][:])
shear_allvalues = np.squeeze(nc.variables['shear_values'][:])
sst_100s = np.squeeze(nc.variables['SST_R100km'][:])
sst_200s = np.squeeze(nc.variables['SST_R200km'][:])
cw_100s  = np.squeeze(nc.variables['CW_R100km'][:])
cw_200s = np.squeeze(nc.variables['CW_R200km'][:])
lons_eye = np.squeeze(nc.variables['lon_eye_img'][:])
lats_eye = np.squeeze(nc.variables['lat_eye_img'][:])
windmaxs_sar = np.squeeze(nc.variables['max_spd_img'][:])
rmw_sar = np.squeeze(nc.variables['rmw_img'][:])
yslp_mean = np.squeeze(nc.variables['mean_eyewall_slp'][:])
hetero_ratio = np.squeeze(nc.variables['hetero_ratio'][:])

ffts = nc.groups['Azimuthal_Analysis']
freqs = ffts.variables['frequencies'][:]
power_levels_sigs = ffts.variables['power_levels_WN_sigs'][:]
[el_shp,el_rmw,el_r34,el_mw,el_yslp] = np.transpose(power_levels_sigs,[1,0,2])
[int_shp,int_rmw,int_r34,int_mw,int_yslp] = np.transpose(ffts.variables['integral_value_sigs'][:])

ell = nc.groups['Ellipse_Fitting']
ell_wr_windval = ell.variables['ellipse_wr_values'][:]
ell_wr_angles = ell.variables['ellipse_angles_wr'][:]
ell_wr_npts = ell.variables['ellipse_npts_wr'][:]
ell_wr_errors = ell.variables['ellipse_errors_wr'][:]

bess = nc.groups['Bessel_Decomposition']
bess_powers = bess.variables['power_bessel_comp'][:]

ell_wr_angles = ell_wr_angles*180/np.pi
ell_wr_angles = [harmonize_orientation(tau) for tau in ell_wr_angles]
error_cumul_ell = (np.transpose([np.max(ell_wr_errors,1)])-ell_wr_errors)*(1-ell_wr_npts)
outl = np.array([np.where(np.isnan(tonan_outliers(error_cumul_ell_i,m=10))==True)[0] for error_cumul_ell_i in error_cumul_ell])
for i in range(0,len(error_cumul_ell)):
    ell_wr_angles[i].mask[outl[i]] = True

mean_rotation = [np.mean(np.gradient(diri)) for diri in ell_wr_angles]

vars_exp_mean = np.transpose(bess_powers,axes=(0,2,1))/np.transpose([np.ma.sum(bess_powers,axis=1)],(1,2,0))*100

var_exp_2D_wn1 = np.mean(vars_exp_mean[:,:,1],1)
var_exp_2D_wn2 = np.mean(vars_exp_mean[:,:,2],1)
var_exp_2D_wn3 = np.mean(vars_exp_mean[:,:,3],1)
var_exp_2D_wn4 = np.mean(vars_exp_mean[:,:,4],1)
var_exp_2D_wn5 = np.mean(vars_exp_mean[:,:,5],1)
var_exp_2D_wn6 = np.mean(vars_exp_mean[:,:,6],1)
var_exp_2D_wn7 = np.mean(vars_exp_mean[:,:,7],1)
var_exp_2D_wn8 = np.mean(vars_exp_mean[:,:,8],1)
var_exp_2D_wn9 = np.mean(vars_exp_mean[:,:,9],1)
var_exp_2D_wn10 = np.mean(vars_exp_mean[:,:,10],1)

wns_dom_rad = []
nbcomps_expvar = []

for i in range(0,len(vars_exp_mean)):
    var_exp_mean = vars_exp_mean[i]
    wn_dom_rad = [np.argmax(var_exp_mean[ii]) for ii in range(0,np.shape(var_exp_mean)[0])]
    wns_dom_rad.append(wn_dom_rad)
    wns_sorted = np.sort(var_exp_mean,1)
    wns_sums = [len(np.where((np.cumsum(wns_sorted[ii][::-1])>95)==False)[0]) for ii in range(0,len(wns_sorted))]
    nbcomps_expvar.append(wns_sums)

wns_dom_rad = np.ma.array(wns_dom_rad)
wns_dom_rad.mask = vars_exp_mean.mask[:,:,0]
mean_wn_2D = wns_dom_rad.mean(axis=1)
std_wn_2D = wns_dom_rad.std(axis=1)

nbcomps_expvar = np.ma.array(nbcomps_expvar)
nbcomps_expvar.mask = vars_exp_mean.mask[:,:,0]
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

nb_wn = 10
epks_shp = []
epks_rmw = []
epks_r34 = []
epks_mw = []
for i in range(0,nb_wn+1):
    epks_shp.append([ii[i] for ii in el_shp])
    epks_rmw.append([ii[i] for ii in el_rmw])
    epks_r34.append([ii[i] for ii in el_r34])
    epks_mw.append([ii[i] for ii in el_mw])

lvl_pk1_shp = np.array([el_shp[i][1] for i in range(0,len(el_shp))])
lvl_pk2_shp = np.array([el_shp[i][2] for i in range(0,len(el_shp))])
lvl_pk3_shp = np.array([el_shp[i][3] for i in range(0,len(el_shp))])
lvl_pk4_shp = np.array([el_shp[i][4] for i in range(0,len(el_shp))])

lvl_pk1_rmw = np.array([el_rmw[i][1] for i in range(0,len(el_rmw))])
lvl_pk2_rmw = np.array([el_rmw[i][2] for i in range(0,len(el_rmw))])
lvl_pk3_rmw = np.array([el_rmw[i][3] for i in range(0,len(el_rmw))])
lvl_pk4_rmw = np.array([el_rmw[i][4] for i in range(0,len(el_rmw))])

lvl_pk1_r34 = np.array([el_r34[i][1] for i in range(0,len(el_r34))])
lvl_pk2_r34 = np.array([el_r34[i][2] for i in range(0,len(el_r34))])
lvl_pk3_r34 = np.array([el_r34[i][3] for i in range(0,len(el_r34))])
lvl_pk4_r34 = np.array([el_r34[i][4] for i in range(0,len(el_r34))])

lvl_pk1_mw = np.array([el_mw[i][1] for i in range(0,len(el_mw))])
lvl_pk2_mw = np.array([el_mw[i][2] for i in range(0,len(el_mw))])
lvl_pk3_mw = np.array([el_mw[i][3] for i in range(0,len(el_mw))])
lvl_pk4_mw = np.array([el_mw[i][4] for i in range(0,len(el_mw))])

lvl_pk1_yslp = np.array([el_yslp[i][1] for i in range(0,len(el_yslp))])
lvl_pk2_yslp = np.array([el_yslp[i][2] for i in range(0,len(el_yslp))])
lvl_pk3_yslp = np.array([el_yslp[i][3] for i in range(0,len(el_yslp))])
lvl_pk4_yslp = np.array([el_yslp[i][4] for i in range(0,len(el_yslp))])

nb_pks_10 = np.array([len(np.where(el_shp[i]>=el_shp[i]*0+(np.min(el_shp[i])+0.1*(np.max(el_shp[i])-np.min(el_shp[i]))))[0]) for i in range(0,len(el_shp))])
nb_pks_25 = np.array([len(np.where(el_shp[i]>=el_shp[i]*0+(np.min(el_shp[i])+0.25*(np.max(el_shp[i])-np.min(el_shp[i]))))[0]) for i in range(0,len(el_shp))])
nb_pks_50 = np.array([len(np.where(el_shp[i]>=el_shp[i]*0+(np.min(el_shp[i])+0.5*(np.max(el_shp[i])-np.min(el_shp[i]))))[0]) for i in range(0,len(el_shp))])
nb_pks_75 = np.array([len(np.where(el_shp[i]>=el_shp[i]*0+(np.min(el_shp[i])+0.75*(np.max(el_shp[i])-np.min(el_shp[i]))))[0]) for i in range(0,len(el_shp))])
nb_pks_shp = nb_pks_10+nb_pks_25+nb_pks_50+nb_pks_75

nb_pks_10 = np.array([len(np.where(el_rmw[i]>=el_rmw[i]*0+(np.min(el_rmw[i])+0.1*(np.max(el_rmw[i])-np.min(el_rmw[i]))))[0]) for i in range(0,len(el_rmw))])
nb_pks_25 = np.array([len(np.where(el_rmw[i]>=el_rmw[i]*0+(np.min(el_rmw[i])+0.25*(np.max(el_rmw[i])-np.min(el_rmw[i]))))[0]) for i in range(0,len(el_rmw))])
nb_pks_50 = np.array([len(np.where(el_rmw[i]>=el_rmw[i]*0+(np.min(el_rmw[i])+0.5*(np.max(el_rmw[i])-np.min(el_rmw[i]))))[0]) for i in range(0,len(el_rmw))])
nb_pks_75 = np.array([len(np.where(el_rmw[i]>=el_rmw[i]*0+(np.min(el_rmw[i])+0.75*(np.max(el_rmw[i])-np.min(el_rmw[i]))))[0]) for i in range(0,len(el_rmw))])
nb_pks_rmw = nb_pks_10+nb_pks_25+nb_pks_50+nb_pks_75

nb_pks_10 = np.array([len(np.where(el_r34[i]>=el_r34[i]*0+(np.min(el_r34[i])+0.1*(np.max(el_r34[i])-np.min(el_r34[i]))))[0]) for i in range(0,len(el_r34))])
nb_pks_25 = np.array([len(np.where(el_r34[i]>=el_r34[i]*0+(np.min(el_r34[i])+0.25*(np.max(el_r34[i])-np.min(el_r34[i]))))[0]) for i in range(0,len(el_r34))])
nb_pks_50 = np.array([len(np.where(el_r34[i]>=el_r34[i]*0+(np.min(el_r34[i])+0.5*(np.max(el_r34[i])-np.min(el_r34[i]))))[0]) for i in range(0,len(el_r34))])
nb_pks_75 = np.array([len(np.where(el_r34[i]>=el_r34[i]*0+(np.min(el_r34[i])+0.75*(np.max(el_r34[i])-np.min(el_r34[i]))))[0]) for i in range(0,len(el_r34))])
nb_pks_r34 = nb_pks_10+nb_pks_25+nb_pks_50+nb_pks_75

nb_pks_10 = np.array([len(np.where(el_mw[i]>=el_mw[i]*0+(np.min(el_mw[i])+0.1*(np.max(el_mw[i])-np.min(el_mw[i]))))[0]) for i in range(0,len(el_mw))])
nb_pks_25 = np.array([len(np.where(el_mw[i]>=el_mw[i]*0+(np.min(el_mw[i])+0.25*(np.max(el_mw[i])-np.min(el_mw[i]))))[0]) for i in range(0,len(el_mw))])
nb_pks_50 = np.array([len(np.where(el_mw[i]>=el_mw[i]*0+(np.min(el_mw[i])+0.5*(np.max(el_mw[i])-np.min(el_mw[i]))))[0]) for i in range(0,len(el_mw))])
nb_pks_75 = np.array([len(np.where(el_mw[i]>=el_mw[i]*0+(np.min(el_mw[i])+0.75*(np.max(el_mw[i])-np.min(el_mw[i]))))[0]) for i in range(0,len(el_mw))])
nb_pks_mw = nb_pks_10+nb_pks_25+nb_pks_50+nb_pks_75

ratio_pk1_shp = np.array([el_shp[ii][1]/np.sum(np.delete(el_shp[ii],1)) for ii in range(0,len(el_shp))])
ratio_pk1_rmw = np.array([el_rmw[ii][1]/np.sum(np.delete(el_rmw[ii],1)) for ii in range(0,len(el_rmw))])
ratio_pk1_r34 = np.array([el_r34[ii][1]/np.sum(np.delete(el_r34[ii],1)) for ii in range(0,len(el_r34))])
ratio_pk1_mw = np.array([el_mw[ii][1]/np.sum(np.delete(el_mw[ii],1)) for ii in range(0,len(el_mw))])
ratio_pk1_yslp = np.array([el_yslp[ii][1]/np.sum(np.delete(el_yslp[ii],1)) for ii in range(0,len(el_yslp))])

ratio_pk2_shp = np.array([el_shp[ii][2]/np.sum(np.delete(el_shp[ii],2)) for ii in range(0,len(el_shp))])
ratio_pk2_rmw = np.array([el_rmw[ii][2]/np.sum(np.delete(el_rmw[ii],2)) for ii in range(0,len(el_rmw))])
ratio_pk2_r34 = np.array([el_r34[ii][2]/np.sum(np.delete(el_r34[ii],2)) for ii in range(0,len(el_r34))])
ratio_pk2_mw = np.array([el_mw[ii][2]/np.sum(np.delete(el_mw[ii],2)) for ii in range(0,len(el_mw))])
ratio_pk2_yslp = np.array([el_yslp[ii][2]/np.sum(np.delete(el_yslp[ii],2)) for ii in range(0,len(el_yslp))])

ratio_pk3_shp = np.array([el_shp[ii][3]/np.sum(np.delete(el_shp[ii],3)) for ii in range(0,len(el_shp))])
ratio_pk3_rmw = np.array([el_rmw[ii][3]/np.sum(np.delete(el_rmw[ii],3)) for ii in range(0,len(el_rmw))])
ratio_pk3_r34 = np.array([el_r34[ii][3]/np.sum(np.delete(el_r34[ii],3)) for ii in range(0,len(el_r34))])
ratio_pk3_mw = np.array([el_mw[ii][3]/np.sum(np.delete(el_mw[ii],3)) for ii in range(0,len(el_mw))])
ratio_pk3_yslp = np.array([el_yslp[ii][3]/np.sum(np.delete(el_yslp[ii],3)) for ii in range(0,len(el_yslp))])

ratio_pk4_shp = np.array([el_shp[ii][4]/np.sum(np.delete(el_shp[ii],4)) for ii in range(0,len(el_shp))])
ratio_pk4_rmw = np.array([el_rmw[ii][4]/np.sum(np.delete(el_rmw[ii],4)) for ii in range(0,len(el_rmw))])
ratio_pk4_r34 = np.array([el_r34[ii][4]/np.sum(np.delete(el_r34[ii],4)) for ii in range(0,len(el_r34))])
ratio_pk4_mw = np.array([el_mw[ii][4]/np.sum(np.delete(el_mw[ii],4)) for ii in range(0,len(el_mw))])
ratio_pk4_yslp = np.array([el_yslp[ii][4]/np.sum(np.delete(el_yslp[ii],4)) for ii in range(0,len(el_yslp))])

max_pks_shp = [el_shp[ii].argmax() for ii in range(0,len(el_shp))]
max_pks_rmw = [el_rmw[ii].argmax() for ii in range(0,len(el_rmw))]
max_pks_r34 = [el_r34[ii].argmax() for ii in range(0,len(el_r34))]
max_pks_mw = [el_mw[ii].argmax() for ii in range(0,len(el_mw))]
max_pks_yslp = [el_yslp[ii].argmax() for ii in range(0,len(el_yslp))]

nb_pks_above_pc_shp = (ratio_pk1_shp>=0.1).astype(int)+(ratio_pk2_shp>=0.1).astype(int)+(ratio_pk3_shp>=0.1).astype(int)+(ratio_pk4_shp>=0.15).astype(int)
nb_pks_above_pc_rmw = (ratio_pk1_rmw>=0.1).astype(int)+(ratio_pk2_rmw>=0.15).astype(int)+(ratio_pk3_rmw>=0.15).astype(int)+(ratio_pk4_rmw>=0.15).astype(int)
nb_pks_above_pc_r34 = (ratio_pk1_r34>=0.1).astype(int)+(ratio_pk2_r34>=0.15).astype(int)+(ratio_pk3_r34>=0.15).astype(int)+(ratio_pk4_r34>=0.15).astype(int)
nb_pks_above_pc_mw = (ratio_pk1_mw>=0.1).astype(int)+(ratio_pk2_mw>=0.15).astype(int)+(ratio_pk3_mw>=0.15).astype(int)+(ratio_pk4_mw>=0.15).astype(int)
nb_pks_above_pc_yslp = (ratio_pk1_yslp>=0.15).astype(int)+(ratio_pk2_yslp>=0.15).astype(int)+(ratio_pk3_yslp>=0.15).astype(int)+(ratio_pk4_yslp>=0.15).astype(int)

nb_pks_50pc_shp = []
nb_pks_60pc_shp = []
nb_pks_70pc_shp = []
for ii in range(0,len(el_shp)):
    integral = np.sum(el_shp[ii])
    main_pks_total = np.max(el_shp[ii])
    main_pks_inds = [el_shp[ii].argmax()]
    cnt=1
    while main_pks_total <= 0.5*integral:
        main_pks_total = main_pks_total+np.max(np.delete(el_shp[ii],main_pks_inds))
        main_pks_inds.append(np.delete(el_shp[ii],main_pks_inds).argmax())
        cnt+=1
    nb_pks_50pc_shp.append(cnt)
    main_pks_total = np.max(el_shp[ii])
    main_pks_inds = [el_shp[ii].argmax()]
    cnt=1
    while main_pks_total <= 0.6*integral:
        main_pks_total = main_pks_total+np.max(np.delete(el_shp[ii],main_pks_inds))
        main_pks_inds.append(np.delete(el_shp[ii],main_pks_inds).argmax())
        cnt+=1
    nb_pks_60pc_shp.append(cnt)
    main_pks_total = np.max(el_shp[ii])
    main_pks_inds = [el_shp[ii].argmax()]
    cnt=1
    while main_pks_total <= 0.7*integral:
        main_pks_total = main_pks_total+np.max(np.delete(el_shp[ii],main_pks_inds))
        main_pks_inds.append(np.delete(el_shp[ii],main_pks_inds).argmax())
        cnt+=1
    nb_pks_70pc_shp.append(cnt)

nb_pks_50pc_r34 = []
nb_pks_60pc_r34 = []
nb_pks_70pc_r34 = []
for ii in range(0,len(el_r34)):
    integral = np.sum(el_r34[ii])
    main_pks_total = np.max(el_r34[ii])
    main_pks_inds = [el_r34[ii].argmax()]
    cnt=1
    while main_pks_total <= 0.5*integral:
        main_pks_total = main_pks_total+np.max(np.delete(el_r34[ii],main_pks_inds))
        main_pks_inds.append(np.delete(el_r34[ii],main_pks_inds).argmax())
        cnt+=1
    nb_pks_50pc_r34.append(cnt)
    main_pks_total = np.max(el_r34[ii])
    main_pks_inds = [el_r34[ii].argmax()]
    cnt=1
    while main_pks_total <= 0.6*integral:
        main_pks_total = main_pks_total+np.max(np.delete(el_r34[ii],main_pks_inds))
        main_pks_inds.append(np.delete(el_r34[ii],main_pks_inds).argmax())
        cnt+=1
    nb_pks_60pc_r34.append(cnt)
    main_pks_total = np.max(el_r34[ii])
    main_pks_inds = [el_r34[ii].argmax()]
    cnt=1
    while main_pks_total <= 0.7*integral:
        main_pks_total = main_pks_total+np.max(np.delete(el_r34[ii],main_pks_inds))
        main_pks_inds.append(np.delete(el_r34[ii],main_pks_inds).argmax())
        cnt+=1
    nb_pks_70pc_r34.append(cnt)


nb_pks_50pc_rmw = []
nb_pks_60pc_rmw = []
nb_pks_70pc_rmw = []
for ii in range(0,len(el_rmw)):
    integral = np.sum(el_rmw[ii])
    main_pks_total = np.max(el_rmw[ii])
    main_pks_inds = [el_rmw[ii].argmax()]
    cnt=1
    while main_pks_total <= 0.5*integral:
        main_pks_total = main_pks_total+np.max(np.delete(el_rmw[ii],main_pks_inds))
        main_pks_inds.append(np.delete(el_rmw[ii],main_pks_inds).argmax())
        cnt+=1
    nb_pks_50pc_rmw.append(cnt)
    main_pks_total = np.max(el_rmw[ii])
    main_pks_inds = [el_rmw[ii].argmax()]
    cnt=1
    while main_pks_total <= 0.6*integral:
        main_pks_total = main_pks_total+np.max(np.delete(el_rmw[ii],main_pks_inds))
        main_pks_inds.append(np.delete(el_rmw[ii],main_pks_inds).argmax())
        cnt+=1
    nb_pks_60pc_rmw.append(cnt)
    main_pks_total = np.max(el_rmw[ii])
    main_pks_inds = [el_rmw[ii].argmax()]
    cnt=1
    while main_pks_total <= 0.7*integral:
        main_pks_total = main_pks_total+np.max(np.delete(el_rmw[ii],main_pks_inds))
        main_pks_inds.append(np.delete(el_rmw[ii],main_pks_inds).argmax())
        cnt+=1
    nb_pks_70pc_rmw.append(cnt)
    

nb_pks_50pc_yslp = []
nb_pks_60pc_yslp = []
nb_pks_70pc_yslp = []
for ii in range(0,len(el_yslp)):
    integral = np.sum(el_yslp[ii])
    main_pks_total = np.max(el_yslp[ii])
    main_pks_inds = [el_yslp[ii].argmax()]
    cnt=1
    while main_pks_total <= 0.5*integral:
        main_pks_total = main_pks_total+np.max(np.delete(el_yslp[ii],main_pks_inds))
        main_pks_inds.append(np.delete(el_yslp[ii],main_pks_inds).argmax())
        cnt+=1
    nb_pks_50pc_yslp.append(cnt)
    main_pks_total = np.max(el_yslp[ii])
    main_pks_inds = [el_yslp[ii].argmax()]
    cnt=1
    while main_pks_total <= 0.6*integral:
        main_pks_total = main_pks_total+np.max(np.delete(el_yslp[ii],main_pks_inds))
        main_pks_inds.append(np.delete(el_yslp[ii],main_pks_inds).argmax())
        cnt+=1
    nb_pks_60pc_yslp.append(cnt)
    main_pks_total = np.max(el_yslp[ii])
    main_pks_inds = [el_yslp[ii].argmax()]
    cnt=1
    while main_pks_total <= 0.7*integral:
        main_pks_total = main_pks_total+np.max(np.delete(el_yslp[ii],main_pks_inds))
        main_pks_inds.append(np.delete(el_yslp[ii],main_pks_inds).argmax())
        cnt+=1
    nb_pks_70pc_yslp.append(cnt)
    

nb_pks_50pc_mw = []
nb_pks_60pc_mw = []
nb_pks_70pc_mw = []
for ii in range(0,len(el_mw)):
    integral = np.sum(el_mw[ii])
    main_pks_total = np.max(el_mw[ii])
    main_pks_inds = [el_mw[ii].argmax()]
    cnt=1
    while main_pks_total <= 0.5*integral:
        main_pks_total = main_pks_total+np.max(np.delete(el_mw[ii],main_pks_inds))
        main_pks_inds.append(np.delete(el_mw[ii],main_pks_inds).argmax())
        cnt+=1
    nb_pks_50pc_mw.append(cnt)
    main_pks_total = np.max(el_mw[ii])
    main_pks_inds = [el_mw[ii].argmax()]
    cnt=1
    while main_pks_total <= 0.6*integral:
        main_pks_total = main_pks_total+np.max(np.delete(el_mw[ii],main_pks_inds))
        main_pks_inds.append(np.delete(el_mw[ii],main_pks_inds).argmax())
        cnt+=1
    nb_pks_60pc_mw.append(cnt)
    main_pks_total = np.max(el_mw[ii])
    main_pks_inds = [el_mw[ii].argmax()]
    cnt=1
    while main_pks_total <= 0.7*integral:
        main_pks_total = main_pks_total+np.max(np.delete(el_mw[ii],main_pks_inds))
        main_pks_inds.append(np.delete(el_mw[ii],main_pks_inds).argmax())
        cnt+=1
    nb_pks_70pc_mw.append(cnt)



path_save = outpath+'plots/'
if not os.path.isdir(path_save):
    os.system('mkdir -p '+path_save)
fig=plt.figure()
plt.plot(windmaxs_sar,windmaxs_sar,ls='-.',c='r')
plt.plot(windmaxs_sar,windmaxs_bt,'o')
plt.xlabel('Max. Wind Speed from image (m/s)')
plt.ylabel('Max. Wind Speed from Best-Track (m/s)')
plt.title('Comparison between BT and image Max. Wind Speed (m/s)')
for ii in range(0,len(windmaxs_sar)):
    plt.annotate(str(ii),(windmaxs_sar[ii],windmaxs_bt[ii]))
plt.grid(True)
plt.savefig(path_save+'diff_mw.png')
plt.close(fig)
fig=plt.figure()
plt.plot(rmw_sar,rmw_sar,ls='-.',c='r')
plt.plot(rmw_sar,rmws_bt,'o')
plt.xlabel('RMW from image (km)')
plt.ylabel('RMW from Best-Track (km)')
plt.title('Comparison between BT and image RMW (km)')
for ii in range(0,len(rmw_sar)):
    plt.annotate(str(ii),(rmw_sar[ii],rmws_bt[ii]))
plt.grid(True)
plt.savefig(path_save+'diff_rmw.png')
plt.close(fig)

#nb_pks_energy = np.array([float(len(np.where(ii>0)[0])) for ii in azimuthal_epks])
#
#mean_pnd_wns = []
#for i in range(0,len(azimuthal_wns)):
#    mean_pnd_i = 0.
#    for ii in range(0,len(azimuthal_wns[i])):
#        if azimuthal_epks[i][ii] >= 0:
#            mean_pnd_i = mean_pnd_i + azimuthal_wns[i][ii]*azimuthal_epks[i][ii]
#    mean_pnd_wns.append(mean_pnd_i)

#%% First PCA on all components

deal_outl=0
varlist = [windmaxs_sar,rmw_sar,int_rate_b_bt,int_yslp,int_r34,int_shp,yslp_mean,mean_rotation,mean_nbcomp_expvar,\
           std_nbcomp_expvar,np.abs(mean_rotation),shear_2days]
           #,shear_1day-shear_2days,sst_100s,cw_100s,max_pks_shp,max_pks_rmw,max_pks_r34, \
           #max_pks_yslp,max_pks_mw,nb_pks_50pc_shp,nb_pks_50pc_rmw,nb_pks_50pc_r34,nb_pks_50pc_mw,nb_pks_50pc_yslp,nb_pks_60pc_shp,nb_pks_60pc_rmw,nb_pks_60pc_r34,nb_pks_60pc_mw,nb_pks_60pc_yslp, \
           #nb_pks_70pc_shp,nb_pks_70pc_rmw,nb_pks_70pc_r34,nb_pks_70pc_mw,nb_pks_70pc_yslp]
var_labels = ['MAXWND','RMW','INT_RATE_B','INT_EYE_SLP','INT_R34','INT_SHP','MEAN_EYE_SLP','AVG_EYE_ROTATION', \
              'AVG_NBCMP_EXPVAR','STD_NBCMP_EXPVAR','ABS_AVG_EYE_ROTATION','SHEAR_2D']
#var_labels = ['MAXWND','RMW','TRSPD','INT_RATE_B','INT_PHASE','INT_SHP','INT_R34','INT_RMW','INT_MW','INT_EYE_SLP','MEAN_EYE_SLP','SHEAR_2D','DSHEAR_1D_2D','SST','CW','MAX_PKS_SHP','MAX_PKS_RMW','MAX_PKS_R34', \
              #'MAX_PKS_YSLP','MAX_PKS_MW','NB_PKS_50PC_SHP','NB_PKS_50PC_RMW','NB_PKS_50PC_R34','NB_PKS_50PC_MW','NB_PKS_50PC_YSLP','NB_PKS_60PC_SHP','NB_PKS_60PC_RMW','NB_PKS_60PC_R34','NB_PKS_60PC_MW', \
              #'NB_PKS_60PC_YSLP','NB_PKS_70PC_SHP','NB_PKS_70PC_RMW','NB_PKS_70PC_R34','NB_PKS_70PC_MW','NB_PKS_70PC_YSLP']

nan_ind,varlist = remove_nan_samples(varlist)
imgIDs_nonan = imgIDs[nan_ind==0]
el_shp_nonan = el_shp.copy()[nan_ind==0]
el_rmw_nonan = el_rmw.copy()[nan_ind==0]
el_r34_nonan = el_r34.copy()[nan_ind==0]
el_mw_nonan = el_mw.copy()[nan_ind==0]
el_yslp_nonan = el_yslp.copy()[nan_ind==0]

varlist = np.array(varlist)

if deal_outl == 1:
    exclude_IDs = [5,9,13,26,30,31,44,46,47,67]
    varlist = np.delete(varlist,exclude_IDs,1)
    imgIDs_nonan = np.delete(imgIDs_nonan,exclude_IDs,0)
    el_shp_nonan = np.delete(el_shp_nonan,exclude_IDs,0)
    el_rmw_nonan = np.delete(el_rmw_nonan,exclude_IDs,0)
    el_r34_nonan = np.delete(el_r34_nonan,exclude_IDs,0)
    el_mw_nonan = np.delete(el_mw_nonan,exclude_IDs,0)

#%%
# make control plots to check variables relevance 
#variables to check :

vars_checking = np.arange(7,12)
shps_checking = [el_shp_nonan,el_rmw_nonan,el_r34_nonan,el_yslp_nonan,el_mw_nonan,el_shp_nonan,el_rmw_nonan,el_r34_nonan,el_mw_nonan,el_yslp_nonan,el_shp_nonan,el_rmw_nonan,el_r34_nonan,el_mw_nonan,el_yslp_nonan, \
                 el_shp_nonan,el_rmw_nonan,el_r34_nonan,el_mw_nonan,el_yslp_nonan]
cl_1_2 = 1./5.
cl_2_3 = 4./5.

for ind in range(0,len(vars_checking)):
    i_var = vars_checking[ind]
    var_label = var_labels[i_var]
    var = varlist[i_var]    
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
    y = mlab.normpdf( bins, mu, sigma)
    l = plt.plot(bins, y, 'r--', linewidth=1)
    
    plt.xlabel(var_labels[i])
    plt.ylabel('Probability')
    plt.title(r'$\mathrm{Histogram\ of\ '+var_labels[i]+':}\ \mu='+'%.3f' %(mu)+',\ \sigma='+'%.3f' %(sigma)+'$')
    #plt.axis([40, 160, 0, 0.03])
    plt.grid(True)
    plt.savefig(outpath_plots+'histograms/'+var_labels[i]+'_hist.png')
    plt.close(fig)

""" Preliminary variable study :  Scatter plots """

range_j = [3,6] #np.arange(0,len(varlist))
range_i = [0,1] #np.arange(0,len(varlist))
var_labels_ax_j = ['Asymmetry coefficient for inner-core wind gradient','Mean inner-core wind gradient (m/s/km)'] #var_labels
var_labels_ax_i = ['Maximum Wind Speed (m/s)','Radius of Maximum Wind (km)'] #var_labels



redo_plots=True

cpls = []
for ii in range(0,len(range_i)):
    i = range_i[ii]
    fig,ax = plt.subplots(figsize=(10,10))
    for jj in range(0,len(range_j)):
        j = range_j[jj]
        plt.cla()
        start=timeit.default_timer()
        if (j!=i) & (not np.sort([i,j]).tolist() in cpls):
            cpls.append(np.sort([i,j]).tolist())
            if (redo_plots == True) | (not os.path.isfile(outpath_plots+'scatter_plots/'+var_labels[i]+'_'+var_labels[j]+'_vignettes.png')):    
                ax.set_xlabel(var_labels_ax_i[ii])
                ax.set_ylabel(var_labels_ax_j[jj])
                iii_plotted = []
                imgs_add = []
                for iii in range(len(varlist[0])):
                    #ax.annotate(str(ii),(varlist[i][ii],varlist[j][ii]))
                    if (iii==0) | (len(np.where((np.sqrt((varlist[i][iii]-varlist[i][iii_plotted])**2) < 0.15*np.sqrt((np.max(varlist[i])-np.min(varlist[i]))**2)) & \
                                      (np.sqrt((varlist[j][iii]-varlist[j][iii_plotted])**2) < 0.15*np.sqrt((np.max(varlist[j])-np.min(varlist[j]))**2)))[0])==0):
                        iii_plotted.append(iii)
                        imgs_add.append(glob.glob('/home/datawork-cersat-public/project/shoc/SAR_processing_leo/normed_signal_for_fft/*/plots/'+imgIDs_nonan[iii]+'/recap_*.png')[0])

                for iii in range(0,len(iii_plotted)):
                        arr_zoom_eye = plt.imread(imgs_add[iii],format='png')[430:1300,500:1500]
                        imagebox = OffsetImage(arr_zoom_eye, zoom=0.08)
                        imagebox.set_alpha(0.5)
                        imagebox.image.axes = ax
                        del arr_zoom_eye

                        ab = AnnotationBbox(imagebox,(varlist[i][iii_plotted[iii]],varlist[j][iii_plotted[iii]]),xybox=(-60., 60.),xycoords='data',boxcoords="offset points",pad=0.5,arrowprops=dict(arrowstyle="->, head_width=0.05", \
                                            connectionstyle="angle,angleA=0,angleB=90,rad=3",zorder=10))
                        ab.set_alpha(0.5)
                        img = ax.add_artist(ab)
                        img.set_zorder(0)
                        img.set_alpha(0.5)
                        del imagebox
                        del ab
                var_classed = make_classes(varlist[i],np.quantile(varlist[i],0.1)-np.min(varlist[i]))
                #scat = plt.scatter(varlist[i],varlist[j],alpha=0.5,s=40,color='navy',zorder=6)
#                scat = sb.regplot(varlist[i],varlist[j],fit_reg=False)
                #bp = sb.boxplot(var_classed,varlist[j])
                #swm = sb.swarmplot(var_classed,varlist[j],color='dimgrey')
                sb.jointplot(varlist[i],varlist[j],kind='reg',marginal_kws=dict(bins=15,kde_kws={"color": "k", "lw": 0.3, "ls": '--', \
                },hist_kws={"linewidth": 0.4,"alpha": 0.5, "color": "navy"}),joint_kws=dict(robust=True,order=1,\
                color='crimson',marker='+',line_kws={'color':'crimson'},scatter_kws={'color':'gold','edgecolors':'k','s':20,'zorder':7}))
                plt.grid(True)
                plt.savefig(outpath_plots+'scatter_plots/'+var_labels[i]+'_'+var_labels[j]+'_vignettes.png',dpi=500)
        end=timeit.default_timer()
        print(str(i)+', '+str(j)+': '+'%.1f' %(end-start))
        gc.collect()
    plt.close(fig)


cpls = []

for i in range(0,len(varlist)):
    for j in range(0,len(varlist)):
        if (j!=i) & (not np.sort([i,j]).tolist() in cpls):
            dat_plot = pd.DataFrame(data={var_labels[i]: varlist[i],var_labels[j]: varlist[j]})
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


#for i in range(0,len(varlist)-3):   
#    fig = plt.figure()
#    plt.xlabel(var_labels[i])
#    plt.ylabel('shear evolution (d-2 --> d)')
#    for ii in range(len(varlist[0])):
#        plt.plot([varlist[i][ii],varlist[i][ii],varlist[i][ii]],[varlist[7][ii],varlist[8][ii],varlist[9][ii]],'-',c='gray')
#        plt.plot(varlist[i][ii],varlist[7][ii],'or')
#        plt.plot(varlist[i][ii],varlist[8][ii],'oy')
#        plt.plot(varlist[i][ii],varlist[9][ii],'og')
#        plt.annotate(str(ii),(varlist[i][ii],varlist[j][ii]))
#    fit = np.polyfit(varlist[i],varlist[7],1)
#    fit_d = np.poly1d(fit)
#    fit = np.polyfit(varlist[i],varlist[8],1)
#    fit_1d = np.poly1d(fit)
#    fit = np.polyfit(varlist[i],varlist[9],1)
#    fit_2d = np.poly1d(fit)
#    plt.plot(varlist[i],fit_d(varlist[i]),'r')
#    plt.plot(varlist[i],fit_1d(varlist[i]),'y')
#    plt.plot(varlist[i],fit_2d(varlist[i]),'g')
#    plt.grid(True)
#    plt.savefig(outpath_plots+'scatter_plots/'+var_labels[i]+'_shear_evolution.png')
#    plt.close(fig)


""" PCA : Principal Component Analysis """

varlist = np.transpose(varlist)

varlist_std,pca = do_pca(varlist)


X = varlist_std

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

for i_color in range(0,len(varlist[0,:])):

    fig, axes = plt.subplots(figsize=(12,12))
    minx,maxx = np.floor(min(np.min(projected[:,0]),np.min(projected[:,1]))),np.floor(max(np.max(projected[:,0]),np.max(projected[:,1]))+1)
    axes.set_xlim(minx,maxx) #même limites en abscisse
    axes.set_ylim(minx,maxx) #et en ordonnée

    plt.scatter(projected[:, 0], projected[:, 1],c=varlist[:,i_color],edgecolor='none', alpha=0.5,cmap='jet',label=var_labels[i_color])
    for i in range(len(varlist[:,0])):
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
for i in range(len(varlist[0])):
    plt.annotate(var_labels[i],(pca.components_[0,i],pca.components_[1,i]),size=8.)
plt.xlabel('Component 1')
plt.ylabel('Component 2')
plt.plot([minx,maxx],[0,0],color='silver',linestyle='-',linewidth=1)
plt.plot([0,0],[minx,maxx],color='silver',linestyle='-',linewidth=1)
circle = plt.Circle((0,0),1.,color='k',fill=False)
ax.add_artist(circle)
plt.savefig(outpath_plots+'correl_circle_pca.png')
plt.close(fig)

#%% Classification of SAR images with respect to int_shp value (i.e. asymetry) %%#
# Goal : try several classifiers and several groups of variables in order to determine the
# optimal classifier and the optimal group of variables in relation with the asymetry

deal_outl=1

if deal_outl == 0:
    outpath_plots = outpath+'plots/'+'Group_separation/'
else:
    outpath_plots = outpath+'plots/'+'Group_separation/'

varlist_gen = [windmaxs_sar,rmw,trspds_bt,int_rate_b_bt,abs(int_rate_b_bt),int_phase_bt,int_shp,int_r34,int_rmw,int_mw,int_yslp,shear_2days,shear_1day-shear_2days,sst_100s,cw_100s]
var_labels_gen = ['MAXWND','RMW','TRSPD','INT_RATE','ABS_INT_RATE','INT_PHASE','INT_SHP','INT_R34','INT_RMW','INT_MW','INT_EYE_SLP','MEAN_EYE_SLP','SHEAR_2D','DSHEAR_1D_2D','SST','CW']

vars_group_separation = [ratio_pk1_r34,ratio_pk2_r34,ratio_pk3_r34,ratio_pk4_r34,ratio_pk1_rmw,ratio_pk2_rmw,ratio_pk3_rmw,ratio_pk4_rmw,ratio_pk1_mw, \
                         ratio_pk2_mw,ratio_pk3_mw,ratio_pk4_mw,ratio_pk1_shp,ratio_pk2_shp,ratio_pk3_shp,ratio_pk4_shp,ratio_pk1_yslp,ratio_pk2_yslp, \
                         ratio_pk3_yslp,ratio_pk4_yslp]
varnames_group_separation = ['Q_P1_R34','Q_P2_R34','Q_P3_R34','Q_P4_R34','Q_P1_RMW','Q_P2_RMW','Q_P3_RMW','Q_P4_RMW','Q_P1_MW','Q_P2_MW','Q_P3_MW','Q_P4_MW', \
                             'Q_P1_SHP','Q_P2_SHP','Q_P3_SHP','Q_P4_SHP','Q_P1_YSLP','Q_P2_YSLP','Q_P3_YSLP','Q_P4_YSLP']

varlist = np.vstack((vars_group_separation,varlist_gen))

nan_ind,varlist = remove_nan_samples(varlist)
imgIDs_nonan = imgIDs[nan_ind==0]
el_shp_nonan = el_shp.copy()[nan_ind==0]
el_rmw_nonan = el_rmw.copy()[nan_ind==0]
el_r34_nonan = el_r34.copy()[nan_ind==0]
el_mw_nonan = el_mw.copy()[nan_ind==0]
el_yslp_nonan = el_yslp.copy()[nan_ind==0]

if deal_outl == 1:
    exclude_IDs = [5,9,13,26,30,31,44,46,47,67]
    varlist = np.delete(varlist,exclude_IDs,1)
    imgIDs_nonan = np.delete(imgIDs_nonan,exclude_IDs,0)
    el_shp_nonan = np.delete(el_shp_nonan,exclude_IDs,0)
    el_rmw_nonan = np.delete(el_rmw_nonan,exclude_IDs,0)
    el_r34_nonan = np.delete(el_r34_nonan,exclude_IDs,0)
    el_mw_nonan = np.delete(el_mw_nonan,exclude_IDs,0)
    el_yslp_nonan = np.delete(el_yslp_nonan,exclude_IDs,0)

frac0 = 0.25
frac1 = 0.75
cpls = []
for i in range(0,len(vars_group_separation)):
    var_class = varlist[i]
    i_low = np.where(var_class <= np.quantile(var_class,frac0))[0]
    i_high = np.where(var_class >= np.quantile(var_class,frac1))[0]
    i_med = np.where((var_class > np.quantile(var_class,frac0)) & (var_class < np.quantile(var_class,frac1)))[0]
    fig,ax = plt.subplots()
    for j in range(len(vars_group_separation),len(varlist)):
        plt.cla()
        var = varlist[j]
        if not os.path.isdir(outpath_plots+varnames_group_separation[i]+'_groups_'+str(frac0)+'_'+str(frac1)+'/'):
            os.system('mkdir -p '+outpath_plots+varnames_group_separation[i]+'_groups_'+str(frac0)+'_'+str(frac1)+'/')
        ax.plot(i_low,var[i_low],'o',c='midnightblue',label='low values (<'+str(frac0*100)+' %)')
        ax.plot(i_med,var[i_med],'o',c='forestgreen',label='medium values (between '+str(frac0*100)+' and '+str(frac1*100)+'%)')
        ax.plot(i_high,var[i_high],'o',c='firebrick',label='high values (>'+str(frac1*100)+'%)')
        ax.plot(i_low,var[i_low]*0+np.mean(var[i_low]),c='midnightblue',label='mean values')
        ax.plot(i_low,var[i_low]*0+np.median(var[i_low]),ls='--',c='midnightblue',label='median values')
        ax.plot(i_med,var[i_med]*0+np.mean(var[i_med]),c='forestgreen')
        ax.plot(i_med,var[i_med]*0+np.median(var[i_med]),c='forestgreen',ls='--')
        ax.plot(i_high,var[i_high]*0+np.mean(var[i_high]),c='firebrick')
        ax.plot(i_high,var[i_high]*0+np.median(var[i_high]),c='firebrick',ls='--')
        ax.set_xlabel('ID')
        ax.set_ylabel(var_labels_gen[j-len(vars_group_separation)])
        #ax.set_xlim((np.min(var)-0.1*(np.max(var)-np.min(var)),np.max(var)+0.4*(np.max(var)-np.min(var))))
        plt.legend(title=varnames_group_separation[i]+' distribution',fontsize='small',loc='upper right',fancybox=True)
        plt.grid(True)
        plt.savefig(outpath_plots+varnames_group_separation[i]+'_groups_'+str(frac0)+'_'+str(frac1)+'/'+var_labels_gen[j-len(vars_group_separation)]+'_'+varnames_group_separation[i]+'.png')
    plt.close(fig)
        
#%%
deal_outl=1

if deal_outl == 0:
    outpath_plots = outpath+'plots/'+'Group_separation/'
else:
    outpath_plots = outpath+'plots/'+'Group_separation/'

varlist_gen = [windmaxs_sar,rmw,trspds_bt,int_rate_b_bt,abs(int_rate_b_bt),int_phase_bt,int_shp,int_r34,int_rmw,int_mw,int_yslp,shear_2days,shear_1day-shear_2days,sst_100s,cw_100s,abs_lats]
var_labels_gen = ['MAXWND','RMW','TRSPD','INT_RATE','ABS_INT_RATE','INT_PHASE','INT_SHP','INT_R34','INT_RMW','INT_MW','INT_EYE_SLP','SHEAR_2D','DSHEAR_1D_2D','SST','CW','ABS_LATITUDE']

vars_group_separation = [int_shp,int_rmw,int_r34]
varnames_group_separation = ['INT_SHP','INT_RMW','INT_R34']

varlist = np.vstack((varlist_gen,vars_group_separation))

nan_ind,varlist = remove_nan_samples(varlist)
imgIDs_nonan = imgIDs[nan_ind==0]
el_shp_nonan = el_shp.copy()[nan_ind==0]
el_rmw_nonan = el_rmw.copy()[nan_ind==0]
el_r34_nonan = el_r34.copy()[nan_ind==0]
el_mw_nonan = el_mw.copy()[nan_ind==0]
el_yslp_nonan = el_yslp.copy()[nan_ind==0]

if deal_outl == 1:
    exclude_IDs = [5,9,13,26,30,31,44,46,47,67]
    varlist = np.delete(varlist,exclude_IDs,1)
    imgIDs_nonan = np.delete(imgIDs_nonan,exclude_IDs,0)
    el_shp_nonan = np.delete(el_shp_nonan,exclude_IDs,0)
    el_rmw_nonan = np.delete(el_rmw_nonan,exclude_IDs,0)
    el_r34_nonan = np.delete(el_r34_nonan,exclude_IDs,0)
    el_mw_nonan = np.delete(el_mw_nonan,exclude_IDs,0)
    el_yslp_nonan = np.delete(el_yslp_nonan,exclude_IDs,0)

for i in range(0,len(varlist_gen)):
    var_plot = varlist[i]
    fig,ax = plt.subplots()
    for j in range(len(varlist_gen),len(varlist)):
        plt.cla()
        var_classes = varlist[j]
        if not os.path.isdir(outpath_plots+varnames_group_separation[j-len(varlist_gen)]+'_groups/'):
            os.system('mkdir -p '+outpath_plots+varnames_group_separation[j-len(varlist_gen)]+'_groups/')
        #ax.scatter(np.arange(0,len(var_classes)),var_plot,c=var_classes,cmap='gist_rainbow',label='dominant wavenumber in azimuthal distribution')
        colors = ['magenta','mediumblue','cyan','limegreen','gold','red','crimson']
        for ii in np.array(list(set(var_classes))).astype(int):
            ii=np.int(ii)
            if ii==np.array(list(set(var_classes))).astype(int)[0]:
                plt.plot(np.where(var_classes==ii)[0],var_plot[np.where(var_classes==ii)],'o',c=colors[ii],label = 'scattered distribution')
                plt.plot(np.arange(0,len(var_classes)),var_classes*0+np.mean(var_plot[np.where(var_classes==ii)]),label='mean values',c=colors[ii])
                plt.plot(np.arange(0,len(var_classes)),var_classes*0+np.median(var_plot[np.where(var_classes==ii)]),label='median values',ls='-.',c=colors[ii])
                plt.fill_between(np.arange(0,len(var_classes)),var_classes*0+np.mean(var_plot[np.where(var_classes==ii)])-np.std(var_plot[np.where(var_classes==ii)])/2, \
                                 var_classes*0+np.mean(var_plot[np.where(var_classes==ii)])+np.std(var_plot[np.where(var_classes==ii)])/2,color=colors[ii],alpha=0.2,label='standard deviation from mean')
            else:
                plt.plot(np.where(var_classes==ii)[0],var_plot[np.where(var_classes==ii)],'o',c=colors[ii])
                plt.plot(np.arange(0,len(var_classes)),var_classes*0+np.mean(var_plot[np.where(var_classes==ii)]),c=colors[ii])
                plt.plot(np.arange(0,len(var_classes)),var_classes*0+np.median(var_plot[np.where(var_classes==ii)]),ls='--',c=colors[ii])
                plt.fill_between(np.arange(0,len(var_classes)),var_classes*0+np.mean(var_plot[np.where(var_classes==ii)])-np.std(var_plot[np.where(var_classes==ii)])/2, \
                                 var_classes*0+np.mean(var_plot[np.where(var_classes==ii)])+np.std(var_plot[np.where(var_classes==ii)])/2,color=colors[ii],alpha=0.2)
            
        for ii in range(0,len(var_classes)):
            ax.annotate('%1d' %(var_classes[ii]),(np.arange(0,len(var_classes))[ii],var_plot[ii]))
        ax.set_xlabel('ID')
        ax.set_ylabel(var_labels_gen[i])
        #ax.set_xlim((np.min(var)-0.1*(np.max(var)-np.min(var)),np.max(var)+0.4*(np.max(var)-np.min(var))))
        plt.legend(title=varnames_group_separation[j-len(varlist_gen)]+' distribution',fontsize='small',loc='upper right',fancybox=True)
        plt.grid(True)
        plt.savefig(outpath_plots+varnames_group_separation[j-len(varlist_gen)]+'_groups/'+var_labels_gen[i]+'_'+varnames_group_separation[j-len(varlist_gen)]+'.png')
    plt.close(fig)

#%% Classification of SAR images with respect to int_shp value (i.e. asymetry) %%#
# Goal : try several classifiers and several groups of variables in order to determine the
# optimal classifier and the optimal group of variables in relation with the asymetry

deal_outl=1

varlist = [windmaxs_sar,rmw,trspds_bt,int_rate_b_bt,np.abs(int_rate_b_bt),int_phase_bt,int_shp,int_r34,int_rmw,int_yslp,yslp,shear_2days,sst_100s,cw_100s]
var_labels = ['MAXWND','RMW','TRSPD','INT_RATE','ABS_INT_RATE','INT_PHASE','INT_SHP','INT_R34','INT_RMW','INT_EYE_SLP','MEAN_EYE_SLP','SHEAR_2D','DSHEAR_1D_2D','SST','CW']
var_labels_plots = ['Max. Wind Speed', 'RMW', 'Translation Speed', 'Intensification Rate','Abs. Int. Rate','Fraction of Life Cycle','Eye Shape Asym. Coef.', 'R34 Asym. Coef.','RMW Asym. Coef.','dV/dR asym.coef.','Mean dV/dR', \
                    'Vert. Wind Shear','VWS gradient','SST in 100 km radius','Cold Wake in 100 km radius']
nan_ind,varlist = remove_nan_samples(varlist)
imgIDs_nonan = imgIDs[nan_ind==0]
el_shp_nonan = el_shp.copy()[nan_ind==0]
el_rmw_nonan = el_rmw.copy()[nan_ind==0]
el_r34_nonan = el_r34.copy()[nan_ind==0]
el_mw_nonan = el_mw.copy()[nan_ind==0]

if deal_outl == 1:
    exclude_IDs = [5,9,13,26,30,31,44,46,47,67]
    varlist = np.delete(varlist,exclude_IDs,1)
    imgIDs_nonan = np.delete(imgIDs_nonan,exclude_IDs,0)
    el_shp_nonan = np.delete(el_shp_nonan,exclude_IDs,0)
    el_rmw_nonan = np.delete(el_rmw_nonan,exclude_IDs,0)
    el_r34_nonan = np.delete(el_r34_nonan,exclude_IDs,0)
    el_mw_nonan = np.delete(el_mw_nonan,exclude_IDs,0)


# i_var_split : numbers of variables to be classed
# i_del : for each variable, variables to be ignored for classification

i_var_split = [0,1,2,3,4,5]
i_del = [[0,1,2,3,4,5],[0,1,2,3,4,5],[0,1,2,3,4,5],[0,1,2,3,4,5],[0,1,2,3,4,5],[0,1,2,3,4,5]]

frac0 = 0.33
frac1 = 0.66

class_num = 3

for ii in range(0,len(i_var_split)):

    i_lowintshp = np.where(varlist[i_var_split[ii]] <= np.quantile(varlist[i_var_split[ii]],frac0))[0]
    i_highintshp = np.where(varlist[i_var_split[ii]] >= np.quantile(varlist[i_var_split[ii]],frac1))[0]
    i_medintshp = np.where((varlist[i_var_split[ii]] > np.quantile(varlist[i_var_split[ii]],frac0)) & (varlist[i_var_split[ii]] < np.quantile(varlist[i_var_split[ii]],frac1)))[0]

    classes_asym = varlist[i_var_split[ii]]*0.
    classes_asym[i_lowintshp] = 0.
    classes_asym[i_medintshp] = 1.
    classes_asym[i_highintshp] = 2.

    varlist_classif = np.delete(varlist,i_del[ii],0)

    if class_num == 2:
        varlist_classif = np.delete(varlist_classif,i_medintshp,1)
        classes_asym = np.delete(classes_asym,i_medintshp,0)
    
    var_labels_classif = np.delete(var_labels,i_del[ii])
    var_labels_plots_classif = np.delete(var_labels_plots,i_del[ii],0)

    outpath_plots = outpath+'plots/'+'Classification/'+'-'.join(var_labels_classif)+'_vs_'+var_labels[i_var_split[ii]]+'_'+str(frac0)+'_'+str(frac1)+'_'+str(class_num)+'C/'
    
    if not os.path.isdir(outpath_plots):
        os.system('mkdir -p '+outpath_plots)
    
    # Load data
    X, y = varlist_classif.transpose(),classes_asym
    print(X.shape)
    print(y.shape)
    
    # Standardize data
    sc = MinMaxScaler()
    X = sc.fit_transform(X) # Scale data between 0 and 1
    sc = StandardScaler()
    X = sc.fit_transform(X) # Scale data between 0 and 1
    
    """ Maximize Class Separation with Linear Discriminant Analysis """
    maximizer = dan.LinearDiscriminantAnalysis(solver='eigen',n_components=2)
    maximizer.fit(X,y)
    X_sep = maximizer.transform(X)
    
    fig,ax = plt.subplots(2,1,figsize=(10,20))
    ax[0].scatter(X[:,0],X[:,1],c=y)
    ax[0].set_title('Before LDA')
    ax[0].set_xlabel(var_labels_classif[0])
    ax[0].set_ylabel(var_labels_classif[1])
    if any(y==1):
        ax[1].scatter(X_sep[:,0],X_sep[:,1],c=y)
        ax[1].set_xlabel('Component 1')
        ax[1].set_ylabel('Component 2')
    else:
        ax[1].scatter(X[:,0],X_sep,c=y)
        ax[1].set_xlabel(var_labels_classif[0])
        ax[1].set_ylabel('LDA Component')
    ax[1].set_title('After LDA')

    plt.savefig(outpath_plots+'LDA_separation.png')
    plt.close(fig)

    X_train, X_test, y_train, y_test = msl.train_test_split(X_sep, y, train_size=0.75, random_state=0, stratify=y)

    """ set up parameter ranges for parameter optimization """

    degree = sp.arange(0,4) # Degree of the polynomial kernel
    C = 10.0**sp.arange(-1,4) # Penality of the optimization problem
    gamma = 2.0**sp.arange(-4,4) # Scale of the RBF kernel
    n_estimators=np.arange(10,1500,100)
    max_features=np.array(['auto', 'sqrt', 'log2'])

    best_params = []
    grids = []

    """ set up classification models for comparison """

    models = [svm.SVC(),
              svm.LinearSVC(),
              svm.SVC(),
              svm.SVC()]
    params = [dict(kernel=['linear'], C=C),
              dict(C=C),
              dict(kernel=['poly'],degree=degree, C=C),
              dict(kernel=['rbf'],gamma=gamma, C=C)]

    """ run parameter optimizer and store best values """

    for model,clf, params_ in zip(models,['Linear', 'LinearSVC', 'Poly', 'Gaussian'], params):
        print("Classifier {}".format(clf))
        grid = msl.GridSearchCV(model,  # Set up the classifier
                        param_grid=params_, 
                        cv= 5,
                        n_jobs=-1) # Do the grid search in parallel
        grid.fit(X_train, y_train) # Run the grid search

        # Print some results
        print("Best score: {}".format(grid.best_score_)) # Default scorer in scikit is the correct classification rate
        print("Best set of hyperparameters: {}".format(grid.best_params_))

        # Learn the optimal model
        clf = grid.best_estimator_  # Get the best estimator
        clf.fit(X_train,y_train)  # Fit it using the training set

        # Predict new samples
        y_pred = clf.predict(X_test)
        best_params.append(grid.best_params_)
        grids.append(grid)
        # Compute the overall accuracies
        print("Correct classification rate on the test set: {}\n".format(accuracy_score(y_test,y_pred)))

    """ plot parameters optimization for models with several parameters """

#    res = grids[3].cv_results_['mean_test_score'].reshape(C.size,gamma.size)
#    XX, YY = sp.meshgrid(gamma, C)
#    fig, ax = plt.subplots(1,1)
#    plt.title('Parameter Optimization for Gaussian Kernel SVM')
#    cp = ax.contourf(XX, YY, res)
#    ax.scatter(grids[3].best_params_['gamma'],grids[3].best_params_['C'],color='k')
#    ax.set_xscale("log")
#    ax.set_yscale("log")
#    ax.set_xlabel("Gamma")
#    ax.set_ylabel("C")
#    fig.colorbar(cp)
#    plt.savefig(outpath_plots+'param_test_gaussian_kernel_svm.png')
#    plt.close(fig)
#
#    res = grids[4].cv_results_['mean_test_score'].reshape(max_features.size,n_estimators.size)
#    XX, YY = sp.meshgrid(n_estimators,np.arange(0,len(max_features)))
#    fig, ax = plt.subplots(1,1)
#    plt.title('Parameter Optimization for Gaussian Kernel SVM')
#    cp = ax.contourf(XX, YY, res)
#    ax.scatter(grids[4].best_params_['n_estimators'],np.where(max_features==grids[4].best_params_['max_features'])[0],color='k')
#    ax.set_xlabel("n_estimators")
#    ax.set_yticks(np.arange(0,len(max_features)))
#    ax.set_yticklabels(max_features)
#    ax.set_ylabel("max_features")
#    fig.colorbar(cp)
#    plt.savefig(outpath_plots+'param_test_random_forest.png')
#    plt.close(fig)

    """ fit Models with data and best set of parameters """

    models = (svm.SVC(kernel=best_params[0]["kernel"], C=best_params[0]["C"]),
              svm.LinearSVC(C=best_params[1]["C"]))
    #,
     #         svm.SVC(kernel='poly', degree=best_params[2]["degree"], C=best_params[2]["C"]),
      #        svm.SVC(kernel='rbf', gamma=best_params[3]["gamma"], C=best_params[3]["C"]))
    models = (clf.fit(X_train, y_train) for clf in models)

    """ Scatter Plots for model comparison """

    # title for the plots
    titles = ('SVC with linear kernel',
              'LinearSVC (linear kernel)')
    #,
    #          'SVC with RBF kernel',
    #          'SVC with polynomial (degree 3) kernel')

    # Set-up 2x2 grid for plotting.
    fig, sub = plt.subplots(2,1,figsize=(10,20))
    #plt.subplots_adjust(wspace=0.4, hspace=0.4)
    cm_bright = mpl.colors.ListedColormap(['#FF0000', '#0000FF'])
    if any(y==1):
        X0, X1 = X_sep[:,0], X_sep[:,1]
        T0, T1 = 'Component 1','Component 2'
    else:
        X0, X1 = np.arange(0,len(X_sep)), X_sep
        T0, T1 = 'Samples','LDA Component'

    for clf, title, ax in zip(models, titles, sub.flatten()):
        y_pred = clf.predict(X_test)
        if any(y==1):
            xx, yy = make_meshgrid(X0, X1)
            plot_contours(ax, clf, xx, yy, cmap='RdYlGn', alpha=0.8)
            ax.scatter(X0, X1, c=y, cmap='RdYlGn', s=60, edgecolors='k')
            ax.scatter(X0[np.where(y==0)[0][0]],X1[np.where(y==0)[0][0]],c='firebrick',edgecolors='k',s=60,label='1st class : low values (<'+'%2d' %(frac0*100)+'%)')
            ax.scatter(X0[np.where(y==1)[0][0]],X1[np.where(y==1)[0][0]],c='lemonchiffon',edgecolors='k',s=60,label='2nd class : intermediate (<'+'%2d' %(frac0*100)+'% & >'+'%2d' %(frac1*100)+'%)')
            ax.scatter(X0[np.where(y==2)[0][0]],X1[np.where(y==2)[0][0]],c='g',edgecolors='k',s=60,label='3rd class : high (>'+'%2d' %(frac1*100)+'%)')
            ax.annotate('Accuracy Scores: - General '+'%.3f' %(accuracy_score(y_test,y_pred))+'\n- Class 1 '+'%.3f' %(accuracy_score(y_test[y_test==0],y_pred[y_test==0]))+'\n- Class 2 '+'%.3f' \
                        %(accuracy_score(y_test[y_test==1],y_pred[y_test==1]))+'\n- Class 3 '+'%.3f' %(accuracy_score(y_test[y_test==2],y_pred[y_test==2])),(0.02,0.02),xycoords='axes fraction',\
                        ha='left',va='bottom',fontsize=24,bbox=dict(boxstyle="round",ec='g',fc='w'))
            ax.set_xlim(xx.min(), xx.max())
            ax.set_ylim(yy.min(), yy.max())
            ax.legend(fontsize=22.5,loc=2)
            #ax.set_xlabel(T0,fontsize=20)
            #ax.set_ylabel(T1,fontsize=20)
            ax.set_title(title,fontsize=24)
        else:
            yy = np.arange(X1.min(),X1.max(),0.02)
            Z = np.tile(clf.predict(yy.reshape(-1,1)),(len(X0),1))
            ax.contourf(X0,yy,Z.transpose(),cmap=cm_bright,alpha=0.8)
            ax.scatter(X0, X1, c=y, cmap=cm_bright, s=20, edgecolors='k')
            ax.text(X0.min(),X1.min(),'Accuracy Score: '+'%.3f' %(accuracy_score(y_test,y_pred)),ha='left',va='bottom',bbox=dict(boxstyle="round",ec='g',fc='w'))
            ax.set_xlim(X0.min(), X0.max())
            ax.set_ylim(X1.min(), X1.max())
            ax.set_xlabel(T0)
            ax.set_ylabel(T1)
            ax.set_title(title)
    plt.savefig(outpath_plots+'scatter_classes.png')
    plt.close(fig)

    """ correlation circle """

    fig,ax = plt.subplots(figsize=(11,11))
    if any(y==1):
        minx,maxx = np.floor(min(np.min(maximizer.coef_[0]),np.min(maximizer.coef_[1]))),np.floor(max(np.max(maximizer.coef_[0]),np.max(maximizer.coef_[1]))+1)
        ax.set_xlim(minx,maxx) #même limites en abscisse
        ax.set_ylim(minx,maxx) #et en ordonnée
        plt.scatter(maximizer.coef_[0],maximizer.coef_[1],edgecolor='none', alpha=0.5,cmap='jet')
        for i in range(len(varlist_classif[:,0])):
            plt.annotate(var_labels_plots_classif[i],(maximizer.coef_[0,i],maximizer.coef_[1,i]),size=24.)
        plt.xlabel('LDA Component 1',fontsize=24)
        plt.ylabel('LDA Component 2',fontsize=24)
        plt.plot([minx,maxx],[0,0],color='silver',linestyle='-',linewidth=1)
        plt.plot([0,0],[minx,maxx],color='silver',linestyle='-',linewidth=1)
        circle = plt.Circle((0,0),1.,color='k',fill=False)
        ax.add_artist(circle)
    else:
        minx,maxx = np.floor(np.min(maximizer.coef_[0])),np.floor(np.max(maximizer.coef_[0]))+1
        ax.set_xlim(minx,maxx) #même limites en abscisse
        ax.set_ylim(-0.1,0.1) #et en ordonnée
        plt.scatter(maximizer.coef_[0],maximizer.coef_[0]*0,edgecolor='none', alpha=0.5,cmap='jet')
        for i in range(len(varlist_classif[:,0])):
            plt.annotate(var_labels_classif[i],(maximizer.coef_[0,i],0),size=8.)
        plt.xlabel('LDA Component')
        plt.plot([minx,maxx],[0,0],color='silver',linestyle='-',linewidth=1)
        plt.plot([0,0],[minx,maxx],color='silver',linestyle='-',linewidth=1)
        
    plt.savefig(outpath_plots+'correl_circle_lda.png')
    plt.close(fig)


#%% ------------------------------------------------------------------------------------------------------------- %%#
##  ------------------------------------------- GAM Analysis ----------------------------------------------------  ##
##  -------------------------------------------------------------------------------------------------------------  ##


# GAM #1 


varmain = windmaxs_sar
varmain_name = 'MAXWIND'
varmain = windmaxslps
varmain_name = 'INT_RATE'
vars_gam = trspds,trspdslps,windmaxs_sar,sst_100s,cw_100s
varnames_gam = 'TRSPD','ACCEL','MAXWIND','SST','CW'
X = np.transpose(np.array(vars_gam))
y = varmain
lam = [0.6, 0.6, 0.6, 0.6, 0.6]
n_splines = [20,20,20,20,20]
constraints = [None, None, None, None, None]
gam = LinearGAM(lam=lam,n_splines=n_splines,constraints=constraints).gridsearch(X, y)
gam.summary()
plt.rcParams['figure.figsize'] = (28, 8)
fig, axs = plt.subplots(1, len(vars_gam))
titles = varnames_gam
for i, ax in enumerate(axs):
    XX = gam.generate_X_grid(term=i)
    ax.plot(XX[:, i], gam.partial_dependence(term=i, X=XX))
    ax.plot(XX[:, i], gam.partial_dependence(term=i, X=XX, width=.95)[1], c='r', ls='--')
    if i == 0:
        ax.set_ylabel(varmain_name)
    ax.set_title(titles[i]);

vars_gam = rmw_sar_az,nb_pks_energy
varnames_gam = 'RMW_AZ','NB_PKS'
plt.rcParams['figure.figsize'] = (28, 8)
fig, axs = plt.subplots(1, len(vars_gam))
titles = varnames_gam
for i, ax in enumerate(axs):
    ax.scatter(vars_gam[i],varmain)
    if i == 0:
        ax.set_ylabel(varmain_name)
    ax.set_title(titles[i]);
plt.savefig('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/GAM/scatter_windmax.png')
plt.close()

for n_spl in range(10,21):
    n_splns = (n_spl*np.ones(len(vars_gam))).tolist()
    n_splines = [int(ii) for ii in n_splns]
    X = np.transpose(np.array(vars_gam))
    y = varmain
    gam = LinearGAM(n_splines=n_splines).gridsearch(X, y)
    gam.summary()
    plt.rcParams['figure.figsize'] = (28, 8)
    fig, axs = plt.subplots(1, len(vars_gam))
    titles = varnames_gam
    for i, ax in enumerate(axs):
        XX = gam.generate_X_grid(term=i)
        ax.plot(XX[:, i], gam.partial_dependence(term=i, X=XX))
        ax.plot(XX[:, i], gam.partial_dependence(term=i, X=XX, width=.95)[1], c='r', ls='--')
        if i == 0:
            ax.set_ylabel(varmain_name)
        ax.set_title(titles[i]);
    plt.savefig('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/GAM/gam_windmax_nspl'+str(n_spl)+'.png')
    plt.close()

# GAM #2

varmain = windmaxslps
varmain_name = 'INT_RATE'
vars_gam = trspds,trspdslps,windmaxs_sar,sst_100s,cw_100s
varnames_gam = 'TRSPD','ACCEL','MAXWIND','SST','CW'
X = np.transpose(np.array(vars_gam))
y = varmain
lam = [0.6, 0.6, 0.6, 0.6, 0.6]
n_splines = [20,20,20,20,20]
constraints = [None, None, None, None, None]
gam = LinearGAM(lam=lam,n_splines=n_splines,constraints=constraints).gridsearch(X, y)
gam.summary()
plt.rcParams['figure.figsize'] = (28, 8)
fig, axs = plt.subplots(1, len(vars_gam))
titles = varnames_gam
for i, ax in enumerate(axs):
    XX = gam.generate_X_grid(term=i)
    ax.plot(XX[:, i], gam.partial_dependence(term=i, X=XX))
    ax.plot(XX[:, i], gam.partial_dependence(term=i, X=XX, width=.95)[1], c='r', ls='--')
    if i == 0:
        ax.set_ylabel(varmain_name)
    ax.set_title(titles[i]);


# GAM #3
varmain = windmaxslps
varmain_name = 'INT_RATE'
vars_gam = windmaxs_sar,sst_100s,cw_100s,asym_main,nb_pks_energy,rmw_sar_az
varnames_gam = 'MAXWIND','SST','CW','ASYM','NB_PKS','RMW_AZ'
plt.rcParams['figure.figsize'] = (28, 8)
fig, axs = plt.subplots(1, len(vars_gam))
titles = varnames_gam
for i, ax in enumerate(axs):
    ax.scatter(vars_gam[i],varmain)
    if i == 0:
        ax.set_ylabel(varmain_name)
    ax.set_title(titles[i]);
plt.savefig('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/GAM/scatter_intrate.png')
plt.close()

for n_spl in range(5,13):
    X = np.transpose(np.array(vars_gam))
    y = varmain
    lam = [0.6, 0.6, 0.6, 0.6, 0.6]
    n_splns = (n_spl*np.ones(len(vars_gam))).tolist()
    n_splines = [int(ii) for ii in n_splns]
    constraints = [None, None, None, None, None]
    gam = LinearGAM(n_splines=n_splines).gridsearch(X, y)
    gam.summary()
    plt.rcParams['figure.figsize'] = (28, 8)
    fig, axs = plt.subplots(1, len(vars_gam))
    titles = varnames_gam
    for i, ax in enumerate(axs):
        XX = gam.generate_X_grid(term=i)
        ax.plot(XX[:, i], gam.partial_dependence(term=i, X=XX))
        ax.plot(XX[:, i], gam.partial_dependence(term=i, X=XX, width=.95)[1], c='r', ls='--')
        if i == 0:
            ax.set_ylabel(varmain_name)
        ax.set_title(titles[i]);
    plt.savefig('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/GAM/gam_intrate_nspl'+str(n_spl)+'.png')
    plt.close()

#plt.scatter(windmaxslps,gam.predict(X))


from sklearn.linear_model import LinearRegression

#créer un objet reg lin
modeleReg=LinearRegression()

#créer y et X
list_var=vars_gam
y=varmain
X=np.transpose(vars_gam)

modeleReg.fit(X,y)

np.corrcoef(y,modeleReg.predict(X))




#%% ------------------------------------------------------------------------------------------------------------- %%#
##  -------------------------------- Classification : check on 2 groups -----------------------------------------  ##
##  -------------------------------------------------------------------------------------------------------------  ##

""" Make groups """
# First Group : high wind, small and round eye
# Second group : low wind, large and asymetric eye

outpath_groups = outpath+'plots/'+'PCA/verif_classes/'

if not os.path.isdir(outpath_groups):
    os.system('mkdir -p '+outpath_groups)

for i in range(len(imgIDs_nonan)):
    img = imgIDs_nonan[i]
    fl_img = '/home/datawork-cersat-public/project/shoc/SAR_processing_leo/plots/'+img+'/spectral_analysis.png'
    img=mpimg.imread(fl_img)
    fig = plt.figure(figsize=(15,15))
    imgplot = plt.imshow(img)
    plt.title(str(i))
    plt.savefig(outpath_groups+'img_'+str(i)+'.png')
    plt.close(fig)

#%%

varlist = [windmaxs_sar,rmw,trspds_bt,windmaxslps_bt,trspdslps_bt,nb_pks_shp,nb_pks_rmw,nb_pks_r34,nb_pks_mw,ratio_main_pks_shp,ratio_main_pks_rmw, \
           ratio_main_pks_r34,ratio_main_pks_mw,shear_2days,shear_1day-shear_2days,sst_100s,cw_100s,hetero_ratio]

var_labels = ['MAXWND','RMW','TRSPD','INT_RATE','ACCEL','NB_PKS_SHP','NB_PKS_RMW','NB_PKS_R34','NB_PKS_MW','RATIO_MAIN_SHP','RATIO_MAIN_RMW','RATIO_MAIN_R34', \
              'RATIO_MAIN_MW','SHEAR_2D','DSHEAR_1D_2D','SST','CW','HETERO_RATIO']

nan_ind,varlist = remove_nan_samples(varlist)
imgIDs_nonan = imgIDs[nan_ind==0]

exclude_IDs = [6,48,31,11,18,35,52]
varlist = np.delete(varlist,exclude_IDs,1)
imgIDs_nonan = np.delete(imgIDs_nonan,exclude_IDs,0)

grp1 = [1,3,12,15,16,21,27,44,55,56]
grp2 = [4,6,10,11,14,19,20,22,23,30]
cat = varlist[0]*0
cat[grp1] = 1.
cat[grp2] = 2.

cat = np.hstack((cat[grp1],cat[grp2]))
imgIDs_labelized = np.hstack((imgIDs_nonan[grp1],imgIDs_nonan[grp2]))
varlist_labelized = np.hstack((np.array(varlist)[:,grp1],np.array(varlist)[:,grp2]))
var_labels_labelized = var_labels

outpath_plots = outpath+'plots/'+'PCA_labelized/'+'-'.join(var_labels_labelized)+'/'
if not os.path.isdir(outpath_plots):
    os.system('mkdir -p '+outpath_plots)
    os.system('mkdir '+outpath_plots+'histograms/')
    os.system('mkdir '+outpath_plots+'scatter_plots/')
    os.system('mkdir '+outpath_plots+'proj_samples/')

""" Preliminary variable study :  histograms """

for i in range(0,len(varlist_labelized)):

    fig = plt.figure()
    var = varlist_labelized[i]
    # the histogram of the data
    mu,sigma = np.mean(var),np.std(var)
    n, bins, patches = plt.hist(var, 30, normed=1, facecolor='green', edgecolor='k', alpha=0.75)

    # add a 'best fit' line
    y = mlab.normpdf( bins, mu, sigma)
    l = plt.plot(bins, y, 'r--', linewidth=1)

    plt.xlabel(var_labels_labelized[i])
    plt.ylabel('Probability')
    plt.title(r'$mathrm{Histogram of '+var_labels_labelized[i]+':} mu='+'%.3f' %(mu)+', sigma='+'%.3f' %(sigma)+'$')
    #plt.axis([40, 160, 0, 0.03])
    plt.grid(True)
    plt.savefig(outpath_plots+'histograms/'+var_labels_labelized[i]+'_hist.png')
    plt.close(fig)

""" Preliminary variable study :  Scatter plots """

cpls = []

for i in range(0,len(varlist_labelized)-1):
    for j in range(0,len(varlist_labelized)):
        if (j!=i) & (not np.sort([i,j]).tolist() in cpls):
            cpls.append(np.sort([i,j]).tolist())
            fig = plt.figure()
            plt.scatter(varlist_labelized[i],varlist_labelized[j],c=cat-1,cmap='RdYlGn',alpha=0.75)
            plt.xlabel(var_labels_labelized[i])
            plt.ylabel(var_labels_labelized[j])
            for ii in range(len(varlist_labelized[0])):
                plt.annotate(str(ii),(varlist_labelized[i][ii],varlist_labelized[j][ii]))
            plt.savefig(outpath_plots+'scatter_plots/'+var_labels_labelized[i]+'_'+var_labels_labelized[j]+'.png')
            plt.close(fig)

""" PCA : Principal Component Analysis """

varlist_labelized = np.transpose(varlist_labelized)

varlist_labelized_std,pca = do_pca(varlist_labelized)


X = varlist_labelized_std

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
ax[0].scatter(X[:, vars[0]], X[:, vars[1]], c=cat, cmap='RdYlGn', alpha=0.2)
for length, vector in zip(pca.explained_variance_[0:2], pca.components_[0:2]):
    v = vector * 3 * np.sqrt(length)
    draw_vector([pca.mean_[vars[0]],pca.mean_[vars[1]]],[(pca.mean_ + v)[vars[0]],(pca.mean_ + v)[vars[1]]],ax=ax[0])
ax[0].axis('equal');
ax[0].set(xlabel=var_labels_labelized[vars[0]], ylabel=var_labels_labelized[vars[1]], title='input')

""" plot principal components """

X_pca = pca.transform(X)
ax[1].scatter(X_pca[:, 0], X_pca[:, 1], c=cat, cmap='RdYlGn', alpha=0.2)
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

for i_color in range(0,len(varlist_labelized[0,:])):
    
    fig, axes = plt.subplots(figsize=(12,12))
    minx,maxx = np.floor(min(np.min(projected[:,0]),np.min(projected[:,1]))),np.floor(max(np.max(projected[:,0]),np.max(projected[:,1]))+1)
    axes.set_xlim(minx,maxx) #même limites en abscisse
    axes.set_ylim(minx,maxx) #et en ordonnée
    
    plt.scatter(projected[:, 0], projected[:, 1],c=varlist_labelized[:,i_color],edgecolor='none', alpha=0.5,cmap='jet',label=var_labels_labelized[i_color])
    for i in range(len(varlist_labelized[:,0])):
        plt.annotate(str(i),(projected[i,0],projected[i,1]))
    plt.xlabel('component 1')
    plt.ylabel('component 2')

    plt.plot([minx,maxx],[0,0],color='silver',linestyle='-',linewidth=1)
    plt.plot([0,0],[minx,maxx],color='silver',linestyle='-',linewidth=1)
    plt.savefig(outpath_plots+'proj_samples/'+var_labels_labelized[i_color]+'_samples_projected_pca.png')
    plt.close(fig)

fig, axes = plt.subplots(figsize=(12,12))
minx,maxx = np.floor(min(np.min(projected[:,0]),np.min(projected[:,1]))),np.floor(max(np.max(projected[:,0]),np.max(projected[:,1]))+1)
axes.set_xlim(minx,maxx) #même limites en abscisse
axes.set_ylim(minx,maxx) #et en ordonnée

plt.scatter(projected[:, 0], projected[:, 1],c=cat,edgecolor='none', alpha=0.5,cmap='jet',label=var_labels_labelized[i_color])
for i in range(len(varlist_labelized[:,0])):
    plt.annotate(str(i),(projected[i,0],projected[i,1]))
plt.xlabel('component 1')
plt.ylabel('component 2')

plt.plot([minx,maxx],[0,0],color='silver',linestyle='-',linewidth=1)
plt.plot([0,0],[minx,maxx],color='silver',linestyle='-',linewidth=1)
plt.savefig(outpath_plots+'proj_samples/'+'CAT_samples_projected_pca.png')
plt.close(fig)


""" correlation circle """
    
fig,ax = plt.subplots(figsize=(10,10))
minx,maxx = np.floor(min(np.min(pca.components_[0]),np.min(pca.components_[1]))),np.floor(max(np.max(pca.components_[0]),np.max(pca.components_[1]))+1)
ax.set_xlim(minx,maxx) #même limites en abscisse
ax.set_ylim(minx,maxx) #et en ordonnée
plt.scatter(pca.components_[0],pca.components_[1],edgecolor='none', alpha=0.5,cmap='jet')
for i in range(len(varlist_labelized[0])):
    plt.annotate(var_labels_labelized[i],(pca.components_[0,i],pca.components_[1,i]),size=8.)
plt.xlabel('Component 1')
plt.ylabel('Component 2')
plt.plot([minx,maxx],[0,0],color='silver',linestyle='-',linewidth=1)
plt.plot([0,0],[minx,maxx],color='silver',linestyle='-',linewidth=1)
circle = plt.Circle((0,0),1.,color='k',fill=False)
ax.add_artist(circle)
plt.savefig(outpath_plots+'correl_circle_pca.png')
plt.close(fig)
