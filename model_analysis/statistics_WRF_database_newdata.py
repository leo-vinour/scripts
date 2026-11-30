#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 26 14:03:25 2018

@author: stage-legos
"""

import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/model_analysis/')

import numpy as np
import matplotlib as mpl
from data_process_lib import cmp_chavas_profile
import pandas as pds
from stats_functions import remove_nan_samples,do_pca,draw_vector,make_classif
import scipy as scp
import os
import matplotlib.pyplot as plt
import glob
import seaborn as sb
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import gc
from matplotlib.offsetbox import OffsetImage,AnnotationBbox
from data_plot_lib import set_limaxes, make_cmap
from scipy.stats import gaussian_kde
from mpl_toolkits.axes_grid1 import make_axes_locatable

from extract_statistical_dataset import extract_statistical_dataset

cm_cyc = make_cmap(['k','darkslategrey','teal','darkturquoise',
                    'turquoise','paleturquoise','lightcyan','azure','ivory','gold','darkorange','orangered','firebrick','m','magenta'])


""" 

This is the main script for statistical processing of SAR image extracted data. \n

1st section : definition of functions, reading the input file with image data and defining additional variables,
making control plots of comparison with best-track data

"""

processing_name = 'simus_moving_nest'
file_list_SAR = '/home/datawork-cersat-public/project/shoc/model_stat_analysis/'+processing_name+'/recap_model_data.nc'
outpath = '/home/datawork-cersat-public/project/shoc/model_stat_analysis/'+processing_name+'/'
path_out_proc = '/home/datawork-cersat-public/project/shoc/model_processing_leo/'+processing_name+'/'


data,exclude_IDs,radius_scaled,radial_profiles_scaled,radial_profiles_scaled_radius_wind,radius_vectors_km_scaled,windmaxs_distrib,rmw_distrib,yslps_1,avg_eye_wind\
 = extract_statistical_dataset(file_list_SAR,path_out_proc,type_data='WRF')

deal_outl = 1

lats_eye = np.array(data.VAR_VALUE[data.VAR_NAME == 'LAT'].tolist())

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
#plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/scatter_plots/'+variables_plots[0]+'_'+variables_plots[1]+'.png')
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
    fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/scatter_plots/'+variables_plots[0]+'_'+variables_plots[1]
else:
    fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/scatter_plots/'+variables_plots[0]+'_'+variables_plots[1]+'_color_'+variables_plots[2]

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
    fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/scatter_plots/'+variables_plots[0]+'_'+variables_plots[1]
else:
    fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/scatter_plots/'+variables_plots[0]+'_'+variables_plots[1]+'_color_'+variables_plots[2]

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
vars_absc = ['MAXWIND','RMW','INT_RATE_D6H','INT_RATE_D6H','ABS_INT_RATE','ABS_INT_RATE']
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
        elif var_absc=='INT_RATE_D6H':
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
            if var_absc=='INT_RATE_D6H':
                ax.set_xticks(np.arange(0,len(medians)))
            else:
                ax.set_xticks(np.arange(0,len(medians)))    
            if np.array(names_groups)[np.where(np.array(variables_variances)==np.array(groups_variables_variances))[0][0]]=='variances':
                if ii==0:
                    ax.set_ylabel('Variance of Normalized \nazimuthal signal',fontsize=20)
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
        fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/hist_side_varsabsc_'+variables_plots[0]+'_'+\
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
        
            if var_absc=='INT_RATE_D6H':
                ax.set_xticks(np.arange(0,len(medians_sec)))
            else:
                ax.set_xticks(np.arange(0,len(medians_sec)))
    
            if np.array(names_groups)[np.where(np.array(variables_variances)==np.array(groups_variables_variances))[0][0]]=='variances':
                if ii==0:
                    ax.set_ylabel('Variance of Normalized \nazimuthal signal',fontsize=20)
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
        fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/hist_side_varsabsc_'+variables_plots[0]+'_'+\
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
            if var_absc=='INT_RATE_D6H':
                ax.set_xticks(np.arange(0,len(medians_sec)))
            else:
                ax.set_xticks(np.arange(0,len(medians_sec)))    
            if np.array(names_groups)[np.where(np.array(variables_variances)==np.array(groups_variables_variances))[0][0]]=='variances':
                if ii==0:
                    ax.set_ylabel('Variance of Normalized \nazimuthal signal',fontsize=20)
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
        fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/hist_side_varsabsc_'+variables_plots[0]+'_'+\
        np.array(names_groups)[np.where(np.array(variables_variances)==np.array(groups_variables_variances))[0][0]]+'_distrib_mean_varsec_'+var_secondary+str(1)
        plt.savefig(fl_out+'.png')
        plt.close(fig)
        

variables_wns = ['YSLP','SHP','RMW','MW']
vars_absc = ['MAXWIND','RMW','INT_RATE_D6H','INT_RATE_D6H','ABS_INT_RATE','ABS_INT_RATE']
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
    elif var_absc=='INT_RATE_D6H':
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
        fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/hist_side_wnsabsc_'+variables_plots[0]+'_wavenumber_distrib_'+var_wns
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
        fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/hist_side_wnsabsc_'+variables_plots[0]+'_wavenumber_distrib_'+var_wns+'_varsec_'+var_secondary+str(0)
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
        fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/hist_side_wnsabsc_'+variables_plots[0]+'_wavenumber_distrib_'+var_wns+'_varsec_'+var_secondary+str(1)
        plt.tight_layout()
        plt.savefig(fl_out+'.png')
        plt.close(fig)
        
        
#%%
groups_variables_variances = [['YSLP_WN1','YSLP_WN2','YSLP_WN3','YSLP_WN4','YSLP_WN5'],['SHP_WN1','SHP_WN2','SHP_WN3','SHP_WN4','SHP_WN5'],
                              ['RMW_WN1','RMW_WN2','RMW_WN3','RMW_WN4','RMW_WN5'],['MW_WN1','MW_WN2','MW_WN3','MW_WN4','MW_WN5']]
names_groups = ['Eyewall_gradient','Eye_shape','RMW','Maximum Wind']
vars_absc = ['MAXWIND','RMW','INT_RATE_D6H','ABS_INT_RATE']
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
        elif var_absc=='INT_RATE_D6H':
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
#            fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/pie_'+variables_plots[0]+'_'+str(ii)+'_'+\
#            np.array(names_groups)[np.where(np.array(variables_variances)==np.array(groups_variables_variances))[0][0]]
#            plt.tight_layout()
#            plt.savefig(fl_out+'.png',transparent=True)
#            plt.close(fig)
#            ax.pie(np.concatenate((means[ii],[100-np.sum(means[ii])])),autopct=['%.3f' %(means[ii][iii])+', STD='+'%.3f' %(stds[ii][iii]) for ii in range(0,len(means[ii]))])
#%%

variables_stats = ['IC_ADJUST_POWER','OC_ADJUST_POWER']
vars_absc = ['MAXWIND','RMW','INT_RATE_D6H','ABS_INT_RATE']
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
    elif var_absc=='INT_RATE_D6H':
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
    fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/var_distrib_'+variables_plots[1]+'_vs_'+variables_plots[0]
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
    fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/var_distrib_'+variables_plots[2]+'_vs_'+variables_plots[0]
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
vars_absc = ['MAXWIND','RMW','INT_RATE_D6H','INT_RATE_D6H']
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
    elif var_absc=='INT_RATE_D6H':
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
    fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/var_distrib_'+variables_plots[2]+'_vs_'+variables_plots[0]+'_subcat_'+variables_plots[1]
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
    fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/var_distrib_'+variables_plots[3]+'_vs_'+variables_plots[0]+'_subcat_'+variables_plots[1]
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
plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/comp_rankine_vortex_colrmw.png')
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
plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/rankdiff_col_rmw.png')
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

plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/eye_contraction.png')
plt.close(fig)

#%%

variables_plots = np.array(['MAXWIND','RMW_AZIM_AVG','INT_RATE_D6H','INT_RATE_D6H','INT_RATE_D6H','ABS_LAT'])
variables_secondary = np.array(['RMW_AZIM_AVG','MAXWIND','MAXWIND','RMW_AZIM_AVG','ABS_LAT','MAXWIND'])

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
    elif variables_plots[k] == 'RMW_AZIM_AVG':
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
    elif variables_plots[k] == 'INT_RATE_D6H':
        " Intensification Rate Categories "
        cats = np.array([np.nanmin(varlist[0]),-10.,-5.,-1.,1.,5.,10.])
        labels_cats = np.array(['<-10','-10 to -5','-5 to -1','-1 to 1','1 to 5','5 to 10','>10'])
        cmap = mpl.cm.get_cmap('RdYlBu')
        colors = np.array([cmap((float(ii)/(len(labels_cats)))/(float(len(labels_cats)-1)/len(labels_cats))) for ii in range(0,(len(labels_cats)))])
        cat_name = 'INT_RATE_D6H'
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
    elif variables_secondary[k] == 'RMW_AZIM_AVG':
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

    mean_profiles_cats = np.ma.array([np.nanmean(radial_prof_scaled[inds],axis=0) for inds in inds_cat if len(inds)>0])
    mean_profiles_cats.mask = np.isnan(mean_profiles_cats)
    nb_smp_cats = [len(inds) for inds in inds_cat if len(inds)>0]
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
        ax.plot(radius_scaled,mean_profiles_cats[ii],c=colors[ii],label=labels_cats[ii]+', #'+str(nb_smp_cats[ii]),lw=2,zorder=2)
        ax.plot(radius_scaled,median_profiles_qrt_1[ii],c=colors[ii],lw=1,ls='-.',zorder=2)
        ax.plot(radius_scaled,median_profiles_qrt_2[ii],c=colors[ii],lw=1,ls='-.',zorder=2)        
        ax.fill_between(radius_scaled,median_profiles_qrt_1[ii],median_profiles_qrt_2[ii],color=colors[ii],alpha=0.3,zorder=1)
        if ii==len(inds_cat)-1:
            ax.scatter(radius_scaled[argmin_ic],radial_prof_ic[argmin_ic],marker='|',c='k',edgecolors='k',s=230,zorder=5,label='eye outer \nboundary')
            ax.scatter(radius_scaled[argmax_ic],radial_prof_ic[argmax_ic],marker='|',c='dimgrey',edgecolors='k',s=230,zorder=5,label='eyewall outer \nboundary')
            #ax.plot(radius_scaled[mean_profiles_cats[ii].argmax()],mean_profiles_cats[ii][mean_profiles_cats[ii].argmax()],'o',mfc='darkblue',ms=12,mec='k',mew=1,zorder=5,label='eyewall outer boundary')
            ax.axvspan(radius_scaled[mean_profiles_cats[ii].argmax()],radius_scaled[3*mean_profiles_cats[ii].argmax()],color='grey',alpha=0.3,label='near-cor area',zorder=0)
        else:
            ax.scatter(radius_scaled[argmin_ic],radial_prof_ic[argmin_ic],marker='|',c='k',edgecolors='k',s=230,zorder=5)
            ax.scatter(radius_scaled[argmax_ic],radial_prof_ic[argmax_ic],marker='|',c='dimgrey',edgecolors='k',s=230,zorder=5)
            
        #,mean_profiles_cats[ii][3*mean_profiles_cats[ii].argmax()],'o',mfc='darkblue',ms=12,mec='k',mew=1,zorder=5,label='eyewall outer boundary')
        #ax.plot(radius_scaled,radial_prof_ic,c='k',lw=5,zorder=0,ls='--')
#        if ii==len(inds_cat)-1:
#            ax.plot(radius_scaled[argmin_ic],radial_prof_ic[argmin_ic],'X',mfc='w',ms=12,mec='k',mew=2,zorder=5,label='eye boundary')
#        else:
#            ax.plot(radius_scaled[argmin_ic],radial_prof_ic[argmin_ic],'X',mfc='w',ms=12,mec='k',mew=2,zorder=5)
#        if ii==len(inds_cat)-1:
#            ax.plot(radius_scaled[[np.abs(radius_scaled-1.).argmin(),np.abs(radius_scaled-3.).argmin()]],mean_profiles_cats[ii][[np.abs(radius_scaled-1.).argmin(),np.abs(radius_scaled-3.).argmin()]],'^',mfc='r',ms=12,mec='k',mew=3,zorder=5,label='near-core area')
#        else:
#            ax.plot(radius_scaled[[np.abs(radius_scaled-1.).argmin(),np.abs(radius_scaled-3.).argmin()]],mean_profiles_cats[ii][[np.abs(radius_scaled-1.).argmin(),np.abs(radius_scaled-3.).argmin()]],'^',mfc='r',ms=12,mec='k',mew=3,zorder=5)
    
    legend = ax.legend(fontsize='x-large',loc='lower right',frameon=True,fancybox=True,ncol=3)
    plt.setp(legend.get_title(),fontsize='xx-large',horizontalalignment='left')
    plt.grid(True)
    plt.xlabel('R/RMW',fontsize=22)
    plt.xlim((0,4))
    plt.ylim((0,70))
    plt.ylabel('Azimuthally Averaged Wind Speed (m/s)',fontsize=22)
    ax.tick_params(axis = 'both', which = 'major', labelsize = 22)
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/avg_profile_cat_'+cat_name+'_xlim_'+str(int(ax.get_xlim()[1]))+'.png')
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
            ax.plot(radius_scaled[[argmin_ic,argmax_ic]],radial_prof_ic[[argmin_ic,argmax_ic]],'X',mfc='w',ms=12,mec='k',mew=2,zorder=5,label='eyewall area')
        else:
            ax.plot(radius_scaled[[argmin_ic,argmax_ic]],radial_prof_ic[[argmin_ic,argmax_ic]],'X',mfc='w',ms=12,mec='k',mew=2,zorder=5)
        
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
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/avg_profile_cat_'+cat_name+'_ic.png')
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
#    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/avg_profile_cat_'+cat_name+'_difference.png',dpi=200)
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
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/std_profile_cat_'+cat_name+'_ic.png',dpi=200)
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
    plt.ylabel('Azimuthally Averaged Wind Speed scaled by Max. Wind',fontsize=22)
    ax.tick_params(axis = 'both', which = 'major', labelsize = 22)
    plt.tight_layout()
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/avg_profile_cat_'+cat_name+'_windsc.png',dpi=200)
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
    #plt.ylabel('Azimuthally Averaged Wind Speed scaled by Max. Wind',fontsize=22)
    ax.tick_params(axis = 'both', which = 'major', labelsize = 22)
    plt.tight_layout()
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/avg_profile_cat_'+cat_name+'_windsc_subcats_'+variables_secondary[k]+'.png',dpi=200)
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
    #plt.ylabel('Azimuthally Averaged Wind Speed scaled by Max. Wind',fontsize=22)
    ax.tick_params(axis = 'both', which = 'major', labelsize = 22)
    plt.tight_layout()
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/avg_profile_gradient_cat_'+cat_name+'_windsc_subcats_'+variables_secondary[k]+'.png',dpi=200)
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
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/std_profile_cat_'+cat_name+'_windsc.png',dpi=200)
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
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/std_profile_cat_'+cat_name+'_windsc.png',dpi=200)
    plt.close(fig)

#%%


variables_plots = np.array(['MAXWIND'])
variables_secondary = np.array(['RMW_AZIM_AVG'])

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


    if (variables_secondary[k] == 'RMW') | (variables_secondary[k] == 'RMW_AZIM_AVG'):
        " RMW categories "
        cats_sec = 40.
        labels_cats_sec = np.array(['$\geqslant40km$','$<40km$'])
        cat_name_sec = 'rmw'
        legend_sec = 'RMW categories'
        variables_secondary[k] = 'RMW'

    inds_cat = []
    labs_cat = []
    inds_cat = np.array([np.where(varlist[0] < cats)[0], np.where(varlist[0] >= cats)[0]])
    labs_cat = labels_cats

    inds_sec = []
    names_inds_sec = []
    for i in range(0,len(inds_cat)):
        if ((len(np.where((varlist[1] < cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0])>10) & 
            (len(np.where((varlist[1] > cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0])>10)) :
            names_inds_sec.extend([variables_plots[k]+' '+labs_cat[i]+',\n '+variables_secondary[k]+labels_cats_sec[0],variables_plots[k]+' '+labs_cat[i]+',\n '+variables_secondary[k]+labels_cats_sec[1]])
            inds_sec.extend([np.where((varlist[1] >= cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0],
                         np.where((varlist[1] < cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0]])
        elif (len(np.where((varlist[1] >= cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0])>10):
            names_inds_sec.extend([variables_plots[k]+' '+labs_cat[i]+',\n '+variables_secondary[k]+labels_cats_sec[0]])
            inds_sec.extend([np.where((varlist[1] >= cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0]])
        elif (len(np.where((varlist[1] < cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0])>10) :
            names_inds_sec.extend([variables_plots[k]+' '+labs_cat[i]+',\n '+variables_secondary[k]+labels_cats_sec[1]])
            inds_sec.extend([np.where((varlist[1] < cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0]])

    nb_samples_cats = [len(radial_prof_scaled_radius_wind[inds]) for inds in inds_sec if len(inds)>0]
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

        ax.plot(radius_scaled,mean_profiles_cats[ii],c='k',lw=3,zorder=2)
        ax.plot(radius_scaled,mean_profiles_cats[ii],c=colors[ii],label=labels_cats[ii]+' ,#'+str(nb_samples_cats[ii]),lw=2,zorder=2)
        ax.plot(radius_scaled,median_profiles_qrt_1[ii],c=colors[ii],lw=1,ls='-.',zorder=2)
        ax.plot(radius_scaled,median_profiles_qrt_2[ii],c=colors[ii],lw=1,ls='-.',zorder=2)        
        ax.fill_between(radius_scaled,median_profiles_qrt_1[ii],median_profiles_qrt_2[ii],color=colors[ii],alpha=0.3,zorder=1)
        if ii==len(inds_sec)-1:
            ax.plot(radius_scaled[argmin_ic],radial_prof_ic[argmin_ic],'X',mfc='w',ms=12,mec='k',mew=2,zorder=5,label='eye boundary')
        else:
            ax.plot(radius_scaled[argmin_ic],radial_prof_ic[argmin_ic],'X',mfc='w',ms=12,mec='k',mew=2,zorder=5)

    legend = ax.legend(fontsize='x-large',loc='lower right',frameon=True,fancybox=True)
    plt.setp(legend.get_title(),fontsize='xx-large',horizontalalignment='left')
    plt.grid(True)
    plt.xlabel('R/RMW',fontsize=22)
    plt.xlim((0,2))
    plt.ylabel('Azimuthally Averaged Wind Speed (m/s)',fontsize=22)
    ax.tick_params(axis = 'both', which = 'major', labelsize = 22)
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/avg_profile_3groups_xlim_'+str(int(ax.get_xlim()[1]))+'.png')
    plt.close(fig)
   
    
#%%

variables_plots = np.array(['MAXWIND','RMW_AZIM_AVG','INT_RATE_D12H','VAR_YSLP','VAR_MW','VAR_RMW','VAR_SHP',
                            'VAR_EXP_YSLP_LOW','VAR_EXP_MW_LOW','VAR_EXP_RMW_LOW','VAR_EXP_SHP_LOW','VAR_EXP_YSLP_MID','VAR_EXP_MW_MID','VAR_EXP_RMW_MID','VAR_EXP_SHP_MID',
                            'VAR_EXP_YSLP_HIGH','VAR_EXP_MW_HIGH','VAR_EXP_RMW_HIGH','VAR_EXP_SHP_HIGH','EYEWALL_GRAD','MAXWIND_AZIM_AVG','RMW_AZIM_AVG','NC_GRAD','MATURITY'])

varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in variables_plots]
varnames_plot = [np.array(data.VAR_LONG_NAME[data.VAR_NAME == i])[0] for i in variables_plots]
varlist = np.array(varlist)

IDs_not_mature = np.where(varlist[23]<0.25)[0]


if deal_outl == 1:
    varlist = np.delete(varlist,list(set(np.concatenate((IDs_not_mature,exclude_IDs)))),1)


"""Plots for intensification rate"""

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

inds_sec = inds_cat
names_inds_sec = [variables_plots[0]+ii for ii in labs_cat]


if (variables_plots[2] == 'INT_RATE_D6H') | (variables_plots[2] == 'INT_RATE_D6H_6HA') | (variables_plots[2] == 'INT_RATE_D3H') | (variables_plots[2] == 'INT_RATE_D12H'):
    " Intensification Rate Categories "
    cats_ir = np.array([np.nanmin(varlist[2]),-10.,-3.,3.,10.])
    labels_cats_ir = np.array(['<-10','-10 to -3','-3 to 3','3 to 10','>10'])
    cmap_ir = mpl.cm.get_cmap('RdYlBu_r')
    colors_ir = np.array([cmap_ir((float(ii)/(len(labels_cats_ir)))/(float(len(labels_cats_ir)-1)/len(labels_cats_ir))) for ii in range(0,(len(labels_cats_ir)))])
    cat_name_ir = 'INT_RATE'
    legend_ir = 'Intensification Rate (m/s/day)'
    inds_cat_ir = []
    inds_cat_ir_subcats = []
    labs_cat_ir = []
    for i in range(0,len(cats_ir)):
        if i < len(cats_ir)-1:
            if len(np.where((varlist[2] > cats_ir[i]) & (varlist[2] <= cats_ir[i+1]))[0])>0:
                inds_cat_ir.append(np.where((varlist[2] > cats_ir[i]) & (varlist[2] <= cats_ir[i+1]))[0])
                inds_cat_ir_subcats.append([np.where((varlist[2] > cats_ir[i]) & (varlist[2] <= cats_ir[i+1]) & 
                                                     ([ii in inds_sec[iii] for ii in np.arange(0,len(varlist[2]))]))[0] for iii in range(0,len(inds_sec))])
                labs_cat_ir.append(labels_cats_ir[i])
        else:
            if len(np.where(varlist[2] > cats_ir[i])[0])>0:
                inds_cat_ir.append(np.where(varlist[2] > cats_ir[i])[0])
                inds_cat_ir_subcats.append([np.where((varlist[2] > cats_ir[i]) & ([ii in inds_sec[iii] for ii in np.arange(0,len(varlist[2]))]))[0] for iii in range(0,len(inds_sec))])
                labs_cat_ir.append(labels_cats_ir[i])
elif variables_plots[2] == 'VAR_LIFE_CYCLE':
    " Intensification Rate Categories "
    cats_ir = np.array(np.sort(list(set(varlist[2]))))
    labels_cats_ir = np.array(['Decline','Trough','Intensification','Peak'])
    colors_ir = np.array(['olivedrab','darkcyan','darkorchid','goldenrod'])
    cat_name_ir = 'LIFE_CYCLE_PHASE'
    legend_ir = 'Life Cycle Phase'
    inds_cat_ir = []
    inds_cat_ir_subcats = []
    labs_cat_ir = []
    inds_cat_ir = np.array([np.where(varlist[2]==j)[0] for j in cats_ir])
    inds_cat_ir_subcats = np.array([[np.where((varlist[2]==j) & ([ii in inds_sec[iii] for ii in np.arange(0,len(varlist[2]))]))[0] for iii in range(0,len(inds_sec))] for j in cats_ir])
    labs_cat_ir = labels_cats_ir



vars_normalize = ['VAR_YSLP','VAR_SHP','VAR_RMW','VAR_MW']
# Standardize data
for ii in np.array([np.where(variables_plots==iii)[0][0] for iii in vars_normalize]):
    varlist[ii] = varlist[ii]/np.max(varlist[ii])

nb_samples_cats = [len(inds) for inds in inds_sec if len(inds)>0]
labels_cats = names_inds_sec

nb_smp_4sig_cats_subcats = np.array([[len(inds) for inds in inds_cat_ir_subcats[iii]] for iii in range(0,len(inds_cat_ir_subcats))])
mean_variances_4sig_cats_subcats = np.array([[np.nanmean(varlist[3:7][:,inds],axis=1) for inds in inds_cat_ir_subcats[iii]] for iii in range(0,len(inds_cat_ir_subcats))])
qrt1_variances_4sig_cats_subcats = np.array([[np.nanquantile(varlist[3:7][:,inds],0.25,axis=1) for inds in inds_cat_ir_subcats[iii]] for iii in range(0,len(inds_cat_ir_subcats))])
qrt2_variances_4sig_cats_subcats = np.array([[np.nanquantile(varlist[3:7][:,inds],0.75,axis=1) for inds in inds_cat_ir_subcats[iii]] for iii in range(0,len(inds_cat_ir_subcats))])

nb_smp_4sig_cats = np.array([len(inds) for inds in inds_cat_ir])
mean_variances_4sig_cats = np.array([np.nanmean(varlist[3:7][:,inds],axis=1) for inds in inds_cat_ir])
qrt1_variances_4sig_cats = np.array([np.nanquantile(varlist[3:7][:,inds],0.25,axis=1) for inds in inds_cat_ir])
qrt2_variances_4sig_cats = np.array([np.nanquantile(varlist[3:7][:,inds],0.75,axis=1) for inds in inds_cat_ir if len(inds)>0])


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
    ax.set_xticklabels(['                  '+' '.join(iii.split(' ')[0:-1]) for iii in varnames_plot[3:7]])
    fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/hist_side_variances_'+variables_plots[2]+'_subcat_'+str(i)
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
ax.set_xticklabels(['                  '+' '.join(iii.split(' ')[0:-1]) for iii in varnames_plot[3:7]])
fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/hist_side_variances_'+variables_plots[2]
plt.tight_layout()
plt.savefig(fl_out+'.png')
plt.close(fig)

mean_ir_cats = np.array([np.nanmean(varlist[2][inds],axis=0) for inds in inds_cat_ir if len(inds)>0])
mean_ir_cats_subcats = np.array([[np.nanmean(varlist[2][inds],axis=0) for inds in inds_cat_ir_subcats[i] if len(inds)>0] for i in range(0,len(inds_cat_ir_subcats))])

mean_wns02_4sig_cats_subcats = np.array([[np.nanmean(varlist[7:11][:,inds],axis=1) for inds in inds_cat_ir_subcats[iii] if len(inds)>0] for iii in range(0,len(inds_cat_ir_subcats))])
qrt1_wns02_4sig_cats_subcats = np.array([[np.nanquantile(varlist[7:11][:,inds],0.25,axis=1) for inds in inds_cat_ir_subcats[iii] if len(inds)>0] for iii in range(0,len(inds_cat_ir_subcats))])
qrt2_wns02_4sig_cats_subcats = np.array([[np.nanquantile(varlist[7:11][:,inds],0.75,axis=1) for inds in inds_cat_ir_subcats[iii] if len(inds)>0] for iii in range(0,len(inds_cat_ir_subcats))])

mean_wns02_4sig_cats = np.array([np.nanmean(varlist[7:11][:,inds],axis=1) for inds in inds_cat_ir if len(inds)>0])
qrt1_wns02_4sig_cats = np.array([np.nanquantile(varlist[7:11][:,inds],0.25,axis=1) for inds in inds_cat_ir if len(inds)>0])
qrt2_wns02_4sig_cats = np.array([np.nanquantile(varlist[7:11][:,inds],0.75,axis=1) for inds in inds_cat_ir if len(inds)>0])

mean_wns310_4sig_cats_subcats = np.array([[np.nanmean(varlist[11:15][:,inds],axis=1) for inds in inds_cat_ir_subcats[iii] if len(inds)>0] for iii in range(0,len(inds_cat_ir_subcats))])
qrt1_wns310_4sig_cats_subcats = np.array([[np.nanquantile(varlist[11:15][:,inds],0.25,axis=1) for inds in inds_cat_ir_subcats[iii] if len(inds)>0] for iii in range(0,len(inds_cat_ir_subcats))])
qrt2_wns310_4sig_cats_subcats = np.array([[np.nanquantile(varlist[11:15][:,inds],0.75,axis=1) for inds in inds_cat_ir_subcats[iii] if len(inds)>0] for iii in range(0,len(inds_cat_ir_subcats))])

mean_wns310_4sig_cats = np.array([np.nanmean(varlist[11:15][:,inds],axis=1) for inds in inds_cat_ir if len(inds)>0])
qrt1_wns310_4sig_cats = np.array([np.nanquantile(varlist[11:15][:,inds],0.25,axis=1) for inds in inds_cat_ir if len(inds)>0])
qrt2_wns310_4sig_cats = np.array([np.nanquantile(varlist[11:15][:,inds],0.75,axis=1) for inds in inds_cat_ir if len(inds)>0])

mean_wns10_4sig_cats_subcats = np.array([[np.nanmean(varlist[15:19][:,inds],axis=1) for inds in inds_cat_ir_subcats[iii] if len(inds)>0] for iii in range(0,len(inds_cat_ir_subcats))])
qrt1_wns10_4sig_cats_subcats = np.array([[np.nanquantile(varlist[15:19][:,inds],0.25,axis=1) for inds in inds_cat_ir_subcats[iii] if len(inds)>0] for iii in range(0,len(inds_cat_ir_subcats))])
qrt2_wns10_4sig_cats_subcats = np.array([[np.nanquantile(varlist[15:19][:,inds],0.75,axis=1) for inds in inds_cat_ir_subcats[iii] if len(inds)>0] for iii in range(0,len(inds_cat_ir_subcats))])

mean_wns10_4sig_cats = np.array([np.nanmean(varlist[15:19][:,inds],axis=1) for inds in inds_cat_ir if len(inds)>0])
qrt1_wns10_4sig_cats = np.array([np.nanquantile(varlist[15:19][:,inds],0.25,axis=1) for inds in inds_cat_ir if len(inds)>0])
qrt2_wns10_4sig_cats = np.array([np.nanquantile(varlist[15:19][:,inds],0.75,axis=1) for inds in inds_cat_ir if len(inds)>0])

mean_wns02_4sig_cats_subcats[nb_smp_4sig_cats_subcats<5]*=np.nan
qrt1_wns02_4sig_cats_subcats[nb_smp_4sig_cats_subcats<5]*=np.nan
qrt2_wns02_4sig_cats_subcats[nb_smp_4sig_cats_subcats<5]*=np.nan

mean_wns310_4sig_cats_subcats[nb_smp_4sig_cats_subcats<5]*=np.nan
qrt1_wns310_4sig_cats_subcats[nb_smp_4sig_cats_subcats<5]*=np.nan
qrt2_wns310_4sig_cats_subcats[nb_smp_4sig_cats_subcats<5]*=np.nan

mean_wns10_4sig_cats_subcats[nb_smp_4sig_cats_subcats<5]*=np.nan
qrt1_wns10_4sig_cats_subcats[nb_smp_4sig_cats_subcats<5]*=np.nan
qrt2_wns10_4sig_cats_subcats[nb_smp_4sig_cats_subcats<5]*=np.nan

mean_wns_cats = [mean_wns02_4sig_cats[:,0:2],mean_wns310_4sig_cats[:,0:2],mean_wns10_4sig_cats[:,0:2]]
qrt1_wns_cats = [qrt1_wns02_4sig_cats[:,0:2],qrt1_wns310_4sig_cats[:,0:2],qrt1_wns10_4sig_cats[:,0:2]]
qrt2_wns_cats = [qrt2_wns02_4sig_cats[:,0:2],qrt2_wns310_4sig_cats[:,0:2],qrt2_wns10_4sig_cats[:,0:2]]
mean_wns_cats_subcats = [mean_wns02_4sig_cats_subcats[:,:,0:2],mean_wns310_4sig_cats_subcats[:,:,0:2],mean_wns10_4sig_cats_subcats[:,:,0:2]]
labels=['0-2','3-5','6-10']
for jj in range(0,len(mean_wns_cats)):
    mean_wns_jj = mean_wns_cats[jj]
    qrt1_wns_jj = qrt1_wns_cats[jj]
    qrt2_wns_jj = qrt2_wns_cats[jj]
    fig,ax = plt.subplots(figsize=(10,6))
    widths = 1./(len(mean_wns_jj)+2)
    for ii in range(0,len(mean_wns_jj)):
        ax.bar(np.arange(0,len(mean_wns_jj[0]))+float(ii)/(len(mean_wns_jj)+1)+1./(2*(len(mean_wns_jj)+1)),
               mean_wns_jj[ii,:],widths,yerr=np.c_[qrt1_wns_jj[ii,:],qrt2_wns_jj[ii,:]].transpose(),
               color=colors_ir[ii],label=labels_cats_ir[ii]+', #'+str(nb_smp_4sig_cats[ii]))
    
    legend = ax.legend(fontsize='large',loc='upper right',ncol=3,title=legend_ir,frameon=True,fancybox=True)
    plt.setp(legend.get_title(),fontsize='large',horizontalalignment='left')
    ax.set_ylabel('Percentage of variance explained by WNs '+labels[jj],fontsize=15)
    ax.tick_params(axis = 'both', which = 'major', labelsize = 15)
    ax.set_xticks(np.arange(0,len(mean_wns_jj[0])+1))
    ax.set_xticklabels(['                  '+' '.join(iii.split(' ')[0:-1]) for iii in varnames_plot[3:5]])
    fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/hist_side_wns'+labels[jj]+'_'+variables_plots[2]
    plt.tight_layout()
    plt.savefig(fl_out+'.png')
    plt.close(fig)

fig,ax = plt.subplots(figsize=(10,10))
colors=['darkblue','darkgreen','darkred']
gs = mpl.gridspec.GridSpec(nrows=2, ncols=len(mean_wns02_4sig_cats[0])/2)
plt.axis('off')
for i in range(0,len(mean_wns02_4sig_cats[0])):

    ax = fig.add_subplot(gs[i])
    ax.set_title(' '.join(varnames_plot[7:11][i].split(' ')[6::]),fontsize=18)
    ax.plot(mean_ir_cats,mean_wns02_4sig_cats[:,i],'-^',color=colors[0],label=' '.join(varnames_plot[7:11][i].split(' ')[3:5]))
    ax.plot(mean_ir_cats,qrt1_wns02_4sig_cats[:,i],':',color=colors[0],alpha=0.7)
    ax.plot(mean_ir_cats,qrt2_wns02_4sig_cats[:,i],':',color=colors[0],alpha=0.7)
    ax.fill_between(mean_ir_cats,qrt1_wns02_4sig_cats[:,i],qrt2_wns02_4sig_cats[:,i],color=colors[0],alpha=0.3)

    ax.plot(mean_ir_cats,mean_wns310_4sig_cats[:,i],'-^',color=colors[1],label=' '.join(varnames_plot[11:15][i].split(' ')[3:5]))
    ax.plot(mean_ir_cats,qrt1_wns310_4sig_cats[:,i],':',color=colors[1],alpha=0.7)
    ax.plot(mean_ir_cats,qrt2_wns310_4sig_cats[:,i],':',color=colors[1],alpha=0.7)
    ax.fill_between(mean_ir_cats,qrt1_wns310_4sig_cats[:,i],qrt2_wns310_4sig_cats[:,i],color=colors[1],alpha=0.3)

    ax.plot(mean_ir_cats,mean_wns10_4sig_cats[:,i],'-^',color=colors[2],label=' '.join(varnames_plot[15:19][i].split(' ')[3:5]))
    ax.plot(mean_ir_cats,qrt1_wns10_4sig_cats[:,i],':',color=colors[2],alpha=0.7)
    ax.plot(mean_ir_cats,qrt2_wns10_4sig_cats[:,i],':',color=colors[2],alpha=0.7)
    ax.fill_between(mean_ir_cats,qrt1_wns10_4sig_cats[:,i],qrt2_wns10_4sig_cats[:,i],color=colors[2],alpha=0.3)
    
    if (i==0) | (i==2):
        ax.set_ylabel('Normalized percentage of \nexplained variance (%)',fontsize=15)

    ax.tick_params(axis = 'both', which = 'major', labelsize = 12)

    plt.grid(True)
    legend = ax.legend(fontsize='large',loc='upper left',frameon=True,fancybox=True)
    ax.set_xlabel(varnames_plot[2],fontsize=15)

plt.tight_layout()

plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/distrib_wns_v_'+variables_plots[2]+'.png')
plt.close(fig)

for i in range(0,len(inds_sec)):

    fig,ax = plt.subplots(figsize=(10,6))
    widths = 1./(len(mean_wns02_4sig_cats_subcats)+2)
    for ii in range(0,len(mean_wns02_4sig_cats_subcats)):
        if nb_smp_4sig_cats_subcats[ii,i]>3:
            ax.bar(np.arange(0,len(mean_wns02_4sig_cats_subcats[0,i]))+float(ii)/(len(mean_wns02_4sig_cats_subcats)+1)+1./(2*(len(mean_wns02_4sig_cats_subcats)+1)),
                   mean_wns02_4sig_cats_subcats[ii,i,:],widths,yerr=np.c_[qrt1_wns02_4sig_cats_subcats[ii,i,:],qrt2_wns02_4sig_cats_subcats[ii,i,:]].transpose(),
                   color=colors_ir[ii],label=labels_cats_ir[ii]+', #'+str(nb_smp_4sig_cats_subcats[ii,i]))

    legend = ax.legend(fontsize='large',loc='upper right',ncol=3,title=legend_ir,frameon=True,fancybox=True)
    plt.setp(legend.get_title(),fontsize='large',horizontalalignment='left')
    ax.set_ylabel(' '.join(varnames_plot[7:11][i].split(' ')[0:5]),fontsize=15)
    ax.set_title(names_inds_sec[i],fontsize=20)
    ax.tick_params(axis = 'both', which = 'major', labelsize = 15)
    ax.set_xticks(np.arange(0,len(mean_wns02_4sig_cats[0])+1))
    ax.set_xticklabels(['                  '+' '.join(iii.split(' ')[0:-1]) for iii in varnames_plot[3:7]])
    fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/hist_side_wns_'+'_'.join(variables_plots[7].split('_')[3::])+'_'+variables_plots[2]+'_subcat_'+str(i)
    plt.tight_layout()
    plt.savefig(fl_out+'.png')
    plt.close(fig)


for i in range(0,len(inds_sec)):

    fig,ax = plt.subplots(figsize=(10,6))
    widths = 1./(len(mean_wns310_4sig_cats_subcats)+2)
    for ii in range(0,len(mean_wns310_4sig_cats_subcats)):
        if nb_smp_4sig_cats_subcats[ii,i]>3:
            ax.bar(np.arange(0,len(mean_wns310_4sig_cats_subcats[0,i]))+float(ii)/(len(mean_wns310_4sig_cats_subcats)+1)+1./(2*(len(mean_wns310_4sig_cats_subcats)+1)),
                   mean_wns310_4sig_cats_subcats[ii,i,:],widths,yerr=np.c_[qrt1_wns310_4sig_cats_subcats[ii,i,:],qrt2_wns310_4sig_cats_subcats[ii,i,:]].transpose(),
                   color=colors_ir[ii],label=labels_cats_ir[ii]+', #'+str(nb_smp_4sig_cats_subcats[ii,i]))

    legend = ax.legend(fontsize='large',loc='upper right',ncol=3,title=legend_ir,frameon=True,fancybox=True)
    plt.setp(legend.get_title(),fontsize='large',horizontalalignment='left')
    ax.set_ylabel(' '.join(varnames_plot[11:15][i].split(' ')[0:5]),fontsize=15)
    ax.set_title(names_inds_sec[i],fontsize=20)
    ax.tick_params(axis = 'both', which = 'major', labelsize = 15)
    ax.set_xticks(np.arange(0,len(mean_wns310_4sig_cats[0])+1))
    ax.set_xticklabels(['                  '+' '.join(iii.split(' ')[0:-1]) for iii in varnames_plot[3:7]])
    fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/hist_side_wns_'+'_'.join(variables_plots[11].split('_')[3::])+'_'+variables_plots[2]+'_subcat_'+str(i)
    plt.tight_layout()
    plt.savefig(fl_out+'.png')
    plt.close(fig)
    

for i in range(0,len(inds_sec)):

    fig,ax = plt.subplots(figsize=(10,6))
    widths = 1./(len(mean_wns10_4sig_cats_subcats)+2)
    for ii in range(0,len(mean_wns10_4sig_cats_subcats)):
        if nb_smp_4sig_cats_subcats[ii,i]>3:
            ax.bar(np.arange(0,len(mean_wns10_4sig_cats_subcats[0,i]))+float(ii)/(len(mean_wns10_4sig_cats_subcats)+1)+1./(2*(len(mean_wns10_4sig_cats_subcats)+1)),
                   mean_wns10_4sig_cats_subcats[ii,i,:],widths,yerr=np.c_[qrt1_wns10_4sig_cats_subcats[ii,i,:],qrt2_wns10_4sig_cats_subcats[ii,i,:]].transpose(),
                   color=colors_ir[ii],label=labels_cats_ir[ii]+', #'+str(nb_smp_4sig_cats_subcats[ii,i]))

    legend = ax.legend(fontsize='large',loc='upper right',ncol=3,title=legend_ir,frameon=True,fancybox=True)
    plt.setp(legend.get_title(),fontsize='large',horizontalalignment='left')
    ax.set_ylabel(' '.join(varnames_plot[15:19][i].split(' ')[0:5]),fontsize=15)
    ax.set_title(names_inds_sec[i],fontsize=20)
    ax.tick_params(axis = 'both', which = 'major', labelsize = 15)
    ax.set_xticks(np.arange(0,len(mean_wns10_4sig_cats[0])+1))
    ax.set_xticklabels(['                  '+' '.join(iii.split(' ')[0:-1]) for iii in varnames_plot[3:7]])
    fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/hist_side_wns_'+'_'.join(variables_plots[15].split('_')[3::])+'_subcat_'+str(i)
    plt.tight_layout()
    plt.savefig(fl_out+'.png')
    plt.close(fig)

fig,ax = plt.subplots(figsize=(10,6))
widths = 1./(len(mean_wns02_4sig_cats)+2)
for ii in range(0,len(mean_wns02_4sig_cats)):
    if nb_smp_4sig_cats[ii]>3:
        ax.bar(np.arange(0,len(mean_wns02_4sig_cats[0]))+float(ii)/(len(mean_wns02_4sig_cats)+1)+1./(2*(len(mean_wns02_4sig_cats)+1)),
               mean_wns02_4sig_cats[ii,:],widths,yerr=np.c_[qrt1_wns02_4sig_cats[ii,:],qrt2_wns02_4sig_cats[ii,:]].transpose(),
               color=colors_ir[ii],label=labels_cats_ir[ii]+', #'+str(nb_smp_4sig_cats[ii]))

legend = ax.legend(fontsize='large',loc='upper right',ncol=3,title=legend_ir,frameon=True,fancybox=True)
plt.setp(legend.get_title(),fontsize='large',horizontalalignment='left')
ax.set_ylabel(' '.join(varnames_plot[7:11][i].split(' ')[0:5]),fontsize=15)
ax.tick_params(axis = 'both', which = 'major', labelsize = 15)
ax.set_xticks(np.arange(0,len(mean_wns02_4sig_cats[0])+1))
ax.set_xticklabels(['                  '+' '.join(iii.split(' ')[0:-1]) for iii in varnames_plot[3:7]])
fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/hist_side_wns_'+'_'.join(variables_plots[7].split('_')[3::])+'_'+variables_plots[2]
plt.tight_layout()
plt.savefig(fl_out+'.png')
plt.close(fig)

fig,ax = plt.subplots(figsize=(10,6))
widths = 1./(len(mean_wns310_4sig_cats)+2)
for ii in range(0,len(mean_wns310_4sig_cats)):
    if nb_smp_4sig_cats[ii]>3:
        ax.bar(np.arange(0,len(mean_wns310_4sig_cats[0]))+float(ii)/(len(mean_wns310_4sig_cats)+1)+1./(2*(len(mean_wns310_4sig_cats)+1)),
               mean_wns310_4sig_cats[ii,:],widths,yerr=np.c_[qrt1_wns310_4sig_cats[ii,:],qrt2_wns310_4sig_cats[ii,:]].transpose(),
               color=colors_ir[ii],label=labels_cats_ir[ii]+', #'+str(nb_smp_4sig_cats[ii]))

legend = ax.legend(fontsize='large',loc='upper right',ncol=3,title=legend_ir,frameon=True,fancybox=True)
plt.setp(legend.get_title(),fontsize='large',horizontalalignment='left')
ax.set_ylabel(' '.join(varnames_plot[11:15][i].split(' ')[0:5]),fontsize=15)
ax.tick_params(axis = 'both', which = 'major', labelsize = 15)
ax.set_xticks(np.arange(0,len(mean_wns310_4sig_cats[0])+1))
ax.set_xticklabels(['                  '+' '.join(iii.split(' ')[0:-1]) for iii in varnames_plot[3:7]])
fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/hist_side_wns_'+'_'.join(variables_plots[11].split('_')[3::])+'_'+variables_plots[2]
plt.tight_layout()
plt.savefig(fl_out+'.png')
plt.close(fig) 

fig,ax = plt.subplots(figsize=(10,6))
widths = 1./(len(mean_wns10_4sig_cats)+2)
for ii in range(0,len(mean_wns10_4sig_cats)):
    if nb_smp_4sig_cats[ii]>3:
        ax.bar(np.arange(0,len(mean_wns10_4sig_cats[0]))+float(ii)/(len(mean_wns10_4sig_cats)+1)+1./(2*(len(mean_wns10_4sig_cats)+1)),
               mean_wns10_4sig_cats[ii,:],widths,yerr=np.c_[qrt1_wns10_4sig_cats[ii,:],qrt2_wns10_4sig_cats[ii,:]].transpose(),
               color=colors_ir[ii],label=labels_cats_ir[ii]+', #'+str(nb_smp_4sig_cats[ii]))

legend = ax.legend(fontsize='large',loc='upper right',ncol=3,title=legend_ir,frameon=True,fancybox=True)
plt.setp(legend.get_title(),fontsize='large',horizontalalignment='left')
ax.set_ylabel(' '.join(varnames_plot[15:19][i].split(' ')[0:5]),fontsize=15)
ax.tick_params(axis = 'both', which = 'major', labelsize = 15)
ax.set_xticks(np.arange(0,len(mean_wns10_4sig_cats[0])+1))
ax.set_xticklabels(['                  '+' '.join(iii.split(' ')[0:-1]) for iii in varnames_plot[3:7]])
fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/hist_side_wns_'+'_'.join(variables_plots[15].split('_')[3::])+'_'+variables_plots[2]
plt.tight_layout()
plt.savefig(fl_out+'.png')
plt.close(fig)


for ii in range(0,len(mean_wns02_4sig_cats_subcats[0])):
    fig,ax = plt.subplots(figsize=(10,10))
    colors=['darkblue','darkgreen','darkred']
    gs = mpl.gridspec.GridSpec(nrows=2, ncols=len(mean_wns02_4sig_cats_subcats[0,0])/2)
    plt.axis('off')
    for i in range(0,len(mean_wns02_4sig_cats_subcats[0,0])):
    
        ax = fig.add_subplot(gs[i])
        ax.set_title(' '.join(varnames_plot[7:11][i].split(' ')[6::]),fontsize=18)
        ax.plot(mean_ir_cats_subcats[:,ii],mean_wns02_4sig_cats_subcats[:,ii,i],'-^',color=colors[0],label=' '.join(varnames_plot[7:11][ii].split(' ')[3:5]))
        ax.plot(mean_ir_cats_subcats[:,ii],qrt1_wns02_4sig_cats_subcats[:,ii,i],':',color=colors[0],alpha=0.7)
        ax.plot(mean_ir_cats_subcats[:,ii],qrt2_wns02_4sig_cats_subcats[:,ii,i],':',color=colors[0],alpha=0.7)
        ax.fill_between(mean_ir_cats_subcats[:,ii],qrt1_wns02_4sig_cats_subcats[:,ii,i],qrt2_wns02_4sig_cats_subcats[:,ii,i],color=colors[0],alpha=0.3)
    
        ax.plot(mean_ir_cats_subcats[:,ii],mean_wns310_4sig_cats_subcats[:,ii,i],'-^',color=colors[1],label=' '.join(varnames_plot[11:15][ii].split(' ')[3:5]))
        ax.plot(mean_ir_cats_subcats[:,ii],qrt1_wns310_4sig_cats_subcats[:,ii,i],':',color=colors[1],alpha=0.7)
        ax.plot(mean_ir_cats_subcats[:,ii],qrt2_wns310_4sig_cats_subcats[:,ii,i],':',color=colors[1],alpha=0.7)
        ax.fill_between(mean_ir_cats_subcats[:,ii],qrt1_wns310_4sig_cats_subcats[:,ii,i],qrt2_wns310_4sig_cats_subcats[:,ii,i],color=colors[1],alpha=0.3)
    
        ax.plot(mean_ir_cats_subcats[:,ii],mean_wns10_4sig_cats_subcats[:,ii,i],'-^',color=colors[2],label=' '.join(varnames_plot[15:19][ii].split(' ')[3:5]))
        ax.plot(mean_ir_cats_subcats[:,ii],qrt1_wns10_4sig_cats_subcats[:,ii,i],':',color=colors[2],alpha=0.7)
        ax.plot(mean_ir_cats_subcats[:,ii],qrt2_wns10_4sig_cats_subcats[:,ii,i],':',color=colors[2],alpha=0.7)
        ax.fill_between(mean_ir_cats_subcats[:,ii],qrt1_wns10_4sig_cats_subcats[:,ii,i],qrt2_wns10_4sig_cats_subcats[:,ii,i],color=colors[2],alpha=0.3)
        
        if (i==0) | (i==2):
            ax.set_ylabel('Normalized percentage of \nexplained variance (%)',fontsize=15)
    
        ax.tick_params(axis = 'both', which = 'major', labelsize = 12)

        plt.grid(True)
        legend = ax.legend(fontsize='large',loc='upper left',frameon=True,fancybox=True)
        ax.set_xlabel(varnames_plot[2],fontsize=15)
    
    plt.tight_layout()
    
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/distrib_wns_v_'+variables_plots[2]+'_subcat_'+str(ii)+'.png')
    plt.close(fig)

    fig,ax = plt.subplots(figsize=(10,10))
    colors=['darkblue','darkgreen','darkred','goldenrod']

    ax.set_title(' '.join(varnames_plot[7:11][0].split(' ')[3:5]),fontsize=18)
    for i in range(0,len(mean_wns02_4sig_cats_subcats[0,0])):
        ax.plot(mean_ir_cats_subcats[:,ii],mean_wns02_4sig_cats_subcats[:,ii,i],'-^',color=colors[i],label=' '.join(varnames_plot[7:11][i].split(' ')[6::]))
        ax.plot(mean_ir_cats_subcats[:,ii],qrt1_wns02_4sig_cats_subcats[:,ii,i],':',color=colors[i],alpha=0.7)
        ax.plot(mean_ir_cats_subcats[:,ii],qrt2_wns02_4sig_cats_subcats[:,ii,i],':',color=colors[i],alpha=0.7)
        ax.fill_between(mean_ir_cats_subcats[:,ii],qrt1_wns02_4sig_cats_subcats[:,ii,i],qrt2_wns02_4sig_cats_subcats[:,ii,i],color=colors[i],alpha=0.3)

    ax.set_ylabel('Percentage of \nexplained variance (%)',fontsize=15)
    
    ax.tick_params(axis = 'both', which = 'major', labelsize = 15)
    plt.grid(True)
    legend = ax.legend(fontsize='xx-large',loc='upper left',frameon=True,fancybox=True)
    ax.set_xlabel(varnames_plot[2],fontsize=15)
    plt.tight_layout()
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/distrib_WN_'+variables_plots[7].split('_')[-1]+'_v_'+variables_plots[2]+'_subcat_'+str(ii)+'.png')
    plt.close(fig)    


    fig,ax = plt.subplots(figsize=(10,10))
    colors=['darkblue','darkgreen','darkred','goldenrod']

    ax.set_title(' '.join(varnames_plot[11:15][0].split(' ')[3:5]),fontsize=18)
    for i in range(0,len(mean_wns310_4sig_cats_subcats[0,0])):
        ax.plot(mean_ir_cats_subcats[:,ii],mean_wns310_4sig_cats_subcats[:,ii,i],'-^',color=colors[i],label=' '.join(varnames_plot[11:15][i].split(' ')[6::]))
        ax.plot(mean_ir_cats_subcats[:,ii],qrt1_wns310_4sig_cats_subcats[:,ii,i],':',color=colors[i],alpha=0.7)
        ax.plot(mean_ir_cats_subcats[:,ii],qrt2_wns310_4sig_cats_subcats[:,ii,i],':',color=colors[i],alpha=0.7)
        ax.fill_between(mean_ir_cats_subcats[:,ii],qrt1_wns310_4sig_cats_subcats[:,ii,i],qrt2_wns310_4sig_cats_subcats[:,ii,i],color=colors[i],alpha=0.3)

    ax.set_ylabel('Percentage of \nexplained variance (%)',fontsize=15)
    
    ax.tick_params(axis = 'both', which = 'major', labelsize = 15)
    plt.grid(True)
    legend = ax.legend(fontsize='xx-large',loc='upper left',frameon=True,fancybox=True)
    ax.set_xlabel(varnames_plot[2],fontsize=15)
    plt.tight_layout()
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/distrib_WN_'+variables_plots[11].split('_')[-1]+'_v_'+variables_plots[2]+'_subcat_'+str(ii)+'.png')
    plt.close(fig)    

    fig,ax = plt.subplots(figsize=(10,10))
    colors=['darkblue','darkgreen','darkred','goldenrod']

    ax.set_title(' '.join(varnames_plot[15:19][0].split(' ')[3:5]),fontsize=18)
    for i in range(0,len(mean_wns310_4sig_cats_subcats[0,0])):
        ax.plot(mean_ir_cats_subcats[:,ii],mean_wns10_4sig_cats_subcats[:,ii,i],'-^',color=colors[i],label=' '.join(varnames_plot[15:19][i].split(' ')[6::]))
        ax.plot(mean_ir_cats_subcats[:,ii],qrt1_wns10_4sig_cats_subcats[:,ii,i],':',color=colors[i],alpha=0.7)
        ax.plot(mean_ir_cats_subcats[:,ii],qrt2_wns10_4sig_cats_subcats[:,ii,i],':',color=colors[i],alpha=0.7)
        ax.fill_between(mean_ir_cats_subcats[:,ii],qrt1_wns10_4sig_cats_subcats[:,ii,i],qrt2_wns10_4sig_cats_subcats[:,ii,i],color=colors[i],alpha=0.3)

    ax.set_ylabel('Percentage of \nexplained variance (%)',fontsize=15)
    
    ax.tick_params(axis = 'both', which = 'major', labelsize = 15)
    plt.grid(True)
    legend = ax.legend(fontsize='xx-large',loc='upper left',frameon=True,fancybox=True)
    ax.set_xlabel(varnames_plot[2],fontsize=15)
    plt.tight_layout()
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/distrib_WN_'+variables_plots[15].split('_')[-1]+'_v_'+variables_plots[2]+'_subcat_'+str(ii)+'.png')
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
    
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/distrib_comprk_v_'+variables_plots[2]+'_subcat_'+str(i)+'.png')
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

plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/distrib_comprk_v_'+variables_plots[2]+'.png')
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
    
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/distrib_'+variables_plots[22]+'_v_'+variables_plots[2]+'_subcat_'+str(i)+'.png')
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

plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/distrib_'+variables_plots[22]+'_v_'+variables_plots[2]+'.png')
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

plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/distrib_comprk_v_'+variables_plots[2]+'_scatter.png')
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

plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/distrib_'+variables_plots[22]+'_v_'+variables_plots[2]+'_scatter.png')
plt.close(fig)


#%%


variables_plots = np.array(['MAXWIND','RMW_AZIM_AVG','EYEWALL_GRAD','MAXWIND_AZIM_AVG','RMW_AZIM_AVG','NC_GRAD','VAR_YSLP','VAR_MW','VAR_SHP','VAR_RMW',
                            'VAR_EXP_YSLP_LOW','VAR_EXP_MW_LOW','VAR_EXP_SHP_LOW','VAR_EXP_RMW_LOW','VAR_EXP_YSLP_MID','VAR_EXP_MW_MID','VAR_EXP_SHP_MID','VAR_EXP_RMW_MID',
                            'VAR_EXP_YSLP_HIGH','VAR_EXP_MW_HIGH','VAR_EXP_SHP_HIGH','VAR_EXP_RMW_HIGH'])


varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in variables_plots]
varnames_plot = [np.array(data.VAR_LONG_NAME[data.VAR_NAME == i])[0] for i in variables_plots]
varlist = np.array(varlist)


vars_normalize = ['VAR_YSLP','VAR_SHP','VAR_RMW','VAR_MW']
# Standardize data
for ii in np.array([np.where(variables_plots==iii)[0][0] for iii in vars_normalize]):
    print varnames_plot[ii]+', '+str(np.mean(varlist[ii]))
    varlist[ii] = varlist[ii]/np.max(varlist[ii])


" Plots for average values of Inner-core radial gradient "

if deal_outl == 1:
    varlist = np.delete(varlist,exclude_IDs,1)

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
plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/distrib_'+variables_plots[2]+'_v_'+variables_plots[0]+'_2groups.png')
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
plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/distrib_'+variables_plots[5]+'_v_'+variables_plots[0]+'_2groups.png')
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
plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/distrib_'+variables_plots[2]+'_v_'+variables_plots[0]+'.png')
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

plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/distrib_'+variables_plots[5]+'_v_'+variables_plots[0]+'.png')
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
colors = ['orangered','purple']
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

plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/distrib_variances_v_'+variables_plots[0]+'.png')
plt.close(fig)


fig,ax = plt.subplots(figsize=(15,15))
colors=['darkcyan','goldenrod']
colors = ['orangered','purple']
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
        ax.set_ylabel('Normalized variance of azimuthal signal',fontsize=15)
    ax.set_ylim((np.min(varlist[6:10]),1.))
    ax.set_yscale('log')
    plt.grid(True)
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

plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/distrib_logvar_v_'+variables_plots[0]+'.png')
plt.close(fig)

mean_wns02_4sig_cats = np.array([np.nanmean(varlist[10:14][:,inds],axis=1) for inds in inds_cat if len(inds)>0])
qrt1_wns02_4sig_cats = np.array([np.nanquantile(varlist[10:14][:,inds],0.25,axis=1) for inds in inds_cat if len(inds)>0])
qrt2_wns02_4sig_cats = np.array([np.nanquantile(varlist[10:14][:,inds],0.75,axis=1) for inds in inds_cat if len(inds)>0])

mean_wns02_4sig_cats_subcats = np.array([[np.nanmean(varlist[10:14][:,inds],axis=1) for inds in inds_sec[:,i]] for i in range(0,len(inds_sec[0]))])
qrt1_wns02_4sig_cats_subcats = np.array([[np.nanquantile(varlist[10:14][:,inds],0.25,axis=1) for inds in inds_sec[:,i]] for i in range(0,len(inds_sec[0]))])
qrt2_wns02_4sig_cats_subcats = np.array([[np.nanquantile(varlist[10:14][:,inds],0.75,axis=1) for inds in inds_sec[:,i]] for i in range(0,len(inds_sec[0]))])

mean_wns10_4sig_cats = np.array([np.nanmean(varlist[18:22][:,inds],axis=1) for inds in inds_cat if len(inds)>0])
qrt1_wns10_4sig_cats = np.array([np.nanquantile(varlist[18:22][:,inds],0.25,axis=1) for inds in inds_cat if len(inds)>0])
qrt2_wns10_4sig_cats = np.array([np.nanquantile(varlist[18:22][:,inds],0.75,axis=1) for inds in inds_cat if len(inds)>0])

mean_wns10_4sig_cats_subcats = np.array([[np.nanmean(varlist[18:22][:,inds],axis=1) for inds in inds_sec[:,i]] for i in range(0,len(inds_sec[0]))])
qrt1_wns10_4sig_cats_subcats = np.array([[np.nanquantile(varlist[18:22][:,inds],0.25,axis=1) for inds in inds_sec[:,i]] for i in range(0,len(inds_sec[0]))])
qrt2_wns10_4sig_cats_subcats = np.array([[np.nanquantile(varlist[18:22][:,inds],0.75,axis=1) for inds in inds_sec[:,i]] for i in range(0,len(inds_sec[0]))])

mean_wns310_4sig_cats = np.array([np.nanmean(varlist[14:18][:,inds],axis=1) for inds in inds_cat if len(inds)>0])
qrt1_wns310_4sig_cats = np.array([np.nanquantile(varlist[14:18][:,inds],0.25,axis=1) for inds in inds_cat if len(inds)>0])
qrt2_wns310_4sig_cats = np.array([np.nanquantile(varlist[14:18][:,inds],0.75,axis=1) for inds in inds_cat if len(inds)>0])

mean_wns310_4sig_cats_subcats = np.array([[np.nanmean(varlist[14:18][:,inds],axis=1) for inds in inds_sec[:,i]] for i in range(0,len(inds_sec[0]))])
qrt1_wns310_4sig_cats_subcats = np.array([[np.nanquantile(varlist[14:18][:,inds],0.25,axis=1) for inds in inds_sec[:,i]] for i in range(0,len(inds_sec[0]))])
qrt2_wns310_4sig_cats_subcats = np.array([[np.nanquantile(varlist[14:18][:,inds],0.75,axis=1) for inds in inds_sec[:,i]] for i in range(0,len(inds_sec[0]))])

#mean_maxwnds_cats = [np.nanmean(varlist[0][inds],axis=0) for inds in inds_cat if len(inds)>0]
#mean_rmws_cats = [np.nanmean(varlist[4][inds],axis=0) for inds in inds_cat if len(inds)>0]

#mean_maxwnds_cats = [np.nanmean(varlist[0][inds],axis=0) for inds in inds_cat if len(inds)>0]
#mean_rmws_cats = [np.nanmean(varlist[4][inds],axis=0) for inds in inds_cat if len(inds)>0]

#mean_maxwnds_cats = [np.nanmean(varlist[0][inds],axis=0) for inds in inds_cat if len(inds)>0]
#mean_rmws_cats = [np.nanmean(varlist[4][inds],axis=0) for inds in inds_cat if len(inds)>0]
mean_wns_4sig_cats = [mean_wns02_4sig_cats,mean_wns310_4sig_cats,mean_wns10_4sig_cats]
qrt1_wns_4sig_cats = [qrt1_wns02_4sig_cats,qrt1_wns310_4sig_cats,qrt1_wns10_4sig_cats]
qrt2_wns_4sig_cats = [qrt2_wns02_4sig_cats,qrt2_wns310_4sig_cats,qrt2_wns10_4sig_cats]
mean_wns_4sig_cats_subcats = [mean_wns02_4sig_cats_subcats,mean_wns310_4sig_cats_subcats,mean_wns10_4sig_cats_subcats]
qrt1_wns_4sig_cats_subcats = [qrt1_wns02_4sig_cats_subcats,qrt1_wns310_4sig_cats_subcats,qrt1_wns10_4sig_cats_subcats]
qrt2_wns_4sig_cats_subcats = [qrt2_wns02_4sig_cats_subcats,qrt2_wns310_4sig_cats_subcats,qrt2_wns10_4sig_cats_subcats]

names = ['02','310','10']

for ii in range(0,len(mean_wns_4sig_cats)):
    fig,ax = plt.subplots(figsize=(5,7))
    colors=['darkblue','darkgreen','firebrick','darkgoldenrod']
    for i in range(0,len(mean_wns_4sig_cats[ii][0])-2):
        plt.plot(mean_maxwnds_cats,mean_wns_4sig_cats[ii][:,i],'-^',color=colors[i],label=' '.join(varnames_plot[10:14][i].split(' ')[6::]))
        plt.plot(mean_maxwnds_cats,qrt1_wns_4sig_cats[ii][:,i],':',color=colors[i],alpha=0.7)
        plt.plot(mean_maxwnds_cats,qrt2_wns_4sig_cats[ii][:,i],':',color=colors[i],alpha=0.7)
        plt.fill_between(mean_maxwnds_cats,qrt1_wns_4sig_cats[ii][:,i],qrt2_wns_4sig_cats[ii][:,i],color=colors[i],alpha=0.3)
    plt.xlabel(varnames_plot[0],fontsize=15)
    plt.ylabel('Average Normalized Signal Variance',fontsize=15)
    #plt.grid(True)
    
    ax2 = ax.twiny()
    # Decide the ticklabel position in the new x-axis,
    # then convert them to the position in the old x-axis
    newlabel = ['       TD','               TS','            1','      2', '        3', '           4', '          5'] # labels of the xticklabels: the position in the new x-axis
    newpos   = [0,17,32,42,49,58,70]   # position of the xticklabels in the old x-axis
    ax2.set_xticks(newpos)
    ax2.set_xticklabels(newlabel)
    
    for label in ax2.xaxis.get_ticklabels():
        label.set_horizontalalignment('right')
    
    ax2.xaxis.set_ticks_position('bottom') # set the position of the second x-axis to bottom
    ax2.xaxis.set_label_position('bottom') # set the position of the second x-axis to bottom
    ax2.spines['bottom'].set_position(('outward', 50))
    ax2.set_xlabel('Category (Saffir-Simpson scale)',fontsize=15,color='crimson')
    ax2.tick_params(axis = 'both', which = 'major', labelsize = 15, color='crimson', labelcolor='crimson')
    ax2.set_xlim(ax.get_xlim())
    plt.grid(True,color='crimson')
    legend = ax.legend(fontsize='xx-large',loc='upper right',frameon=True,fancybox=True)
    plt.tight_layout()

    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/distrib_wns_'+names[ii]+'_v_'+variables_plots[0]+'.png')
    plt.close(fig)
    
    for iii in range(0,len(mean_wns_4sig_cats_subcats[0])):
        fig,ax = plt.subplots(figsize=(5,7))
        colors=['darkblue','darkgreen','firebrick','darkgoldenrod']
        for i in range(0,len(mean_wns_4sig_cats[ii][0])-2):
            plt.plot(mean_maxwnds_cats,mean_wns_4sig_cats_subcats[ii][iii,:,i],'-^',color=colors[i],label=' '.join(varnames_plot[10:14][i].split(' ')[6::]))
            plt.plot(mean_maxwnds_cats,qrt1_wns_4sig_cats_subcats[ii][iii,:,i],':',color=colors[i],alpha=0.7)
            plt.plot(mean_maxwnds_cats,qrt2_wns_4sig_cats_subcats[ii][iii,:,i],':',color=colors[i],alpha=0.7)
            plt.fill_between(mean_maxwnds_cats,qrt1_wns_4sig_cats_subcats[ii][iii,:,i],qrt2_wns_4sig_cats_subcats[ii][iii,:,i],color=colors[i],alpha=0.3)
        plt.xlabel(varnames_plot[0],fontsize=15)
        plt.ylabel('Average Normalized Signal Variance',fontsize=15)
        #plt.grid(True)
        
        ax2 = ax.twiny()
        # Decide the ticklabel position in the new x-axis,
        # then convert them to the position in the old x-axis
        newlabel = ['       TD','               TS','            1','      2', '        3', '           4', '          5'] # labels of the xticklabels: the position in the new x-axis
        newpos   = [0,17,32,42,49,58,70]   # position of the xticklabels in the old x-axis
        ax2.set_xticks(newpos)
        ax2.set_xticklabels(newlabel)
        
        for label in ax2.xaxis.get_ticklabels():
            label.set_horizontalalignment('right')
        
        ax2.xaxis.set_ticks_position('bottom') # set the position of the second x-axis to bottom
        ax2.xaxis.set_label_position('bottom') # set the position of the second x-axis to bottom
        ax2.spines['bottom'].set_position(('outward', 50))
        ax2.set_xlabel('Category (Saffir-Simpson scale)',fontsize=15,color='crimson')
        ax2.tick_params(axis = 'both', which = 'major', labelsize = 15, color='crimson', labelcolor='crimson')
        ax2.set_xlim(ax.get_xlim())
        plt.grid(True,color='crimson')
        legend = ax.legend(fontsize='xx-large',loc='upper right',frameon=True,fancybox=True)
        plt.tight_layout()
    
        plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/distrib_wns_'+names[ii]+'_v_'+variables_plots[0]+'_subcat_'+str(iii)+'.png')
        plt.close(fig)


fig,ax = plt.subplots(figsize=(10,10))
colors=['darkblue','darkgreen','darkred']
gs = mpl.gridspec.GridSpec(nrows=2, ncols=len(mean_wns02_4sig_cats[0])/2)
plt.axis('off')
for i in range(0,len(mean_wns02_4sig_cats[0])):

    ax = fig.add_subplot(gs[i])
    ax.set_title(' '.join(varnames_plot[10:14][i].split(' ')[6::]),fontsize=18)
    ax.plot(mean_maxwnds_cats,mean_wns02_4sig_cats[:,i],'-^',color=colors[0],label=' '.join(varnames_plot[10:14][i].split(' ')[3:5]))
    ax.plot(mean_maxwnds_cats,qrt1_wns02_4sig_cats[:,i],':',color=colors[0],alpha=0.7)
    ax.plot(mean_maxwnds_cats,qrt2_wns02_4sig_cats[:,i],':',color=colors[0],alpha=0.7)
    ax.fill_between(mean_maxwnds_cats,qrt1_wns02_4sig_cats[:,i],qrt2_wns02_4sig_cats[:,i],color=colors[0],alpha=0.3)

    ax.plot(mean_maxwnds_cats,mean_wns310_4sig_cats[:,i],'-^',color=colors[1],label=' '.join(varnames_plot[14:18][i].split(' ')[3:5]))
    ax.plot(mean_maxwnds_cats,qrt1_wns310_4sig_cats[:,i],':',color=colors[1],alpha=0.7)
    ax.plot(mean_maxwnds_cats,qrt2_wns310_4sig_cats[:,i],':',color=colors[1],alpha=0.7)
    ax.fill_between(mean_maxwnds_cats,qrt1_wns310_4sig_cats[:,i],qrt2_wns310_4sig_cats[:,i],color=colors[1],alpha=0.3)

    ax.plot(mean_maxwnds_cats,mean_wns10_4sig_cats[:,i],'-^',color=colors[2],label=' '.join(varnames_plot[18:22][i].split(' ')[3:5]))
    ax.plot(mean_maxwnds_cats,qrt1_wns10_4sig_cats[:,i],':',color=colors[2],alpha=0.7)
    ax.plot(mean_maxwnds_cats,qrt2_wns10_4sig_cats[:,i],':',color=colors[2],alpha=0.7)
    ax.fill_between(mean_maxwnds_cats,qrt1_wns10_4sig_cats[:,i],qrt2_wns10_4sig_cats[:,i],color=colors[2],alpha=0.3)
    
    if (i==0) | (i==2):
        ax.set_ylabel('Normalized percentage of \nexplained variance (%)',fontsize=15)

    ax.tick_params(axis = 'both', which = 'major', labelsize = 12)

    plt.grid(True)
    ax.set_xlabel(varnames_plot[0],fontsize=15)

    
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
    ax2.spines['bottom'].set_position(('outward', 50))
    ax2.set_xlabel('Category (Saffir-Simpson scale)',fontsize=15,color='crimson')
    ax2.tick_params(axis = 'both', which = 'major', labelsize = 15, color='crimson', labelcolor='crimson')
    ax2.set_xlim(ax.get_xlim())
    plt.grid(True,color='crimson')
    legend = ax.legend(fontsize='large',loc='upper right',frameon=True,fancybox=True)
plt.tight_layout()

plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/distrib_wn_v_'+variables_plots[0]+'.png')
plt.close(fig)

for ii in range(0,len(mean_wns02_4sig_cats_subcats)):
    fig,ax = plt.subplots(figsize=(10,10))
    colors=['darkblue','darkgreen','darkred']
    gs = mpl.gridspec.GridSpec(nrows=2, ncols=len(mean_wns02_4sig_cats_subcats[0,0])/2)
    plt.axis('off')
    for i in range(0,len(mean_wns02_4sig_cats_subcats[0,0])):
    
        ax = fig.add_subplot(gs[i])
        ax.set_title(' '.join(varnames_plot[10:14][i].split(' ')[6::]),fontsize=18)
        ax.plot(mean_maxwnds_cats_subcats[ii],mean_wns02_4sig_cats_subcats[ii,:,i],'-^',color=colors[0],label=' '.join(varnames_plot[10:14][i].split(' ')[3:5]))
        ax.plot(mean_maxwnds_cats_subcats[ii],qrt1_wns02_4sig_cats_subcats[ii,:,i],':',color=colors[0],alpha=0.7)
        ax.plot(mean_maxwnds_cats_subcats[ii],qrt2_wns02_4sig_cats_subcats[ii,:,i],':',color=colors[0],alpha=0.7)
        ax.fill_between(mean_maxwnds_cats_subcats[ii],qrt1_wns02_4sig_cats_subcats[ii,:,i],qrt2_wns02_4sig_cats_subcats[ii,:,i],color=colors[0],alpha=0.3)
    
        ax.plot(mean_maxwnds_cats_subcats[ii],mean_wns310_4sig_cats_subcats[ii,:,i],'-^',color=colors[1],label=' '.join(varnames_plot[14:18][i].split(' ')[3:5]))
        ax.plot(mean_maxwnds_cats_subcats[ii],qrt1_wns310_4sig_cats_subcats[ii,:,i],':',color=colors[1],alpha=0.7)
        ax.plot(mean_maxwnds_cats_subcats[ii],qrt2_wns310_4sig_cats_subcats[ii,:,i],':',color=colors[1],alpha=0.7)
        ax.fill_between(mean_maxwnds_cats_subcats[ii],qrt1_wns310_4sig_cats_subcats[ii,:,i],qrt2_wns310_4sig_cats_subcats[ii,:,i],color=colors[1],alpha=0.3)
    
        ax.plot(mean_maxwnds_cats_subcats[ii],mean_wns10_4sig_cats_subcats[ii,:,i],'-^',color=colors[2],label=' '.join(varnames_plot[18:22][i].split(' ')[3:5]))
        ax.plot(mean_maxwnds_cats_subcats[ii],qrt1_wns10_4sig_cats_subcats[ii,:,i],':',color=colors[2],alpha=0.7)
        ax.plot(mean_maxwnds_cats_subcats[ii],qrt2_wns10_4sig_cats_subcats[ii,:,i],':',color=colors[2],alpha=0.7)
        ax.fill_between(mean_maxwnds_cats_subcats[ii],qrt1_wns10_4sig_cats_subcats[ii,:,i],qrt2_wns10_4sig_cats_subcats[ii,:,i],color=colors[2],alpha=0.3)
        
        if (i==0) | (i==2):
            ax.set_ylabel('Normalized percentage of \nexplained variance (%)',fontsize=15)
    
        ax.tick_params(axis = 'both', which = 'major', labelsize = 12)
    
        plt.grid(True)
        ax.set_xlabel(varnames_plot[0],fontsize=15)
    
        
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
        ax2.spines['bottom'].set_position(('outward', 50))
        ax2.set_xlabel('Category (Saffir-Simpson scale)',fontsize=15,color='crimson')
        ax2.tick_params(axis = 'both', which = 'major', labelsize = 15, color='crimson', labelcolor='crimson')
        ax2.set_xlim(ax.get_xlim())
        plt.grid(True,color='crimson')
        legend = ax.legend(fontsize='large',loc='upper right',frameon=True,fancybox=True)
    plt.tight_layout()
    
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/distrib_wn_v_'+variables_plots[0]+'_subcat_'+str(ii)+'.png')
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
fl_out = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/hist_side_variances_'+variables_plots[0]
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
plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/scatter_plots/'+variables_plots[0]+'_'+variables_plots[1]+'_reg_10qts.png')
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

var_labels=['MAXWIND','RMW_AZIM_AVG','BASIN','CAT','TRSPD','INT_RATE_D6H','LOG_RMW','ABS_LAT','EYEWALL_GRAD','NC_GRAD','VAR_SHP','VAR_RMW','VAR_YSLP','VAR_RMW']

varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in var_labels]
IDs_not_mature = np.where(np.array(data.VAR_VALUE[data.VAR_NAME=='MATURITY'].tolist())<0.3)[0]

nan_ind,varlist = remove_nan_samples(varlist)

imgIDs = np.array(data.VAR_VALUE[data.VAR_NAME=='ID'].tolist())[nan_ind==0]

###      images à enlever     ###
varlist_dtypes = [var.dtype for var in varlist]
varlist = np.array(varlist)



if deal_outl == 1:
    varlist_mature = np.delete(varlist,list(set(np.concatenate((IDs_not_mature,exclude_IDs)))),1)
    imgIDs_mature = np.delete(imgIDs,list(set(np.concatenate((IDs_not_mature,exclude_IDs)))),0)
    varlist = np.delete(varlist,exclude_IDs,1)
    imgIDs = np.delete(imgIDs,exclude_IDs,0)
var_labels_plots = [data.VAR_LONG_NAME[data.VAR_NAME == i].tolist()[0] for i in var_labels]

var_labels_plots[5] = 'Intensification rate ($m.s^{-1}.day^{-1}$)'

for i in range(0,len(var_labels)):
    fig,ax = plt.subplots(figsize=(4,3))
    #sb.distplot(varlist[i])
    if not varlist_dtypes[i] in [np.dtype('float32'),np.dtype('float64')]:
        if var_labels[i]=='CAT':
            labels=['TD','TS','1','2','3','4','5']
        else:
            labels = list(set(varlist_mature[i]))
        samples = [len(np.where(varlist_mature[i]==lab)[0]) for lab in labels]
        if var_labels[i]=='BASIN':
            ax.bar(np.arange(0,len(samples)),samples,facecolor='coral',edgecolor='k')
            ax.set_xticks(np.arange(0,len(samples)))
            ax.set_xticklabels(labels,fontsize=9)
            plt.setp(ax.get_xticklabels(), rotation=40, ha="right",
             rotation_mode="anchor")   
        else:
            ax.bar(np.arange(0,len(samples)),samples,facecolor='coral',edgecolor='k')
            ax.set_xticks(np.arange(0,len(samples)))
            ax.set_xticklabels(labels)
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right",
             rotation_mode="anchor")
    else:
        ax.hist(varlist_mature[i].astype(varlist_dtypes[i]),facecolor='coral',edgecolor='k')
    ax.set_yticks(np.arange(0,ax.get_ylim()[1]-ax.get_ylim()[1]%10+10,5),minor=True)
    plt.grid(True,which='minor')
    ax.set_xlabel(var_labels_plots[i])
    ax.set_ylabel('Sample count')
    plt.tight_layout()
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/hist_'+var_labels[i]+'.png',dpi=200)
    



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

varlists_0 = ['INT_RATE_D6H']#,'INT_RATE_D6H_6HA','INT_RATE_D6H_12HA','INT_RATE_D6H_18HA']
#varlists_0 = ['INT_RATE_D3H','INT_RATE_D6H','INT_RATE_D9H','INT_RATE_D12H']

lims_tot = []

acc_score_lda_preLDA = []
acc_score_lda_postLDA = []
qrt1_score_lda_preLDA = []
qrt1_score_lda_postLDA = []
qrt2_score_lda_preLDA = []
qrt2_score_lda_postLDA = []

acc_score_qda_preLDA = []
acc_score_qda_postLDA = []
qrt1_score_qda_preLDA = []
qrt1_score_qda_postLDA = []
qrt2_score_qda_preLDA = []
qrt2_score_qda_postLDA = []

for varlist_0 in varlists_0:

    var_labels = [varlist_0,
                  'MAXWIND','RMW_AZIM_AVG','ABS_LAT',
                  'EYEWALL_GRAD','EYEWALL_GRAD_v_RK','NC_GRAD',
                  'VAR_YSLP','VAR_SHP','VAR_MW','VAR_RMW',
                  'SHP_WN1','MW_WN1','RMW_WN1','YSLP_WN1',
                  'SHP_WN2','MW_WN2','RMW_WN2','YSLP_WN2',
                  'SHP_WN3','MW_WN3','RMW_WN3','YSLP_WN3',
                  'SHP_WN4','MW_WN4','RMW_WN4','YSLP_WN4',
                  'SHP_WN5','MW_WN5','RMW_WN5','YSLP_WN5',
                  'VAR_EXP_SHP_HIGH','VAR_EXP_MW_HIGH','VAR_EXP_RMW_HIGH','VAR_EXP_YSLP_HIGH']

    var_labels = [varlist_0,
                  'MAXWIND','RMW_AZIM_AVG','ABS_LAT',
                  'EYEWALL_GRAD','EYEWALL_GRAD_v_RK','NC_GRAD',
                  'VAR_YSLP','YSLP_WN1','YSLP_WN2','YSLP_WN3','YSLP_WN4','YSLP_WN5','VAR_EXP_YSLP_HIGH',
                  'VAR_SHP','SHP_WN1','SHP_WN2','SHP_WN3','SHP_WN4','SHP_WN5','VAR_EXP_SHP_HIGH',
                  'VAR_MW','MW_WN1','MW_WN2','MW_WN3','MW_WN4','MW_WN5','VAR_EXP_MW_HIGH',
                  'VAR_RMW','RMW_WN1','RMW_WN2','RMW_WN3','RMW_WN4','RMW_WN5','VAR_EXP_RMW_HIGH']

    varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in var_labels]
    IDs_not_mature = np.where(np.array(data.VAR_VALUE[data.VAR_NAME=='MATURITY'].tolist())<0.3)[0]

    nan_ind,varlist = remove_nan_samples(varlist)

    imgIDs = np.array(data.VAR_VALUE[data.VAR_NAME=='ID'].tolist())[nan_ind==0]

    ###      images à enlever     ###

    varlist = np.array(varlist)

    if deal_outl == 1:
        varlist = np.delete(varlist,list(set(np.concatenate((IDs_not_mature,exclude_IDs)))),1)
        imgIDs = np.delete(imgIDs,list(set(np.concatenate((IDs_not_mature,exclude_IDs)))),0)
#
#    if deal_outl == 1:
#        varlist = np.delete(varlist,exclude_IDs,1)
#        imgIDs = np.delete(imgIDs,exclude_IDs,0)

    var_labels_plots = [data.VAR_LONG_NAME[data.VAR_NAME == i].tolist()[0] for i in var_labels]

    ' inds_vars_classif : numbers of variables to be classed '

    #inds_vars_classif = [0,0,0,0,0,0]

    ' inds_vars_delete : for each variable, variables to be ignored for classification '
    i_end = len(var_labels)

    inds_vars_classifiers = [np.arange(1,4),np.arange(1,7),np.arange(1,11),np.arange(1,15),
                             np.arange(1,19),np.arange(1,23),np.arange(1,27),np.arange(1,31),np.arange(1,i_end)]
#    inds_vars_classifiers = [np.delete(np.arange(1,len(var_labels)),np.arange(0,3)),np.delete(np.arange(1,len(var_labels)),np.arange(3,6)),
#                             np.delete(np.arange(1,len(var_labels)),np.arange(6,10)),np.delete(np.arange(1,len(var_labels)),np.arange(10,34))]
#    inds_vars_classifiers = [np.delete(np.arange(1,len(var_labels)),np.arange(0,3)),np.delete(np.arange(1,len(var_labels)),np.arange(3,6)),
#                             np.delete(np.arange(1,len(var_labels)),np.arange(0,6)),np.delete(np.arange(1,len(var_labels)),np.arange(6,10)),
#                             np.delete(np.arange(1,len(var_labels)),np.arange(10,14)),
#                             np.delete(np.arange(1,len(var_labels)),np.arange(14,18)),np.delete(np.arange(1,len(var_labels)),np.arange(18,22)),
#                             np.delete(np.arange(1,len(var_labels)),np.arange(22,26)),np.delete(np.arange(1,len(var_labels)),np.arange(26,30)),
#                             np.delete(np.arange(1,len(var_labels)),np.arange(30,34)),np.delete(np.arange(1,len(var_labels)),np.arange(10,34)),np.arange(1,i_end)]
#    inds_vars_classifiers = [np.arange(1,4),np.arange(1,7),np.concatenate((np.arange(1,4),np.arange(7,11))),
#                             np.concatenate((np.arange(1,4),np.arange(11,15))),np.concatenate((np.arange(1,4),np.arange(15,19))),
#                             np.concatenate((np.arange(1,4),np.arange(19,23))),np.concatenate((np.arange(1,4),np.arange(23,27))),
#                             np.concatenate((np.arange(1,4),np.arange(27,31))),np.concatenate((np.arange(1,4),np.arange(31,35))),
#                             np.concatenate((np.arange(1,4),np.arange(11,35))),np.arange(1,i_end)]

#    inds_vars_classifiers = [np.arange(1,4),np.arange(1,7),np.arange(1,14),np.arange(1,21),np.arange(1,28),np.arange(1,35)]#,np.arange(1,i_end)]
#    inds_vars_classifiers = [np.delete(np.arange(1,len(var_labels)),np.arange(7,14)),np.delete(np.arange(1,len(var_labels)),np.arange(14,21)),
#                             np.delete(np.arange(1,len(var_labels)),np.arange(21,28)),np.delete(np.arange(1,len(var_labels)),np.arange(28,35)),
#                             np.arange(1,len(var_labels))]
#['vortex',
    
    inds_vars_classif = np.zeros(len(inds_vars_classifiers)).astype(int)
    
    out_files = ['vortex','vortex+radial','vortex+radial+var','vortex+radial+var+wn1','vortex+radial+var+wn1+wn2','vortex+radial+var+wn1+wn2+wn3',
                'vortex+radial+var+wn1+wn2+wn3+wn4','vortex+radial+var+wn1+wn2+wn3+wn4+wn5','vortex+radial+var+wn1+wn2+wn3+wn4+wn5+highwns']
#    out_files = ['no-vortex','no-radial','no-var','no-wns']
#    out_files = ['no-vortex','no-radial','no-vortex-radial','no-var','no-wn1','no-wn2','no-wn3','no-wn4','no-wn5','no-highwns','no-wns','total']
#    out_files = ['vortex','vortex+radial','vortex+var','vortex+wn1','vortex+wn2','vortex+wn3','vortex+wn4','vortex+wn5','vortex+highwns','vortex+allwns','total']
#    out_files = ['vortex','vortex+radial','vortex+radial+yslp','vortex+radial+yslp+mw','vortex+radial+yslp+mw+shp','vortex+radial+yslp+mw+shp+rmw']
#    out_files = ['no-yslp','no-shp','no_mw','no_rmw','all']
    class_up=5.

    
    acc_score,lims = make_classif(varlist,var_labels,var_labels_plots,imgIDs,outpath,inds_vars_classif,inds_vars_classifiers,
                             deal_outl=False,classif_groups='amplitude',class_type='nb_samples',model_names=['Linear','Gaussian'],
                             cmap_classes='coolwarm',rmv_center_classes=True,file_out=out_files,n_classes=3,
                             fracs=[0.,0.33,0.66,1.],class_up=class_up,bootstrap=True,n_bootstraps=2)
#['Vortex Parameters',
    group_names = ['Vortex Parameters','+ Radial Gradients','+ Azimuthal Variances','+ Azimuthal WN1','+ Azimuthal WN2','+ Azimuthal WN3',
                   '+ Azimuthal WN4','+ Azimuthal WN5','+ Azimuthal WNs>5']
#    group_names = ['- Vortex Parameters','- Radial Gradients','- Azimuthal Variances','- Azimuthal WNs']
#    group_names = ['- Vortex Parameters','- Radial Gradients','- Vortex param. \nand radial gradients','- Azimuthal Variances','- Azimuthal WN1','- Azimuthal WN2','- Azimuthal WN3',
#                  '- Azimuthal WN4','- Azimuthal WN5','- Azimuthal WNs>5','- All Azimuthal WNs','Total']
#    group_names = ['Vortex Parameters','Vortex + \nRadial Gradients','Vortex + \nAzimuthal Variances','Vortex + \nAzimuthal WN1','Vortex + \nAzimuthal WN2','Vortex + \nAzimuthal WN3',
#                   'Vortex + \nAzimuthal WN4','Vortex + \nAzimuthal WN5','Vortex + \nAzimuthal WNs>5','Vortex + \nall WNs','Total']
#    group_names = ['Vortex Parameters','+ Radial Gradients','+ Eyewall Radial Gradient','+ Maximum Wind','+ Eye Shape','+ RMW']
#    group_names = ['no dV/dR','no Eye Shape','no $V_{MAX}$','no RMW','Total' ]

    suffix = 'addition'
#    suffix='substract'
 #   suffix='addition_1by1'
#    suffix='comp_4sig_addition'
#    suffix='comp_4sig_substract'
    lims_tot.append(lims)

    acc_score_lda = np.array(acc_score)[:,1]

    acc_score_lda_preLDA.append(np.array([np.mean(acc_score_lda[i][0]['test_score']) for i in range(0,len(acc_score_lda))]))
    acc_score_lda_postLDA.append(np.array([np.mean(acc_score_lda[i][1]['test_score']) for i in range(0,len(acc_score_lda))]))
    qrt1_score_lda_preLDA.append(np.array([np.quantile(acc_score_lda[i][0]['test_score'],0.25) for i in range(0,len(acc_score_lda))]))
    qrt2_score_lda_preLDA.append(np.array([np.quantile(acc_score_lda[i][0]['test_score'],0.75) for i in range(0,len(acc_score_lda))]))
    qrt1_score_lda_postLDA.append(np.array([np.quantile(acc_score_lda[i][1]['test_score'],0.25) for i in range(0,len(acc_score_lda))]))
    qrt2_score_lda_postLDA.append(np.array([np.quantile(acc_score_lda[i][1]['test_score'],0.75) for i in range(0,len(acc_score_lda))]))

    acc_score_qda = np.array(acc_score)[:,2]

    acc_score_qda_preLDA.append(np.array([np.mean(acc_score_qda[i][0]['test_score']) for i in range(0,len(acc_score_qda))]))
    acc_score_qda_postLDA.append(np.array([np.mean(acc_score_qda[i][1]['test_score']) for i in range(0,len(acc_score_qda))]))
    qrt1_score_qda_preLDA.append(np.array([np.quantile(acc_score_qda[i][0]['test_score'],0.25) for i in range(0,len(acc_score_qda))]))
    qrt2_score_qda_preLDA.append(np.array([np.quantile(acc_score_qda[i][0]['test_score'],0.75) for i in range(0,len(acc_score_qda))]))
    qrt1_score_qda_postLDA.append(np.array([np.quantile(acc_score_qda[i][1]['test_score'],0.25) for i in range(0,len(acc_score_qda))]))
    qrt2_score_qda_postLDA.append(np.array([np.quantile(acc_score_qda[i][1]['test_score'],0.75) for i in range(0,len(acc_score_qda))]))
#    acc_score_low.append(np.array([np.mean(np.array(acc_score[i])[:,0]) for i in range(0,len(acc_score))]))
#    acc_score_high.append(np.array([np.mean(np.array(acc_score[i])[:,1]) for i in range(0,len(acc_score))]))
#    std_score_total.append(np.array([np.std(np.array(acc_score[i])[:,2]) for i in range(0,len(acc_score))]))
#    std_score_low.append(np.array([np.std(np.array(acc_score[i])[:,0]) for i in range(0,len(acc_score))]))
#    std_score_high.append(np.array([np.std(np.array(acc_score[i])[:,1]) for i in range(0,len(acc_score))]))
#    qrt1_score_total.append(np.array([np.quantile(np.array(acc_score[i])[:,2],0.25) for i in range(0,len(acc_score))]))
#    qrt1_score_low.append(np.array([np.quantile(np.array(acc_score[i])[:,0],0.25) for i in range(0,len(acc_score))]))
#    qrt1_score_high.append(np.array([np.quantile(np.array(acc_score[i])[:,1],0.25) for i in range(0,len(acc_score))]))
#    qrt2_score_total.append(np.array([np.quantile(np.array(acc_score[i])[:,2],0.75) for i in range(0,len(acc_score))]))
#    qrt2_score_low.append(np.array([np.quantile(np.array(acc_score[i])[:,0],0.75) for i in range(0,len(acc_score))]))
#    qrt2_score_high.append(np.array([np.quantile(np.array(acc_score[i])[:,1],0.75) for i in range(0,len(acc_score))]))

lims = [' - '.join(['%.3f' %(kk[1][1]),'%.3f' %(kk[0][0])]) for kk in lims_tot]
#
#fig,ax = plt.subplots(figsize=(6,5))
#colors=['darkgreen','darkblue','darkmagenta','fuchsia','darkorange','firebrick','olive']
#for i in range(0,len(acc_score_lda_preLDA)):
#    plt.plot(np.arange(0,len(acc_score_lda_preLDA[i])),acc_score_lda_preLDA[i],c=colors[i],marker='o',ls='-',label=varlists_0[i]+', ['+lims[i]+']')
#    plt.fill_between(np.arange(0,len(acc_score_lda_preLDA[i])),qrt1_score_lda_preLDA[i],qrt2_score_lda_preLDA[i],color=colors[i],linestyle='--',alpha=0.3)
##    plt.plot(np.arange(0,len(acc_score_total[i])),acc_score_total[i]-acc_score_total[i][0],c=colors[i],marker='o',ls='-',label=varlists_0[i])
##    plt.fill_between(np.arange(0,len(acc_score_total[i])),qrt1_score_total[i]-qrt1_score_total[i][0],qrt2_score_total[i]-qrt2_score_total[i][0],color=colors[i],linestyle='--',alpha=0.3)
#ax.set_ylabel('LDA average accuracy score')
#ax.set_xticks(np.arange(0,len(acc_score)))
#ax.set_xticklabels(group_names)
#plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
#         rotation_mode="anchor")
#plt.legend(fontsize='large',loc='lower right')
#plt.grid(True)
#plt.tight_layout()
##plt.ylim((0.5,1.1))
#plt.savefig(outpath+'sum_up_acc_scores_'+'_'.join(varlists_0)+'_'+str(int(class_up))+'_noLDA_LDA_'+suffix+'.png',dpi=200)
#
#fig,ax = plt.subplots(figsize=(6,5))
#colors=['darkgreen','darkblue','darkmagenta','fuchsia','darkorange','firebrick','olive']
#for i in range(0,len(acc_score_lda_postLDA)):
#    plt.plot(np.arange(0,len(acc_score_lda_postLDA[i])),acc_score_lda_postLDA[i],c=colors[i],marker='o',ls='-',label=varlists_0[i]+', ['+lims[i]+']')
#    plt.fill_between(np.arange(0,len(acc_score_lda_postLDA[i])),qrt1_score_lda_postLDA[i],qrt2_score_lda_postLDA[i],color=colors[i],linestyle='--',alpha=0.3)
##    plt.plot(np.arange(0,len(acc_score_total[i])),acc_score_total[i]-acc_score_total[i][0],c=colors[i],marker='o',ls='-',label=varlists_0[i])
##    plt.fill_between(np.arange(0,len(acc_score_total[i])),qrt1_score_total[i]-qrt1_score_total[i][0],qrt2_score_total[i]-qrt2_score_total[i][0],color=colors[i],linestyle='--',alpha=0.3)
#ax.set_ylabel('LDA average accuracy score')
#ax.set_xticks(np.arange(0,len(acc_score)))
#ax.set_xticklabels(group_names)
#plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
#         rotation_mode="anchor")
#plt.legend(fontsize='large',loc='lower right')
#plt.grid(True)
#plt.tight_layout()
##plt.ylim((0.5,1.1))
#plt.savefig(outpath+'sum_up_acc_scores_'+'_'.join(varlists_0)+'_'+str(int(class_up))+'_LDA_LDA_'+suffix+'.png',dpi=200)
#
#fig,ax = plt.subplots(figsize=(6,5))
#colors=['darkgreen','darkblue','darkmagenta','fuchsia','darkorange','firebrick','olive']
#for i in range(0,len(acc_score_lda_postLDA)):
#    plt.bar(np.arange(0,len(acc_score_lda_postLDA[i]))[0:-1],acc_score_lda_postLDA[i][0:-1]/acc_score_lda_postLDA[i][acc_score_lda_postLDA[i].argmax()]*100.,color=colors[i],ls='-',label=varlists_0[i]+', ['+lims[i]+']',
#            yerr=[(acc_score_lda_postLDA[i][0:-1]-qrt1_score_lda_postLDA[i][0:-1])/acc_score_lda_postLDA[i][acc_score_lda_postLDA[i].argmax()]*100,(qrt2_score_lda_postLDA[i][0:-1]-acc_score_lda_postLDA[i][0:-1])/acc_score_lda_postLDA[i][acc_score_lda_postLDA[i].argmax()]*100.])
##    plt.plot(np.arange(0,len(acc_score_total[i])),acc_score_total[i]-acc_score_total[i][0],c=colors[i],marker='o',ls='-',label=varlists_0[i])
##    plt.fill_between(np.arange(0,len(acc_score_total[i])),qrt1_score_total[i]-qrt1_score_total[i][0],qrt2_score_total[i]-qrt2_score_total[i][0],color=colors[i],linestyle='--',alpha=0.3)
#ax.set_ylabel('LDA average accuracy score \n(% of score with all variables)')
#ax.set_xticks(np.arange(0,len(acc_score)-1))
#ax.set_xticklabels(group_names)
#plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
#         rotation_mode="anchor")
#plt.legend(fontsize='large',loc='lower right')
##plt.grid(True)
#plt.tight_layout()

fig,ax = plt.subplots(figsize=(6,5))
colors=['darkgreen','darkblue','darkmagenta','fuchsia','darkorange','firebrick','olive']
for i in range(0,len(acc_score_lda_postLDA)):
    plt.axhline(y=acc_score_lda_postLDA[i][0])#acc_score_lda_postLDA[i][acc_score_lda_postLDA[i].argmax()])
    plt.scatter(np.arange(0,len(acc_score_lda_postLDA[i]))[1::],acc_score_lda_postLDA[i][1::],marker='s',c=colors[i])
    for ii in range(1,len(acc_score_lda_postLDA[i])):
        plt.vlines(x=np.arange(0,len(acc_score_lda_postLDA[i]))[ii],ymin=acc_score_lda_postLDA[i][0],ymax=acc_score_lda_postLDA[i][ii])

ax.annotate('LDA classification score, vortex parameters only', xy=(1.5, acc_score_lda_postLDA[i][0]), xytext=(1.5, acc_score_lda_postLDA[i][0]-0.035),
            arrowprops=dict(facecolor='black', width=0.0002,frac=0.00001,headwidth=4,shrink=0.01),
            )
ax.set_ylabel('LDA classification score')
ax.set_xticks(np.arange(1,len(acc_score)))
ax.set_xticklabels(group_names[1::])
ax.set_ylim((acc_score_lda_postLDA[i][0]-0.04,acc_score_lda_postLDA[i][-1]+0.025))
plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
         rotation_mode="anchor")
#plt.legend(fontsize='large',loc='upper left')
plt.grid(True)
plt.tight_layout()
#plt.ylim((0.5,1.1))
plt.savefig(outpath+'sum_up_acc_scores_'+'_'.join(varlists_0)+'_'+str(int(class_up))+'_LDA_LDA_'+suffix+'_comp_0.png',dpi=200)

fig,ax = plt.subplots(figsize=(6,5))
colors=['darkgreen','darkblue','darkmagenta','fuchsia','darkorange','firebrick','olive']
for i in range(0,len(acc_score_lda_postLDA)):
    #plt.axhline(y=0)#acc_score_lda_postLDA[i][-1])#acc_score_lda_postLDA[i][acc_score_lda_postLDA[i].argmax()])
    plt.scatter(np.arange(0,len(acc_score_lda_postLDA[i])),acc_score_lda_postLDA[i],marker='s',c=colors[i],label=varlists_0[i])
    plt.errorbar(np.arange(0,len(acc_score_lda_postLDA[i])),acc_score_lda_postLDA[i],\
                 yerr=np.abs(acc_score_lda_postLDA[i]-np.array([qrt1_score_lda_postLDA[i],qrt2_score_lda_postLDA[i]])),\
                 uplims=True,lolims=True,ls='',ecolor='gray')
#    for ii in range(0,len(acc_score_lda_postLDA[i])-1):
#        plt.vlines(x=np.arange(0,len(acc_score_lda_postLDA[i]))[ii],ymax=0,ymin=-(acc_score_lda_postLDA[i][ii]-acc_score_lda_postLDA[i][-1]))
ax.set_ylabel('LDA classification score')
ax.set_xticks(np.arange(0,len(acc_score)))
ax.set_xticklabels(group_names)
#ax.set_ylim((0,1))
plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
         rotation_mode="anchor")
#plt.legend(fontsize='large',loc='lower left')
plt.grid(True)
plt.tight_layout()
#plt.ylim((0.5,1.1))
plt.savefig(outpath+'sum_up_acc_scores_'+'_'.join(varlists_0)+'_'+str(int(class_up))+'_LDA_LDA_'+suffix+'_distrib.png',dpi=200)
#
#fig,ax = plt.subplots(figsize=(6,5))
#colors=['darkgreen','darkblue','darkmagenta','fuchsia','darkorange','firebrick','olive']
#for i in range(0,len(acc_score_qda_preLDA)):
#    plt.plot(np.arange(0,len(acc_score_qda_preLDA[i])),acc_score_qda_preLDA[i],c=colors[i],marker='o',ls='-',label=varlists_0[i]+', ['+lims[i]+']')
#    plt.fill_between(np.arange(0,len(acc_score_qda_preLDA[i])),qrt1_score_qda_preLDA[i],qrt2_score_qda_preLDA[i],color=colors[i],linestyle='--',alpha=0.3)
##    plt.plot(np.arange(0,len(acc_score_total[i])),acc_score_total[i]-acc_score_total[i][0],c=colors[i],marker='o',ls='-',label=varlists_0[i])
##    plt.fill_between(np.arange(0,len(acc_score_total[i])),qrt1_score_total[i]-qrt1_score_total[i][0],qrt2_score_total[i]-qrt2_score_total[i][0],color=colors[i],linestyle='--',alpha=0.3)
#ax.set_ylabel('QDA average accuracy score')
#ax.set_xticks(np.arange(0,len(acc_score)))
#ax.set_xticklabels(group_names)
#plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
#         rotation_mode="anchor")
#plt.legend(fontsize='large',loc='lower right')
#plt.grid(True)
#plt.tight_layout()
##plt.ylim((0.5,1.1))
#plt.savefig(outpath+'sum_up_acc_scores_'+'_'.join(varlists_0)+'_'+str(int(class_up))+'_noLDA_QDA_'+suffix+'.png',dpi=200)
#
#
#fig,ax = plt.subplots(figsize=(6,5))
#colors=['darkgreen','darkblue','darkmagenta','fuchsia','darkorange','firebrick','olive']
#for i in range(0,len(acc_score_qda_postLDA)):
#    plt.plot(np.arange(0,len(acc_score_qda_postLDA[i])),acc_score_qda_postLDA[i],c=colors[i],marker='o',ls='-',label=varlists_0[i]+', ['+lims[i]+']')
#    plt.fill_between(np.arange(0,len(acc_score_qda_postLDA[i])),qrt1_score_qda_postLDA[i],qrt2_score_qda_postLDA[i],color=colors[i],linestyle='--',alpha=0.3)
##    plt.plot(np.arange(0,len(acc_score_total[i])),acc_score_total[i]-acc_score_total[i][0],c=colors[i],marker='o',ls='-',label=varlists_0[i])
##    plt.fill_between(np.arange(0,len(acc_score_total[i])),qrt1_score_total[i]-qrt1_score_total[i][0],qrt2_score_total[i]-qrt2_score_total[i][0],color=colors[i],linestyle='--',alpha=0.3)
#ax.set_ylabel('QDA average accuracy score')
#ax.set_xticks(np.arange(0,len(acc_score)))
#ax.set_xticklabels(group_names)
#plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
#         rotation_mode="anchor")
#plt.legend(fontsize='large',loc='lower right')
#plt.grid(True)
#plt.tight_layout()
##plt.ylim((0.5,1.1))
#plt.savefig(outpath+'sum_up_acc_scores_'+'_'.join(varlists_0)+'_'+str(int(class_up))+'_LDA_QDA_'+suffix+'.png',dpi=200)
#
