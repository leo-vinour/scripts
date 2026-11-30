# -*- coding: utf-8 -*-
"""
Created on Mon Nov 26 14:03:25 2018

@author: stage-legos
"""

import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/model_analysis/')

import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib as mpl
from data_process_lib import cmp_chavas_profile, basin_name_code,smth_sig_list
import pandas as pds
from stats_functions import remove_nan_samples,do_pca,draw_vector,make_classif
from basic_functions import smth_sig_expvar_pct,interp_z_to_grid,mean_z_to_grid,rm_inds_nan_inf,crosscorr
import scipy as scp
import os
import matplotlib.pyplot as plt
import glob
import seaborn as sb
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from extract_track import get_ibtracs_data
import gc
from matplotlib.offsetbox import OffsetImage,AnnotationBbox
from data_plot_lib import set_limaxes, make_cmap
from scipy.stats import gaussian_kde
from mpl_toolkits.axes_grid1 import make_axes_locatable
import itertools as its
import datetime
from extract_statistical_dataset import extract_statistical_dataset,get_data_from_dict,get_long_label

cm_cyc = make_cmap(['k','darkslategrey','teal','darkturquoise',
                    'turquoise','paleturquoise','lightcyan','azure','ivory','gold','darkorange','orangered','firebrick','m','magenta'])


""" 

This is the main script for statistical processing of model image extracted data. \n

1st section : definition of functions, reading the input file with image data and defining additional variables,
making control plots of comparison with best-track data


"""


processing_name = 'mean_div_signal_for_fft_allfiles_3km'
file_list_SAR = '/home/datawork-cersat-public/project/shoc/SAR_stat_analysis/'+processing_name+'/recap_SAR_data_from_img_selected.nc'
outpath = '/home/datawork-cersat-public/project/shoc/SAR_stat_analysis/'+processing_name+'/'
path_out_proc = '/home/datawork-cersat-public/project/shoc/SAR_processing_leo/'+processing_name+'/'
path_save_figs = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/sar_data/'
if not os.path.isdir(path_save_figs):
    os.system('mkdir -p '+path_save_figs)

data,exclude_IDs,[radius_scaled,radial_profiles_scaled,radial_profiles_scaled_radius_wind,radius_vectors_km_scaled,windmaxs_distrib,\
windmaxs_distrib_smth,rmw_distrib,yslps_1,avg_eye_wind,time_vects,int_vects,diff_model_obs] = extract_statistical_dataset(file_list_SAR,path_out_proc,type_data='SAR',do_chavas_adjustment=True)

deal_outl = 0

lats_eye = np.array(data.VAR_VALUE[data.VAR_NAME == 'LAT'].tolist())


#%%


log_x = False
log_y = False
linreg=False
error_bars = True
saffsimp = True

def qrt1(arr):
    return(np.quantile(arr,0.25))
def qrt2(arr):
    return(np.quantile(arr,0.75))

variables_groups = [np.array(['MAXWIND','RMW_AZIM_AVG']),np.array(['MAXWIND_BT','RMW_BT']),np.array(['MAXWIND','RMW_AZIM_AVG_BIS'])]
for n in range(0,len(variables_groups)):
    variables_plots = variables_groups[n]
    varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in variables_plots]
    varnames_plot = [np.array(data.VAR_LONG_NAME[data.VAR_NAME == i])[0] for i in variables_plots]
    varlist = np.array(varlist)
    inds_rm = np.where(varlist[1]<0.)[0]
    deal_msk = 1
    if deal_msk == 1:
        varlist = np.delete(varlist,inds_rm,1)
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
            ax.scatter(x,y,c='k',edgecolors='',s=50,marker='+',zorder=2,alpha=0.8)
        else:
            ax.scatter(x,y,c=var_color,s=30,edgecolors='k',alpha=0.8,cmap='gray')
        lims_x = ax.get_xlim()
        lims_y = ax.get_ylim()
        xi, yi = np.mgrid[lims_x[0]:lims_x[1]:nbins*1j, lims_y[0]:lims_y[1]:nbins*1j]  #np.mgrid[x.min():x.max():nbins*1j, y.min():y.max():nbins*1j]
        zi = k.pdf(np.vstack([xi.flatten(), yi.flatten()]))
        if not error_bars:
            ax.contourf(xi, yi, zi.reshape(xi.shape), levels=np.linspace(zi.min(),zi.max(),20),cmap = 'YlGnBu')
        else:
            binned_mean = scp.stats.binned_statistic(x,y,'median',10)
            binned_std = scp.stats.binned_statistic(x,y,'std',10)
            binned_qrt1 = scp.stats.binned_statistic(x,y,qrt1,10)
            binned_qrt2 = scp.stats.binned_statistic(x,y,qrt2,10)
            x_bin = (binned_mean.bin_edges[:-1]+binned_mean.bin_edges[1:])/2
            y_bin = binned_mean.statistic
            ax.plot(x_bin,y_bin,c='k')
            plt.fill_between(x_bin, y_bin-binned_std.statistic, y_bin+binned_std.statistic,color='gray',alpha=0.3)
#            plt.fill_between(x_bin, binned_qrt1.statistic, binned_qrt2.statistic,color='gray',alpha=0.3)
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
        fl_out = path_save_figs+'scatter_plots/'+variables_plots[0]+'_'+variables_plots[1]
    else:
        fl_out = path_save_figs+'scatter_plots/'+variables_plots[0]+'_'+variables_plots[1]+'_color_'+variables_plots[2]
    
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
plt.savefig(path_save_figs+'comp_rankine_vortex_colrmw.png')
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
plt.savefig(path_save_figs+'rankdiff_col_rmw.png')
plt.close(fig)

vmaxs = get_data_from_dict(data,'MAXWIND')
rmaxs = get_data_from_dict(data,'RMW_AZIM_AVG')
rimws = get_data_from_dict(data,'RMW_AZIM_AVG')
vmaxs_bt = get_data_from_dict(data,'MAXWIND_BT')
rmaxs_bt = get_data_from_dict(data,'RMW_BT')
rmaxs_bt.mask[rmaxs_bt<0] = 1.


fig,ax = plt.subplots(figsize=(10,10))

inds_hist = [np.where((vmaxs<=50.)&(rmaxs>50.)),np.where((vmaxs<=50.)&(rmaxs<=50.)),np.where(vmaxs>50.)]
names_cats_hist = ['$V_{MAX} \leq 50m.s^{-1}$,\n$RMW > 50km$','$V_{MAX} \leq 50m.s^{-1}$,\n$RMW \leq 50km$','$V_{MAX} > 50m.s^{-1}$']
colors = ['orangered','mediumorchid','indigo']
for i in range(0,len(inds_hist)):
    scat = ax.scatter(vmaxs[inds_hist[i]],rmaxs[inds_hist[i]],\
                   edgecolors='k',c=colors[i],alpha=0.7,marker='o',s=20,label=names_cats_hist[i],zorder=10)
binned_mean = scp.stats.binned_statistic(vmaxs,rmaxs,'median',10)
binned_std = scp.stats.binned_statistic(vmaxs,rmaxs,'std',10)

x_bin = (binned_mean.bin_edges[:-1]+binned_mean.bin_edges[1:])/2
y_bin = binned_mean.statistic
ax.plot(x_bin,y_bin,c='k')
ax.legend(loc='upper right',fontsize=20)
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
ylims_sar = ax.get_ylim()
plt.grid(True,color='crimson')
ax.set_xlabel('$V_{Max} (m.s^{-1})$',fontsize=22)
ax.set_ylabel('$RMW (km)$',fontsize=22)
ax.tick_params(axis = 'both', which = 'major', labelsize = 22)
ax2.tick_params(axis = 'both', which = 'major', labelsize = 20, color='crimson', labelcolor='crimson')
plt.tight_layout()

plt.savefig(path_save_figs+'eye_contraction.png',dpi=200)
plt.close(fig)


fig,ax = plt.subplots(figsize=(10,10))

inds_hist = [np.where((vmaxs<=50.)&(rmaxs>50.)),np.where((vmaxs<=50.)&(rmaxs<=50.)),np.where(vmaxs>50.)]
names_cats_hist = ['$V_{MAX} \leq 50m.s^{-1}$,\n$RMW > 50km$','$V_{MAX} \leq 50m.s^{-1}$,\n$RMW \leq 50km$','$V_{MAX} > 50m.s^{-1}$']
colors = ['orangered','mediumorchid','indigo']
for i in range(0,len(inds_hist)):
    scat = ax.scatter(vmaxs_bt[inds_hist[i]],rmaxs_bt[inds_hist[i]],\
                   edgecolors='k',c=colors[i],alpha=0.7,marker='o',s=20,label=names_cats_hist[i],zorder=10)
binned_mean = scp.stats.binned_statistic(vmaxs_bt[~rmaxs_bt.mask],rmaxs_bt[~rmaxs_bt.mask],'median',10)
binned_std = scp.stats.binned_statistic(vmaxs_bt[~rmaxs_bt.mask],rmaxs_bt[~rmaxs_bt.mask],'std',10)

x_bin = (binned_mean.bin_edges[:-1]+binned_mean.bin_edges[1:])/2
y_bin = binned_mean.statistic
ax.plot(x_bin,y_bin,c='k')
ax.legend(loc='upper right',fontsize=20)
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
ax.set_ylim(ylims_sar)
plt.grid(True,color='crimson')
ax.set_xlabel('$V_{MAX} (m.s^{-1})$',fontsize=22)
ax.set_ylabel('$RMW (km)$',fontsize=22)
ax.tick_params(axis = 'both', which = 'major', labelsize = 22)
ax2.tick_params(axis = 'both', which = 'major', labelsize = 20, color='crimson', labelcolor='crimson')
ax.set_title('Best Track')
plt.tight_layout()

plt.savefig(path_save_figs+'eye_contraction_bt.png',dpi=200)
plt.close(fig)

fs_lab = 22
fs_leg = 15
sc_ms = 40
pl_ms=10
vl_lw=2.
fig,ax = plt.subplots(figsize=(10,4))

inds_hist = [np.where((vmaxs<=50.)&(rmaxs>50.)),np.where((vmaxs<=50.)&(rmaxs<=50.)),np.where(vmaxs>50.)]
names_cats_hist = ['$V_{MAX} \leq 50m.s^{-1}$,\n$RMW > 50km$','$V_{MAX} \leq 50m.s^{-1}$,\n$RMW \leq 50km$','$V_{MAX} > 50m.s^{-1}$']
colors = ['orangered','mediumorchid','indigo']
zorders = [1,1,1]
bin_every = 5
for i in range(0,len(inds_hist)):
    ax.hist(rmaxs[inds_hist[i]],bins = np.arange(vmaxs.min()-vmaxs.min()%bin_every,vmaxs.max()-vmaxs.max()%bin_every+float(bin_every),bin_every),facecolor=colors[i],\
    alpha=0.5,edgecolor='k',label=names_cats_hist[i]+', std='+'%.3f' %(np.std(rmws[inds_hist[i]]))+' (#'+str(len(inds_hist[i][0]))+')',zorder=zorders[i])
ylims = ax.get_ylim()
ax.vlines(x=50.,ymin=ylims[0],ymax=ylims[1],color='k',lw=vl_lw,linestyle='--')
ax.set_ylim(ylims)
ax.set_xlabel('RMW (km)',fontsize=fs_lab)
ax.set_ylabel('Count',fontsize=fs_lab)
ax.grid(True)
ax.tick_params(axis = 'both', which = 'major', labelsize = fs_lab)
ax.legend(fontsize=fs_leg,ncol=1)
fig.tight_layout()
fig.savefig(path_save_figs+'histograms_3_groups_rmw.png',dpi=400)
plt.close(fig)


inds_big_rmaxs = [np.where(rmaxs==ii)[0][0] for ii in np.sort(rmaxs)[::-1][0:20]]
inds_big_rmaxs = np.where((vmaxs<50)&(np.abs(rmaxs-rmaxs_bt)<1))[0]
names_big_rmaxs = np.array(data.VAR_VALUE[data.VAR_NAME=='ID'].tolist())[inds_big_rmaxs]
for ii in range(0,len(inds_big_rmaxs)):
    ind_big = inds_big_rmaxs[ii]
    fig,ax = plt.subplots(figsize=(4,4))

    cmap = mpl.cm.get_cmap('Paired')
    scat = ax.scatter(vmaxs_bt,rmaxs_bt,\
                       edgecolors='k',c='k',marker='+',s=30,label='azimuth of maximum wind',zorder=10)
    ax.scatter(vmaxs_bt[ind_big],rmaxs_bt[ind_big],marker='o',s=100,edgecolors='r',c='',zorder=11)
    #c=[cmap(float(ii)/len(wnds)) for ii in range(0,len(wnds))],
    binned_mean = scp.stats.binned_statistic(vmaxs_bt[~rmaxs_bt.mask],rmaxs_bt[~rmaxs_bt.mask],'median',10)
    binned_std = scp.stats.binned_statistic(vmaxs_bt[~rmaxs_bt.mask],rmaxs_bt[~rmaxs_bt.mask],'std',10)
    
    x_bin = (binned_mean.bin_edges[:-1]+binned_mean.bin_edges[1:])/2
    y_bin = binned_mean.statistic
    ax.plot(x_bin,y_bin,c='k')
    ax.fill_between(x_bin, y_bin-binned_std.statistic, y_bin+binned_std.statistic,color='gray',alpha=0.3)
    ax.grid(True)
    ax.set_xlabel('$V_{MAX} (m.s^{-1})$',fontsize=11.)
    ax.set_ylabel('$RMW (km)$',fontsize=11.)
    ax.set_title('Best Track',fontsize=12.)
    plt.tight_layout()
    #plt.title(names_big_rmaxs[ii],fontsize=10.)
    fig.savefig(path_save_figs+'comp_cases_large_rmw/eye_contraction_bt_'+names_big_rmaxs[ii]+'.png',dpi=200)
    plt.close(fig)
    
    fig,ax = plt.subplots(figsize=(4,4))
    
    cmap = mpl.cm.get_cmap('Paired')
    scat = ax.scatter(vmaxs,rmaxs,\
                       edgecolors='k',c='k',marker='+',s=30,label='azimuth of maximum wind',zorder=10)
    ax.scatter(vmaxs[ind_big],rmaxs[ind_big],marker='o',s=100,edgecolors='r',c='',zorder=11)
    #c=[cmap(float(ii)/len(wnds)) for ii in range(0,len(wnds))],
    binned_mean = scp.stats.binned_statistic(vmaxs,rmaxs,'median',10)
    binned_std = scp.stats.binned_statistic(vmaxs,rmaxs,'std',10)
    
    x_bin = (binned_mean.bin_edges[:-1]+binned_mean.bin_edges[1:])/2
    y_bin = binned_mean.statistic
    ax.plot(x_bin,y_bin,c='k')
    ax.fill_between(x_bin, y_bin-binned_std.statistic, y_bin+binned_std.statistic,color='gray',alpha=0.3)
    ax.grid(True)
    ax.set_xlabel('$V_{MAX} (m.s^{-1})$',fontsize=11.)
    ax.set_ylabel('$RMW (km)$',fontsize=11.)
    ax.set_title('SAR',fontsize=12.)
    plt.tight_layout()
    #plt.title(names_big_rmaxs[ii],fontsize=10.)
    fig.savefig(path_save_figs+'comp_cases_large_rmw/eye_contraction_sar_'+names_big_rmaxs[ii]+'.png',dpi=200)
    plt.close(fig)

#files_recap = []
#for k in range(0,len(inds_big_rmaxs)):
#    files_recap.append(subprocess.check_output('ls '+path_out_proc+'*/plots/'+names_big_rmaxs[k]+'/recap_extractions*.png',shell=True).split('\n')[0:-1][0])


#%%

variables_plots = np.array(['MAXWIND','RMW_AZIM_AVG','INT_RATE_D6H','INT_RATE_D6H','INT_RATE_D6H','ABS_LAT'])
variables_secondary = np.array(['RMW_AZIM_AVG','MAXWIND','MAXWIND','RMW_AZIM_AVG','ABS_LAT','MAXWIND'])
eye_limits_v = np.array(data.VAR_VALUE[data.VAR_NAME=='EYE_RADIUS'].tolist())
eyewall_limits_v = np.array(data.VAR_VALUE[data.VAR_NAME=='EYEWALL_RADIUS'].tolist())

for k in range(0,len(variables_plots)):

    varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in [variables_plots[k],variables_secondary[k]]]
    varnames_plot = [np.array(data.VAR_LONG_NAME[data.VAR_NAME == i])[0] for i in [variables_plots[k],variables_secondary[k]]]
    varlist = np.array(varlist)
    rad_scaled = radius_scaled.copy()
    radial_prof_scaled = radial_profiles_scaled.copy()
    radial_prof_scaled_radius_wind = radial_profiles_scaled_radius_wind.copy()
    radius_vect_km_scaled = radius_vectors_km_scaled.copy()

    """Plots for average radial profiles"""

    if variables_plots[k] == 'MAXWIND':
        " intensity categories "
        cats = np.array([0,17,32,42,49,58])
        labels_cats = np.array(['TD','TS','Cat. 1','Cat. 2','Cat. 3','Cat. 4 & 5'])
        colors = np.array(['lightgrey','dimgrey','green','gold','darkorange','darkred'])
        cat_name = 'intensity'
        legend = 'Category \n(Saffir-Simpson)'
    elif variables_plots[k] == 'RMW_AZIM_AVG':
        " RMW categories "
        cats = np.array([0,20,30,40])
        labels_cats = np.array(['0-20km','20-30km','30-40km','>40km'])
        cmap = mpl.cm.get_cmap('Paired')
        colors = np.array([cmap(float(ii)/len(cats)) for ii in range(0,len(cats))])
        cat_name = 'RMW_AZIM_AVG'
        legend = 'RMW categories'
    elif 'INT_RATE' in variables_plots[k]:    
        " Intensification Rate Categories "
        cats = np.array([np.nanmin(varlist[0]),-5.,5.])
        labels_cats = np.array(['<-5','-5 to 5','$\geqslant 5$'])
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
    elif variables_secondary[k] == 'RMW_AZIM_AVG':
        " RMW categories "
        cats_sec = 30.
        labels_cats_sec = np.array(['<30km','>30km'])
        cat_name_sec = 'RMW_AZIM_AVG'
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
    eye_radius_cats = [np.nanmean(eye_limits_v[inds_cat[ii]])/mean_rmws_cats[ii] for ii in range(0,len(inds_cat)) if len(inds_cat[ii])>0]
    eyewall_radius_cats = [np.nanmean(eyewall_limits_v[inds_cat[ii]])/mean_rmws_cats[ii] for ii in range(0,len(inds_cat)) if len(inds_cat[ii])>0]
    mean_mws_cats = [np.nanmean([np.nanmax(radial_prof_scaled[ii]) for ii in inds],axis=0) for inds in inds_cat if len(inds)>0]
    mean_diff_model_obs_cats =[np.nanmean(diff_model_obs[inds].data,axis=0) for inds in inds_cat if len(inds)>0] 
    diff_model_obs_quartile_1 = [np.nanquantile(diff_model_obs[inds].data,0.25,axis=0) for inds in inds_cat if len(inds)>0]
    diff_model_obs_quartile_2 = [np.nanquantile(diff_model_obs[inds].data,0.75,axis=0) for inds in inds_cat if len(inds)>0]    
    lats_cats = [np.nanmean([lats_eye[ii] for ii in inds],axis=0) for inds in inds_cat if len(inds)>0]
    V_chav_cats_mean = [cmp_chavas_profile(mean_rmws_cats[ii],mean_mws_cats[ii],lats_cats[ii])[0] for ii in range(0,len([ind for ind in inds_cat if len(ind)>0]))]
    radius_cats_mean = [cmp_chavas_profile(mean_rmws_cats[ii],mean_mws_cats[ii],lats_cats[ii])[1] for ii in range(0,len([ind for ind in inds_cat if len(ind)>0]))]
    median_profiles_cats = [np.nanmedian(radial_prof_scaled[inds],axis=0) for inds in inds_cat if len(inds)>0]
    median_profiles_qrt_1 = [np.nanquantile(radial_prof_scaled[inds],0.25,axis=0) for inds in inds_cat if len(inds)>0]
    median_profiles_qrt_2 = [np.nanquantile(radial_prof_scaled[inds],0.75,axis=0) for inds in inds_cat if len(inds)>0]
    stds_profiles_cats = [np.nanstd(radial_prof_scaled[inds],axis=0) for inds in inds_cat if len(inds)>0]
    median_rmws_cats = [np.nanmedian([radius_vect_km_scaled[ii][np.where(radial_prof_scaled[ii]==np.nanmax(radial_prof_scaled[ii]))[0][0]] for ii in inds],axis=0) for inds in inds_cat if len(inds)>0]
    median_mws_cats = [np.nanmedian([np.nanmax(radial_prof_scaled[ii]) for ii in inds],axis=0) for inds in inds_cat if len(inds)>0]
    median_diff_model_obs_cats =[np.nanmedian(diff_model_obs[inds],axis=0) for inds in inds_cat if len(inds)>0] 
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

    ls_lm_1,ls_lm_2,ms_lm,mew_lm = 's','D',12.,0.5

    for xlim in [1,2,4]:
        fig, ax = plt.subplots(figsize=(10,10))
        ylims = [0,70]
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
            ax.plot(radius_scaled,mean_profiles_cats[ii],c=colors[ii],label=labels_cats[ii]+', #'+str(len(inds_cat[ii])),\
                    lw=2,zorder=2)
            ax.plot(radius_scaled,median_profiles_qrt_1[ii],c=colors[ii],lw=1,ls='-.',zorder=2)
            ax.plot(radius_scaled,median_profiles_qrt_2[ii],c=colors[ii],lw=1,ls='-.',zorder=2)        
            ax.fill_between(radius_scaled,median_profiles_qrt_1[ii],median_profiles_qrt_2[ii],color=colors[ii],alpha=0.3,zorder=1)
            #ax.plot(radius_scaled,radial_prof_ic,c='k',lw=5,zorder=0,ls='--')
            if ii==len(inds_cat)-1:
                #ax.vlines(eye_radius_cats[ii],ymin=ylims[0],ymax=ylims[1],linewidths=1.,colors=colors[ii])
                ax.plot(eye_radius_cats[ii],np.interp(eye_radius_cats[ii],radius_scaled,radial_prof_ic),ls='',marker=ls_lm_1,mfc=colors[ii],ms=ms_lm,mec='k',mew=mew_lm,zorder=5,label='$R_{EW_{INT}}$')
                #ax.vlines(eyewall_radius_cats[ii],ymin=ylims[0],ymax=ylims[1],linewidths=1.,colors=colors[ii])
                ax.plot(eyewall_radius_cats[ii],np.interp(eyewall_radius_cats[ii],radius_scaled,radial_prof_ic),ls='',marker=ls_lm_2,mfc=colors[ii],ms=ms_lm,mec='k',mew=mew_lm,zorder=5,label='$R_{EW_{EXT}}$')
            else:
                #ax.vlines(eye_radius_cats[ii],ymin=ylims[0],ymax=ylims[1],linewidths=1.,colors=colors[ii])
                ax.plot(eye_radius_cats[ii],np.interp(eye_radius_cats[ii],radius_scaled,radial_prof_ic),ls='',marker=ls_lm_1,mfc=colors[ii],ms=ms_lm,mec='k',mew=mew_lm,zorder=5)
                #ax.vlines(eyewall_radius_cats[ii],ymin=ylims[0],ymax=ylims[1],linewidths=1.,colors=colors[ii])
                ax.plot(eyewall_radius_cats[ii],np.interp(eyewall_radius_cats[ii],radius_scaled,radial_prof_ic),ls='',marker=ls_lm_2,mfc=colors[ii],ms=ms_lm,mec='k',mew=mew_lm,zorder=5)
    #        if ii==len(inds_cat)-1:
    #            ax.plot(radius_scaled[[np.abs(radius_scaled-1.).argmin(),np.abs(radius_scaled-3.).argmin()]],mean_profiles_cats[ii][[np.abs(radius_scaled-1.).argmin(),np.abs(radius_scaled-3.).argmin()]],'^',mfc='r',ms=12,mec='k',mew=3,zorder=5,label='near-core area')
    #        else:
    #            ax.plot(radius_scaled[[np.abs(radius_scaled-1.).argmin(),np.abs(radius_scaled-3.).argmin()]],mean_profiles_cats[ii][[np.abs(radius_scaled-1.).argmin(),np.abs(radius_scaled-3.).argmin()]],'^',mfc='r',ms=12,mec='k',mew=3,zorder=5)
            ax.set_ylim(ylims)
        legend = ax.legend(fontsize='xx-large',loc='lower right',ncol=3,frameon=True,fancybox=True)
        plt.setp(legend.get_title(),fontsize='xx-large',horizontalalignment='left')
        plt.grid(True)
        plt.xlabel('R/RMW',fontsize=22)
        plt.xlim((0,xlim))
        plt.ylim(ylims)
        plt.ylabel('Azimuthally Averaged Wind Speed (m/s)',fontsize=22)
        ax.tick_params(axis = 'both', which = 'major', labelsize = 22)
        plt.savefig(path_save_figs+'avg_profile_cat_'+cat_name+'_xlim_'+str(int(ax.get_xlim()[1]))+'.png')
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
    plt.savefig(path_save_figs+'avg_profile_cat_'+cat_name+'_ic.png')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10,10))

    for ii in range(0,len(inds_cat)):
        #ax.plot(radius_scaled,mean_diff_model_obs_cats[ii],c='k',lw=3,zorder=2)
        #ax.plot(radius_scaled[mean_diff_model_obs_cats[ii].argmax()],np.max(mean_diff_model_obs_cats[ii]),marker='o',c=colors[ii],ms=8,mec='k',zorder=3)
        ax.plot(radius_scaled,mean_diff_model_obs_cats[ii],c=colors[ii],label=labels_cats[ii]+' ('+str(len(inds_cat[ii]))+' images)',lw=2,zorder=2)
        #ax.fill_between(radius_scaled,diff_model_obs_quartile_1[ii],diff_model_obs_quartile_2[ii],color=colors[ii],alpha=0.2,zorder=2)
        ax.plot(radius_scaled,diff_model_obs_quartile_1[ii],c=colors[ii],ls='--',lw=1,zorder=2)
        #ax.plot(radius_scaled[np.where(diff_model_obs_quartile_1[ii]==np.nanmax(diff_model_obs_quartile_1[ii]))[0][0]],np.nanmax(diff_model_obs_quartile_1[ii]),marker='v',c=colors[ii],ms=5,mec='k',zorder=3)
        ax.plot(radius_scaled,diff_model_obs_quartile_2[ii],c=colors[ii],ls='--',lw=1,zorder=2)
        #ax.plot(radius_scaled[np.where(diff_model_obs_quartile_2[ii]==np.nanmax(diff_model_obs_quartile_2[ii]))[0][0]],np.nanmax(diff_model_obs_quartile_2[ii]),marker='^',c=colors[ii],ms=5,mec='k',zorder=3)
        #ax.plot(radius_scaled,diff_model_obs_quartile_2[ii],ls='--',c=colors[ii],lw=2,zorder=2)
    legend = ax.legend(title = legend,fontsize='xx-large',loc='upper right',frameon=True,fancybox=True)
    plt.setp(legend.get_title(),fontsize='xx-large',horizontalalignment='left')
    plt.grid(True)
    plt.xlabel('R/RMW',fontsize=22)
    plt.xlim((0,8))
    plt.ylim((-15,15))
    plt.ylabel('Difference between Chavas model\n and observed wind speed (m/s)',fontsize=22)
    ax.tick_params(axis = 'both', which = 'major', labelsize = 22)
    plt.tight_layout()
    plt.savefig(path_save_figs+'avg_profile_cat_'+cat_name+'_difference.png',dpi=200)
    plt.close(fig)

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
    plt.savefig(path_save_figs+'std_profile_cat_'+cat_name+'_ic.png',dpi=200)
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


    if variables_secondary[k] == 'RMW_AZIM_AVG':
        " RMW categories "
        cats_sec = 50.
        labels_cats_sec = np.array(['$<50km$','$\geqslant50km$'])
        cat_name_sec = 'RMW_AZIM_AVG'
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
    colors = ['red','blue','green','gold']


    fig, ax = plt.subplots(figsize=(10,10))
    
    for ii in range(0,len(inds_sec)):
        for xlim in [1,2,5]:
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
            plt.xlim((0,xlim))
            #plt.ylim((0,70))
            plt.ylabel('Azimuthally Averaged Wind Speed (m/s)',fontsize=22)
            ax.tick_params(axis = 'both', which = 'major', labelsize = 22)
            plt.savefig(path_save_figs+'avg_profile_3groups_xlim_'+str(int(ax.get_xlim()[1]))+'.png')
            plt.close(fig)

#%%

variables_plots = np.array(['MAXWIND','RMW_AZIM_AVG','RMW_BT','RMW_AZIM_AVG','EYEWALL_GRAD','EYEWALL_GRAD_v_RK','NC_GRAD','VAR_DVDR','VAR_SHP','VAR_RMW','VAR_MW'])
legend_locs = ['upper left','upper left','upper left','upper right','upper left','upper left','upper left','upper right','upper right','upper right','upper right']
variables_short_names = ['Max. Wind','RMW_AZIM_AVG']
IDs = get_data_from_dict(data,'ID')
varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in variables_plots]
varnames_plot = [np.array(data.VAR_LONG_NAME[data.VAR_NAME == i])[0] for i in variables_plots]
varlist = np.array(varlist)
rad_scaled = radius_scaled.copy()
radial_prof_scaled = radial_profiles_scaled.copy()
radial_prof_scaled_radius_wind = radial_profiles_scaled_radius_wind.copy()
radius_vect_km_scaled = radius_vectors_km_scaled.copy()
log_scale_y = ['VAR_' in i for i in variables_plots]
do_plot_indiv_cases = True
## Standardize data
#for ii in range(6,len(varlist)):
#    varlist[ii] = varlist[ii]/np.max(varlist[ii])

" Plots for average values of Inner-core radial gradient "

if deal_outl == 1:
    varlist = np.delete(varlist,exclude_IDs,1)
    radial_prof_scaled = np.delete(radial_prof_scaled,exclude_IDs,0)
    radial_prof_scaled_radius_wind = np.delete(radial_prof_scaled_radius_wind,exclude_IDs,0)
    radius_vect_km_scaled = np.delete(radius_vect_km_scaled,exclude_IDs,0)
    IDs = np.delete(IDs,exclude_IDs,0)

if (variables_plots[0] == 'MAXWIND')|(variables_plots[0] == 'MAXWIND_AZIM_AVG'):
    " intensity categories "
    cats = np.array([0,17,32,42,49,58,70])
    labels_cats = np.array(['TD','TS','Cat. 1','Cat. 2','Cat. 3','Cat. 4', 'Cat. 5'])
    colors = np.array(['deepskyblue','aqua','lightblue','gold','darkorange','orangered','firebrick'])
    cat_name = 'intensity'
    legend = 'Category \n(Saffir-Simpson)'
elif variables_plots[0] == 'RMW_AZIM_AVG':
    " RMW categories "
    cats = np.array([0,20,30,40])
    labels_cats = np.array(['0-20km','20-30km','30-40km','>40km'])
    cmap = mpl.cm.get_cmap('Paired')
    colors = np.array([cmap(float(ii)/len(cats)) for ii in range(0,len(cats))])
    cat_name = 'RMW_AZIM_AVG'
    legend = 'RMW categories'
elif 'INT_RATE' in variables_plots[0]:
    " Intensification Rate Categories "
    cats = np.array([np.nanmin(varlist[0]),-5.,5.])
    labels_cats = np.array(['<-5','-5 to 5','$\geqslant 5$'])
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
    cats_sec = 50.
    labels_cats_sec = np.array(['$<50$km','$\geqslant50$km'])
    cat_name_sec = 'RMW_AZIM_AVG'
    legend_sec = 'RMW categories'
elif variables_plots[1] == 'ABS_LAT':
    " Absolute latitude categories "
    cats_sec = 20.
    labels_cats_sec = np.array(['< 20', '> 20'])
    cat_name_sec = 'abs_latitude'
    legend_sec = 'Absolute latitude (deg)'

inds_cat = []
labs_cat = []
absc_cat = []
for i in range(0,len(cats)):
    if i < len(cats)-1:
        if len(np.where((varlist[0] > cats[i]) & (varlist[0] <= cats[i+1]))[0])>0:
            inds_cat.append(np.where((varlist[0] > cats[i]) & (varlist[0] <= cats[i+1]))[0])
            labs_cat.append(labels_cats[i])
            absc_cat.append((cats[i]+cats[i+1])/2.)
    else:
        if len(np.where(varlist[0] > cats[i])[0])>0:
            inds_cat.append(np.where(varlist[0] > cats[i])[0])
            labs_cat.append(labels_cats[i])
            absc_cat.append((cats[i]+varlist[0].max())/2.)

inds_sec = []
names_inds_sec = []
#        names_inds_sec.extend([variables_plots[0]+' '+labs_cat[i]+', '+variables_plots[1]+labels_cats_sec[0],variables_plots[0]+' '+labs_cat[i]+', '+variables_plots[1]+labels_cats_sec[1]])
for i in range(0,len(inds_cat)):
    names_inds_sec.append([varnames_plot[0]+' '+labs_cat[i]+', '+varnames_plot[1]+labels_cats_sec[0],varnames_plot[0]+' '+labs_cat[i]+', '+varnames_plot[1]+labels_cats_sec[1]])
    inds_sec.append([np.where((varlist[1] < cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0],
                     np.where((varlist[1] >= cats_sec) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0]])
inds_sec = np.array(inds_sec)


mean_maxwnds_cats = [np.nanmedian(varlist[0][inds],axis=0) for inds in inds_cat if len(inds)>0]
mean_rmws_cats = [np.nanmedian(varlist[1][inds],axis=0) for inds in inds_cat if len(inds)>0]

absc_cats_0 = [absc_cat[i] for i in range(0,len(inds_sec)) if len(inds_sec[i,0])>5]
mean_maxwnds_cats_0 = [np.nanmedian(varlist[0][inds],axis=0) for inds in inds_sec[:,0] if len(inds)>5]
mean_rmws_cats_0 = [np.nanmedian(varlist[1][inds],axis=0) for inds in inds_sec[:,0] if len(inds)>5]

absc_cats_1 = [absc_cat[i] for i in range(0,len(inds_sec)) if len(inds_sec[i,1])>5]
mean_maxwnds_cats_1 = [np.nanmedian(varlist[0][inds],axis=0) for inds in inds_sec[:,1] if len(inds)>5]
mean_rmws_cats_1 = [np.nanmedian(varlist[1][inds],axis=0) for inds in inds_sec[:,1] if len(inds)>5]


for i in range(3,len(variables_plots)):
    
    mean_cats =  np.array([np.nanmedian(varlist[i][inds]) for inds in inds_cat if len(inds)>0])
    mean_cats_0 =  np.array([np.nanmedian(varlist[i][inds],axis=0) for inds in inds_sec[:,0] if len(inds)>5])
    mean_cats_1 =  np.array([np.nanmedian(varlist[i][inds],axis=0) for inds in inds_sec[:,1] if len(inds)>5])
    type_mean='median'


    qrt1_cats = np.array([np.nanquantile(varlist[i][inds],0.25,axis=0) for inds in inds_cat if len(inds)>0])
    qrt1_cats_0 = np.array([np.nanquantile(varlist[i][inds],0.25,axis=0) for inds in inds_sec[:,0] if len(inds)>5])
    qrt1_cats_1 = np.array([np.nanquantile(varlist[i][inds],0.25,axis=0) for inds in inds_sec[:,1] if len(inds)>5])
    qrt2_cats = np.array([np.nanquantile(varlist[i][inds],0.75,axis=0) for inds in inds_cat if len(inds)>0])
    qrt2_cats_0 = np.array([np.nanquantile(varlist[i][inds],0.75,axis=0) for inds in inds_sec[:,0] if len(inds)>5])
    qrt2_cats_1 = np.array([np.nanquantile(varlist[i][inds],0.75,axis=0) for inds in inds_sec[:,1] if len(inds)>5])
    std_cats = np.array([np.nanstd(varlist[i][inds],axis=0) for inds in inds_cat if len(inds)>0])
    
    fs=7
    
    fs_lab = 18
    fs_leg = 13
    sc_ms = 12
    pl_ms=8
    fig,ax = plt.subplots(figsize=(fs,fs))
    
    ax.scatter(varlist[0][varlist[1] < cats_sec],varlist[i][varlist[1] < cats_sec],marker='o',s=sc_ms,linewidths=1.,\
               edgecolors='indigo',c='',label='samples ('+varnames_plot[1]+labels_cats_sec[0]+')')
    ax.scatter(varlist[0][varlist[1] >= cats_sec],varlist[i][varlist[1] >= cats_sec],marker='o',s=sc_ms,linewidths=1.,\
               edgecolors='orangered',c='',label='samples ('+varnames_plot[1]+labels_cats_sec[1]+')')
    ax.plot(absc_cats_0,mean_cats_0,'-o',ms=pl_ms,c='indigo',label=type_mean+' ('+varnames_plot[1]+labels_cats_sec[0]+')')
    ax.plot(absc_cats_1,mean_cats_1,'-o',ms=pl_ms,c='orangered',label=type_mean+' ('+varnames_plot[1]+labels_cats_sec[1]+')')
    ax.fill_between(absc_cats_0, qrt1_cats_0, qrt2_cats_0,color='indigo',alpha=0.3)
    ax.fill_between(absc_cats_1, qrt1_cats_1, qrt2_cats_1,color='orangered',alpha=0.3)
    if log_scale_y[i]:
        ax.set_yscale('log')
    ax.set_ylim((np.nanmin(varlist[i]),np.nanmax(varlist[i])))
    ax.set_xlabel(varnames_plot[0],fontsize=fs_lab)
    ax.set_ylabel(varnames_plot[i],fontsize=fs_lab)
    ax.grid(True)
    legend = ax.legend(fontsize=fs_leg,loc=legend_locs[i],frameon=True,fancybox=True)
    ax.tick_params(axis = 'both', which = 'major', labelsize = fs_lab)
    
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
    ax2.spines['bottom'].set_position(('outward', 90*fs/10.))
    ax2.set_xlabel('Category (Saffir-Simpson scale)',fontsize=fs_lab-2,color='crimson')
    ax2.tick_params(axis = 'both',which ='major',labelsize=fs_lab, color='crimson', labelcolor='crimson')
    ax2.set_xlim(ax.get_xlim())
    plt.grid(True,color='crimson')
    plt.tight_layout()
    plt.savefig(path_save_figs+'distrib_'+variables_plots[i]+'_v_'+variables_plots[0]+'_2groups.png',dpi=400)
    plt.close(fig)

    fig,ax = plt.subplots(figsize=(fs,fs))
    
    ax.scatter(varlist[0],varlist[i],marker='o',s=sc_ms,linewidths=1.,\
               edgecolors='k',c='')
    ax.plot(absc_cat,mean_cats,'-o',ms=pl_ms,c='k')
    ax.fill_between(absc_cat, qrt1_cats, qrt2_cats,color='grey',alpha=0.3)
    if log_scale_y[i]:
        ax.set_yscale('log')
    ax.set_ylim((np.nanmin(varlist[i]),np.nanmax(varlist[i])))
    ax.set_xlabel(varnames_plot[0],fontsize=fs_lab)
    ax.set_ylabel(varnames_plot[i],fontsize=fs_lab)
    ax.grid(True)
    legend = ax.legend(fontsize=fs_leg,loc=legend_locs[i],frameon=True,fancybox=True)
    ax.tick_params(axis = 'both', which = 'major', labelsize = fs_lab)
    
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
    ax2.spines['bottom'].set_position(('outward', 90*fs/10.))
    ax2.set_xlabel('Category (Saffir-Simpson scale)',fontsize=fs_lab-2,color='crimson')
    ax2.tick_params(axis = 'both',which ='major',labelsize=fs_lab, color='crimson', labelcolor='crimson')
    ax2.set_xlim(ax.get_xlim())
    plt.grid(True,color='crimson')
    plt.tight_layout()
    plt.savefig(path_save_figs+'distrib_'+variables_plots[i]+'_v_'+variables_plots[0]+'.png',dpi=400)
    plt.close(fig)    
    
    if i==3:
        fs=10
    
        fs_lab = 26
        fs_leg = 17
        sc_ms = 40
        pl_ms=13 
        fig,axs = plt.subplots(figsize=(fs+2,fs))
        plt.axis('off')
        gs = mpl.gridspec.GridSpec(nrows=1,ncols=5)
        ax = fig.add_subplot(gs[0:1,0:4])
        vmaxs = varlist[0]
        rmaxs = varlist[1]
        inds_hist = [np.where((vmaxs<=50.)&(rmaxs>50.)),np.where((vmaxs<=50.)&(rmaxs<=50.)),np.where(vmaxs>50.)]
        names_cats_hist = ['$V_{MAX} \leq 50m.s^{-1}$,\n$RMW > 50km$','$V_{MAX} \leq 50m.s^{-1}$,\n$RMW \leq 50km$','$V_{MAX} > 50m.s^{-1}$']
        names_cats_hist = ['moderate & large','moderate & small','intense & small']
        colors = ['orangered','mediumorchid','indigo']
#        handles = []
#        labels = []
        for ii in range(0,len(inds_hist)):
            scat = ax.scatter(vmaxs[inds_hist[ii]],rmaxs[inds_hist[ii]],\
                   edgecolors='k',c=colors[ii],alpha=0.7,linewidths=0.2,marker='o',s=sc_ms,label=names_cats_hist[ii],zorder=10)
#            handles.extend(scat)
#            labels.extend(names_cats_hist[ii])
#        ax.plot(varlist[0],varlist[i],'+',c='gray',label='samples')
        mean_pl = ax.plot(absc_cat,mean_cats,'-o',ms=pl_ms,c='k',label='median values\n by category')
#        handles.extend(mean_pl[0])
#        labels.extend('average values\n by category')
        #ax.fill_between(mean_maxwnds_cats, qrt1_cats, qrt2_cats,color='gray',alpha=0.3,label='quartiles by category')
        std_pl = ax.fill_between(absc_cat, mean_cats-std_cats, mean_cats+std_cats,color='gray',alpha=0.3,label='Standard deviation\n by category')
#        handles.extend(std_pl[0])
#        labels.extend('average values\n by category')
        xlims = ax.get_xlim()
        for ii in range(1,len(cats)-1):
            ax.hlines(y=mean_cats[ii-1],xmin=cats[ii],xmax=cats[ii+1],linewidths=0.8,linestyles='--',color='k')
        ax.hlines(y=mean_cats[-1],xmin=cats[-1],xmax=xlims[1],linewidths=0.8,linestyles='--',color='k')
        ax.set_xlim(xlims)
        ax.tick_params(axis = 'both', which = 'major', labelsize = fs_lab)
        
        if log_scale_y[i]:
            ax.set_yscale('log')
        ax.set_xlabel(varnames_plot[0],fontsize=fs_lab)
        ax.set_ylabel(varnames_plot[i],fontsize=fs_lab)
        ylims = ax.get_ylim()
        ax.grid(True)
        handles,labels = ax.get_legend_handles_labels()
            #
        handles = [handles[0], handles[4], handles[1],handles[2], handles[3]]
        labels = [labels[0], labels[4], labels[1],labels[2], labels[3]]
        legend = ax.legend(handles,labels,fontsize=fs_leg,loc=legend_locs[i],frameon=True,fancybox=True)
        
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
        ax2.spines['bottom'].set_position(('outward', 70*fs/10.))
        ax2.set_xlabel('Category (Saffir-Simpson scale)',fontsize=fs_lab,color='crimson')
        ax2.tick_params(axis = 'both', which = 'major', labelsize=fs_lab, color='crimson', labelcolor='crimson')
        ax2.set_xlim(ax.get_xlim())
        plt.grid(True,color='crimson')
        
        ax3 = fig.add_subplot(gs[0:1,4:5]) 
        zorders = [1,1,1]
        bin_every = 5
        for ii in range(0,len(inds_hist)):
            hist = ax3.hist(rmaxs[inds_hist[ii]],bins = np.arange(rmaxs.min()-rmaxs.min()%bin_every,\
                     rmaxs.max()-rmaxs.max()%bin_every+float(bin_every),bin_every),facecolor=colors[ii],\
            alpha=0.5,edgecolor='k',orientation='horizontal',zorder=zorders[ii])
            #,label=names_cats_hist[i]+', std='+'%.3f' %(np.std(rmws[inds_hist[i]]))+' (#'+str(len(inds_hist[i][0]))+')',\
            #zorder=zorders[i])
        xlims = ax3.get_xlim()
        ax3.hlines(y=50.,xmin=xlims[0],xmax=xlims[1],color='k',lw=1.,linestyle='--')
        ax3.set_xlim(xlims)
        ax3.set_ylim(ylims)
        ax3.set_ylabel('RMW (km)',fontsize=fs_lab)
        ax3.set_xlabel('Count',fontsize=fs_lab)
        ax3.grid(True)
        ax3.tick_params(axis = 'both', which = 'major', labelsize = fs_lab)
        ax3.yaxis.tick_right()
        ax3.yaxis.set_label_position("right")
        
        plt.tight_layout()
        plt.savefig(path_save_figs+'distrib_'+variables_plots[i]+'_v_'+variables_plots[0]+'.png',dpi=400)
        plt.close(fig)
        
        if do_plot_indiv_cases : 
            fs=10
            fs_leg = 18
            fs_lab = 22
            IDs_idv = ['S1A_EW_OWIM_CM_20190706T030714_20190706T030900_027991_03292B',\
                       'S1A_EW_OWIM_CM_20190216T072052_20190216T072256_025951_02E3FF',\
                       'S1A_EW_OWIM_CM_20181009T142906_20181009T143110_024060_02A122',\
                       'RS2__OWI_CM_20170804T211741_20170804T211857_50325_0B25E',\
                       'S1A_EW_OWIM_CM_20190329T140231_20190329T140436_026553_02F9EC']
            labels_idv = ['B','C','D','E','F']
            
            fig,ax = plt.subplots(figsize=(fs,fs))            
            vmaxs = varlist[0]
            rmaxs = varlist[1]
            rmaxs_bt = varlist[2]
            inds_hist = [np.where((vmaxs<=50.)&(rmaxs>50.)),np.where((vmaxs<=50.)&(rmaxs<=50.)),np.where(vmaxs>50.)]
            names_cats_hist = ['$V_{MAX} \leq 50m.s^{-1}$,\n$RMW > 50km$','$V_{MAX} \leq 50m.s^{-1}$,\n$RMW \leq 50km$','$V_{MAX} > 50m.s^{-1}$']
            colors = ['orangered','mediumorchid','indigo']
    #        handles = []
    #        labels = []
            for ii in range(0,len(inds_hist)):
                scat = ax.scatter(vmaxs[inds_hist[ii]],rmaxs[inds_hist[ii]],\
                       edgecolors='k',c=colors[ii],alpha=0.7,linewidths=0.2,marker='o',s=sc_ms,label=names_cats_hist[ii],zorder=10)
    #            handles.extend(scat)
    #            labels.extend(names_cats_hist[ii])
    #        ax.plot(varlist[0],varlist[i],'+',c='gray',label='samples')
            mean_pl = ax.plot(absc_cat,mean_cats,'-o',ms=pl_ms,c='k',label='median values\n by category')
    #        handles.extend(mean_pl[0])
    #        labels.extend('average values\n by category')
            #ax.fill_between(mean_maxwnds_cats, qrt1_cats, qrt2_cats,color='gray',alpha=0.3,label='quartiles by category')
            std_pl = ax.fill_between(absc_cat, mean_cats-std_cats, mean_cats+std_cats,color='gray',alpha=0.3,label='Standard deviation\n by category')
    #        handles.extend(std_pl[0])
    #        labels.extend('average values\n by category')
            for ii in range(0,len(IDs_idv)):
                ind_idv = np.where(IDs==IDs_idv[ii])
                if len(ind_idv[0])>0:
                    ax.scatter(vmaxs[ind_idv],rmaxs[ind_idv],c='',edgecolors='r',marker='s',s=2*sc_ms)
                    ax.annotate(labels_idv[ii],xy=(vmaxs[ind_idv],rmaxs[ind_idv]),xytext=(vmaxs[ind_idv]+1,rmaxs[ind_idv]+1),\
                                fontsize=fs_lab,bbox=dict(facecolor='w', alpha=0.5))
            xlims = ax.get_xlim()
            for ii in range(1,len(cats)-1):
                ax.hlines(y=mean_cats[ii-1],xmin=cats[ii],xmax=cats[ii+1],linewidths=0.8,linestyles='--',color='k')
            ax.hlines(y=mean_cats[-1],xmin=cats[-1],xmax=xlims[1],linewidths=0.8,linestyles='--',color='k')
            ylims = ax.get_ylim()
            ax.set_xlim(xlims)
            ax.tick_params(axis = 'both', which = 'major', labelsize = fs_lab)
            
            if log_scale_y[i]:
                ax.set_yscale('log')
            ax.set_xlabel(varnames_plot[0],fontsize=fs_lab)
            ax.set_ylabel(varnames_plot[i],fontsize=fs_lab)
            ax.grid(True)
            handles,labels = ax.get_legend_handles_labels()
                #
            handles = [handles[0], handles[4], handles[1],handles[2], handles[3]]
            labels = [labels[0], labels[4], labels[1],labels[2], labels[3]]
            legend = ax.legend(handles,labels,fontsize=fs_leg-3,loc=legend_locs[i],frameon=True,fancybox=True)
            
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
            ax2.spines['bottom'].set_position(('outward', 70*fs/10.))
            ax2.set_xlabel('Category (Saffir-Simpson scale)',fontsize=fs_lab,color='crimson')
            ax2.tick_params(axis = 'both', which = 'major', labelsize=fs_lab, color='crimson', labelcolor='crimson')
            ax2.set_xlim(ax.get_xlim())
            plt.grid(True,color='crimson')
            #ax3.legend(fontsize=fs_leg,ncol=1)
            fig.tight_layout()
            plt.savefig(path_save_figs+'distrib_'+variables_plots[i]+'_v_'+variables_plots[0]+'+indiv_cases.png',dpi=400)
            plt.close(fig) 


#%%

lab_x = ['MAXWIND','MAXWIND','INT_RATE_D6H_6HB','INT_RATE_D6H_6HB','INT_RATE_D6H_6HB','INT_RATE_D6H_6HB',\
         'INT_RATE_D6H_6HB','INT_RATE_D6H_6HB','INT_RATE_D6H_6HB','INT_RATE_D6H_6HB','INT_RATE_D6H_6HB','INT_RATE_D6H_6HB']
lab_y = ['INT_RATE_D6H','INT_RATE_D6H','INT_RATE_D6H_6HA','INT_RATE_D6H_6HA','INT_RATE_D6H_6HA','INT_RATE_D6H_6HA',\
         'INT_RATE_D6H_6HA','INT_RATE_D6H_6HA','INT_RATE_D6H_6HA','INT_RATE_D6H_6HA','INT_RATE_D6H_6HA','INT_RATE_D6H_6HA']
lab_c = ['NC_GRAD','EYEWALL_GRAD_v_RK','VAR_EXP_MW_LOW','VAR_EXP_MW_MID','VAR_EXP_MW_HIGH','VAR_EXP_DVDR_LOW',\
         'VAR_EXP_DVDR_MID','VAR_EXP_DVDR_HIGH','VAR_SHP','VAR_DVDR','VAR_MW','VAR_RMW']
log_sc = np.ones(len(lab_c),dtype=np.bool)
#log_sc[[1]] = 0
fs_lab = 10
dn_m=15
dn_i=15
dn_b=10
nlev_i=20

levs=np.zeros(len(lab_x)).tolist()
levs[0]=[0.05,0.075,0.1,0.125,0.15,0.2,0.25,0.5,0.75,1.5,2.,3.,4.,6.,8.]
levs[1]=[0.05,0.1,0.15,0.25,0.5,1.,2.]

for k in range(0,len(lab_x)):
    var_x = get_data_from_dict(data,lab_x[k])
    var_y = get_data_from_dict(data,lab_y[k])
    var_c = get_data_from_dict(data,lab_c[k])
    [var_x,var_y,var_c] = rm_inds_nan_inf([var_x,var_y,var_c])
    fig = plt.figure(figsize=(5,5))
    ax = fig.add_subplot(111)
    if levs[k]!=0.:
        levels=np.logspace(np.nanmin(var_c),np.nanmax(var_c),10)
        cmap = mpl.cm.get_cmap('rainbow',len(levels))
    else:
        levels = np.linspace(np.nanmin(var_c),np.nanmax(var_c),nlev_i)
        cmap = mpl.cm.get_cmap('rainbow')
    if log_sc[k]:
        if any(var_c<0):
            var_c-=np.min(var_c)
            var_c[var_c==0.]=np.nan
        scat=ax.scatter(var_x,var_y,c=var_c,cmap=cmap,s=80,edgecolors='k',alpha=0.7,linewidths=0.5,marker='o',\
                        norm=mpl.colors.LogNorm(vmin=np.nanmin(var_c), vmax=np.nanmax(var_c)))
    else:
        scat=ax.scatter(var_x,var_y,c=var_c,vmin=np.nanmin(var_c),vmax=np.nanmax(var_c),cmap=cmap,s=80,edgecolors='k',alpha=0.7,linewidths=0.5,marker='o')
    xlims = ax.get_xlim()
    ylims = ax.get_ylim()
    if k<2:

        xv_m = np.linspace(xlims[0],xlims[1],dn_m)
        yv_m = np.linspace(ylims[0],ylims[1],dn_m)

        xv_i = np.linspace(xlims[0],xlims[1],dn_i)
        yv_i = np.linspace(ylims[0],ylims[1],dn_i)

    else:

        xv_m = np.linspace(xlims[0],xlims[1],dn_m)
        yv_m = np.linspace(ylims[0],ylims[1],dn_m)

        xv_i = np.linspace(xlims[0],xlims[1],dn_i)
        yv_i = np.linspace(ylims[0],ylims[1],dn_i)

    X_m,Y_m = np.meshgrid(xv_m,yv_m)
    X_i,Y_i = np.meshgrid(xv_i,yv_i)
    cnt_mean_c = mean_z_to_grid(var_x,var_y,var_c,X_m,Y_m)
    cnt_interp_c = interp_z_to_grid(X_m[~np.isnan(cnt_mean_c)].ravel(),Y_m[~np.isnan(cnt_mean_c)].ravel(),cnt_mean_c[~np.isnan(cnt_mean_c)].ravel(),X_i,Y_i,method='nearest')
    bins_x = np.linspace(xlims[0],xlims[1],dn_b)
    corrs_bins_x = bins_x.copy()*0.
    for bn in range(0,len(bins_x)-1):
        corrs_bins_x[bn] = crosscorr(var_y[(var_x>=bins_x[bn])&(var_x<bins_x[bn+1])],\
                    var_c[(var_x>=bins_x[bn])&(var_x<bins_x[bn+1])])*100.
#    ax2.set_ylim((-max(np.abs(np.nanmin(corrs_bins_x)),np.abs(np.nanmax(corrs_bins_x))),\
#                  max(np.abs(np.nanmin(corrs_bins_x)),np.abs(np.nanmax(corrs_bins_x)))))
#    if log_sc[k]:
#        cnt = ax.pcolormesh(X_m,Y_m,cnt_mean_c,cmap=cmap,norm=mpl.colors.LogNorm(vmin=np.nanmin(var_c), vmax=np.nanmax(var_c)),zorder=0)
#    else:
#        cnt = ax.pcolormesh(X_m,Y_m,cnt_mean_c,vmin=np.nanmin(var_c),vmax=np.nanmax(var_c),cmap=cmap,zorder=0)        
#    if log_sc[k]:
#        cnt=ax.contourf(X_i,Y_i,cnt_interp_c,cmap=cmap,levels=levels,\
#                        norm=mpl.colors.LogNorm(vmin=np.nanmin(var_c), vmax=np.nanmax(var_c)),zorder=0)
#    else:
#        cnt=ax.contourf(X_i,Y_i,cnt_interp_c,cmap=cmap,levels=levels,\
#                        vmin=np.nanmin(var_c), vmax=np.nanmax(var_c),zorder=0)
    ax.set_xlim(xlims)
    ax.set_ylim(ylims)
    ax.grid(True)
    ax.set_xlabel(get_long_label(lab_x[k],data),fontsize=fs_lab)
    ax.set_ylabel(get_long_label(lab_y[k],data),fontsize=fs_lab)
    if 'INT_RATE' in lab_y[k]:
        ax.set_ylabel('Intensification rate ($m.s^{-1}.day^{-1}$)')

    #divider = make_axes_locatable(ax)
    #cax = divider.append_axes("right", size = "2%", pad=0.4)
    cbar = fig.colorbar(scat,pad=0.,aspect=50)
    cbar.ax.set_ylabel(get_long_label(lab_c[k],data),fontsize=fs_lab)
    cbar.ax.tick_params(labelsize=fs_lab)
#    ax2 = ax.twinx()
#    ax2.plot(bins_x[0:-1]+np.mean(np.diff(bins_x))/2.,corrs_bins_x[0:-1],'-s',c='k',lw=0.5,ms=5,label='Y/Z cross-correlation for X bins')
#    for bn in range(0,len(bins_x)-1):
#        ax2.vlines(x=bins_x[bn],ymin=-100,ymax=100,color='k',lw=0.3,zorder=1)
#        ax2.hlines(y=corrs_bins_x[bn],xmin=bins_x[bn],xmax=bins_x[bn+1],color='k',linewidths=0.8,linestyles='dashed',zorder=5)
#    ax2.set_ylabel('Cross-correlation (%)',fontsize=fs_lab)
#    ax2.legend(loc='lower left',fontsize=fs_lab-1)
#    ax2.set_ylim((-100,100))
    ax.set_title('Cross-correlations: '+'%.2f' %(crosscorr(var_x,var_c))+' (X/Z), '+'%.2f' %(crosscorr(var_y,var_c))+' (Y/Z)',fontsize=fs_lab)
    plt.setp(ax.get_xticklabels(), fontsize=fs_lab)
    plt.setp(ax.get_yticklabels(), fontsize=fs_lab)
    plt.setp(ax2.get_xticklabels(), fontsize=fs_lab)
    plt.setp(ax2.get_yticklabels(), fontsize=fs_lab)
    fig.tight_layout()
    plt.savefig(path_save_figs+'scatter_'+lab_x[k]+'_'+lab_y[k]+'_'+lab_c[k]+'.png',dpi=400)
    plt.close(fig)
    

#%%
    

variables_plots = np.array(['INT_RATE_D6H','MAXWIND','RMW_AZIM_AVG','RMW_AZIM_AVG','EYEWALL_GRAD','EYEWALL_GRAD_v_RK','NC_GRAD','VAR_YSLP','VAR_SHP','VAR_RMW','VAR_MW'])
legend_locs = ['upper left','upper left','upper left','upper left','upper left','upper left','upper left','upper left','upper right','upper right','upper left']
variables_short_names = ['Int. rate','Vmax','RMW']
varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in variables_plots]
varnames_plot = [np.array(data.VAR_LONG_NAME[data.VAR_NAME == i])[0] for i in variables_plots]
varlist = np.array(varlist)
rad_scaled = radius_scaled.copy()
radial_prof_scaled = radial_profiles_scaled.copy()
radial_prof_scaled_radius_wind = radial_profiles_scaled_radius_wind.copy()
radius_vect_km_scaled = radius_vectors_km_scaled.copy()

## Standardize data
#for ii in range(6,len(varlist)):
#    varlist[ii] = varlist[ii]/np.max(varlist[ii])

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
elif variables_plots[0] == 'RMW_AZIM_AVG':
    " RMW categories "
    cats = np.array([0,20,30,40])
    labels_cats = np.array(['0-20km','20-30km','30-40km','>40km'])
    cmap = mpl.cm.get_cmap('Paired')
    colors = np.array([cmap(float(ii)/len(cats)) for ii in range(0,len(cats))])
    cat_name = 'RMW_AZIM_AVG'
    legend = 'RMW categories'
elif 'INT_RATE' in variables_plots[0]:
    " Intensification Rate Categories "
    cats = np.array([np.nanmin(varlist[0]),-5.,5.])
    labels_cats = np.array(['<-5','-5 to 5','$\geqslant 5$'])
    cmap = mpl.cm.get_cmap('RdYlBu')
    colors = np.array([cmap((float(ii)/(len(labels_cats)))/(float(len(labels_cats)-1)/len(labels_cats))) for ii in range(0,(len(labels_cats)))])
    cat_name = 'int_rate'
    legend = 'Intensification Rate \n(m/s/day)'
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

if (variables_plots[1] == 'MAXWIND'):
    " intensity categories "
    cats_sec = 50.
    labels_cats_sec = np.array(['<Cat.3',' \geqslant Cat.3'])
    cat_name_sec = 'intensity'
    legend_sec = 'Category \n(Saffir-Simpson)'
elif (variables_plots[1] == 'RMW_AZIM_AVG')|(variables_plots[1] == 'RMW_AZIM_AVG'):
    " RMW categories "
    cats_sec = 50.
    labels_cats_sec = np.array(['<50km',' \geqslant 50km'])
    cat_name_sec = 'RMW'
    legend_sec = 'RMW categories'
elif variables_plots[1] == 'ABS_LAT':
    " Absolute latitude categories "
    cats_sec = 20.
    labels_cats_sec = np.array(['<20', '>20'])
    cat_name_sec = 'abs_latitude'
    legend_sec = 'Absolute latitude (deg)'

if (variables_plots[2] == 'RMW_AZIM_AVG'):
    " RMW categories "
    cats_sec_2 = 50.
    labels_cats_sec_2 = np.array(['<50km',' \geqslant 50km'])
    cat_name_sec_2 = 'RMW_AZIM_AVG'
    legend_sec_2 = 'RMW categories'   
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
names_inds_sec = []
#        names_inds_sec.extend([variables_plots[0]+' '+labs_cat[i]+', '+variables_plots[1]+labels_cats_sec[0],variables_plots[0]+' '+labs_cat[i]+', '+variables_plots[1]+labels_cats_sec[1]])
for i in range(0,len(inds_cat)):
    names_inds_sec.append(['$'+variables_short_names[1]+labels_cats_sec[0]+', '+variables_short_names[2]+labels_cats_sec_2[1]+'$',
                           '$'+variables_short_names[1]+labels_cats_sec[0]+', '+variables_short_names[2]+labels_cats_sec_2[0]+'$',
                           '$'+variables_short_names[1]+labels_cats_sec[1]+', '+variables_short_names[2]+labels_cats_sec_2[0]+'$',
                           '$'+variables_short_names[1]+labels_cats_sec[1]+', '+variables_short_names[2]+labels_cats_sec_2[1]+'$'])
    inds_sec.append([np.where((varlist[1]<cats_sec) & (varlist[2]>=cats_sec_2) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0],
                     np.where((varlist[1]<cats_sec) & (varlist[2]<cats_sec_2) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0],
                     np.where((varlist[1]>=cats_sec) & (varlist[2]<cats_sec_2) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0],
                     np.where((varlist[1]>=cats_sec) & (varlist[2]>=cats_sec_2) & ([ii in inds_cat[i] for ii in np.arange(0,len(varlist[1]))]))[0],
                     ])
inds_sec = np.array(inds_sec)


mean_maxwnds_cats = np.array([np.nanmean(varlist[0][inds],axis=0) for inds in inds_cat if len(inds)>0])
mean_rmws_cats = np.array([np.nanmedian(varlist[1][inds],axis=0) for inds in inds_cat if len(inds)>0])

mean_absc_cats_0 = np.array([np.nanmean(varlist[0][inds],axis=0) for inds in inds_sec[:,0] if len(inds)>5])

mean_absc_cats_1 = np.array([np.nanmean(varlist[0][inds],axis=0) for inds in inds_sec[:,1] if len(inds)>5])

mean_absc_cats_2 = np.array([np.nanmean(varlist[0][inds],axis=0) for inds in inds_sec[:,2] if len(inds)>5])

mean_absc_cats_3 = np.array([np.nanmean(varlist[0][inds],axis=0) for inds in inds_sec[:,3] if len(inds)>5])


for i in range(3,len(variables_plots)):
    
    mean_cats =  np.array([np.nanmean(varlist[i][inds]) for inds in inds_cat if len(inds)>0])
    qrt1_cats = np.array([np.nanquantile(varlist[i][inds],0.25,axis=0) for inds in inds_cat if len(inds)>0])
    qrt2_cats = np.array([np.nanquantile(varlist[i][inds],0.75,axis=0) for inds in inds_cat if len(inds)>0])

    mean_cats_0 = np.array([np.nanmean(varlist[i][inds],axis=0) for inds in inds_sec[:,0] if len(inds)>5])
    qrt1_cats_0 = np.array([np.nanquantile(varlist[i][inds],0.25,axis=0) for inds in inds_sec[:,0] if len(inds)>5])
    qrt2_cats_0 = np.array([np.nanquantile(varlist[i][inds],0.75,axis=0) for inds in inds_sec[:,0] if len(inds)>5])
    inds_cats_0 = np.array([ii for ii in range(0,len(inds_sec[:,0])) if len(inds_sec[:,0][ii])>5])
    nb_smp_0 = np.array([len(inds) for inds in inds_sec[:,0] if len(inds)>5])

    mean_cats_1 =  np.array([np.nanmean(varlist[i][inds],axis=0) for inds in inds_sec[:,1] if len(inds)>5])
    qrt1_cats_1 = np.array([np.nanquantile(varlist[i][inds],0.25,axis=0) for inds in inds_sec[:,1] if len(inds)>5])
    qrt2_cats_1 = np.array([np.nanquantile(varlist[i][inds],0.75,axis=0) for inds in inds_sec[:,1] if len(inds)>5])
    inds_cats_1 = np.array([ii for ii in range(0,len(inds_sec[:,1])) if len(inds_sec[:,1][ii])>5])
    nb_smp_1 = np.array([len(inds) for inds in inds_sec[:,1] if len(inds)>5])

    mean_cats_2 =  np.array([np.nanmean(varlist[i][inds],axis=0) for inds in inds_sec[:,2] if len(inds)>5])
    qrt1_cats_2 = np.array([np.nanquantile(varlist[i][inds],0.25,axis=0) for inds in inds_sec[:,2] if len(inds)>5])
    qrt2_cats_2 = np.array([np.nanquantile(varlist[i][inds],0.75,axis=0) for inds in inds_sec[:,2] if len(inds)>5])
    inds_cats_2 = np.array([ii for ii in range(0,len(inds_sec[:,2])) if len(inds_sec[:,2][ii])>5])
    nb_smp_2 = np.array([len(inds) for inds in inds_sec[:,2] if len(inds)>5])
    
    mean_cats_3 =  np.array([np.nanmean(varlist[i][inds],axis=0) for inds in inds_sec[:,3] if len(inds)>5])
    qrt1_cats_3 = np.array([np.nanquantile(varlist[i][inds],0.25,axis=0) for inds in inds_sec[:,3] if len(inds)>5])
    qrt2_cats_3 = np.array([np.nanquantile(varlist[i][inds],0.75,axis=0) for inds in inds_sec[:,3] if len(inds)>5])

    fig,ax = plt.subplots(figsize=(6,3))

    if len(inds_cats_0)>0:
        ax.bar(np.array(inds_cats_0)-0.2,mean_cats_0,yerr=[mean_cats_0-qrt1_cats_0,qrt2_cats_0-mean_cats_0],width=0.15,color='orangered',edgecolor='k',label=names_inds_sec[0][0]+', #'+str(np.sum(nb_smp_0)))
    if len(inds_cats_1)>0:
        ax.bar(np.array(inds_cats_1),mean_cats_1,yerr=[mean_cats_1-qrt1_cats_1,qrt2_cats_1-mean_cats_1],width=0.15,color='mediumorchid',edgecolor='k',label=names_inds_sec[0][1]+', #'+str(np.sum(nb_smp_1)))
    if len(inds_cats_2)>0:
        ax.bar(np.array(inds_cats_2)+0.2,mean_cats_2,yerr=[mean_cats_2-qrt1_cats_2,qrt2_cats_2-mean_cats_2],width=0.15,color='indigo',edgecolor='k',label=names_inds_sec[0][2]+', #'+str(np.sum(nb_smp_2)))
    plt.xlabel(varnames_plot[0])
    plt.ylabel(varnames_plot[i])
    plt.grid(True)
    legend = ax.legend(loc=legend_locs[i],frameon=True,fancybox=True,fontsize=8,ncol=2)
    ax.set_xticks(np.arange(0,len(labels_cats)))
    ax.set_xticklabels(labels_cats)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(path_save_figs+'distrib_'+variables_plots[i]+'_v_'+variables_plots[0]+'_subgroups_morecats.png',dpi=200)
    plt.close(fig)


#%%
# make control plots to check variables relevance 
#variables to check :

variables_plots = np.array(['MAXWIND','RMW_AZIM_AVG','ABS_LAT',
                            'EYEWALL_GRAD','EYEWALL_GRAD_v_RK','NC_GRAD',
                            'VAR_YSLP','VAR_SHP','VAR_MW','VAR_RMW',
                            'SHP_WN1','MW_WN1','RMW_WN1','YSLP_WN1',
                            'SHP_WN2','MW_WN2','RMW_WN2','YSLP_WN2',
                            'SHP_WN3','MW_WN3','RMW_WN3','YSLP_WN3',
                            'SHP_WN4','MW_WN4','RMW_WN4','YSLP_WN4',
                            'SHP_WN5','MW_WN5','RMW_WN5','YSLP_WN5',
                            'SHP_WN6','MW_WN6','RMW_WN6','YSLP_WN6',
                            'SHP_WN7','MW_WN7','RMW_WN7','YSLP_WN7',
                            'SHP_WN8','MW_WN8','RMW_WN8','YSLP_WN8',
                            'SHP_WN9','MW_WN9','RMW_WN9','YSLP_WN9',
                            'SHP_WN10','MW_WN10','RMW_WN10','YSLP_WN10',
                            'RANDOM_0','RANDOM_1','RANDOM_2','RANDOM_3'])

varlist = np.array([data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in variables_plots])
var_labels = [np.array(data.VAR_NAME[data.VAR_NAME == i])[0] for i in variables_plots]
varnames_plot = [np.array(data.VAR_LONG_NAME[data.VAR_NAME == i])[0] for i in variables_plots]

outpath_plots = outpath+'plots/'+'PCA/'+'-'.join(var_labels)+'/'

outpath_plots = outpath+'plots/PCA/all_variables/'

if not os.path.isdir(outpath_plots):
    os.system('mkdir -p '+outpath_plots)
    os.system('mkdir '+outpath_plots+'histograms/')
    os.system('mkdir '+outpath_plots+'scatter_plots/')
    os.system('mkdir '+outpath_plots+'proj_samples/')


nan_ind,varlist = remove_nan_samples(varlist)
varlist = np.array(varlist)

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
fig, ax = plt.subplots(figsize=(20,20))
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


#%% PCA + correlation circle
varlist_pca = np.transpose(varlist)

varlist_pca_std,pca = do_pca(varlist_pca)


X = varlist_pca_std

""" correlation circle """

fig,ax = plt.subplots(figsize=(10,10))
minx,maxx = np.floor(min(np.min(pca.components_[0]),np.min(pca.components_[1]))),np.floor(max(np.max(pca.components_[0]),np.max(pca.components_[1]))+1)
ax.set_xlim(minx,maxx) #même limites en abscisse
ax.set_ylim(minx,maxx) #et en ordonnée
plt.scatter(pca.components_[0],pca.components_[1],edgecolor='none', alpha=0.5,cmap='jet')
for i in range(len(varlist_pca[0])):
    plt.annotate(var_labels[i],xy=(pca.components_[0,i],pca.components_[1,i]),xytext=(pca.components_[0,i]*2.5,pca.components_[1,i]*2.5),\
                 size=8.,ha='center',va='center',alpha=0.5,rotation=np.arctan(pca.components_[1,i]/pca.components_[0,i])*180/np.pi,\
                 arrowprops=dict(arrowstyle="-",alpha=0.2))
plt.xlabel('Component 1')
plt.ylabel('Component 2')
plt.plot([minx,maxx],[0,0],color='silver',linestyle='-',linewidth=1)
plt.plot([0,0],[minx,maxx],color='silver',linestyle='-',linewidth=1)
circle = plt.Circle((0,0),1.,color='k',fill=False)
ax.add_artist(circle)
plt.savefig(outpath_plots+'correl_circle_pca.png')
plt.close(fig)

#%%

var_labels=['MAXWIND','RMW_AZIM_AVG','BASIN','CAT','TRSPD','INT_RATE_D6H_BT','LOG_RMW','ABS_LAT','EYEWALL_GRAD','NC_GRAD','VAR_SHP','VAR_RMW','VAR_DVDR','VAR_RMW']

varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in var_labels]
IDs_not_mature = np.where(np.array(data.VAR_VALUE[data.VAR_NAME=='MATURITY'].tolist())<0.5)[0]

nan_ind,varlist = remove_nan_samples(varlist)

imgIDs = np.array(data.VAR_VALUE[data.VAR_NAME=='ID'].tolist())[nan_ind==0]

###      images à enlever     ###
varlist_dtypes = [var.dtype for var in varlist]
varlist = np.array(varlist)



if deal_outl == 1:
    varlist_mature = np.delete(varlist,IDs_not_mature,1)
    imgIDs_mature = np.delete(imgIDs,IDs_not_mature,0)

var_labels_plots = [data.VAR_LONG_NAME[data.VAR_NAME == i].tolist()[0] for i in var_labels]

var_labels_plots[5] = 'Intensification rate ($m.s^{-1}.day^{-1}$)'

for i in range(0,len(var_labels)):
    fig,ax = plt.subplots(figsize=(4,3))
    #sb.distplot(varlist[i])
    if not varlist_dtypes[i] in [np.dtype('float32'),np.dtype('float64')]:
        if var_labels[i]=='CAT':
            labels=['TD','TS','1','2','3','4','5']
        else:
            labels = ['NA','NEP','NWP','SP','SIO','NIO']
        samples = [len(np.where(varlist[i]==lab)[0]) for lab in labels]
        
        ax.bar(np.arange(0,len(samples)),samples,facecolor='grey',edgecolor='k')
        samples_mat = [len(np.where(varlist_mature[i]==lab)[0]) for lab in labels]
        
        ax.bar(np.arange(0,len(samples_mat)),samples_mat,facecolor='darkred',alpha=0.5,edgecolor='k')
        ax.set_xticks(np.arange(0,len(samples_mat)))
        ax.set_xticklabels(labels)
    else:
        hist,bins_nomat,patch = ax.hist(varlist[i].astype(varlist_dtypes[i]),bins=10,facecolor='grey',edgecolor='k')
        ax.hist(varlist_mature[i].astype(varlist_dtypes[i]),bins=bins_nomat,facecolor='darkred',alpha=0.5,edgecolor='k')
    ax.set_yticks(np.arange(0,ax.get_ylim()[1]-ax.get_ylim()[1]%10+10,5),minor=True)
    plt.grid(True,which='minor')
    ax.set_xlabel(var_labels_plots[i])
    ax.set_ylabel('Sample count')
    plt.tight_layout()
    plt.savefig(path_save_figs+'hist_'+var_labels[i]+'_comp_maturity.png',dpi=200)
    plt.close(fig)

for i in range(0,len(var_labels)):
    #sb.distplot(varlist[i])
    if not varlist_dtypes[i] in [np.dtype('float32'),np.dtype('float64')]:
        fig,ax = plt.subplots(figsize=(3,4))

        if var_labels[i]=='CAT':
            labels=['TD','TS','1','2','3','4','5']
        elif var_labels[i]=='BASIN':
            labels = ['NA','EP','WP','SP','SI','IO']
            varlist[i] = [basin_name_code(ii) for ii in varlist[i]]
            varlist_mature[i] = [basin_name_code(ii) for ii in varlist_mature[i]]
        samples = [len(np.where(varlist[i]==lab)[0]) for lab in labels]
        plt.gca().invert_yaxis()
        ax.barh(y=np.arange(0,len(samples))-0.2,width=samples,facecolor='grey',edgecolor='k',height=0.25,label = 'all samples')
        samples_mat = [len(np.where(varlist_mature[i]==lab)[0]) for lab in labels]
        ax.barh(np.arange(0,len(samples_mat))+0.2,samples_mat,facecolor='darkred',edgecolor='k',height=0.25,label='$\geqslant 0.5*max(V_{t})$')
        ax.set_yticks(np.arange(0,len(samples_mat)))
        ax.set_yticklabels(labels)
        plt.gca().invert_yaxis()
        plt.legend(loc='lower right')
        ax.set_xlabel('sample count')
    else:
        fig,ax = plt.subplots(figsize=(3,4))
        my_pal = {"all samples": "grey", "$\geqslant 0.5*max(V_{t})$": "darkred"}
        var_maturity = np.concatenate((np.repeat('all samples',len(varlist[i].astype(varlist_dtypes[i]))),np.repeat('$\geqslant 0.5*max(V_{t})$',len(varlist_mature[i].astype(varlist_dtypes[i])))))
        var_values = np.concatenate((varlist[i].astype(varlist_dtypes[i]),varlist_mature[i].astype(varlist_dtypes[i])))
        dataframe_maturity = pds.DataFrame({var_labels_plots[i]:var_values,'maturity':var_maturity})
        sb.violinplot(x="maturity", y=var_labels_plots[i],data=dataframe_maturity, dodge=False, palette = my_pal)
        sb.boxplot(x="maturity", y=var_labels_plots[i],data=dataframe_maturity, dodge=False, showfliers=False, showbox=False)
    plt.tight_layout()
    plt.savefig(path_save_figs+'violin_plot_'+var_labels[i]+'_comp_maturity.png',dpi=200)
    plt.close(fig)
    
#%%

fl_ibtracs = '/home/datawork-cersat-public/project/shoc/best_tracks/IBTrACS.ALL.v04r00.nc'
[wind_ibt, rmw_ibt, lat_ibt, trspd_ibt,events_ibt,time_ibt] = get_ibtracs_data(fl_ibtracs,['usa_wind','usa_rmw','lat','storm_speed','name','iso_time'])
inds_data = np.array([len(np.where(wind_ibt[ii].mask==False)[0])>10 for ii in range(0,len(wind_ibt))])
[wind_ibt, rmw_ibt, lat_ibt, trspd_ibt,events_ibt,time_ibt] = [wind_ibt[inds_data==True], rmw_ibt[inds_data==True], \
 lat_ibt[inds_data==True], trspd_ibt[inds_data==True],events_ibt[inds_data==True],time_ibt[inds_data==True]]
events_ibt = np.array([''.join(ii[ii.mask==False]) for ii in events_ibt])
time_ibt = np.array([[''.join(tt) for tt in tvect.data] for tvect in time_ibt])
time_ibt_datetime = np.array([[datetime.datetime.strptime(tt,'%Y-%m-%d %H:%M:%S') for tt in time_ibt[ii][~wind_ibt[ii].mask]] for ii in range(0,len(time_ibt))])

int_rate_ibt = np.array([np.gradient(smth_sig_expvar_pct(wind_ibt[ii][~wind_ibt[ii].mask].data,t_vect=np.array([(tt-\
                        datetime.datetime(1,1,1)).total_seconds() for tt in time_ibt_datetime[ii]]),cutoff_period=15.))\
                        /np.gradient(np.array([(tt-np.min(time_ibt_datetime[ii])).total_seconds()/(24.*3600.) for tt in \
                        time_ibt_datetime[ii]])) for ii in range(0,len(wind_ibt))])

vars_ibt = [wind_ibt.flatten()[~wind_ibt.flatten().mask],rmw_ibt.flatten()[~rmw_ibt.flatten().mask],\
            [],[],trspd_ibt.flatten()[~trspd_ibt.flatten().mask],np.concatenate(int_rate_ibt),\
            [],np.abs(lat_ibt).flatten()[~lat_ibt.flatten().mask],[],[],[],[],[],[]]


#%%
var_labels=['MAXWIND','RMW_AZIM_AVG','BASIN','CAT','TRSPD','INT_RATE_D6H_BT','LOG_RMW','ABS_LAT','EYEWALL_GRAD','NC_GRAD','VAR_SHP','VAR_MW','VAR_DVDR','VAR_RMW']

var_labels_plots = [get_long_label(ii,data) for ii in var_labels]

logs = [False,False,False,False,False,False,False,False,False,False,True,True,True,True]

sides = ['left','right','right','right','right','left','right','right','right','right','left','left','left','left']

var_labels_plots[5] = 'Intensification rate ($m.s^{-1}.day^{-1}$)'

groups = ['SAR']
color_groups = ['darkred','darkblue','grey']
for i in range(0,len(var_labels)):
    fig0,ax0 = plt.subplots()
    fig,ax = plt.subplots(figsize=(4,3))
    xlims = []
    vars_plt = []
    for j in range(0,len(groups)):
        #range(0,len(groups)):
    
        varlist = [data.VAR_VALUE[data.VAR_NAME == ii].tolist() for ii in var_labels]
        
        nan_ind,varlist = remove_nan_samples(varlist)
        
        imgIDs = np.array(data.VAR_VALUE[data.VAR_NAME=='ID'].tolist())[nan_ind==0]
        
        ###      images à enlever     ###
        varlist_dtypes = [var.dtype for var in varlist]
        varlist = np.array(varlist)
        
#        if j==2:
#            varlist = varlist[:,::6]
        #sb.distplot(varlist[i])
        if not varlist_dtypes[i] in [np.dtype('float32'),np.dtype('float64')]:
            if var_labels[i]=='CAT':
                labels=['TD','TS','1','2','3','4','5']
            else:
                if j<2:
                    labels = ['Eastern Pacific','Northern Atlantic','Northern Indian','Southern Indian','Western Pacific','Southern Pacific']
                else:
                    labels = ['NA','NEP','NWP','SP','SIO','NIO']
            samples = [len(np.where(varlist[i]==lab)[0]) for lab in labels]
            
            ax0.bar(np.arange(0,len(samples)),np.array(samples,dtype=np.float64)/len(varlist[i]),facecolor='grey',alpha=0.8,edgecolor='k',label=groups[j]+', #'+str(len(varlist[0])))
            ax0.set_xticks(ax0.get_xticks()[1::])
            ax0.set_xticklabels(labels)
            plt.setp(ax0.get_xticklabels(), rotation=20, ha="right",rotation_mode="anchor")            
            xlims.append((np.arange(0,len(samples)).min(),np.arange(0,len(samples)).max()))
            vars_plt.append(np.arange(0,len(samples)))
        else:
            var_plt = varlist[i].astype(varlist_dtypes[i])
            var_plt = var_plt[np.abs(var_plt)<1000]
            if logs[i]:
                var_plt = np.log(var_plt)
            sb.distplot(var_plt,ax=ax0,color=None,kde_kws={"color":None,"alpha":0.},hist=False)
            xticks = ax0.get_xticks()
#            hist,bins_nomat,patch = ax.hist(var_plt,bins=nbins,density=True,\
#            facecolor=color_groups[j],alpha=0.8,edgecolor='k',label=groups[j]+', #'+str(len(varlist[0])))
#            ax.set_ylim((0.,hist.max()-hist.max()%5+5.))
            vars_plt.append(var_plt)
            #xlims.append((var_plt.min()-(var_plt.max()-var_plt.min())*0.05,var_plt.max()+(var_plt.max()-var_plt.min())*0.05))
    for j in range(0,len(groups)):
        var_plt = vars_plt[j]
        bw = 0.1*np.median(np.abs(np.diff(var_plt)))*len(var_plt)/100.
        if (i==5) & (j==1):
            bw*=3.
        print bw
        nbins = np.arange(xticks[0]-np.diff(xticks)[0],xticks[-1]+np.diff(xticks)[0],np.diff(xticks)[0]/4.)
        hist,bins_nomat,patch = ax.hist(var_plt,bins=nbins,density=True,histtype='stepfilled',\
        facecolor=color_groups[j],alpha=0.5,edgecolor='k',label=groups[j]+', #'+str(len(var_plt)))
        ax.fill_between((nbins[0:-1]+nbins[1::])/2.,hist*0,hist,color=color_groups[j],alpha=0.)
        #,label=groups[j]+', #'+str(len(var_plt)))

        #ds_plt = sb.kdeplot(var_plt,ax=ax,shade=True,linewidth=1,bw='scott',color=color_groups[j],\
        #                         label = groups[j]+', #'+str(len(var_plt)))
        xlims.append((var_plt.min()-(var_plt.max()-var_plt.min())*0.05,var_plt.max()+(var_plt.max()-var_plt.min())*0.05))
        #xlims.append(ds_plt.get_xlim())
    if vars_ibt[i]!=[]:
        if i==5:
            bw=5.
        var_plt = vars_ibt[i]
        if logs[i]:
            var_plt = np.log(var_plt)
        #bw = 0.1*np.median(np.abs(np.diff(var_plt)))
        #ax.hist(var_plt,bins=nbins,density=True,facecolor=None,edgecolor=None,alpha=0.)
        bw = 0.1*np.mean(np.abs(np.diff(var_plt)))*len(var_plt)/100.
        xticks = ax.get_xticks()
        hist,bins_nomat,patch = ax.hist(var_plt,bins=nbins,density=True,histtype='stepfilled',\
                                        facecolor=color_groups[2],alpha=0.5,edgecolor='k',label='IBTrACs'+', #'+\
                                        str(len(var_plt)))
        ax.fill_between((nbins[0:-1]+nbins[1::])/2.,hist*0,hist,color=color_groups[2],alpha=0.)#,label='IBTrACs'+', #'+\
                                        #str(len(var_plt)))
        
#        ds_plt = sb.kdeplot(var_plt,bw='silverman',ax=ax,shade=True,linewidth=1,\
#                             color=color_groups[2],label = 'IBTrACs'+', #'+str(len(var_plt)))
#        ax.set_ylim((0.,hist.max()-hist.max()%5+5.))
        #xlims.append((var_plt.min()-(var_plt.max()-var_plt.min())*0.05,var_plt.max()+(var_plt.max()-var_plt.min())*0.05))
    #ax.set_yticks(np.arange(0,ax.get_ylim()[1]-ax.get_ylim()[1]%10+10,5),minor=True)
    #ax.set_xlim(np.array(xlims).min(),np.array(xlims).max())
    ax.grid(True,which='minor')
    xlabel = var_labels_plots[i]
    if logs[i]:
        ax.set_xticklabels(['%.3f' %(np.exp(tick)) for tick in ax.get_xticks()])
        xlabel += ' (log scale)'
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Normalized histogram')
#    ax.spines['left'].set_color(color_groups[0])
#    ax.yaxis.label.set_color(color_groups[0])
#    ax2.set_xlim(np.array(xlims).min(),np.array(xlims).max())
#    ax2.set_ylabel('SAR sample count')
#    ax2.spines['left'].set_color(color_groups[0])
#    ax2.spines['right'].set_color(color_groups[1])
#    ax2.yaxis.label.set_color(color_groups[1])
    ax.legend(loc='upper '+sides[i],fontsize=8)
    ax.grid(True)
    #ax2.legend(loc='upper right',fontsize=6)
    fig.tight_layout()
    fig.savefig(path_save_figs+'hist_'+var_labels[i]+'.png',dpi=200)
    plt.close(fig)
    plt.close(fig0)
    

#%%

cycnames = get_data_from_dict(data,'EVENT')
maxwind = get_data_from_dict(data,'MAXWIND')
dates = get_data_from_dict(data,'DATE')
int_rate = get_data_from_dict(data,'INT_RATE_D18H')
nb_acq_per_case = np.array([len(np.where(cycnames==ii)[0]) for ii in list(set(cycnames))])
events_more_acq = np.array(list(set(cycnames)))[nb_acq_per_case>=3]
cyc = 'IRMA'
inds_cyc = np.where(cycnames==cyc)[0]
tvect = time_vects[inds_cyc[0]]
mwvect = int_vects[inds_cyc[0]]
inds_bad_vect = np.where((tvect=='nan')|(mwvect>500.))[0]
tvect = np.delete(tvect,inds_bad_vect)
mwvect = np.delete(mwvect,inds_bad_vect)

tvect = np.array([datetime.datetime.strptime(ii,'%Y/%m/%d, %H:%M:%S') for ii in tvect]) 
tvect_sec = np.array([(tt-datetime.datetime(1,1,1)).total_seconds() for tt in tvect])
dates_sec = np.array([(tt-datetime.datetime(1,1,1)).total_seconds() for tt in dates])
mwvect_smth = smth_sig_expvar_pct(mwvect,t_vect=tvect_sec,cutoff_period=18)
fig,ax = plt.subplots(figsize=(5,3))
ax.plot(tvect_sec/3600.,mwvect,c='k',lw=0.5,label='raw best-track')
ax.plot(tvect_sec/3600.,mwvect_smth,lw=5.,c='darkgreen',alpha=0.3,label='best-track, smoothing 6h')
ax.plot(dates_sec[inds_cyc]/3600.,maxwind[inds_cyc],'o',mec='k',mfc='r',ms=4.,label='SAR acquisitions')

for i in inds_cyc:
    int_rate_raw = np.interp(dates_sec[i],tvect_sec,np.gradient(mwvect)/(np.gradient(tvect_sec)/(3600.*24.)))
    ax.annotate("",xy=(dates_sec[i]/3600.+30.*np.cos(np.arctan(int_rate[i]*np.gradient(tvect_sec)[0]/(3600.*24.))),\
                       maxwind[i]+30.*np.sin(np.arctan(int_rate[i]*np.gradient(tvect_sec)[0]/(3600.*24.)))),\
                xytext=(dates_sec[i]/3600.,maxwind[i]),arrowprops=dict(arrowstyle="->",color='darkgreen',lw=1.))
    ax.annotate("",xy=(dates_sec[i]/3600.+30.*np.cos(np.arctan(int_rate_raw*np.gradient(tvect_sec)[0]/(3600.*24.))),\
                       maxwind[i]+30.*np.sin(np.arctan(int_rate_raw*np.gradient(tvect_sec)[0]/(3600.*24.)))),\
                xytext=(dates_sec[i]/3600.,maxwind[i]),arrowprops=dict(arrowstyle="->",color='k',lw=0.5))
    
        #ax.arrow(dates[i],maxwind[i],1.,int_rate[i]) #5*np.cos(np.arctan(int_rate[i])),5*np.sin(np.arctan(int_rate[i])))        
ax.legend(loc='lower left',fontsize=8.,ncol=2)
ax.set_xticklabels([datetime.datetime.strftime(datetime.timedelta(hours=tt)+datetime.datetime(1,1,1),'%Y/%m/%d, %HH') for tt in ax.get_xticks()])
plt.setp(ax.get_xticklabels(), rotation=20, ha="right",
         rotation_mode="anchor")
ax.grid(True)
ax.set_xlabel('Date')
ax.set_ylabel('Wind Speed ($m.s^{-1}$)')
fig.tight_layout()
fig.savefig(path_save_figs+'cases_best_track_'+cyc+'.png',dpi=200)
plt.close(fig)

#%% Classification of SAR images with respect to int_shp value (i.e. asymetry) %%#
# Goal : try several classifiers and several groups of variables in order to determine the
# optimal classifier and the optimal group of variables in relation with the asymetry
varlist_0 = ['INT_RATE_D3H','INT_RATE_D6H']

for var_0 in varlist_0:

    path_save_figs_ir = path_save_figs +'_' + var_0 + '/'

    if not os.path.isdir(path_save_figs_ir):
        os.system('mkdir -p '+path_save_figs_ir)

#var_labels = [  [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_SHP','SHP_WN1','SHP_WN2','SHP_WN3','SHP_WN4','SHP_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_RMW','RMW_WN1','RMW_WN2','RMW_WN3','RMW_WN4','RMW_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_MW','MW_WN1','MW_WN2','MW_WN3','MW_WN4','MW_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_YSLP','YSLP_WN1','YSLP_WN2','YSLP_WN3','YSLP_WN4','YSLP_WN5','RANDOM'],
#var_labels = [  [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_SHP','SHP_WN1','SHP_WN2','SHP_WN3','SHP_WN4','SHP_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_RMW','RMW_WN1','RMW_WN2','RMW_WN3','RMW_WN4','RMW_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_MW','MW_WN1','MW_WN2','MW_WN3','MW_WN4','MW_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_YSLP','YSLP_WN1','YSLP_WN2','YSLP_WN3','YSLP_WN4','YSLP_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_SHP','SHP_WN1','SHP_WN2','SHP_WN3','SHP_WN4','SHP_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_RMW','RMW_WN1','RMW_WN2','RMW_WN3','RMW_WN4','RMW_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_MW','MW_WN1','MW_WN2','MW_WN3','MW_WN4','MW_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_YSLP','YSLP_WN1','YSLP_WN2','YSLP_WN3','YSLP_WN4','YSLP_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_SHP','SHP_WN1','SHP_WN2','SHP_WN3','SHP_WN4','SHP_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_RMW','RMW_WN1','RMW_WN2','RMW_WN3','RMW_WN4','RMW_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_MW','MW_WN1','MW_WN2','MW_WN3','MW_WN4','MW_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_YSLP','YSLP_WN1','YSLP_WN2','YSLP_WN3','YSLP_WN4','YSLP_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_SHP','SHP_WN1','SHP_WN2','SHP_WN3','SHP_WN4','SHP_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_RMW','RMW_WN1','RMW_WN2','RMW_WN3','RMW_WN4','RMW_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_MW','MW_WN1','MW_WN2','MW_WN3','MW_WN4','MW_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_YSLP','YSLP_WN1','YSLP_WN2','YSLP_WN3','YSLP_WN4','YSLP_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_SHP','SHP_WN1','SHP_WN2','SHP_WN3','SHP_WN4','SHP_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_RMW','RMW_WN1','RMW_WN2','RMW_WN3','RMW_WN4','RMW_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_MW','MW_WN1','MW_WN2','MW_WN3','MW_WN4','MW_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_YSLP','YSLP_WN1','YSLP_WN2','YSLP_WN3','YSLP_WN4','YSLP_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_SHP','SHP_WN1','SHP_WN2','SHP_WN3','SHP_WN4','SHP_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_RMW','RMW_WN1','RMW_WN2','RMW_WN3','RMW_WN4','RMW_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_MW','MW_WN1','MW_WN2','MW_WN3','MW_WN4','MW_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_YSLP','YSLP_WN1','YSLP_WN2','YSLP_WN3','YSLP_WN4','YSLP_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_SHP','SHP_WN1','SHP_WN2','SHP_WN3','SHP_WN4','SHP_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_RMW','RMW_WN1','RMW_WN2','RMW_WN3','RMW_WN4','RMW_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_MW','MW_WN1','MW_WN2','MW_WN3','MW_WN4','MW_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_YSLP','YSLP_WN1','YSLP_WN2','YSLP_WN3','YSLP_WN4','YSLP_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_SHP','SHP_WN1','SHP_WN2','SHP_WN3','SHP_WN4','SHP_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_RMW','RMW_WN1','RMW_WN2','RMW_WN3','RMW_WN4','RMW_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_MW','MW_WN1','MW_WN2','MW_WN3','MW_WN4','MW_WN5','RANDOM'],
#                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_YSLP','YSLP_WN1','YSLP_WN2','YSLP_WN3','YSLP_WN4','YSLP_WN5','RANDOM']
#                ]
    var_labels = [  [var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD'],
                    [var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_SHP','SHP_WN1','SHP_WN2','SHP_WN3','SHP_WN4','SHP_WN5','RANDOM'],
                    [var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_RMW','RMW_WN1','RMW_WN2','RMW_WN3','RMW_WN4','RMW_WN5','RANDOM'],
                    [var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_MW','MW_WN1','MW_WN2','MW_WN3','MW_WN4','MW_WN5','RANDOM'],
                    [var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_YSLP','YSLP_WN1','YSLP_WN2','YSLP_WN3','YSLP_WN4','YSLP_WN5','RANDOM']]
    #                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_SHP','SHP_WN1','SHP_WN2','SHP_WN3','SHP_WN4','SHP_WN5','RANDOM'],
    #                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_RMW','RMW_WN1','RMW_WN2','RMW_WN3','RMW_WN4','RMW_WN5','RANDOM'],
    #                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_MW','MW_WN1','MW_WN2','MW_WN3','MW_WN4','MW_WN5','RANDOM'],
    #                [varlist_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_YSLP','YSLP_WN1','YSLP_WN2','YSLP_WN3','YSLP_WN4','YSLP_WN5','RANDOM']
    #                ]
    
    
    i_end = [len(ii) for ii in var_labels]
    
    #inds_vars_classifiers = [np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5))),
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[2])),5))),
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[3])),5))),
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[4])),5))),
    #inds_vars_classifiers = [np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))\
    #                         [np.where(np.array([len(np.where((ii>=6)&(ii<11)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])==1)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[2])),5)))\
    #                         [np.where(np.array([len(np.where((ii>=6)&(ii<11)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])==1)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[3])),5)))\
    #                         [np.where(np.array([len(np.where((ii>=6)&(ii<11)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])==1)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[4])),5)))\
    #                         [np.where(np.array([len(np.where((ii>=6)&(ii<11)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])==1)[0]],                         
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))\
    #                         [np.where(np.array([len(np.where((ii>=6)&(ii<11)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])==2)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[2])),5)))\
    #                         [np.where(np.array([len(np.where((ii>=6)&(ii<11)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])==2)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[3])),5)))\
    #                         [np.where(np.array([len(np.where((ii>=6)&(ii<11)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])==2)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[4])),5)))\
    #                         [np.where(np.array([len(np.where((ii>=6)&(ii<11)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])==2)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))\
    #                         [np.where(np.array([len(np.where((ii>=6)&(ii<11)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])==3)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[2])),5)))\
    #                         [np.where(np.array([len(np.where((ii>=6)&(ii<11)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])==3)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[3])),5)))\
    #                         [np.where(np.array([len(np.where((ii>=6)&(ii<11)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])==3)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[4])),5)))\
    #                         [np.where(np.array([len(np.where((ii>=6)&(ii<11)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])==3)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))\
    #                         [np.where(np.array([len(np.where((ii>=6)&(ii<11)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])>3)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[2])),5)))\
    #                         [np.where(np.array([len(np.where((ii>=6)&(ii<11)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])>3)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[3])),5)))\
    #                         [np.where(np.array([len(np.where((ii>=6)&(ii<11)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])>3)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[4])),5)))\
    #                         [np.where(np.array([len(np.where((ii>=6)&(ii<11)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])>3)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))\
    #                         [np.where(np.array([len(np.where((ii>0)&(ii<6)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])==1)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[2])),5)))\
    #                         [np.where(np.array([len(np.where((ii>0)&(ii<6)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])==1)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[3])),5)))\
    #                         [np.where(np.array([len(np.where((ii>0)&(ii<6)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])==1)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[4])),5)))\
    #                         [np.where(np.array([len(np.where((ii>0)&(ii<6)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])==1)[0]],                         
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))\
    #                         [np.where(np.array([len(np.where((ii>0)&(ii<6)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])==2)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[2])),5)))\
    #                         [np.where(np.array([len(np.where((ii>0)&(ii<6)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])==2)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[3])),5)))\
    #                         [np.where(np.array([len(np.where((ii>0)&(ii<6)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])==2)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[4])),5)))\
    #                         [np.where(np.array([len(np.where((ii>0)&(ii<6)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])==2)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))\
    #                         [np.where(np.array([len(np.where((ii>0)&(ii<6)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])==3)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[2])),5)))\
    #                         [np.where(np.array([len(np.where((ii>0)&(ii<6)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])==3)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[3])),5)))\
    #                         [np.where(np.array([len(np.where((ii>0)&(ii<6)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])==3)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[4])),5)))\
    #                         [np.where(np.array([len(np.where((ii>0)&(ii<6)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])==3)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))\
    #                         [np.where(np.array([len(np.where((ii>0)&(ii<6)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])>3)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[2])),5)))\
    #                         [np.where(np.array([len(np.where((ii>0)&(ii<6)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])>3)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[3])),5)))\
    #                         [np.where(np.array([len(np.where((ii>0)&(ii<6)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])>3)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[4])),5)))\
    #                         [np.where(np.array([len(np.where((ii>0)&(ii<6)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))])>3)[0]]
    #                ]
    inds_vars_classifiers = [np.array([np.arange(1,len(var_labels[0]))]),
                             np.array(list(its.combinations(np.arange(1,len(var_labels[1])),4))),
                             np.array(list(its.combinations(np.arange(1,len(var_labels[2])),4))),
                             np.array(list(its.combinations(np.arange(1,len(var_labels[3])),4))),
                             np.array(list(its.combinations(np.arange(1,len(var_labels[4])),4)))]
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[1])),4)))\
    #                         [np.where(np.array([len(np.where((ii>=6)&(ii<11)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),4)))])>=3)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[2])),4)))\
    #                         [np.where(np.array([len(np.where((ii>=6)&(ii<11)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),4)))])>=3)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[3])),4)))\
    #                         [np.where(np.array([len(np.where((ii>=6)&(ii<11)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),4)))])>=3)[0]],
    #                         np.array(list(its.combinations(np.arange(1,len(var_labels[4])),4)))\
    #                         [np.where(np.array([len(np.where((ii>=6)&(ii<11)==True)[0]) for ii \
    #                                             in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),4)))])>=3)[0]]]
                             
    
    out_files = [[','.join([var_labels[i][ii[iii]] for iii in range(0,len(ii))]) for ii in inds_vars_classifiers[i]] for i in range(0,len(var_labels))]
    #              [','.join([var_labels[1][ii[iii]] for iii in range(0,len(ii))]) for ii in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))],
    #              [','.join([var_labels[2][ii[iii]] for iii in range(0,len(ii))]) for ii in np.array(list(its.combinations(np.arange(1,len(var_labels[2])),5)))],
    #              [','.join([var_labels[3][ii[iii]] for iii in range(0,len(ii))]) for ii in np.array(list(its.combinations(np.arange(1,len(var_labels[3])),5)))],
    #              [','.join([var_labels[4][ii[iii]] for iii in range(0,len(ii))]) for ii in np.array(list(its.combinations(np.arange(1,len(var_labels[4])),5)))],
    #              [','.join([var_labels[1][ii[iii]] for iii in range(0,len(ii))])+'_2wns' for ii in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))],
    #              [','.join([var_labels[2][ii[iii]] for iii in range(0,len(ii))])+'_2wns' for ii in np.array(list(its.combinations(np.arange(1,len(var_labels[2])),5)))],
    #              [','.join([var_labels[3][ii[iii]] for iii in range(0,len(ii))])+'_2wns' for ii in np.array(list(its.combinations(np.arange(1,len(var_labels[3])),5)))],
    #              [','.join([var_labels[4][ii[iii]] for iii in range(0,len(ii))])+'_2wns' for ii in np.array(list(its.combinations(np.arange(1,len(var_labels[4])),5)))],
    #              [','.join([var_labels[1][ii[iii]] for iii in range(0,len(ii))])+'_3wns' for ii in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))],
    #              [','.join([var_labels[2][ii[iii]] for iii in range(0,len(ii))])+'_3wns' for ii in np.array(list(its.combinations(np.arange(1,len(var_labels[2])),5)))],
    #              [','.join([var_labels[3][ii[iii]] for iii in range(0,len(ii))])+'_3wns' for ii in np.array(list(its.combinations(np.arange(1,len(var_labels[3])),5)))],
    #              [','.join([var_labels[4][ii[iii]] for iii in range(0,len(ii))])+'_3wns' for ii in np.array(list(its.combinations(np.arange(1,len(var_labels[4])),5)))],
    #              [','.join([var_labels[1][ii[iii]] for iii in range(0,len(ii))])+'_4wns' for ii in np.array(list(its.combinations(np.arange(1,len(var_labels[1])),5)))],
    #              [','.join([var_labels[2][ii[iii]] for iii in range(0,len(ii))])+'_4wns' for ii in np.array(list(its.combinations(np.arange(1,len(var_labels[2])),5)))],
    #              [','.join([var_labels[3][ii[iii]] for iii in range(0,len(ii))])+'_4wns' for ii in np.array(list(its.combinations(np.arange(1,len(var_labels[3])),5)))],
    #              [','.join([var_labels[4][ii[iii]] for iii in range(0,len(ii))])+'_4wns' for ii in np.array(list(its.combinations(np.arange(1,len(var_labels[4])),5)))],
    #            ]
    
    group_names = [[','.join([var_labels[i][ii[iii]] for iii in range(0,len(ii))]) for ii in inds_vars_classifiers[i]] for i in range(0,len(var_labels))]
    
    #suffix = ['random_combinations_5vars_shp','random_combinations_5vars_rmw','random_combinations_5vars_mw','random_combinations_5vars_yslp',
    #suffix = ['random_combinations_5vars_shp_1wn','random_combinations_5vars_rmw_1wn','random_combinations_5vars_mw_1wn','random_combinations_5vars_yslp_1wn',
    #          'random_combinations_5vars_shp_2wns','random_combinations_5vars_rmw_2wns','random_combinations_5vars_mw_2wns','random_combinations_5vars_yslp_2wns',
    #          'random_combinations_5vars_shp_3wns','random_combinations_5vars_rmw_3wns','random_combinations_5vars_mw_3wns','random_combinations_5vars_yslp_3wns',
    #          'random_combinations_5vars_shp_4wns','random_combinations_5vars_rmw_4wns','random_combinations_5vars_mw_4wns','random_combinations_5vars_yslp_4wns',
    #          'random_combinations_5vars_shp_1pm','random_combinations_5vars_rmw_1pm','random_combinations_5vars_mw_1pm','random_combinations_5vars_yslp_1pm',
    #          'random_combinations_5vars_shp_2pms','random_combinations_5vars_rmw_2pms','random_combinations_5vars_mw_2pms','random_combinations_5vars_yslp_2pms',
    #          'random_combinations_5vars_shp_3pms','random_combinations_5vars_rmw_3pms','random_combinations_5vars_mw_3pms','random_combinations_5vars_yslp_3pms',
    #          'random_combinations_5vars_shp_4pms','random_combinations_5vars_rmw_4pms','random_combinations_5vars_mw_4pms','random_combinations_5vars_yslp_4pms',
    #          ]
    suffix = ['vortex_only','random_combinations_5vars_shp','random_combinations_5vars_rmw','random_combinations_5vars_mw','random_combinations_5vars_yslp']
    threshold_maturity = [0.]
#%%
    classif = True
    if classif :
        
        total_scores = []
        total_avg_classif_score = []
        total_avg_scores = []
        max_scores = []
        max_scores_comb_names = []
        average_scores_allcombs = []
        
        for j in range(0,len(suffix)):#0,len(suffix)):
            print j
            deal_outl=1
            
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
            
            len_dataset = []
            
            for jj in range(0,len(threshold_maturity)):
                
                for rnd in range(0,10):
                    print(str(rnd+1)+'/'+str(10))
        
                    varlabs = np.copy(var_labels[j]).tolist()
                    t_mat = threshold_maturity[jj]
                    IDs_not_mature = np.where(np.array(data.VAR_VALUE[data.VAR_NAME=='MATURITY'].tolist())<t_mat)[0]
                    IDs_not_mature_max = np.where(np.array(data.VAR_VALUE[data.VAR_NAME=='MATURITY'].tolist())<np.max(threshold_maturity))[0]
        
                    ###      images à enlever     ###
        
                    inds_del = IDs_not_mature
                    inds_del_max = IDs_not_mature_max
                    inds_del_2 = np.random.randint(0,len(data.VAR_VALUE[data.VAR_NAME=='MATURITY'].tolist()),len(inds_del_max)-len(inds_del))
        
                    varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in varlabs]
                    varlist[-1] = np.random.random(size=len(varlist[0]))
                    nan_ind,varlist = remove_nan_samples(varlist)
        
                    imgIDs = np.array(data.VAR_VALUE[data.VAR_NAME=='ID'].tolist())[nan_ind==0]
        
                    ###      images à enlever     ###
                    varlist = np.array(varlist)
                    if deal_outl == 1:
                        varlist = np.delete(varlist,inds_del,1)
                        imgIDs = np.delete(imgIDs,inds_del,0)
                    varlist = np.delete(varlist,inds_del_2,1)
                    imgIDs = np.delete(imgIDs,inds_del_2,0)
                #
                #    if deal_outl == 1:
                #        varlist = np.delete(varlist,exclude_IDs,1)
                #        imgIDs = np.delete(imgIDs,exclude_IDs,0)
                    var_labels_plots = [data.VAR_LONG_NAME[data.VAR_NAME == i].tolist() for i in varlabs]
                    var_labels_plots[-1] = ['Random']
                    var_labels_plots = [i[0] for i in var_labels_plots]
                    ' inds_vars_classif : numbers of variables to be classed '
        
                    #inds_vars_classif = [0,0,0,0,0,0]
        
                    ' inds_vars_delete : for each variable, variables to be ignored for classification '
        
                    inds_vars_classif = np.zeros(len(inds_vars_classifiers[j])).astype(int)
                    len_dataset.append(len(varlist[0]))
                    class_up=5.
                    
                    bs = False
        
                    if (rnd == 0) & (jj == 0):
                        acc_score,lims,test_len,class_len = make_classif(varlist,varlabs,var_labels_plots,imgIDs,outpath,inds_vars_classif,inds_vars_classifiers[j],
                                         deal_outl=False,classif_groups='amplitude',class_type='nb_samples',model_names=['Linear','Gaussian'],
                                         cmap_classes='coolwarm',rmv_center_classes=True,file_out=out_files[j],n_classes=3,
                                         fracs=[0.,0.33,0.66,1.],class_up=class_up,bootstrap=bs,n_bootstraps=2,dim_reduc=None,nb_comp_pca=0,
                                         make_plots=True)
                    else:
                        acc_score,lims,test_len,class_len = make_classif(varlist,varlabs,var_labels_plots,imgIDs,outpath,inds_vars_classif,inds_vars_classifiers[j],
                                         deal_outl=False,classif_groups='amplitude',class_type='nb_samples',model_names=['Linear','Gaussian'],
                                         cmap_classes='coolwarm',rmv_center_classes=True,file_out=out_files[j],n_classes=3,
                                         fracs=[0.,0.33,0.66,1.],class_up=class_up,bootstrap=bs,n_bootstraps=2,dim_reduc=None,nb_comp_pca=0,
                                         make_plots=False)
                    
                    
                    #print('test_length = '+str(test_len)+'; class length = '+str(class_len))
                    lims_tot.append(lims)
                    
                    if rnd==0:
                        model_names = [acc_score[0][0][i] for i in range(0,len(acc_score[0][0]))]
                        acc_score_avg = np.array([np.transpose(np.array([np.array(i)[1] for i in np.array(acc_score)]),(1,0))],dtype=float)
                    else:
                        acc_score_i = np.array([np.transpose(np.array([np.array(i)[1] for i in np.array(acc_score)]),(1,0))],dtype=float)
                        acc_score_avg = np.concatenate((acc_score_avg,acc_score_i),axis=0)
                
                if bs == False:
        
                    acc_score_total = np.mean(acc_score_avg,axis=0)
                    qrt1_score_total = np.quantile(acc_score_avg,0.25,axis=0)
                    qrt2_score_total = np.quantile(acc_score_avg,0.75,axis=0)
                    
                else:
                    
                    acc_score_lda_postLDA.append(np.array([np.mean(acc_score_lda[i][1]) for i in range(0,len(acc_score_lda))]))
                    qrt1_score_lda_postLDA.append(np.array([np.quantile(acc_score_lda[i][1],0.25) for i in range(0,len(acc_score_lda))]))
                    qrt2_score_lda_postLDA.append(np.array([np.quantile(acc_score_lda[i][1],0.75) for i in range(0,len(acc_score_lda))]))
                    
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
        
            mean_score_vars_allmodels = []
            varnames  = varlabs[1::]
            var_groups = [ii.split(',') for ii in group_names[j]]
            for m in range(0,len(model_names)):
                mean_acc_score_vars = []
                for varname in varnames : 
                    mean_acc_score_vars.append(np.mean(acc_score_total[m,np.where(np.array([varname in group for group in var_groups]))[0]]))
                mean_score_vars_allmodels.append(mean_acc_score_vars)
                fig, ax = plt.subplots()
                ax.bar(varnames,mean_acc_score_vars,width=0.5)
                plt.setp(ax.get_xticklabels(), rotation=60, ha="right",
                         rotation_mode="anchor")
                ax.set_title("Average classification score, "+model_names[m])
                plt.ylim((np.min(mean_acc_score_vars)-0.05,np.max(mean_acc_score_vars)+0.05))
                fig.tight_layout()
                plt.savefig(path_save_figs_ir+'average_score_all_variables_model_'+suffix[j]+'_'+str(m)+'.png')
                plt.close(fig)
        
                score_matrix = np.tile(np.arange(1,len(varlabs)),(len(varlabs)-1,1))*0.
                name_matrix = np.array(np.tile(np.arange(1,len(varlabs)),(len(varlabs)-1,1))*0.,dtype='str')
                for i in range(0,len(acc_score_total[m])):
                    score_matrix[(inds_vars_classifiers[j][i]-1)[0],(inds_vars_classifiers[j][i]-1)[1]] = acc_score_total[m,i]
                    name_matrix[(inds_vars_classifiers[j][i]-1)[0],(inds_vars_classifiers[j][i]-1)[1]] = '\n'.join(var_groups[i])
                score_matrix = np.ma.array(np.transpose(score_matrix))
                score_matrix.mask = score_matrix*0
                score_matrix.mask[np.triu_indices_from(score_matrix.mask)] = True
                name_matrix = np.ma.array(np.transpose(name_matrix))
                name_matrix.mask = score_matrix*0
                name_matrix.mask[np.triu_indices_from(name_matrix.mask)] = True
                if len(var_groups[0])==2:
                    fig, ax = plt.subplots(figsize=(20,20))
                    #im = ax.pcolormesh(covX)
                    im = sb.heatmap(score_matrix,mask=score_matrix.mask,ax=ax,annot=name_matrix,fmt='',linewidths=0.5,cmap='PRGn',cbar=False)
                    
                    # We want to show all ticks...
                    ax.set_xticks(np.arange(len(score_matrix))+0.5)
                    ax.set_yticks(np.arange(len(score_matrix))+0.5)
                    # ... and label them with the respective list entries
                    ax.set_xticklabels(varnames)
                    ax.set_yticklabels(varnames)
        
                    # Rotate the tick labels and set their alignment.
                    plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
                             rotation_mode="anchor")
                    plt.setp(ax.get_yticklabels(), rotation=45, ha="right",
                             rotation_mode="anchor")
        
                    # Loop over data dimensions and create text annotations.
                    #for i in range(len(covX)):
                    #    for j in range(len(covX)):
                    #        text = ax.text(i+0.5, j+0.5, '%.2f' %(covX[i, j]),ha="center", va="center", color="w")
        
                    ax.set_title("Classification scores, "+model_names[m])
                    fig.tight_layout()
                    plt.savefig(path_save_figs_ir+'covariance_matrix_all_variables_model_'+suffix[j]+'_'+str(m)+'.png')
                    plt.close(fig)
        
            best_combs = np.sort(acc_score_total.mean(axis=0))[::-1]
            max_scores.append(best_combs[0:10]) 
            max_scores_comb_names.append([group_names[j][np.where(acc_score_total.mean(axis=0)==ii)[0][0]] for ii in best_combs[0:10]])
            mean_score_vars_allmodels = np.array(mean_score_vars_allmodels)
            mean_score_by_var = np.mean(mean_score_vars_allmodels,axis=0)
            total_score_by_var = np.mean([[np.where(mean_score_vars_allmodels[m,i]==np.sort(mean_score_vars_allmodels,axis=1)[m])[0].min() for i in range(0,len(mean_score_vars_allmodels[m]))] for m in range(0,len(mean_score_vars_allmodels))],axis=0)/len(varnames)
            fig, ax = plt.subplots()
            ax.bar(varnames,total_score_by_var,width=0.5)
            plt.setp(ax.get_xticklabels(), rotation=60, ha="right",
                     rotation_mode="anchor")
            ax.set_title("Average classification score, "+model_names[m])
            plt.ylim((np.min(total_score_by_var)-0.05,np.max(total_score_by_var)+0.05))
            fig.tight_layout()
            plt.savefig(path_save_figs_ir+'average_score_all_variables_model_'+suffix[j]+'_allmodels.png')
            plt.close(fig)
            total_avg_classif_score.append(np.mean(acc_score_total))
            total_scores.append(total_score_by_var)
            total_avg_scores.append(mean_score_by_var)
            average_scores_allcombs.append(acc_score_total.mean(axis=0))
            
        total_labels = np.array([ii[1::] for ii in var_labels])
        
        for ii in range(0,len(total_scores)):
            if len(total_scores[ii])<np.max([len(k) for k in total_scores]):
                total_scores[ii] = np.concatenate((total_scores[ii],np.zeros(np.max([len(k) for k in total_scores])-len(total_scores[ii]))))
                total_avg_scores[ii] = np.concatenate((total_avg_scores[ii],np.zeros(np.max([len(k) for k in total_avg_scores])-len(total_avg_scores[ii]))))
                total_labels[ii] = np.concatenate((total_labels[ii],np.repeat('NOVAR',np.max([len(k) for k in total_labels])-len(total_labels[ii]))))
        total_avg_scores = np.array([list(ii) for ii in total_avg_scores])
        total_scores = np.array([list(ii) for ii in total_scores])
        total_labels = np.array([list(ii) for ii in total_labels])
        
        score_vortex_only = max_scores[0]
        name_vortex_only = max_scores_comb_names[0]
        max_scores = max_scores[1::]
        max_scores_comb_names = max_scores_comb_names[1::]
        
        for ii in range(1,len(max_scores)):
            if len(max_scores[ii])<np.max([len(k) for k in max_scores]):
                max_scores[ii] = np.concatenate((max_scores[ii],np.zeros(np.max([len(k) for k in max_scores])-len(max_scores[ii]))))
                max_scores_comb_names[ii] = np.concatenate((max_scores_comb_names[ii],np.repeat('NONE',np.max([len(k) for k in max_scores_comb_names])-len(max_scores_comb_names[ii]))))
        
        max_scores = np.array([list(ii) for ii in max_scores])
        max_scores_comb_names = np.array([list(ii) for ii in max_scores_comb_names])
        
        xlabels = ['1 WN by \ncombination','2 WNs by \ncombination','3 WNs by \ncombination','4 WNs by \ncombination',
                   '1 0-1D by \ncombination','2 0-1Ds by \ncombination','3 0-1Ds by \ncombination','4 0-1Ds by \ncombination']
        var_names = list(set(np.concatenate(var_labels)))
        for i in range(0,len(var_names)):
            if var_names[i]!=var_0:
                fig,ax = plt.subplots(figsize=(5,5))
                ax.bar(np.array(suffix)[np.where(total_labels==var_names[i])[0]],total_scores[np.where(total_labels==var_names[i])])
                ax.set_title(var_names[i])
                plt.legend(loc='upper left')
                plt.setp(ax.get_xticklabels(), rotation=60, ha="right",
                         rotation_mode="anchor")
                plt.tight_layout()
                plt.savefig(path_save_figs_ir+'variable_evolution_'+var_names[i]+'_wns_addition.png')
        
        var_grps = ['SHP','YSLP','RMW_AZIM_AVG','MW']
        xlabels = ['1 WN by \ncombination','2 WNs by \ncombination','3 WNs by \ncombination','4 WNs by \ncombination',
                   '1 0-1D by \ncombination','2 0-1Ds by \ncombination','3 0-1Ds by \ncombination','4 0-1Ds by \ncombination']
        for i in range(0,len(var_grps)):
            if var_names[i]!=var_0:
                fig,ax = plt.subplots(figsize=(5,5))
                ax.plot(np.array(suffix)[np.where(total_labels==var_grps[i]+'_WN1')[0]],total_scores[np.where(total_labels==var_grps[i]+'_WN1')],label='WN1'),
                ax.plot(np.array(suffix)[np.where(total_labels==var_grps[i]+'_WN2')[0]],total_scores[np.where(total_labels==var_grps[i]+'_WN2')],label='WN2'),
                ax.plot(np.array(suffix)[np.where(total_labels==var_grps[i]+'_WN3')[0]],total_scores[np.where(total_labels==var_grps[i]+'_WN3')],label='WN3'),
                ax.plot(np.array(suffix)[np.where(total_labels==var_grps[i]+'_WN4')[0]],total_scores[np.where(total_labels==var_grps[i]+'_WN4')],label='WN4'),
                ax.plot(np.array(suffix)[np.where(total_labels==var_grps[i]+'_WN5')[0]],total_scores[np.where(total_labels==var_grps[i]+'_WN5')],label='WN5'),
                ax.plot(np.array(suffix)[np.where(total_labels==var_grps[i]+'_WN1')[0]],
                        np.mean(np.array([total_scores[np.where(total_labels==var_grps[i]+'_WN'+str(ii))] for ii in range(1,5)]),axis=0),
                        c='grey',label='mean'),
                #ax.set_xticklabels(xlabels)
                ax.set_title(var_names[i])
                plt.legend(loc='upper left')
                plt.setp(ax.get_xticklabels(), rotation=60, ha="right",
                         rotation_mode="anchor")
                plt.tight_layout()
                plt.savefig(path_save_figs_ir+'variable_evolution_'+var_names[i]+'_wns_addition.png')
        
        var_grps = ['SHP','RMW_AZIM_AVG','YSLP','MW']
        name_grps = ['Eye shape','$RMW_{AZ}$','$dV/dR_{AZ}$','$Vmax_{AZ}$']
        xlabels = ['all combinations']
        for i in range(0,len(var_grps)):
            fig,ax = plt.subplots(figsize=(8,4))
            avg_score_0 = np.array([total_avg_scores[np.where(total_labels==var_grps[i]+'_WN'+str(ii+1))] for ii in range(0,5)])[:,0]
        #    avg_score_1 = np.array([total_avg_scores[np.where(total_labels==var_grps[i]+'_WN'+str(ii+1))] for ii in range(0,5)])[:,1]
            ax.bar(np.arange(0,5)-0.15,avg_score_0,width=0.25,color='lightgrey',edgecolor='k',linewidth=0.5,label=xlabels[0])
        #    ax.bar(np.arange(0,5)+0.15,avg_score_1,width=0.25,color='darkgreen',edgecolor='k',linewidth=0.5,label=xlabels[1])
            ax.set_xticks(np.arange(0,6))
            ax.set_xticklabels(np.concatenate((['Variance'],['WN '+str(ii) for ii in range(1,6)])))
            ax.set_title(name_grps[i],fontsize=25)
            ax.set_ylabel('Average classification score')
            ax.set_ylim((np.min([avg_score_0])-0.01,np.max([avg_score_0])+0.01))
            plt.legend(loc='upper left')
            plt.grid(True,axis='y')
            plt.tight_layout()
            plt.savefig(path_save_figs_ir+'comp_all_4wns_'+var_grps[i]+'.png',dpi=200)
        
        for j in range(0,len(var_grps)):
            vars_total = ['MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD',var_grps[j],'RANDOM']
            vars_labels = ['$V_{MAX}$','RMW_AZIM_AVG','Latitude','$dV/dR_{MAX}$',name_grps[j],'Random']
            contribs_0 = []
        #    contribs_1 = []
            for ii in vars_total:
                if len(np.where(total_labels==ii)[0])>0:
                    contribs_0.append(total_avg_scores[np.where(total_labels==ii)][0:5][j])
        #            contribs_1.append(total_avg_scores[np.where(total_labels==ii)][4::][j])
                else:
                    contribs_0.append(np.mean(np.concatenate(([total_avg_scores[np.where(total_labels=='VAR_'+ii)][0]],
                       np.array([total_avg_scores[np.where(total_labels==ii+'_WN'+str(i+1))] for i in range(0,5)])[:,0]))))
        #            contribs_1.append(np.mean(np.concatenate(([total_avg_scores[np.where(total_labels=='VAR_'+ii)][1]],
        #               np.array([total_avg_scores[np.where(total_labels==ii+'_WN'+str(i+1))] for i in range(0,5)])[:,1]))))
            fig,ax = plt.subplots(figsize=(8,4))
            ax.bar(np.arange(0,len(vars_total))-0.15,contribs_0,width=0.25,color='lightgrey',edgecolor='k',linewidth=0.5,label=xlabels[0])
        #    ax.bar(np.arange(0,len(vars_total))+0.15,contribs_1,width=0.25,color='darkgreen',edgecolor='k',linewidth=0.5,label=xlabels[1])
            ax.set_ylim((np.min([contribs_0])-0.01,np.max([contribs_0])+0.01))
            ax.set_xticks(np.arange(0,len(vars_total)))
            ax.set_xticklabels(vars_labels)
            ax.set_title(name_grps[j],fontsize=25)
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right",
                     rotation_mode="anchor")
            plt.ylabel('Average classification score')
            plt.legend(loc='upper left')
            plt.grid(True,axis='y')
            plt.tight_layout()
            plt.savefig(path_save_figs_ir+'comp_all_'+var_grps[j]+'_avg.png',dpi=200)
        
        
        var_grps = ['SHP','RMW_AZIM_AVG','YSLP','MW']
        xlabels = ['all combinations']
        for i in range(0,len(var_grps)):
            fig,ax = plt.subplots(figsize=(6,3))
            contrib_all = np.array([total_scores[np.where(total_labels==var_grps[i]+'_WN'+str(ii+1))] for ii in range(0,5)])[:,0]
        #    contrib_3wns = np.array([total_scores[np.where(total_labels==var_grps[i]+'_WN'+str(ii+1))] for ii in range(0,5)])[:,1]
            ax.bar(np.arange(0,5)-0.15,contrib_all,
                   width=0.25,color='lightgrey',edgecolor='k',linewidth=0.5,label=xlabels[0])
        #    ax.bar(np.arange(0,5)+0.15,contrib_3wns,
        #           width=0.25,color='darkgreen',edgecolor='k',linewidth=0.5,label=xlabels[1])
            xlims = [ax.get_xlim()[0],ax.get_xlim()[1]]    
            ax.hlines(y=np.mean(contrib_all),xmin=xlims[0],xmax=xlims[1],color='k',lw=2.5)
            hline_all = ax.hlines(y=np.mean(contrib_all),xmin=xlims[0],xmax=xlims[1],color='lightgrey',lw=2)
        #    ax.hlines(y=np.mean(contrib_3wns),xmin=xlims[0],xmax=xlims[1],color='k',lw=2.5)
        #    hline_3wn = ax.hlines(y=np.mean(contrib_3wns),xmin=xlims[0],xmax=xlims[1],color='darkgreen',lw=2)
            ax.set_xticks(np.arange(0,5))
            ax.set_xticklabels(np.array(['WN '+str(ii) for ii in range(1,6)]))
            ax.set_title(name_grps[i],fontsize=25)
            ax.set_ylabel('Contribution to classification')
            ax.set_ylim((np.min(total_scores)-0.1,np.max(total_scores)))
            ax.set_xlim(xlims)
            plt.legend(loc='upper left')
            plt.grid(True,axis='y')
            plt.tight_layout()
            plt.savefig(path_save_figs_ir+'comp_all_4wns_'+var_names[i]+'_sum_ranks.png',dpi=200)
        
        vars_total = ['MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','SHP','RMW_AZIM_AVG','YSLP','MW','RANDOM']
        var_names_total = []
        fig,ax = plt.subplots(figsize=(8,4))
        mean_scores_allcombs = []
        max_scores_allcombs = []
        min_scores_allcombs = []
        #mean_scores_3wns = []
        #max_scores_3wns = []
        #min_scores_3wns = []
        for var_tot in vars_total:
            if var_tot in total_labels:
                var_names_total.append(var_tot)
                mean_scores_allcombs.append(np.mean(total_avg_scores[np.where(total_labels==var_tot)][0:4]))
                max_scores_allcombs.append(np.max(total_avg_scores[np.where(total_labels==var_tot)][0:4]))
                min_scores_allcombs.append(np.min(total_avg_scores[np.where(total_labels==var_tot)][0:4]))
        #        mean_scores_3wns.append(np.mean(total_avg_scores[np.where(total_labels==var_tot)][4::]))
        #        max_scores_3wns.append(np.max(total_avg_scores[np.where(total_labels==var_tot)][4::]))
        #        min_scores_3wns.append(np.min(total_avg_scores[np.where(total_labels==var_tot)][4::]))
            else:
                suf = ['WN1','WN2','WN3','WN4','WN5']
                vars_azim = np.concatenate((['VAR_'+var_tot],[var_tot+'_'+ii for ii in suf]))
                for var_azim in vars_azim:
                    var_names_total.append(var_azim)
                    mean_scores_allcombs.append(total_avg_scores[np.where(total_labels==var_azim)][0:1])
                    max_scores_allcombs.append(total_avg_scores[np.where(total_labels==var_azim)][0:1])
                    min_scores_allcombs.append(total_avg_scores[np.where(total_labels==var_azim)][0:1])
        #            mean_scores_3wns.append(total_avg_scores[np.where(total_labels==var_azim)][1::])
        #            max_scores_3wns.append(total_avg_scores[np.where(total_labels==var_azim)][1::])
        #            min_scores_3wns.append(total_avg_scores[np.where(total_labels==var_azim)][1::])
        mean_scores_allcombs = np.array(mean_scores_allcombs)
        max_scores_allcombs = np.array(max_scores_allcombs)
        min_scores_allcombs = np.array(min_scores_allcombs)
        #mean_scores_3wns = np.array(mean_scores_3wns)
        #max_scores_3wns = np.array(max_scores_3wns)
        #min_scores_3wns = np.array(min_scores_3wns)
        ax.bar(np.arange(0,len(var_names_total))-0.15,mean_scores_allcombs,
               yerr=[mean_scores_allcombs-min_scores_allcombs,max_scores_allcombs-mean_scores_allcombs],
               width=0.25,color='lightgrey',edgecolor='k',linewidth=0.5)
        #ax.bar(np.arange(0,len(var_names_total))+0.15,mean_scores_3wns,
        #       yerr=[mean_scores_3wns-min_scores_3wns,max_scores_3wns-mean_scores_3wns],
        #       width=0.25,color='darkgreen',edgecolor='k',linewidth=0.5,label=xlabels[1])
        ax.set_ylim((np.min(total_avg_scores[total_avg_scores>0.]),np.max(total_avg_scores)+0.01))
        ax.set_xticks(np.arange(0,len(var_names_total)))
        ax.set_ylabel('Average prediction score')
        xticklabels = [data.VAR_LONG_NAME[data.VAR_NAME==ii].values[0] for ii in var_names_total[0:-1]]
        xticklabels.append('Random')
        xlims = [ax.get_xlim()[0],ax.get_xlim()[1]]
        ax.hlines(y=np.mean(mean_scores_allcombs),xmin=xlims[0],xmax=xlims[1],color='k',lw=2.5)
        hline_all = ax.hlines(y=np.mean(mean_scores_allcombs),xmin=xlims[0],xmax=xlims[1],color='lightgrey',lw=2,label=xlabels[0])
        #ax.hlines(y=np.mean(mean_scores_3wns),xmin=xlims[0],xmax=xlims[1],color='k',lw=2.5)
        #hline_3wn = ax.hlines(y=np.mean(mean_scores_3wns),xmin=xlims[0],xmax=xlims[1],color='darkgreen',lw=2,label=xlabels[1])
        ax.set_xlim(xlims)
        ax.set_xticklabels(xticklabels)
        plt.setp(ax.get_xticklabels(), rotation=60, ha="right",
                 rotation_mode="anchor")
        plt.tight_layout()
        plt.grid(True,axis='y')
        plt.savefig(path_save_figs_ir+'comp_all_main_vars_total_scores.png',dpi=200)
        
        vars_total = ['MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','SHP','RMW_AZIM_AVG','YSLP','MW','RANDOM']
        var_names_total = []
        fig,ax = plt.subplots(figsize=(8,4))
        mean_scores_allcombs = []
        max_scores_allcombs = []
        min_scores_allcombs = []
        #mean_scores_3wns = []
        #max_scores_3wns = []
        #min_scores_3wns = []
        for var_tot in vars_total:
            if var_tot in total_labels:
                var_names_total.append(var_tot)
                mean_scores_allcombs.append(np.mean(total_scores[np.where(total_labels==var_tot)][0:4]))
                max_scores_allcombs.append(np.max(total_scores[np.where(total_labels==var_tot)][0:4]))
                min_scores_allcombs.append(np.min(total_scores[np.where(total_labels==var_tot)][0:4]))
        #        mean_scores_3wns.append(np.mean(total_scores[np.where(total_labels==var_tot)][4::]))
        #        max_scores_3wns.append(np.max(total_scores[np.where(total_labels==var_tot)][4::]))
        #        min_scores_3wns.append(np.min(total_scores[np.where(total_labels==var_tot)][4::]))
            else:
                suf = ['WN1','WN2','WN3','WN4','WN5']
                vars_azim = np.concatenate((['VAR_'+var_tot],[var_tot+'_'+ii for ii in suf]))
                for var_azim in vars_azim:
                    var_names_total.append(var_azim)
                    mean_scores_allcombs.append(total_scores[np.where(total_labels==var_azim)][0:1])
                    max_scores_allcombs.append(total_scores[np.where(total_labels==var_azim)][0:1])
                    min_scores_allcombs.append(total_scores[np.where(total_labels==var_azim)][0:1])
        #            mean_scores_3wns.append(total_scores[np.where(total_labels==var_azim)][1::])
        #            max_scores_3wns.append(total_scores[np.where(total_labels==var_azim)][1::])
        #            min_scores_3wns.append(total_scores[np.where(total_labels==var_azim)][1::])
        mean_scores_allcombs = np.array(mean_scores_allcombs)
        max_scores_allcombs = np.array(max_scores_allcombs)
        min_scores_allcombs = np.array(min_scores_allcombs)
        #mean_scores_3wns = np.array(mean_scores_3wns)
        #max_scores_3wns = np.array(max_scores_3wns)
        #min_scores_3wns = np.array(min_scores_3wns)
        ax.bar(np.arange(0,len(var_names_total))-0.15,mean_scores_allcombs,
               yerr=[mean_scores_allcombs-min_scores_allcombs,max_scores_allcombs-mean_scores_allcombs],
               width=0.25,color='lightgrey',edgecolor='k',linewidth=0.5,label=xlabels[0])
        #ax.bar(np.arange(0,len(var_names_total))+0.15,mean_scores_3wns,
        #       yerr=[mean_scores_3wns-min_scores_3wns,max_scores_3wns-mean_scores_3wns],
        #       width=0.25,color='darkgreen',edgecolor='k',linewidth=0.5,label=xlabels[1])
        ax.set_ylim((np.min(total_scores)-0.05,np.max(total_scores)))
        ax.set_xticks(np.arange(0,len(var_names_total)))
        ax.set_ylabel('Average contribution')
        xticklabels = [data.VAR_LONG_NAME[data.VAR_NAME==ii].values[0] for ii in var_names_total[0:-1]]
        xticklabels.append('Random')
        xlims = [ax.get_xlim()[0],ax.get_xlim()[1]]
        ax.set_xlim(xlims)
        ax.set_xticklabels(xticklabels)
        plt.setp(ax.get_xticklabels(), rotation=60, ha="right",
                 rotation_mode="anchor")
        plt.tight_layout()
        plt.legend(loc='lower left',ncol=2)
        plt.grid(True,axis='y')
        plt.savefig(path_save_figs_ir+'comp_all_main_vars_total_sum_ranks.png',dpi=200)
        
        
        vars_total = ['MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','SHP','RMW_AZIM_AVG','YSLP','MW','RANDOM']
        var_names_total = []
        fig,ax = plt.subplots(figsize=(8,4))
        mean_scores_allcombs = []
        max_scores_allcombs = []
        min_scores_allcombs = []
        mean_scores_3wns = []
        max_scores_3wns = []
        min_scores_3wns = []
        for var_tot in vars_total:
            if var_tot in total_labels:
                var_names_total.append(var_tot)
                mean_scores_allcombs.append(np.mean(total_avg_scores[np.where(total_labels==var_tot)][0:4]))
                max_scores_allcombs.append(np.max(total_avg_scores[np.where(total_labels==var_tot)][0:4]))
                min_scores_allcombs.append(np.min(total_avg_scores[np.where(total_labels==var_tot)][0:4]))
        #        mean_scores_3wns.append(np.mean(total_avg_scores[np.where(total_labels==var_tot)][4::]))
        #        max_scores_3wns.append(np.max(total_avg_scores[np.where(total_labels==var_tot)][4::]))
        #        min_scores_3wns.append(np.min(total_avg_scores[np.where(total_labels==var_tot)][4::]))
            else:
                suf = ['WN1','WN2','WN3','WN4','WN5']
                vars_azim = np.concatenate((['VAR_'+var_tot],[var_tot+'_'+ii for ii in suf]))
                for var_azim in vars_azim:
                    var_names_total.append(var_azim)
                    mean_scores_allcombs.append(total_avg_scores[np.where(total_labels==var_azim)][0:1])
                    max_scores_allcombs.append(total_avg_scores[np.where(total_labels==var_azim)][0:1])
                    min_scores_allcombs.append(total_avg_scores[np.where(total_labels==var_azim)][0:1])
        #            mean_scores_3wns.append(total_avg_scores[np.where(total_labels==var_azim)][1::])
        #            max_scores_3wns.append(total_avg_scores[np.where(total_labels==var_azim)][1::])
        #            min_scores_3wns.append(total_avg_scores[np.where(total_labels==var_azim)][1::])
        mean_scores_allcombs = np.array(mean_scores_allcombs)
        max_scores_allcombs = np.array(max_scores_allcombs)
        min_scores_allcombs = np.array(min_scores_allcombs)
        #mean_scores_3wns = np.array(mean_scores_3wns)
        #max_scores_3wns = np.array(max_scores_3wns)
        #min_scores_3wns = np.array(min_scores_3wns)
        ax.bar(np.arange(0,len(var_names_total))-0.15,mean_scores_allcombs,
               yerr=[mean_scores_allcombs-min_scores_allcombs,max_scores_allcombs-mean_scores_allcombs],
               width=0.25,color='lightgrey',edgecolor='k',linewidth=0.5,label=xlabels[0])
        #ax.bar(np.arange(0,len(var_names_total))+0.15,mean_scores_3wns,
        #       yerr=[mean_scores_3wns-min_scores_3wns,max_scores_3wns-mean_scores_3wns],
        #       width=0.25,color='darkgreen',edgecolor='k',linewidth=0.5,label=xlabels[1])
        ax.set_ylim((np.min(total_avg_scores[total_avg_scores>0.])-0.05,np.max(total_avg_scores)))
        ax.set_xticks(np.arange(0,len(var_names_total)))
        ax.set_ylabel('Average prediction score')
        xticklabels = [data.VAR_LONG_NAME[data.VAR_NAME==ii].values[0] for ii in var_names_total[0:-1]]
        xticklabels.append('Random')
        xlims = [ax.get_xlim()[0],ax.get_xlim()[1]]
        ax.set_xlim(xlims)
        ax.set_xticklabels(xticklabels)
        plt.setp(ax.get_xticklabels(), rotation=60, ha="right",
                 rotation_mode="anchor")
        plt.tight_layout()
        plt.legend(loc='lower left',ncol=2)
        plt.grid(True,axis='y')
        plt.savefig(path_save_figs_ir+'comp_all_main_vars_total_sum_scores.png',dpi=200)
        
        fig,ax = plt.subplots()
        #xlabels = ['all random \ncombinations','1 WN by \ncombination','2 WNs by \ncombination','3 WNs by \ncombination','4 WNs by \ncombination']
        
        ax.bar(suffix,total_avg_classif_score)
        plt.setp(ax.get_xticklabels(), rotation=60, ha="right",
                     rotation_mode="anchor")
        
        inds_data = np.where(max_scores_comb_names!='NONE')
        group_names = ['vortex_only','eye_shape','RMW_AZIM_AVG','mw','yslp']
        for j in range(0,len(max_scores[1:5])):
            fig,ax = plt.subplots()
            ax.bar(max_scores_comb_names[j][::-1],max_scores[j][::-1])
            ax.set_ylim(np.min(max_scores[inds_data])-0.01,np.max(max_scores[inds_data])+0.01)
            plt.setp(ax.get_xticklabels(), rotation=60, ha="right",
                 rotation_mode="anchor")
            plt.savefig(path_save_figs_ir+'best_combinations_separate_signals_'+group_names[j]+'.png',dpi=200)
        
        def get_long_label(var_short_name,data):
            if var_short_name=='NONE':
                return 'None'
            if var_short_name=='RANDOM':
                return 'Random'
            else:
                return data.VAR_LONG_NAME[data.VAR_NAME==var_short_name].values[0]
        
        scores_allcombs,names_allcombs = np.array(average_scores_allcombs[1::]).ravel(),np.array(out_files[1::]).ravel()
        scores = np.array([(scores_allcombs[ii],names_allcombs[ii]) for ii in range(0,len(scores_allcombs))],dtype=[('comb_score', float), ('comb_name', 'S50')])
        sorted_scores = np.sort(scores,order='comb_score')
        
        max_scores_comb_long_names = np.array(np.copy(max_scores_comb_names),dtype='|S100')
        for i in range(0,len(max_scores_comb_names)):
            for j in range(0,len(max_scores_comb_names[0])):
                long_label = [get_long_label(ii,data) for ii in max_scores_comb_names[i,j].split(',')]
                max_scores_comb_long_names[i,j] = ' + '.join(long_label[0:len(long_label)/2])+'\n+ '+' + '.join(long_label[len(long_label)/2::])
        fig,ax = plt.subplots(figsize=(10,5))
        ax.bar([max_scores_comb_long_names[np.where(max_scores==jj)][0] for jj in np.sort(max_scores.flatten())[::-1][0:10][::-1]],
                                      np.sort(max_scores.flatten())[::-1][0:10][::-1]*100.,width=0.3,color='lightgrey',edgecolor='k',linewidth=0.5)
        xlims = ax.get_xlim()
        ax.hlines(y=score_vortex_only*100.,xmin=xlims[0],xmax=xlims[1],color='k',lw=2.5)
        ax.annotate(s='score with only vortex parameters',xy=(1.5,score_vortex_only[0]*100),xytext=(1.5,score_vortex_only[0]*100+4.5),ha='center',va='center',\
                         arrowprops=dict(arrowstyle="-",alpha=0.2),bbox=dict(fc='white',alpha=0.8))
        ax.set_ylim((min((np.min(np.sort(max_scores.flatten())[::-1][0:10])-0.005)*100.,(score_vortex_only[0]-0.002)*100.),(np.max(np.sort(max_scores.flatten())[::-1][0:10])+0.005)*100.))
        ax.set_xlim(xlims)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right",
             rotation_mode="anchor")
        plt.grid(True,axis='y')
        plt.ylabel('Average prediction score on 10 models (%)')
        plt.tight_layout()
        plt.savefig(path_save_figs_ir+'best_combinations_separate_signals_10best.png',dpi=200)
        
#%%
    
print('plots generated, stats OK !')
