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
from data_process_lib import cmp_chavas_profile, basin_name_code, extract_events_from_sig, extract_long_phases
import pandas as pds
from stats_functions import remove_nan_samples,do_pca,draw_vector,make_classif,cmp_bootstrap_interval
from basic_functions import smth_butter, crosscorr, smth_mean, smth_sig_expvar_pct
import scipy as scp
import os
import matplotlib.pyplot as plt
import glob
import seaborn as sb
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import gc
from matplotlib.offsetbox import OffsetImage,AnnotationBbox
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from data_plot_lib import set_limaxes, make_cmap
from scipy.stats import gaussian_kde
from mpl_toolkits.axes_grid1 import make_axes_locatable
import itertools as its
from extract_statistical_dataset import extract_statistical_dataset,get_data_from_dict
from extract_track import get_ibtracs_data
import datetime
import sklearn
cm_cyc = make_cmap(['k','darkslategrey','teal','darkturquoise',
                    'turquoise','paleturquoise','lightcyan','azure','ivory','gold','darkorange','orangered','firebrick','m','magenta'])

"""
This is the main script for statistical processing of model image extracted data. \n

1st section : definition of functions, reading the input file with image data and defining additional variables,
making control plots of comparison with best-track data

"""

path_save_figs = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf+sar_data/'


processing_name = 'mean_div_signal_for_fft_allfiles_3km'
file_list_SAR = '/home/datawork-cersat-public/project/shoc/SAR_stat_analysis/'+processing_name+'/recap_SAR_data_from_img_selected.nc'
outpath = '/home/datawork-cersat-public/project/shoc/SAR_stat_analysis/'+processing_name+'/'
path_out_proc_sar = '/home/datawork-cersat-public/project/shoc/SAR_processing_leo/'+processing_name+'/'
if not os.path.isdir(path_save_figs):
    os.system('mkdir -p '+path_save_figs)

processing_name = 'simus_moving_nest'
file_list_model = '/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/params_WRF_concat.nc'
file_list_model = '/home/datawork-cersat-public/project/shoc/model_stat_analysis/'+processing_name+'/params_WRF_concat.nc'
#file_list_model = '/home/datawork-cersat-public/project/shoc/model_stat_analysis/'+processing_name+'/params_WRF_concat.nc'
outpath = '/home/datawork-cersat-public/project/shoc/model_stat_analysis/'+processing_name+'/'
path_out_proc_wrf = '/home/datawork-cersat-public/project/shoc/model_processing_leo/'+processing_name+'/'
if not os.path.isdir(path_save_figs):
    os.system('mkdir -p '+path_save_figs)

data_sar,exclude_IDs_sar,[radius_scaled_sar,radial_profiles_scaled_sar,radial_profiles_scaled_radius_wind_sar,\
radius_vectors_km_scaled_sar,windmaxs_distrib_sar,windmaxs_distrib_smth_sar,rmw_distrib_sar,yslps_1_sar,avg_eye_wind_sar,time_vect_sar,int_vect_sar]\
 = extract_statistical_dataset(file_list_SAR,path_out_proc_sar,type_data='SAR')

lats_eye_sar = np.array(data_sar.VAR_VALUE[data_sar.VAR_NAME == 'LAT'].tolist())

data_wrf,exclude_IDs_wrf,[radius_scaled_wrf,radial_profiles_scaled_wrf,radial_profiles_scaled_radius_wind_wrf,\
radius_vectors_km_scaled_wrf,windmaxs_distrib_wrf,windmaxs_distrib_smth_wrf,rmw_distrib_wrf,yslps_1_wrf,avg_eye_wind_wrf,time_vect_wrf,int_vect_wrf]\
 = extract_statistical_dataset(file_list_model,path_out_proc_wrf,type_data='WRF',fct_smp=1)

lats_eye_wrf = np.array(data_wrf.VAR_VALUE[data_wrf.VAR_NAME == 'LAT'].tolist())

deal_outl = 0


#%% method for file exploration according to variable threshold

path_imgs_model = path_out_proc_wrf+'WRF/plots/'
path_imgs_sar = path_out_proc_sar+'*/plots/'

def cmd_eog(data_dict,var_name,thr=0,path_imgs='',prefix_fls=''):
    IDs_above_thr = np.array(data_dict.VAR_VALUE[data_dict.VAR_NAME=='ID'].tolist())[np.where(np.array(data_dict.VAR_VALUE[data_dict.VAR_NAME==var_name].tolist())>=thr)[0]]
    os.system('eog '+' '.join([path_imgs+id_img+'/'+prefix_fls+'_'+id_img+'.png' for id_img in IDs_above_thr]))

cmd_eog(data_sar,'VAR_SHP',thr=0.1,path_imgs=path_imgs_sar,prefix_fls='spectral_analysis')


#%%

variables_plots = ['MAXWIND_SMTH','RMW','EVENT']
varlist_raw = [np.ma.array(data_wrf.VAR_VALUE[data_wrf.VAR_NAME == i].tolist(),mask=np.zeros(len(data_wrf.VAR_VALUE[data_wrf.VAR_NAME == i].tolist()))) for i in variables_plots]
varlist = []
varlist_msk = []
for ii in range(0,len(varlist_raw)):
    varlist.append(np.delete(varlist_raw[ii],exclude_IDs_wrf,0))
    varlist_msk.append(np.delete(varlist_raw[ii].mask,exclude_IDs_wrf,0))
varlist = [np.ma.array(varlist[ii],mask=varlist_msk[ii]) for ii in range(0,len(varlist))]

wnds_wrf = varlist[0]
rmws_wrf = varlist[1]
events_wrf = varlist[2]

varlist_raw = ['MAXWIND_SMTH','RMW']
varlist_raw = [np.ma.array(data_sar.VAR_VALUE[data_sar.VAR_NAME == i].tolist(),mask=np.zeros(len(data_sar.VAR_VALUE[data_sar.VAR_NAME == i].tolist()))) for i in variables_plots]
varlist = []
varlist_msk = []
for ii in range(0,len(varlist_raw)):
    varlist.append(np.delete(varlist_raw[ii],exclude_IDs_sar,0))
    varlist_msk.append(np.delete(varlist_raw[ii].mask,exclude_IDs_sar,0))
varlist = [np.ma.array(varlist[ii],mask=varlist_msk[ii]) for ii in range(0,len(varlist))]

wnds_sar = varlist[0]
rmws_sar = varlist[1]


fig,ax = plt.subplots(figsize=(5,5))

scat = ax.scatter(wnds_wrf,rmws_wrf,edgecolors='',linewidths=0.1,\
                  c=np.array([np.where(np.array(list(set(events_wrf)))==ii)[0][0] for ii in events_wrf]),\
                  marker='o',cmap='jet',s=8,zorder=10,alpha=0.7)
binned_mean = scp.stats.binned_statistic(wnds_wrf,rmws_wrf,'mean',5)
binned_std = scp.stats.binned_statistic(wnds_wrf,rmws_wrf,'std',5)
#
#x_bin = (binned_mean.bin_edges[:-1]+binned_mean.bin_edges[1:])/2
#y_bin = binned_mean.statistic
#ax.plot(x_bin,y_bin,c='red')
#plt.fill_between(x_bin, y_bin-binned_std.statistic, y_bin+binned_std.statistic,color='darkred',alpha=0.4)
#plt.grid(True)

cmap = plt.get_cmap('rainbow')
for ii in range(0,len(list(set(events_wrf)))):
    cyc = list(set(events_wrf))[ii]
    ax.scatter(wnds_wrf[::6][events_wrf[::6]==cyc],rmws_wrf[::6][events_wrf[::6]==cyc],edgecolors='k',linewidths=0.2,\
               c=cmap(float(ii)/len(list(set(events_wrf)))),marker='o',s=8,zorder=10,alpha=0.7,\
               label='WRF-'+list(set(events_wrf))[ii])
binned_mean = scp.stats.binned_statistic(wnds_wrf[::6],rmws_wrf[::6],'mean',5)
binned_std = scp.stats.binned_statistic(wnds_wrf[::6],rmws_wrf[::6],'std',5)

x_bin = (binned_mean.bin_edges[:-1]+binned_mean.bin_edges[1:])/2
y_bin = binned_mean.statistic
ax.plot(x_bin,y_bin,c='g',label='binned mean values, WRF',zorder=3)
plt.fill_between(x_bin, y_bin-binned_std.statistic, y_bin+binned_std.statistic,color='darkgreen',alpha=0.4,zorder=4)
plt.grid(True)

scat = ax.scatter(wnds_sar,rmws_sar,edgecolors='k',linewidths=0.2,c='gray',s=10,label='SAR',marker='^',zorder=10)
binned_mean = scp.stats.binned_statistic(wnds_sar,rmws_sar,'mean',5)
binned_std = scp.stats.binned_statistic(wnds_sar,rmws_sar,'std',5)

x_bin = (binned_mean.bin_edges[:-1]+binned_mean.bin_edges[1:])/2
y_bin = binned_mean.statistic
ax.plot(x_bin,y_bin,c='k',label='binned mean values, SAR',zorder=1)
plt.fill_between(x_bin, y_bin-binned_std.statistic, y_bin+binned_std.statistic,color='gray',alpha=0.4,zorder=2)
plt.grid(True)

ax.legend(loc='upper right',ncol=2,fontsize=8)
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
ax2.spines['bottom'].set_position(('outward', 40))
ax2.set_xlabel('Category (Saffir-Simpson scale)',fontsize=8,color='crimson')
ax2.set_xlim(ax.get_xlim())
plt.grid(True,color='crimson')
ax.set_xlabel('$V_{Max} (m.s^{-1})$',fontsize=10)
ax.set_ylabel('$RMW (km)$',fontsize=10)
ax.tick_params(axis = 'both', which = 'major', labelsize = 10)
ax2.tick_params(axis = 'both', which = 'major', labelsize = 8, color='crimson', labelcolor='crimson')
plt.tight_layout()

plt.savefig(path_save_figs+'eye_contraction.png',dpi=500)
plt.close(fig)

#%%

variables_plots = np.array(['MAXWIND','RMW_AZIM_AVG'])

for k in range(0,len(variables_plots)):
    fig0,ax0 = plt.subplots(figsize=(10,10))
    xlims = [1,2,4]
    [figs1,axs1] = [[],[]]
    for xlim in xlims:
        fig1, ax1 = plt.subplots(figsize=(10,10))
        figs1.append(fig1)
        axs1.append(ax1)
    fig2,ax2 = plt.subplots(figsize=(10,10))
    fig3,ax3 = plt.subplots(figsize=(7,4))

    names_grps = ['WRF','SAR']
    linestyles = ['-','-.']
    alphas = [0.3,0.1]
    markers = ['^','v']
    mecs = ['k',None]
    mcs = ['w','grey']
    sizes = [80,60]

    for p in range(0,2):
        data = [data_wrf,data_sar][p]
        lats_eye = [lats_eye_wrf[::6],lats_eye_sar][p]
        radius_scaled = [radius_scaled_wrf,radius_scaled_sar][p]
        wind_distribs = [windmaxs_distrib_wrf,windmaxs_distrib_sar][p]
        radial_profiles_scaled = [radial_profiles_scaled_wrf[::6],radial_profiles_scaled_sar][p]
        radial_profiles_scaled_radius_wind = [radial_profiles_scaled_radius_wind_wrf[::6],radial_profiles_scaled_radius_wind_sar][p]
        radius_vectors_km_scaled = [radius_vectors_km_scaled_wrf[::6],radius_vectors_km_scaled_sar][p]
        eye_limits = np.array(data.VAR_VALUE[data.VAR_NAME=='EYE_RADIUS'].tolist())
        eyewall_limits = np.array(data.VAR_VALUE[data.VAR_NAME=='EYEWALL_RADIUS'].tolist())
        exclude_IDs = [exclude_IDs_wrf[::6],exclude_IDs_sar][p]
        var = data.VAR_VALUE[data.VAR_NAME == variables_plots[k]].tolist()
        if names_grps[p] == 'WRF':
            var = np.array(var)[::6]
            eye_limits = eye_limits[::6]
            eyewall_limits = eyewall_limits[::6]
        else:
            var = np.array(var)
#        var = np.max(radial_profiles_scaled,axis=1)
        rad_scaled = radius_scaled.copy()
        radial_prof_scaled = radial_profiles_scaled.copy()
        radial_prof_scaled_radius_wind = radial_profiles_scaled_radius_wind.copy()
        radius_vect_km_scaled = radius_vectors_km_scaled.copy()

        """Plots for average radial profiles"""

        if ((variables_plots[k] == 'MAXWIND')|(variables_plots[k] == 'MAXWIND_AZIM_AVG')):
            " intensity categories "
            cats = np.array([0,17,32,42,49,58,70])
            labels_cats = np.array(['TD','TS','C1','C2','C3','C4', 'C5'])
            colors = np.array(['deepskyblue','aqua','lightblue','gold','darkorange','orangered','firebrick'])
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
            cats = np.array([np.nanmin(var),-5.,5.])
            labels_cats = np.array(['<-5','-5 to 5','$\geqslant 5$'])
            cmap = mpl.cm.get_cmap('RdYlBu')
            colors = np.array([cmap((float(ii)/(len(labels_cats)))/(float(len(labels_cats)-1)/len(labels_cats))) for ii in range(0,(len(labels_cats)))])
            cat_name = 'int_rate'
            legend = 'Intensification Rate \n(m/s/day)'
        elif variables_plots[k] == 'ABS_INT_RATE':
            " Absolute Intensification Rate Categories "
            cats = np.array([np.nanmin(var),1.,10.])
            labels_cats = np.array(['<1','1 to 10','>10'])
            cmap = mpl.cm.get_cmap('bone_r')
            colors = np.array([cmap((float(ii)/(len(labels_cats)))/(float(len(labels_cats)-1)/len(labels_cats))) for ii in range(0,(len(labels_cats)))])
            cat_name = 'abs_int_rate'
            legend = 'Absolute Intensification Rate \n(m/s/day)'
        elif variables_plots[k] == 'ABS_LAT':
            " Absolute Latitude Categories "
            cats = np.array([np.nanmin(var),15.,20.,25.])
            labels_cats = np.array(['<15','15 to 20','20 to 25','>25'])
            cmap = mpl.cm.get_cmap('RdPu')
            colors = np.array([cmap((float(ii)/(len(labels_cats)))/(float(len(labels_cats)-1)/len(labels_cats))) for ii in range(0,(len(labels_cats)))])
            cat_name = 'abs_latitude'
            legend = 'Absolute Latitude \n(m/s/day)'
    
        inds_cat = []
        labs_cat = []
        for i in range(0,len(cats)):
            if i < len(cats)-1:
    #            if len(np.where((var > cats[i]) & (var <= cats[i+1]))[0])>0:
                inds_cat.append(np.where((var > cats[i]) & (var <= cats[i+1]))[0])
                labs_cat.append(labels_cats[i])
            else:
    #            if len(np.where(var > cats[i])[0])>0:
                inds_cat.append(np.where(var > cats[i])[0])
                labs_cat.append(labels_cats[i])
        
        inds_cat_slct = np.where(np.array([len(inds) for inds in inds_cat])>3)[0]
        mean_profiles_cats = [np.nanmean(radial_prof_scaled[inds],axis=0) for inds in inds_cat if len(inds)>3]
        wind_distrib_std_cats = [np.nanmean(np.array([np.nanstd(wind_distribs[ind]) for ind in inds])) for inds in inds_cat if len(inds)>3]
        print("mean STD :"+str(np.mean(wind_distrib_std_cats)))
        nb_smp_cats = [len(inds) for inds in inds_cat if len(inds)>3]
        mean_rmws_cats = [np.nanmean([radius_vect_km_scaled[ii][np.where(radial_prof_scaled[ii]==np.nanmax(radial_prof_scaled[ii]))[0][0]] for ii in inds_cat[i]],axis=0) for i in inds_cat_slct]
        eye_radius_cats = [np.nanmean(eye_limits[inds_cat[inds_cat_slct[ii]]])/mean_rmws_cats[ii] for ii in range(0,len(inds_cat_slct))]
        eyewall_radius_cats = [np.nanmean(eyewall_limits[inds_cat[inds_cat_slct[ii]]])/mean_rmws_cats[ii] for ii in range(0,len(inds_cat_slct))]
        mean_mws_cats = [np.nanmean([np.nanmax(radial_prof_scaled[ii]) for ii in inds],axis=0) for inds in inds_cat if len(inds)>3]
        lats_cats = [np.nanmean([lats_eye[ii] for ii in inds],axis=0) for inds in inds_cat if len(inds)>3]
        V_chav_cats_mean = [cmp_chavas_profile(mean_rmws_cats[ii],mean_mws_cats[ii],lats_cats[ii])[0] for ii in range(0,len([ind for ind in inds_cat if len(ind)>3]))]
        radius_cats_mean = [cmp_chavas_profile(mean_rmws_cats[ii],mean_mws_cats[ii],lats_cats[ii])[1] for ii in range(0,len([ind for ind in inds_cat if len(ind)>3]))]
        median_profiles_cats = [np.nanmedian(radial_prof_scaled[inds],axis=0) for inds in inds_cat if len(inds)>3]
        median_profiles_qrt_1 = [np.nanquantile(radial_prof_scaled[inds],0.25,axis=0) for inds in inds_cat if len(inds)>3]
        median_profiles_qrt_2 = [np.nanquantile(radial_prof_scaled[inds],0.75,axis=0) for inds in inds_cat if len(inds)>3]
        stds_profiles_cats = [np.nanstd(radial_prof_scaled[inds],axis=0) for inds in inds_cat if len(inds)>3]
        median_rmws_cats = [np.nanmedian([radius_vect_km_scaled[ii][np.where(radial_prof_scaled[ii]==np.nanmax(radial_prof_scaled[ii]))[0][0]] for ii in inds],axis=0) for inds in inds_cat if len(inds)>3]
        median_mws_cats = [np.nanmedian([np.nanmax(radial_prof_scaled[ii]) for ii in inds],axis=0) for inds in inds_cat if len(inds)>3]
        lats_cats = [np.nanmedian([lats_eye[ii] for ii in inds],axis=0) for inds in inds_cat if len(inds)>3]
        V_chav_cats_median = [cmp_chavas_profile(median_rmws_cats[ii],median_mws_cats[ii],lats_cats[ii])[0] for ii in range(0,len([ind for ind in inds_cat if len(ind)>3]))]
        radius_cats_median = [cmp_chavas_profile(median_rmws_cats[ii],median_mws_cats[ii],lats_cats[ii])[1] for ii in range(0,len([ind for ind in inds_cat if len(ind)>3]))]
        inds_nodata = [np.where(np.array(labs_cat)==labels_cats[ii])[0][0] for ii in range(0,len(labels_cats)) if len(inds_cat[ii])>3]
        labels_cats = labels_cats[inds_nodata]
        colors = colors[inds_nodata]
    
        avg_grad_cats = []
        for ii in range(0,len(np.where(np.array([len(iii)>3 for iii in inds_cat]))[0])):
    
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


        [fig,ax] = [fig0,ax0]
        for ii in range(0,len(np.where(np.array([len(iii)>3 for iii in inds_cat]))[0])):
            
            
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
            ax.plot(radius_scaled_wrf,mean_profiles_cats[ii],c='k',lw=3,zorder=2)
            ax.plot(radius_scaled_wrf,mean_profiles_cats[ii],c=colors[ii],ls=linestyles[p],label=names_grps[p]+' '+labels_cats[ii]+', #'+str(nb_smp_cats[ii]),lw=2,zorder=2)
            ax.plot(radius_scaled_wrf,median_profiles_qrt_1[ii],c=colors[ii],lw=1,ls='-.',zorder=2)
            ax.plot(radius_scaled_wrf,median_profiles_qrt_2[ii],c=colors[ii],lw=1,ls='-.',zorder=2)        
            ax.fill_between(radius_scaled_wrf,median_profiles_qrt_1[ii],median_profiles_qrt_2[ii],color=colors[ii],alpha=alphas[p],zorder=1)
            #ax.plot(radius_scaled,radial_prof_ic,c='k',lw=5,zorder=0,ls='--')
            if (ii==len(np.where(np.array([len(iii)>3 for iii in inds_cat]))[0])-1)&(p==0):
                ax.plot(radius_scaled_wrf[argmin_ic],radial_prof_ic[argmin_ic],'X',mfc='w',ms=15,mec='k',mew=3,zorder=5,label='eye boundary')
            else:
                ax.plot(radius_scaled_wrf[argmin_ic],radial_prof_ic[argmin_ic],'X',mfc='w',ms=15,mec='k',mew=3,zorder=5)
    #        if ii==len(inds_cat)-1:
    #            ax.plot(radius_scaled[[np.abs(radius_scaled-1.).argmin(),np.abs(radius_scaled-3.).argmin()]],mean_profiles_cats[ii][[np.abs(radius_scaled-1.).argmin(),np.abs(radius_scaled-3.).argmin()]],'^',mfc='r',ms=12,mec='k',mew=3,zorder=5,label='near-core area')
    #        else:
    #            ax.plot(radius_scaled[[np.abs(radius_scaled-1.).argmin(),np.abs(radius_scaled-3.).argmin()]],mean_profiles_cats[ii][[np.abs(radius_scaled-1.).argmin(),np.abs(radius_scaled-3.).argmin()]],'^',mfc='r',ms=12,mec='k',mew=3,zorder=5)
        
        for kk in range(0,len(xlims)):
            xlim = xlims[kk]
    
            [fig,ax] = [figs1[kk],axs1[kk]]
    
            for ii in range(0,len(np.where(np.array([len(iii)>3 for iii in inds_cat]))[0])):
                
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
                
                if p==0:
                    ax.plot(radius_scaled_wrf,mean_profiles_cats[ii],c='k',lw=3,zorder=2)
                    ax.plot(radius_scaled_wrf,median_profiles_qrt_1[ii],c=colors[ii],lw=1,ls='-.',zorder=2)
                    ax.plot(radius_scaled_wrf,median_profiles_qrt_2[ii],c=colors[ii],lw=1,ls='-.',zorder=2)  
                ax.plot(radius_scaled_wrf,mean_profiles_cats[ii],c=colors[ii],ls=linestyles[p],label=names_grps[p]+' '+labels_cats[ii]+', #'+str(nb_smp_cats[ii])+', $\sigma_{AZ}=$'+'%.2f' %(wind_distrib_std_cats[ii]),lw=2,zorder=2)      
                ax.fill_between(radius_scaled_wrf,median_profiles_qrt_1[ii],median_profiles_qrt_2[ii],color=colors[ii],alpha=alphas[p],zorder=1)
                if (ii==len(np.where(np.array([len(iii)>3 for iii in inds_cat]))[0])-1) & (p==0):
                    ax.scatter(eye_radius_cats[ii],np.interp(eye_radius_cats[ii],radius_scaled,radial_prof_ic),marker='v',c=mcs[p],edgecolors=mecs[p],s=sizes[p],zorder=5,label='$R_{EW_{INT}}$')
                    ax.scatter(eyewall_radius_cats[ii],np.interp(eyewall_radius_cats[ii],radius_scaled,radial_prof_ic),marker='^',c=mcs[p],edgecolors=mecs[p],s=sizes[p],zorder=5,label='$R_{EW_{EXT}}$')
#                    ax.axvspan(radius_scaled_wrf[np.nanargmax(mean_profiles_cats[ii])],radius_scaled_wrf[min(3*np.nanargmax(mean_profiles_cats[ii]),len(radius_scaled_wrf)-1)],color='grey',alpha=0.3,label='near-cor area',zorder=0)
                else:
                    ax.scatter(eye_radius_cats[ii],np.interp(eye_radius_cats[ii],radius_scaled,radial_prof_ic),marker='v',c=mcs[p],edgecolors=mecs[p],s=sizes[p],zorder=5)
                    ax.scatter(eyewall_radius_cats[ii],np.interp(eyewall_radius_cats[ii],radius_scaled,radial_prof_ic),marker='^',c=mcs[p],edgecolors=mecs[p],s=sizes[p],zorder=5)

            legend = ax.legend(fontsize=18,loc='upper right',frameon=True,framealpha=0.4,fancybox=True,ncol=1)
            plt.setp(legend.get_title(),horizontalalignment='left')
            ax.grid(True)
            ax.set_xlabel('R/RMW',fontsize=22)
            ax.set_xlim((0,xlim))
            ax.set_ylim((0,70))
            ax.set_ylabel('Azimuthally Averaged Wind Speed (m/s)',fontsize=22)
            ax.tick_params(axis = 'both', which = 'major', labelsize = 22)
            if p==1:
                fig.savefig(path_save_figs+'avg_profile_cat_'+cat_name+'_xlim_'+str(xlims[kk])+'.png',dpi=200)
    
        [fig,ax]=[fig2,ax2]
    
        for ii in range(0,len(np.where(np.array([len(iii)>3 for iii in inds_cat]))[0])):
            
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
    
            [ax.plot(radius_scaled_wrf,radial_prof_scaled[inds_cat[ii][iii]],c=colors[ii],alpha=alphas[p],lw=0.2) for iii in range(0,len(inds_cat[ii]))]
            ax.plot(radius_scaled_wrf,mean_profiles_cats[ii],c='k',lw=3,zorder=2)
            ax.plot(radius_scaled_wrf,mean_profiles_cats[ii],c=colors[ii],ls=linestyles[p],label=names_grps[p]+' '+labels_cats[ii]+', #'+str(nb_smp_cats[ii]),lw=2,zorder=2)
            ax.plot(radius_scaled_wrf,radial_prof_ic,c='k',lw=5,zorder=0,ls='--')
            if (ii==len(np.where(np.array([len(iii)>3 for iii in inds_cat]))[0])-1)&(p==0):
                ax.plot(radius_scaled_wrf[[argmin_ic,argmax_ic]],radial_prof_ic[[argmin_ic,argmax_ic]],'X',mfc='w',ms=15,mec='k',mew=3,zorder=5,label='eyewall area')
            else:
                ax.plot(radius_scaled_wrf[[argmin_ic,argmax_ic]],radial_prof_ic[[argmin_ic,argmax_ic]],'X',mfc='w',ms=15,mec='k',mew=3,zorder=5)
        legend = ax.legend(title = legend,fontsize='xx-large',loc='upper right',frameon=True,fancybox=True)
        plt.setp(legend.get_title(),fontsize='xx-large',horizontalalignment='left')
        ax.grid(True)
        ax.set_xlabel('R/RMW',fontsize=22)
        ax.set_xlim((0,1.2))
        ax.set_ylim((0,70))
        ax.set_ylabel('Azimuthally Averaged Wind Speed (m/s)',fontsize=22)
        ax.tick_params(axis = 'both', which = 'major', labelsize = 22)
        if p==1:
            fig.savefig(path_save_figs+'avg_profile_cat_'+cat_name+'_ic.png',dpi=200)
    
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
    #    plt.savefig(path_save_figs+'avg_profile_cat_'+cat_name+'_difference.png',dpi=200)
    #    plt.close(fig)
    
        [fig,ax] = [fig3,ax3]
    
        for ii in range(0,len(np.where(np.array([len(iii)>3 for iii in inds_cat]))[0])):
            ax.plot(radius_scaled_wrf,stds_profiles_cats[ii],c='k',lw=3,zorder=3)
            ax.plot(radius_scaled_wrf,stds_profiles_cats[ii],c=colors[ii],label=labels_cats[ii],lw=2,zorder=3) #+' ('+str(len(inds_cat[ii]))+' images)'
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
        ax.grid(True)
        ax.set_xlabel('R/RMW',fontsize=22)
        ax.set_xlim((0,1.1))
        #plt.ylim((0,np.nanmax(stds_profiles_cats_windsc)))
        ax.set_ylabel('Standard Deviation',fontsize=22)
        ax.tick_params(axis = 'both', which = 'major', labelsize = 22)
        if p==1:
            fig.tight_layout()
            fig.savefig(path_save_figs+'std_profile_cat_'+cat_name+'_ic.png',dpi=200)


#%%

variables_plots = np.array(['MAXWIND','RMW_AZIM_AVG','RMW_BT','RMW_AZIM_AVG','EYEWALL_GRAD','EYEWALL_GRAD_v_RK','NC_GRAD'])#,'VAR_YSLP','VAR_SHP','VAR_RMW','VAR_MW'])
legend_locs = ['upper left','upper left','upper left','upper right','upper left','upper left','upper left','upper right','upper right','upper right','upper right']
variables_short_names = ['Max. Wind','RMW_AZIM_AVG']

names_grps = ['WRF','SAR']
linestyles = ['-','-.']
alphas = [0.4,0.2]
markers = ['o','+']
mfcs = ['darkred','darkblue']
sizes = [15,35]
zorders = [10,9]


xlims_all = np.array([[13.72376316, 84.55167565],
       [13.65246018, 84.59069309],
       [13.65246018, 84.59069309],
       [13.06521403, 84.61865719]]) #zeros((len(variables_plots)-3,2))
ylims_all = np.array([[np.nan,  105.],
       [np.nan,  10.],
       [np.nan,  5.25],
       [np.nan,  1.18]]) #zeros((len(variables_plots)-3,2))
[figs1,axs1,figs2,axs2,handles2,labels2] = [[],[],[],[],[],[]]
for i in range(3,len(variables_plots)):
    fig1,ax11 = plt.subplots(figsize=(7,7))
    ax12 = ax11.twiny()
    figs1.append(fig1)
    axs1.append([ax11,ax12])
    if i==3:
        fig2,ax2 = plt.subplots(figsize=(12,10))
        plt.axis('off')
        gs = mpl.gridspec.GridSpec(nrows=1,ncols=5)
        ax21 = fig2.add_subplot(gs[0:1,0:4])
        ax22 = ax21.twiny()
        ax23 = fig2.add_subplot(gs[0:1,4:5])
        figs2.append(fig2)
        handles2.append([])
        labels2.append([])
        axs2.append([ax21,ax22,ax23])
    else:
        fig2,ax2 = plt.subplots(figsize=(8,7.5))
        ax22 = ax2.twiny()
        figs2.append(fig2)
        handles2.append([])
        labels2.append([])
        axs2.append([ax2,ax22])        
for p in range(0,2):
    print p
    data = [data_wrf,data_sar][p]
    events = [np.array(data_wrf.VAR_VALUE[data_wrf.VAR_NAME=='EVENT'].tolist()),np.array(data_sar.VAR_VALUE[data_sar.VAR_NAME=='EVENT'].tolist())][p]

    #exclude_IDs = [exclude_IDs_wrf[::6],exclude_IDs_sar][p]
   
    
    variables_short_names = ['Max. Wind','RMW']
    varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in variables_plots]
    varnames_plot = [np.array(data.VAR_LONG_NAME[data.VAR_NAME == i])[0] for i in variables_plots]
    log_scale_y = ['VAR_' in i for i in variables_plots]

    if names_grps[p] == 'WRF':
        varlist = np.array(varlist)
        inds_bs = np.array([np.random.choice(np.arange(0,len(varlist[0])),int(len(varlist[0])*0.8),replace=True) for k in range(0,100)])

        
    else:
        varlist = np.array(varlist)     
    ## Standardize data
    
    " Plots for average values of Inner-core radial gradient "
    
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
    elif variables_plots[0] == 'INT_RATE':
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
    
    if variables_plots[1] == 'MAXWIND':
        " intensity categories "
        cats_sec = 50.
        labels_cats_sec = np.array(['$< Cat.3$','$\geqslant Cat.3$'])
        cat_name_sec = 'intensity'
        legend_sec = 'Category \n(Saffir-Simpson)'
    elif (variables_plots[1] == 'RMW_AZIM_AVG')|(variables_plots[1] == 'RMW_AZIM_AVG'):
        " RMW categories "
        cats_sec = 40.
        labels_cats_sec = np.array(['$<40km$','$\geqslant40km$'])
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
        names_inds_sec.append([variables_plots[0]+' '+labs_cat[i]+', '+variables_plots[1]+labels_cats_sec[0],variables_plots[0]+' '+labs_cat[i]+', '+variables_plots[1]+labels_cats_sec[1]])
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
        
        absc_cats = np.array([np.nanmedian(varlist[0][inds]) for inds in inds_cat if len(inds)>0])
        mean_cats =  np.array([np.nanmedian(varlist[i][inds]) for inds in inds_cat if len(inds)>0])
        mean_cats_0 =  np.array([np.nanmedian(varlist[i][inds],axis=0) for inds in inds_sec[:,0] if len(inds)>5])
        mean_cats_1 =  np.array([np.nanmedian(varlist[i][inds],axis=0) for inds in inds_sec[:,1] if len(inds)>5])
        type_mean = 'median'
        mean_cats = np.array([cmp_bootstrap_interval([varlist[i,np.intersect1d(bs,inds)] for bs in inds_bs],\
                                                                  stat='median')[0] for inds in inds_cat if len(inds)>0])
        bs_95interval = np.array([cmp_bootstrap_interval([varlist[i,np.intersect1d(bs,inds)] for bs in inds_bs],\
                                                                  stat='median')[1] for inds in inds_cat if len(inds)>0])

    
        qrt1_cats = np.array([np.nanquantile(varlist[i][inds],0.25,axis=0) for inds in inds_cat if len(inds)>0])
        qrt1_cats_0 = np.array([np.nanquantile(varlist[i][inds],0.25,axis=0) for inds in inds_sec[:,0] if len(inds)>5])
        qrt1_cats_1 = np.array([np.nanquantile(varlist[i][inds],0.25,axis=0) for inds in inds_sec[:,1] if len(inds)>5])
        qrt2_cats = np.array([np.nanquantile(varlist[i][inds],0.75,axis=0) for inds in inds_cat if len(inds)>0])
        qrt2_cats_0 = np.array([np.nanquantile(varlist[i][inds],0.75,axis=0) for inds in inds_sec[:,0] if len(inds)>5])
        qrt2_cats_1 = np.array([np.nanquantile(varlist[i][inds],0.75,axis=0) for inds in inds_sec[:,1] if len(inds)>5])
        std_cats = np.array([np.nanstd(varlist[i][inds],axis=0) for inds in inds_cat if len(inds)>0])
        
        if i>=3:
            fs=7
        
            fs_lab = 18
            fs_leg = 14
            sc_ms = 12
            pl_ms=8
            fig,axs = figs2[i-3],axs2[i-3]
            ax = axs[0]
            axs[1].set_visible(False)
            ax.vlines(x=cats,ymin=ylims_all[i-3][0],ymax=ylims_all[i-3][1],linewidths=0.8,linestyles='--',color='k')
#            ax.set_xlim(xlims_all[i-3])
#            ax.set_ylim(ylims_all[i-3])
#            if p==1:
            xlims = ax.get_xlim()
#                for ii in range(1,len(cats)-1):
#                    ax.hlines(y=mean_cats[ii-1],xmin=cats[ii],xmax=cats[ii+1],linewidths=0.8,linestyles='--',color='k')
#                ax.hlines(y=mean_cats[-1],xmin=cats[-1],xmax=xlims[1],linewidths=0.8,linestyles='--',color='k')
            ax.set_xlim(xlims)
            ax.tick_params(axis = 'both', which = 'major', labelsize = fs_lab)
            
            if log_scale_y[i]:
                ax.set_yscale('log')
            ax.set_xlabel(varnames_plot[0]+' ($m.s^{-1}$)',fontsize=fs_lab)
            if i!=3:
                ax.set_ylabel(varnames_plot[i],fontsize=fs_lab)
            else:
                ax.set_ylabel(varnames_plot[i]+' (km)',fontsize=fs_lab)
            ax.grid(True)
            vmaxs = varlist[0]
            rmaxs = varlist[1]
            names_cats_hist = ['$V_{MAX} \leq 50m.s^{-1}$,\n$RMW > 50km$','$V_{MAX} \leq 50m.s^{-1}$,\n$RMW \leq 50km$','$V_{MAX} > 50m.s^{-1}$']
            colors = ['orangered','mediumorchid','indigo']
    #        handles = []
    #        labels = []
            if p==0:
                cmap = plt.get_cmap('jet')
                for ii in range(0,len(list(set(events)))):
                    cyc = list(set(events))[ii]
                    scat_wrf = ax.scatter(varlist[0][events==cyc],varlist[i][events==cyc],marker=markers[p],\
                            c=cmap(float(ii)/len(list(set(events)))),cmap='jet',\
                            edgecolors=cmap(float(ii)/len(list(set(events)))),s=sizes[p],alpha=0.4,\
                            label=names_grps[p]+'-'+cyc,zorder=zorders[p])    
                    handles2[i-3].append(scat_wrf)
                    labels2[i-3].append(names_grps[p]+'-'+cyc)
                legend = ax.legend(handles2[i-3],labels2[i-3],fontsize=fs_leg,ncol=3,loc=legend_locs[i],frameon=True,fancybox=True)
                #fig.savefig(path_save_figs+'distrib_'+variables_plots[i]+'_v_'+variables_plots[0]+'_0.png',dpi=200)
            if p==1:
                scat_sar = ax.scatter(varlist[0],varlist[i],marker=markers[p],c=mfcs[p],edgecolors='k',s=sizes[p],\
                                      label=names_grps[p],zorder=zorders[p])
                handles2[i-3].append(scat_sar)
                labels2[i-3].append(names_grps[p])
                legend = ax.legend(handles2[i-3],labels2[i-3],fontsize=fs_leg,ncol=3,loc=legend_locs[i],frameon=True,fancybox=True)
                #fig.savefig(path_save_figs+'distrib_'+variables_plots[i]+'_v_'+variables_plots[0]+'_2.png',dpi=200)
            mean_pl = ax.plot(absc_cats,mean_cats,'-o',ms=pl_ms,c=mfcs[p],label='Median',zorder=zorders[p]+1)
            #std_pl = ax.fill_between(absc_cat, mean_cats-std_cats, mean_cats+std_cats,color=mfcs[p],alpha=0.3,label='STD')
            qrt1 = ax.plot(absc_cats,mean_cats-std_cats,'--',ms=pl_ms,c=mfcs[p],zorder=zorders[p]+1)
            qrt2 = ax.plot(absc_cats,mean_cats+std_cats,'--',ms=pl_ms,c=mfcs[p],zorder=zorders[p]+1)
            handles2[i-3].append(mean_pl[0])
            handles2[i-3].append((qrt1[0],qrt2[0]))
            labels2[i-3].append(names_grps[p]+' median')
            labels2[i-3].append(names_grps[p]+' STD')            
            legend = ax.legend(handles2[i-3],labels2[i-3],fontsize=fs_leg,ncol=2,loc=legend_locs[i],frameon=True,fancybox=True)
            #fig.savefig(path_save_figs+'distrib_'+variables_plots[i]+'_v_'+variables_plots[0]+'_'+str(2*p+1)+'.png',dpi=200)
            bs_conf_int = ax.fill_between(absc_cats,bs_95interval[:,0],bs_95interval[:,1],color=mfcs[p],alpha=0.3,\
                                              label='Bootstrap 95% conf. int.',zorder=zorders[p]+2)
            handles2[i-3].append(bs_conf_int)
            labels2[i-3].append('95% conf. int.')
            
    #            handles.extend(scat)
    #            labels.extend(names_cats_hist[ii])
    #        ax.plot(varlist[0],varlist[i],'+',c='gray',label='samples')
    #        handles.extend(mean_pl[0])
    #        labels.extend('average values\n by category')
            #ax.fill_between(mean_maxwnds_cats, qrt1_cats, qrt2_cats,color='gray',alpha=0.3,label='quartiles by category')
    #        handles.extend(std_pl[0]ax)
    #        labels.extend('average values\n by category')

            if i==3:
                ax3 = axs[2]
                bin_every = 5
                hist = sb.kdeplot(rmaxs,ax=ax3,shade=True,linewidth=3,color=mfcs[p],bw=2.,\
                                  label = names_grps[p],vertical=True)
            
                #,label=names_cats_hist[i]+', std='+'%.3f' %(np.std(rmws[inds_hist[i]]))+' (#'+str(len(inds_hist[i][0]))+')',\
                #zorder=zorders[i])
                if p==1:
                    ylims_all[i-3] = [np.nanmin(np.column_stack([np.array(ax.get_ylim()),ylims_all[i-3]])[0]),\
                                     np.nanmax(np.column_stack([np.array(ax.get_ylim()),ylims_all[i-3]])[1])]
                    ax3.set_ylim(ylims_all[i-3])
                    ax3.set_ylabel('RMW',fontsize=fs_lab)
                    ax3.set_xlabel('Density',fontsize=fs_lab)
                    ax3.grid(True)
                    ax3.tick_params(axis = 'both', which = 'major', labelsize = fs_lab)
                    ax3.yaxis.tick_right()
                    ax3.yaxis.set_label_position("right")
            
            if p==1:
                xlims_all[i-3] = [np.nanmax(np.column_stack([np.array(ax.get_xlim()),xlims_all[i-3]])[0]),\
                                 np.nanmax(np.column_stack([np.array(ax.get_xlim()),xlims_all[i-3]])[1])]
                ylims_all[i-3] = [np.nanmax(np.column_stack([np.array(ax.get_ylim()),ylims_all[i-3]])[0]),\
                                 np.nanmax(np.column_stack([np.array(ax.get_ylim()),ylims_all[i-3]])[1])]    
                ax.set_xlim(xlims_all[i-3])
                ax.set_ylim(ylims_all[i-3])
                ax2 = ax.twiny()
                newlabel = ['          TD','                    TS','             1','          2', '           3', '               4', '               5'] # labels of the xticklabels: the position in the new x-axis
                newpos   = [0,17,32,42,49,58,70]   # position of the xticklabels in the old x-axis
                ax2.set_xticks(newpos)
                ax2.set_xticklabels(newlabel)
                ax2.tick_params(labelsize = fs_lab,color='crimson')
                
                for label in ax2.xaxis.get_ticklabels():
                    label.set_horizontalalignment('right')
                
                ax2.xaxis.set_ticks_position('bottom') # set the position of the second x-axis to bottom
                ax2.xaxis.set_label_position('bottom') # set the position of the second x-axis to bottom
                ax2.spines['bottom'].set_position(('outward', 60))
                ax2.set_xlabel('Category (Saffir-Simpson scale)',fontsize=fs_lab,color='crimson')
                ax2.grid(True,color='crimson')
                ax2.set_xlim(xlims_all[i-3])
                fig.tight_layout()
                fig.savefig(path_save_figs+'distrib_'+variables_plots[i]+'_v_'+variables_plots[0]+'.png',dpi=200)
                plt.close(fig)


#%%
    

variables_plots = np.array(['INT_RATE_D3H','MAXWIND','RMW_AZIM_AVG','RMW_AZIM_AVG','EYEWALL_GRAD','EYEWALL_GRAD_v_RK','NC_GRAD','VAR_YSLP','VAR_SHP','VAR_RMW','VAR_MW'])
legend_locs = ['upper left','upper left','upper left','upper left','upper left','upper left','upper left','upper left','upper right','upper right','upper left']
variables_short_names = ['Int. rate','Vmax','RMW_AZIM_AVG']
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
    cats_sec = 40.
    labels_cats_sec = np.array(['<40km',' \geqslant 40km'])
    cat_name_sec = 'RMW_AZIM_AVG'
    legend_sec = 'RMW categories'
elif variables_plots[1] == 'ABS_LAT':
    " Absolute latitude categories "
    cats_sec = 20.
    labels_cats_sec = np.array(['<20', '>20'])
    cat_name_sec = 'abs_latitude'
    legend_sec = 'Absolute latitude (deg)'

if (variables_plots[2] == 'RMW_AZIM_AVG'):
    " RMW categories "
    cats_sec_2 = 40.
    labels_cats_sec_2 = np.array(['<40km',' \geqslant 40km'])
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


mean_maxwnds_cats = [np.nanmean(varlist[0][inds],axis=0) for inds in inds_cat if len(inds)>0]
mean_rmws_cats = [np.nanmean(varlist[1][inds],axis=0) for inds in inds_cat if len(inds)>0]

mean_absc_cats_0 = [np.nanmean(varlist[0][inds],axis=0) for inds in inds_sec[:,0] if len(inds)>5]

mean_absc_cats_1 = [np.nanmean(varlist[0][inds],axis=0) for inds in inds_sec[:,1] if len(inds)>5]

mean_absc_cats_2 = [np.nanmean(varlist[0][inds],axis=0) for inds in inds_sec[:,2] if len(inds)>5]

mean_absc_cats_3 = [np.nanmean(varlist[0][inds],axis=0) for inds in inds_sec[:,3] if len(inds)>5]


for i in range(3,len(variables_plots)):
    
    mean_cats =  [np.nanmean(varlist[i][inds]) for inds in inds_cat if len(inds)>0]
    qrt1_cats = [np.nanquantile(varlist[i][inds],0.25,axis=0) for inds in inds_cat if len(inds)>0]
    qrt2_cats = [np.nanquantile(varlist[i][inds],0.75,axis=0) for inds in inds_cat if len(inds)>0]

    mean_cats_0 = [np.nanmean(varlist[i][inds],axis=0) for inds in inds_sec[:,0] if len(inds)>5]
    qrt1_cats_0 = [np.nanquantile(varlist[i][inds],0.25,axis=0) for inds in inds_sec[:,0] if len(inds)>5]
    qrt2_cats_0 = [np.nanquantile(varlist[i][inds],0.75,axis=0) for inds in inds_sec[:,0] if len(inds)>5]
    inds_cats_0 = [ii for ii in range(0,len(inds_sec[:,0])) if len(inds_sec[:,0][ii])>5]
    nb_smp_0 = [len(inds) for inds in inds_sec[:,0] if len(inds)>5]

    mean_cats_1 =  [np.nanmean(varlist[i][inds],axis=0) for inds in inds_sec[:,1] if len(inds)>5]
    qrt1_cats_1 = [np.nanquantile(varlist[i][inds],0.25,axis=0) for inds in inds_sec[:,1] if len(inds)>5]
    qrt2_cats_1 = [np.nanquantile(varlist[i][inds],0.75,axis=0) for inds in inds_sec[:,1] if len(inds)>5]
    inds_cats_1 = [ii for ii in range(0,len(inds_sec[:,1])) if len(inds_sec[:,1][ii])>5]
    nb_smp_1 = [len(inds) for inds in inds_sec[:,1] if len(inds)>5]

    mean_cats_2 =  [np.nanmean(varlist[i][inds],axis=0) for inds in inds_sec[:,2] if len(inds)>5]
    qrt1_cats_2 = [np.nanquantile(varlist[i][inds],0.25,axis=0) for inds in inds_sec[:,2] if len(inds)>5]
    qrt2_cats_2 = [np.nanquantile(varlist[i][inds],0.75,axis=0) for inds in inds_sec[:,2] if len(inds)>5]
    inds_cats_2 = [ii for ii in range(0,len(inds_sec[:,2])) if len(inds_sec[:,2][ii])>5]
    nb_smp_2 = [len(inds) for inds in inds_sec[:,2] if len(inds)>5]
    
    mean_cats_3 =  [np.nanmean(varlist[i][inds],axis=0) for inds in inds_sec[:,3] if len(inds)>5]
    qrt1_cats_3 = [np.nanquantile(varlist[i][inds],0.25,axis=0) for inds in inds_sec[:,3] if len(inds)>5]
    qrt2_cats_3 = [np.nanquantile(varlist[i][inds],0.75,axis=0) for inds in inds_sec[:,3] if len(inds)>5]

    fig,ax = plt.subplots(figsize=(8,4))

    if len(inds_cats_0)>0:
        ax.bar(np.array(inds_cats_0)-0.2,mean_cats_0,yerr=[qrt1_cats_0,qrt2_cats_0],width=0.15,color='orangered',edgecolor='k',label=names_inds_sec[0][0]+', #'+str(np.sum(nb_smp_0)))
    if len(inds_cats_1)>0:
        ax.bar(np.array(inds_cats_1),mean_cats_1,yerr=[qrt1_cats_1,qrt2_cats_1],width=0.15,color='orangered',edgecolor='k',alpha=0.5,label=names_inds_sec[0][1]+', #'+str(np.sum(nb_smp_1)))
    if len(inds_cats_2)>0:
        ax.bar(np.array(inds_cats_2)+0.2,mean_cats_2,yerr=[qrt1_cats_2,qrt2_cats_2],width=0.15,color='purple',edgecolor='k',label=names_inds_sec[0][2]+', #'+str(np.sum(nb_smp_2)))
    plt.xlabel(varnames_plot[0])
    plt.ylabel(varnames_plot[i])
    plt.grid(True)
    legend = ax.legend(loc=legend_locs[i],frameon=True,fancybox=True)
    ax.set_xticks(np.arange(0,len(labels_cats)))
    ax.set_xticklabels(labels_cats)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(path_save_figs+'distrib_'+variables_plots[i]+'_v_'+variables_plots[0]+'_subgroups_morecats.png',dpi=200)
    plt.close(fig)

#%%

variables_plot_groups = [np.array(['MAXWIND','RMW_AZIM_AVG','VAR_YSLP','VAR_MW','VAR_RMW','VAR_SHP','MATURITY']),\
                         np.array(['MAXWIND','RMW_AZIM_AVG','EYEWALL_GRAD','NC_GRAD','RESILIENCY','EYEWALL_GRAD_v_RK','LOG_PERTURB_ANGLE_WN1','MATURITY'])]

plot_groups_names = ['vars_sigs_1d','2d_radial_distrib']

vars_normalize = [['VAR_YSLP','VAR_SHP','VAR_RMW','VAR_MW'],\
                  ['EYEWALL_GRAD','NC_GRAD','RESILIENCY','EYEWALL_GRAD_v_RK','LOG_PERTURB_ANGLE_WN1']]
lc_phases = np.array(['LC_PHASE_D1H','LC_PHASE_D6H','LC_PHASE_D12H'])

for p in range(0,len(variables_plot_groups)):
    [figs1,axs1] = [[],[]]
    [figs2,axs2] = [[],[]]
    for k in range(0,len(lc_phases)):
        fig1,ax1 = [],[]
        for i in range(0,2):
            f1,a1 = plt.subplots(figsize=(10,6))
            fig1.append(f1)
            ax1.append(a1)
        figs1.append(fig1)
        axs1.append(ax1)
        fig2, ax2 = plt.subplots(figsize=(10,6))
        figs2.append(fig2)
        axs2.append(ax2)

    names_grps = ['WRF','SAR']
    linestyles = ['-','-.']
    alphas = [1.,1.]
    markers = ['^','v']
    nb_smps_subcats = [0,0]
    nb_smps = [0,0]

    for pp in range(0,2):
        data = [data_wrf,data_sar][pp]
        exclude_IDs = [exclude_IDs_wrf[::6],exclude_IDs_sar][pp]

        variables_plots = variables_plot_groups[p]
        varlist_plot = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in variables_plots]
        varlist_lc = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in lc_phases]
        varnames_plot = [np.array(data.VAR_LONG_NAME[data.VAR_NAME == i])[0] for i in variables_plots]
        
        if names_grps[pp] == 'WRF':
            varlist_plot = np.array(varlist_plot)[:,::6]
            varlist_lc = np.array(varlist_lc)[:,::6]
        else:
            varlist_plot = np.array(varlist_plot)
            varlist_lc = np.array(varlist_lc)

        IDs_not_mature = np.where(varlist_plot[np.where(variables_plots=='MATURITY')[0]]<0.4)[0]
    
        if deal_outl == 1:
            varlist_plot = np.delete(varlist_plot,list(set(np.concatenate((IDs_not_mature,exclude_IDs)))),1)
            varlist_lc = np.delete(varlist_lc,list(set(np.concatenate((IDs_not_mature,exclude_IDs)))),1)
    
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
    
        inds_cat = np.array([np.where(varlist_plot[0] < cats)[0], np.where(varlist_plot[0] >= cats)[0]])
        labs_cat = labels_cats
    

        inds_sec = inds_cat
        names_inds_sec = [variables_plots[0]+ii for ii in labs_cat]
    
        for k in range(0,len(varlist_lc)):
            var_plot = varlist_lc[k]
            var_plot_name = lc_phases[k]
    
            if (var_plot_name == 'INT_RATE_D6H') | (var_plot_name == 'INT_RATE_D6H_6HA') | (var_plot_name == 'INT_RATE_D3H') | (var_plot_name == 'INT_RATE_D12H'):
                " Intensification Rate Categories "
                cats_ir = np.array([np.nanmin(varlist_plot[0]),-5.,5.])
                labels_cats_ir = np.array(['<-5','-5 to 5','$\geqslant 5$'])
                cmap_ir = mpl.cm.get_cmap('RdYlBu')
                colors_ir = np.array([cmap((float(ii)/(len(labels_cats)))/(float(len(labels_cats)-1)/len(labels_cats))) for ii in range(0,(len(labels_cats)))])
                cat_name_ir = 'int_rate'
                legend_ir = 'Intensification Rate \n(m/s/day)'
                inds_cat_ir = []
                inds_cat_ir_subcats = []
                labs_cat_ir = []
                for i in range(0,len(cats_ir)):
                    if i < len(cats_ir)-1:
                        if len(np.where((var_plot > cats_ir[i]) & (var_plot <= cats_ir[i+1]))[0])>0:
                            inds_cat_ir.append(np.where((var_plot > cats_ir[i]) & (var_plot <= cats_ir[i+1]))[0])
                            inds_cat_ir_subcats.append([np.where((var_plot > cats_ir[i]) & (var_plot <= cats_ir[i+1]) & 
                                                                 ([ii in inds_sec[iii] for ii in np.arange(0,len(var_plot))]))[0] for iii in range(0,len(inds_sec))])
                            labs_cat_ir.append(labels_cats_ir[i])
                    else:
                        if len(np.where(var_plot > cats_ir[i])[0])>0:
                            inds_cat_ir.append(np.where(var_plot > cats_ir[i])[0])
                            inds_cat_ir_subcats.append([np.where((var_plot > cats_ir[i]) & ([ii in inds_sec[iii] for ii in np.arange(0,len(var_plot))]))[0] for iii in range(0,len(inds_sec))])
                            labs_cat_ir.append(labels_cats_ir[i])
            elif 'LC_PHASE' in var_plot_name:
                " Intensification Rate Categories "
                cats_ir = np.array(np.sort(list(set(var_plot))))
                labels_cats_ir = np.array(['Decline        ','Intensification','Trough         ','Peak           '])
                colors_ir = np.array(['olivedrab','darkorchid','darkcyan','goldenrod'])
                cat_name_ir = 'LIFE_CYCLE_PHASE'
                legend_ir = 'Life Cycle Phase'
                inds_cat_ir = np.array([np.where(var_plot==j)[0] for j in cats_ir])
                inds_cat_ir_subcats = np.array([[np.where((var_plot==j) & ([ii in inds_sec[iii] for ii in np.arange(0,len(var_plot))]))[0] for iii in range(0,len(inds_sec))] for j in cats_ir])
                labs_cat_ir = labels_cats_ir
    
            # Standardize data
            varlist = varlist_plot
            for ii in np.array([np.where(variables_plots==iii)[0][0] for iii in vars_normalize[p]]):
                sc = MinMaxScaler()
                varlist[ii] = sc.fit_transform(varlist[ii].reshape(-1,1)).squeeze() # Scale data between 0 and 1
#                sc = StandardScaler()
#                varlist[ii] = sc.fit_transform(varlist[ii].reshape(-1,1)).squeeze()
    
            nb_samples_cats = [len(inds) for inds in inds_sec if len(inds)>0]
            labels_cats = names_inds_sec
    
            nb_smp_4sig_cats_subcats = np.array([[len(inds) for inds in inds_cat_ir_subcats[iii]] for iii in range(0,len(inds_cat_ir_subcats))])
            mean_variances_4sig_cats_subcats = np.array([[np.nanmean(varlist[2:len(varlist)-1][:,inds],axis=1) for inds in inds_cat_ir_subcats[iii]] for iii in range(0,len(inds_cat_ir_subcats))])
            median_variances_4sig_cats_subcats = np.array([[np.nanmedian(varlist[2:len(varlist)-1][:,inds],axis=1) for inds in inds_cat_ir_subcats[iii]] for iii in range(0,len(inds_cat_ir_subcats))])
            qrt1_variances_4sig_cats_subcats = np.array([[np.nanquantile(varlist[2:len(varlist)-1][:,inds],0.25,axis=1) for inds in inds_cat_ir_subcats[iii]] for iii in range(0,len(inds_cat_ir_subcats))])
            qrt2_variances_4sig_cats_subcats = np.array([[np.nanquantile(varlist[2:len(varlist)-1][:,inds],0.75,axis=1) for inds in inds_cat_ir_subcats[iii]] for iii in range(0,len(inds_cat_ir_subcats))])
            nb_smps_subcats[pp] = nb_smp_4sig_cats_subcats
    
            nb_smp_4sig_cats = np.array([len(inds) for inds in inds_cat_ir])
            mean_variances_4sig_cats = np.array([np.nanmean(varlist[2:len(varlist)-1][:,inds],axis=1) for inds in inds_cat_ir])
            median_variances_4sig_cats = np.array([np.nanmedian(varlist[2:len(varlist)-1][:,inds],axis=1) for inds in inds_cat_ir])
            qrt1_variances_4sig_cats = np.array([np.nanquantile(varlist[2:len(varlist)-1][:,inds],0.25,axis=1) for inds in inds_cat_ir])
            qrt2_variances_4sig_cats = np.array([np.nanquantile(varlist[2:len(varlist)-1][:,inds],0.75,axis=1) for inds in inds_cat_ir if len(inds)>0])
            nb_smps[pp] = nb_smp_4sig_cats

            for i in range(0,len(inds_sec)):
    
                fig,ax = figs1[k][i],axs1[k][i]
                widths = 1./((len(mean_variances_4sig_cats_subcats)+2)*2)
                for ii in range(0,len(mean_variances_4sig_cats_subcats)):
                    if nb_smp_4sig_cats_subcats[ii,i]>3:
                        if pp==1:
                            ax.bar(np.arange(0,len(mean_variances_4sig_cats_subcats[0,i]))/float(2)+float(ii)/(2*len(mean_variances_4sig_cats_subcats)+1)+1./(2*(len(mean_variances_4sig_cats_subcats)+1))+len(mean_variances_4sig_cats_subcats[0,i])/float(2)*pp,
                               mean_variances_4sig_cats_subcats[ii,i,:],widths,yerr=np.c_[median_variances_4sig_cats[ii,:]-qrt1_variances_4sig_cats[ii,:],qrt2_variances_4sig_cats[ii,:]-median_variances_4sig_cats[ii,:]].transpose(),
                               color=colors_ir[ii],edgecolor='k',alpha=alphas[pp],label=labels_cats_ir[ii]+', #'+str(nb_smps_subcats[0][ii,i])+' ('+names_grps[0]+')'+' #'+str(nb_smps_subcats[1][ii,i])+' ('+names_grps[1]+')')
                        else:
                            ax.bar(np.arange(0,len(mean_variances_4sig_cats_subcats[0,i]))/float(2)+float(ii)/(2*len(mean_variances_4sig_cats_subcats)+1)+1./(2*(len(mean_variances_4sig_cats_subcats)+1))+len(mean_variances_4sig_cats_subcats[0,i])/float(2)*pp,
                               mean_variances_4sig_cats_subcats[ii,i,:],widths,yerr=np.c_[median_variances_4sig_cats[ii,:]-qrt1_variances_4sig_cats[ii,:],qrt2_variances_4sig_cats[ii,:]-median_variances_4sig_cats[ii,:]].transpose(),
                               color=colors_ir[ii],edgecolor='k',alpha=alphas[pp])
                legend = ax.legend(loc='upper right',fontsize=10,title=legend_ir,frameon=True,fancybox=True)
                plt.setp(legend.get_title(),fontsize='large',horizontalalignment='left')
                ax.set_ylabel('Normalized Variance of Azimuthal Signal',fontsize=12)
                ax.set_ylim((0,1))
                ax.set_title(names_inds_sec[i],fontsize=20)
                ax.tick_params(axis = 'both', which = 'major', labelsize = 12)
                ax.set_xticks(np.arange(0,2*len(mean_variances_4sig_cats[0]))/float(2))
                if plot_groups_names[p]=='vars_sigs_1d':
                    ax.set_xticklabels([' '.join(iii.split(' ')[0:-1]) for iii in np.concatenate((varnames_plot[2:len(varlist)-1],varnames_plot[2:len(varlist)-1]))])
                else:
                    ax.set_xticklabels([' '.join(iii.split(' ')) for iii in np.concatenate((varnames_plot[2:len(varlist)-1],varnames_plot[2:len(varlist)-1]))])                    
                plt.setp(ax.get_xticklabels(), rotation=-20, ha="left",
                             rotation_mode="anchor")
                fl_out = path_save_figs+'hist_side_variances_'+var_plot_name+'_subcat_'+str(i)+'_'+plot_groups_names[p]
                fig.tight_layout()
                if pp==1:
                    fig.savefig(fl_out+'.png',dpi=100)
                    plt.close(fig)
    
            fig,ax = figs2[k],axs2[k]
            widths = 1./(2*(len(mean_variances_4sig_cats)+2))
            for ii in range(0,len(mean_variances_4sig_cats)):
                if pp==1:
                    ax.bar(np.arange(0,len(mean_variances_4sig_cats[0]))/float(2)+float(ii)/(2*(len(mean_variances_4sig_cats)+1))+1./(2*(len(mean_variances_4sig_cats)+1))+len(mean_variances_4sig_cats[0])/float(2)*pp,
                           mean_variances_4sig_cats[ii,:],widths,yerr=np.c_[median_variances_4sig_cats[ii,:]-qrt1_variances_4sig_cats[ii,:],qrt2_variances_4sig_cats[ii,:]-median_variances_4sig_cats[ii,:]].transpose(),
                           color=colors_ir[ii],edgecolor='k',alpha=alphas[pp],label=labels_cats_ir[ii]+', #'+str(nb_smps[0][ii])+' ('+names_grps[0]+')'+' #'+str(nb_smps[1][ii])+' ('+names_grps[1]+')')
                else:
                    ax.bar(np.arange(0,len(mean_variances_4sig_cats[0]))/float(2)+float(ii)/(2*(len(mean_variances_4sig_cats)+1))+1./(2*(len(mean_variances_4sig_cats)+1))+len(mean_variances_4sig_cats[0])/float(2)*pp,
                           mean_variances_4sig_cats[ii,:],widths,yerr=np.c_[median_variances_4sig_cats[ii,:]-qrt1_variances_4sig_cats[ii,:],qrt2_variances_4sig_cats[ii,:]-median_variances_4sig_cats[ii,:]].transpose(),
                           color=colors_ir[ii],edgecolor='k',alpha=alphas[pp])                    
            legend = ax.legend(loc='upper right',fontsize=10,title=legend_ir,frameon=True,fancybox=True)
            plt.setp(legend.get_title(),fontsize='large',horizontalalignment='left')
            ax.set_ylabel('Normalized Variance of Azimuthal Signal',fontsize=12)
            ax.tick_params(axis = 'both', which = 'major', labelsize = 12)
            ax.set_ylim((0,1))
            ax.set_xticks(np.arange(0,2*len(mean_variances_4sig_cats[0]))/float(2))
            if plot_groups_names[p]=='vars_sigs_1d':
                ax.set_xticklabels([' '.join(iii.split(' ')[0:-1]) for iii in np.concatenate((varnames_plot[2:len(varlist)-1],varnames_plot[2:len(varlist)-1]))])
            else:
                ax.set_xticklabels([' '.join(iii.split(' ')) for iii in np.concatenate((varnames_plot[2:len(varlist)-1],varnames_plot[2:len(varlist)-1]))])
            plt.setp(ax.get_xticklabels(), rotation=-20, ha="left",
                             rotation_mode="anchor")
            fl_out = path_save_figs+'hist_side_variances_'+var_plot_name+'_'+plot_groups_names[p]
            fig.tight_layout()
            if pp==1:
                fig.savefig(fl_out+'.png',dpi=100)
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
var_labels=['MAXWIND','RMW_AZIM_AVG','BASIN','CAT','TRSPD','INT_RATE_D12H','LOG_RMW','ABS_LAT','EYEWALL_GRAD','NC_GRAD','VAR_SHP','VAR_MW','VAR_DVDR','VAR_RMW']

var_labels_plots = [data_wrf.VAR_LONG_NAME[data_wrf.VAR_NAME == ii].tolist()[0] for ii in var_labels]

logs = [False,False,False,False,False,False,False,False,False,False,True,True,True,True]

sides = ['left','right','right','right','right','left','right','right','right','right','left','left','left','left']

var_labels_plots[5] = 'Intensification rate ($m.s^{-1}.day^{-1}$)'

groups = ['WRF','SAR','IBTrACs']
color_groups = ['darkred','darkblue','grey']
for i in range(0,len(var_labels)):
    fig0,ax0 = plt.subplots()
    fig,ax = plt.subplots(figsize=(4,3))
    xlims = []
    vars_plt = []
    for j in range(0,len(groups)):
        #range(0,len(groups)):
        if j<2:
            if j < 1:
                data = data_wrf
            else:
                data = data_sar
        
            varlist = [data.VAR_VALUE[data.VAR_NAME == ii].tolist() for ii in var_labels]
            
            nan_ind,varlist = remove_nan_samples(varlist)
            
            imgIDs = np.array(data.VAR_VALUE[data.VAR_NAME=='ID'].tolist())[nan_ind==0]
            
            ###      images à enlever     ###
            varlist_dtypes = [var.dtype for var in varlist]
            varlist = np.array(varlist)
            
            if not varlist_dtypes[i] in [np.dtype('float32'),np.dtype('float64')]:
                if var_labels[i]=='CAT':
                    labels=['TD','TS','1','2','3','4','5']
                else:
                    if j<2:
                        labels = ['EP','NA','NI','SI','WP']
                    else:
                        labels = ['NA','NEP','NWP','SP','SIO','NIO']
                samples = [len(np.where(varlist[i]==lab)[0]) for lab in labels]
                
                ax0.bar(np.arange(0,len(samples)),np.array(samples,dtype=np.float64)/len(varlist[i]),facecolor='grey',alpha=0.8,edgecolor='k',label=groups[j]+', #'+str(len(varlist[0])))
                ax0.set_xticklabels(labels)
                xlims.append((np.arange(0,len(samples)).min(),np.arange(0,len(samples)).max()))
                vars_plt.append(np.arange(0,len(samples)))
            else:
                var_plt = varlist[i].astype(varlist_dtypes[i])
                var_plt = var_plt[np.abs(var_plt)<1000]
                if logs[i]:
                    var_plt = np.log(var_plt)
                sb.distplot(var_plt,ax=ax0,color=None,kde_kws={"color":None,"alpha":0.},hist=False)
                xticks = ax0.get_xticks()
                vars_plt.append(var_plt)
        else:
            var_plt = vars_ibt[i]
            if logs[i]:
                var_plt = np.log(var_plt)
            vars_plt.append(var_plt)
            
    for j in range(0,len(groups)-1):
        var_plt = vars_plt[j]
        if i!=5:
            xlims.append((var_plt.min()-(var_plt.max()-var_plt.min())*0.05,var_plt.max()+(var_plt.max()-var_plt.min())*0.05))
        else:
            xlims.append((np.mean(var_plt)-3*np.std(var_plt),np.mean(var_plt)+3*np.std(var_plt)))
        
    for j in range(0,len(groups)):        
        var_plt = vars_plt[j]
        if var_plt!=[]:
            nbins = np.linspace(np.min(xlims),np.max(xlims),15) #np.arange(xticks[0]-np.diff(xticks)[0],xticks[-1]+np.diff(xticks)[0],np.diff(xticks)[0]/4.)
            hist,bins_nomat,patch = ax.hist(var_plt,bins=nbins,density=True,histtype='stepfilled',\
            facecolor=color_groups[j],alpha=0.5,edgecolor='k',label=groups[j]+', #'+str(len(var_plt)))
            ax.fill_between((nbins[0:-1]+nbins[1::])/2.,hist*0,hist,color=color_groups[j],alpha=0.)


    ax.set_xlim(np.array(xlims).min(),np.array(xlims).max())
    ax.grid(True,which='minor')
    xlabel = var_labels_plots[i]
    if logs[i]:
        ax.set_xticklabels(['%.3f' %(np.exp(tick)) for tick in ax.get_xticks()])
        xlabel += ' (log scale)'
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Probability Density')
    ax.legend(loc='upper '+sides[i],fontsize=8)
    ax.grid(True)
    #ax2.legend(loc='upper right',fontsize=6)
    fig.tight_layout()
    fig.savefig(path_save_figs+'hist_'+var_labels[i]+'.png',dpi=200)
    plt.close(fig)
    plt.close(fig0)
    

#%%


print('plots generated, stats OK !')

