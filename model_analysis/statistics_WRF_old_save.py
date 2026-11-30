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
from data_process_lib import cmp_chavas_profile, basin_name_code, extract_events_from_sig, extract_long_phases, extract_infos_bt
from data_plot_lib import def_map, def_map_objects, plot_colourline, make_cmap, plot_track
import pandas as pds
import netCDF4 as nc4
from stats_functions import remove_nan_samples,do_pca,cmp_bootstrap_interval
from basic_functions import smth_sig_expvar_pct, crosscorr, smth_mean, mape, rae, rmse_norm
import scipy as scp
import os
import matplotlib.pyplot as plt
import seaborn as sb
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import mean_squared_error as mse
from sklearn.linear_model import LinearRegression
from scipy.stats import linregress, kde
from matplotlib.patches import Patch
from data_plot_lib import make_cmap
from scipy.stats import gaussian_kde
from mpl_toolkits.axes_grid1 import make_axes_locatable
from extract_statistical_dataset import extract_statistical_dataset
import datetime
import matplotlib.patheffects as pe

cm_cyc = make_cmap(['k','darkslategrey','teal','darkturquoise',
                    'turquoise','paleturquoise','lightcyan','azure','ivory','gold','darkorange','orangered','firebrick','m','magenta'])

"""

This is the main script for statistical processing of model image extracted data. \n

1st section : definition of functions, reading the input file with image data and defining additional variables,
making control plots of comparison with best-track data

"""

processing_name = 'simus_moving_nest'
file_list_model = '/home/datawork-cersat-public/project/shoc/model_stat_analysis/'+processing_name+'/params_WRF_concat.nc'
outpath = '/home/datawork-cersat-public/project/shoc/model_stat_analysis/'+processing_name+'/'
path_out_proc = '/home/datawork-cersat-public/project/shoc/model_processing_leo/'+processing_name+'/'
path_save_figs = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/'
if not os.path.isdir(path_save_figs):
    os.system('mkdir -p '+path_save_figs)

data,exclude_IDs,radius_scaled,radial_profiles_scaled,radial_profiles_scaled_radius_wind,radius_vectors_km_scaled,windmaxs_distrib,\
windmaxs_distrib_smth,rmw_distrib,yslps_1,avg_eye_wind = extract_statistical_dataset(file_list_model,path_out_proc,type_data='WRF',fct_smp=1)

lats_eye = np.array(data.VAR_VALUE[data.VAR_NAME == 'LAT'].tolist())

#%%
vars_plot = ['MAXWIND','NC_GRAD','RESILIENCY','EYEWALL_GRAD','MW_TRANSFER_CNT','SHP_TRANSFER_CNT']
varlongnames = [np.array(data.VAR_LONG_NAME[data.VAR_NAME==varname].tolist())[0] for varname in vars_plot]
windspd = np.array(data.VAR_VALUE[data.VAR_NAME=='MAXWIND'].tolist(),dtype=np.float64)
events = np.array(data.VAR_VALUE[data.VAR_NAME=='EVENT'])
time_vect = np.array(data.VAR_VALUE[data.VAR_NAME=='DATE'])

vars_plot.append('VMAX_DER')
varlongnames.append('$\dot{V_{MAX}}$')

vars_plot.append('VMAX_SECDER')
varlongnames.append('$\ddot{V_{MAX}}$')

for k in range(0,len(vars_plot)):
    for cyc in list(set(events)):
        inds_ev = np.where(events==cyc)[0]
        t_vec_ev = time_vect[inds_ev]
        t_vec_flo = np.array([(tt-datetime.datetime(1,1,1)).total_seconds() for tt in t_vec_ev])
        if vars_plot[k]=='VMAX_DER':
            var_smth = np.gradient(smth_sig_expvar_pct(windspd[inds_ev],cutoff_period=15.,t_vect=t_vec_flo)[1])
        elif vars_plot[k]=='VMAX_SECDER':
            var_smth = np.gradient(np.gradient(smth_sig_expvar_pct(windspd[inds_ev],cutoff_period=15.,t_vect=t_vec_flo)[1]))
        elif not 'TRANSFER' in vars_plot[k]:
            var_smth = np.array(data.VAR_VALUE[data.VAR_NAME==vars_plot[k]].tolist(),dtype=np.float64)[inds_ev]
            var_smth = smth_sig_expvar_pct(var_smth,cutoff_period=15.,t_vect=t_vec_flo)[1]
        else:
            var_smth = np.array(data.VAR_VALUE[data.VAR_NAME==vars_plot[k]].tolist(),dtype=np.float64)[inds_ev]
        inds_pks = []
        inds_trs = []
        labels_ref = ['peaks','troughs']
        colors_ref = ['green','purple']
        markers_ref = ['^','v']
        inds_pks = np.where((np.gradient(var_smth)[0:-1]>0) & (np.gradient(var_smth)[1::]<=0))[0]
        inds_trs = np.where((np.gradient(var_smth)[0:-1]<=0) & (np.gradient(var_smth)[1::]>0))[0]
        fig,ax = plt.subplots(figsize=(4,1.5))
        ax.plot(t_vec_ev,var_smth,zorder=0)
        ylims = ax.get_ylim()
        ax.scatter(t_vec_ev[inds_pks],var_smth[inds_pks],marker=markers_ref[0],s=30,color=colors_ref[0],label=labels_ref[0],zorder=2)
        ax.scatter(t_vec_ev[inds_trs],var_smth[inds_trs],marker=markers_ref[1],s=30,color=colors_ref[1],label=labels_ref[1],zorder=2)
        ax.set_ylabel(varlongnames[k],fontsize=5)
        ax.legend(fontsize=5,ncol=2,loc='lower center')
        ax.set_title(cyc,fontsize=8)
        plt.setp(ax.get_xticklabels(),rotation=20,fontsize=7)
        plt.setp(ax.get_yticklabels(),fontsize=8)
        ax.set_ylim(ylims)
        fig.tight_layout()
        fig.savefig(path_save_figs+'pks_trs_'+cyc+'_'+vars_plot[k]+'.png',dpi=200)
        plt.close(fig)

#%%

var_labels=['MAXWIND','RMW_AZIM_AVG','BASIN','CAT','TRSPD','INT_RATE_D6H','LOG_RMW','ABS_LAT','EYEWALL_GRAD','NC_GRAD','VAR_SHP','VAR_RMW','VAR_YSLP','VAR_RMW']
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

#%%

var_groups_plot = [['MAXWIND_SMTH','NC_GRAD','RESILIENCY',\
                     'VAR_EXP_SHP_MID','VAR_EXP_MW_MID',\
                     'SHP_TRANSFER','MW_TRANSFER']]
var_long_names = [['intensity','average near-core\n gradient','resiliency',\
                   'mid. WNs eye \nshape exp. var.','mid. WNs $MW_{AZ}$\n exp. var.',\
                   'eye shape low-high\n WN transfer','$MW_{AZ}$ low-high\n WN transfer']]
name_grp = ['summary']
fracts_inc = []
fracts_dec = []
for i in range(0,len(var_groups_plot)):
    vars_plot = var_groups_plot[i]
    fracts_inc_var = []
    fracts_dec_var = []
    for event in list(set(list(data.VAR_VALUE[data.VAR_NAME=='EVENT']))):
        labs_y = var_long_names[i][1::]
        fig,ax = plt.subplots(constrained_layout=True,figsize=(8,6))
        plt.axis('off')
        gs = mpl.gridspec.GridSpec(nrows=4, ncols=1)
        ax1 = fig.add_subplot(gs[0:2])
        ax2 = fig.add_subplot(gs[2:4])
        inds_event = np.where(np.array(data.VAR_VALUE[data.VAR_NAME=='EVENT'])==event)[0]
        t_vect = np.array(data.VAR_VALUE[data.VAR_NAME=='DATE'])[inds_event]
        tvect_flo = np.array([(tt-datetime.datetime(1,1,1)).total_seconds() for tt in t_vect])
        mwind_smth = smth_sig_expvar_pct(np.array(data.VAR_VALUE[data.VAR_NAME=='MAXWIND'].tolist())[inds_event],cutoff_period=15.,t_vect = tvect_flo,per_bool=False)[1]
        pks_intensity = np.where((np.gradient(mwind_smth)[1::]<0)&(np.gradient(mwind_smth)[0:-1]>=0))[0]
        tgh_intensity = np.where((np.gradient(mwind_smth)[1::]>=0)&(np.gradient(mwind_smth)[0:-1]<0))[0]
        c=0
        cmap=mpl.cm.get_cmap('RdBu_r')

        for ii in range(0,len(vars_plot)):
            var = vars_plot[ii]
            var_plt = np.array(data.VAR_VALUE[data.VAR_NAME==var].tolist())[inds_event]
            if var == 'MAXWIND_SMTH':
                ax1.plot(t_vect,var_plt,marker='s',ls='-',lw=0.5,ms=5.,mec='k',mfc='w')
                ax1.plot(t_vect,smth_sig_expvar_pct(var_plt,cutoff_period=15.,t_vect = tvect_flo,per_bool=False)[1],lw=1.5,c='k')
                ax1.grid(True)
                ax1.set_ylabel('Max. Wind Speed (m/s)',fontsize=10)
            elif 'TRANSFER' in var:
                lim_ext = max(np.nanmin(var_plt),np.nanmax(var_plt))
                [plt.fill_between(t_vect[np.where(var_plt==kk)[0]],var_plt[np.where(var_plt==kk)[0]]*0.-c+1,\
                    var_plt[np.where(var_plt==kk)[0]]*0.-c+1.7,color=cmap((kk-np.sign(np.nanmin(var_plt))*lim_ext)\
                    /(2*lim_ext)),alpha=0.8) for kk in \
                    np.array(list(set(var_plt)))[~np.isnan(np.array(list(set(var_plt))))]]
                ax2.grid(True,axis='x')
                c+=1
            else:
                flag_fluct,flag_vars,flag_pk,flag_tg = extract_events_from_sig(var_plt,t_vect)
                lim_ext = max(np.nanmin(flag_vars),np.nanmax(flag_vars))
                [plt.fill_between(t_vect[np.where(flag_vars==kk)[0]],var_plt[np.where(flag_vars==kk)[0]]*0.-c+1,\
                    var_plt[np.where(flag_vars==kk)[0]]*0.-c+1.7,color=cmap((kk-np.sign(np.nanmin(flag_vars))*lim_ext)\
                    /(2*lim_ext)),alpha=0.8) for kk in \
                    np.array(list(set(flag_vars)))[~np.isnan(np.array(list(set(flag_vars))))]]
                ax2.grid(True,axis='x')
                c+=1
                fracts_inc_var.append(float(len(np.where(flag_vars>0)[0]))/len(flag_vars))
                fracts_dec_var.append(float(len(np.where(flag_vars<0)[0]))/len(flag_vars))
        ax2.set_xlim(ax2.get_xlim())
        ax2.set_yticks(np.arange(4-len(var_groups_plot[i]),3)-0.65)
        ax2.set_yticklabels(labs_y[::-1],fontsize=8)
        date_fmt = mpl.dates.DateFormatter("%m/%d,%HH")
        ax2.xaxis.set_major_formatter(date_fmt)
        legend_elements = [Patch(facecolor='darkred', edgecolor='k',
                         label='negative normalized\n gradient'),
                        Patch(facecolor='darkblue', edgecolor='k',
                         label='positive normalized\n gradient')]
        ax1.set_xticklabels(ax1.get_xticklabels(),fontsize=10)
        ax1.xaxis.set_major_formatter(date_fmt)
        ax2.set_xticklabels(ax2.get_xticklabels(),fontsize=10)
        ax2.xaxis.set_major_formatter(date_fmt)
        plt.setp(ax1.get_xticklabels(), rotation=20, ha="right",
                 rotation_mode="anchor")
        plt.setp(ax2.get_xticklabels(), rotation=20, ha="right",
                 rotation_mode="anchor")
        plt.setp(ax2.get_yticklabels(), rotation=20, ha="right",
                 rotation_mode="anchor")
        ax2.legend(handles=legend_elements,fontsize='small',loc='upper right')
        plt.tight_layout()
        plt.savefig(path_save_figs+'life_cycle_events_summary_'+event+'_'+name_grp[i]+'.png',dpi=300)
        plt.close(fig)
        
#%%


var_groups_plot = [['MAXWIND_SMTH','EYEWALL_GRAD','EYEWALL_GRAD_v_RK','NC_GRAD','RESILIENCY',\
                     'VAR_EXP_YSLP_MID','VAR_EXP_SHP_MID','VAR_EXP_MW_MID','VAR_EXP_RMW_MID',\
                     'DVDR_TRANSFER_CNT','SHP_TRANSFER_CNT','MW_TRANSFER_CNT','RMW_TRANSFER_CNT']]
var_long_names = [['intensity','average eyewall gradient','avg. eyewall gradient - Rankine approx.','average near-core gradient','resiliency',\
                   'mid. WNs $dV/dR_{EW_{AZ}}$ exp. var.','mid. WNs eye shape exp. var.','mid. WNs $MW_{AZ}$ exp. var.','mid. WNs $RMW_{AZ}$ exp. var.',\
                   '$dV/dR_{EW_{AZ}}$ low-high WN transfer','eye shape low-high WN transfer','$MW_{AZ}$ low-high WN transfer','$RMW_{AZ}$ low-high WN transfer']]
name_grp = ['summary']

labels_phase = ['Intensification','Decline','Stationnary','Trough','Peak','Stable']

for i in range(0,len(var_groups_plot)):
    fracs_inc = []
    fracs_dec = []
    lens_pos = []
    lens_neg = []
    lens_tot = []
    vars_plot = var_groups_plot[i]
    for ii in range(0,len(vars_plot)):
        lens_pos_var = []
        lens_neg_var = []
        lens_tot_var = []
        var = vars_plot[ii]
        for event in list(set(list(data.VAR_VALUE[data.VAR_NAME=='EVENT']))):
            lens_pos_ev = []
            lens_neg_ev = []
            lens_tot_ev = []
            labs_y = var_long_names[i]
            inds_event = np.where(np.array(data.VAR_VALUE[data.VAR_NAME=='EVENT'])==event)[0]
            intensity = np.array(data.VAR_VALUE[data.VAR_NAME=='MAXWIND_SMTH'].tolist())[inds_event]
            time_vect = np.array(data.VAR_VALUE[data.VAR_NAME=='DATE'])[inds_event]
            intensity_smth = smth_sig_expvar_pct(intensity,t_vect=np.array([(tt-time_vect[0]).total_seconds() for tt in \
                                                                            time_vect]),cutoff_period=15.)[1]
            phases_lc = np.concatenate((extract_long_phases(intensity_smth,time_vect,smth=False),\
                                        extract_long_phases(np.gradient(intensity_smth),time_vect,\
                                                            t_carac=6,thr_val=1.,smth=False)))
            var_plt = np.array(data.VAR_VALUE[data.VAR_NAME==var].tolist())[inds_event]
            t_vect = time_vect
            for j in range(0,len(labels_phase)):
                lens_pos_ph = []
                lens_neg_ph = []
                lens_tot_ph = []
                phases = phases_lc[j]
                for jj in range(0,len(phases)):
                    inds_phase = phases[jj]
                    if 'TRANSFER' in var:
                        var_plt_ph = var_plt[inds_phase]
                        t_vect_ph = t_vect[inds_phase]
                        if len(np.where(np.isnan(var_plt_ph))[0])<len(var_plt_ph):
                            lens_pos_ph.append(float(len(np.where(var_plt_ph>=0)[0])))
                            lens_neg_ph.append(float(len(np.where(var_plt_ph<0)[0])))
                            lens_tot_ph.append(float(len(var_plt_ph[~np.isnan(var_plt_ph)])))
                    else:
                        flag_fluct,flag_vars,flag_pk,flag_tg = extract_events_from_sig(var_plt,t_vect)
                        var_plt_smth = smth_sig_expvar_pct(var_plt,expvar_frac=0.5)[1]
                        grad_sig_smth_norm = np.gradient(var_plt_smth)
                        grad_sig_smth_norm_ph = grad_sig_smth_norm[inds_phase]
                        [flag_fluct_ph,flag_vars_ph,flag_pk_ph,flag_tg_ph,t_vect_ph,var_plt_ph] = [flag_fluct[inds_phase],\
                         flag_vars[inds_phase],flag_pk[inds_phase],flag_tg[inds_phase],t_vect[inds_phase],var_plt[inds_phase]]
                        if len(np.where(np.isnan(grad_sig_smth_norm_ph))[0])<len(grad_sig_smth_norm_ph):
                            lens_pos_ph.append(float(len(np.where(grad_sig_smth_norm_ph>=0)[0])))
                            lens_neg_ph.append(float(len(np.where(grad_sig_smth_norm_ph<0)[0])))
                            lens_tot_ph.append(float(len(grad_sig_smth_norm_ph[~np.isnan(grad_sig_smth_norm_ph)])))
                lens_pos_ev.append(lens_pos_ph)
                lens_neg_ev.append(lens_neg_ph)
                lens_tot_ev.append(lens_tot_ph)
            lens_pos_var.append(lens_pos_ev)
            lens_neg_var.append(lens_neg_ev)
            lens_tot_var.append(lens_tot_ev)
        lens_pos.append(lens_pos_var)
        lens_neg.append(lens_neg_var)
        lens_tot.append(lens_tot_var)

    lens_pos = np.transpose(np.array(lens_pos),(0,2,1))
    lens_neg = np.transpose(np.array(lens_neg),(0,2,1))
    lens_tot = np.transpose(np.array(lens_tot),(0,2,1))
    
    fracs_pos = np.empty((len(vars_plot),len(labels_phase)))
    fracs_neg = np.empty((len(vars_plot),len(labels_phase)))
    for k in range(0,len(vars_plot)):
        for kk in range(0,len(labels_phase)):
            fracs_pos[k,kk] = np.mean(np.concatenate(lens_pos[k,kk])/np.concatenate(lens_tot[k,kk]))
            fracs_neg[k,kk] = np.mean(np.concatenate(lens_neg[k,kk])/np.concatenate(lens_tot[k,kk]))

    fl_out = open(path_save_figs+'fracs_inc_dec_summary.txt','w')
    fl_out.write('Parameter & '+' & '.join(labels_phase)+' \\ \n\hline\n\hline\n')
    for k in range(0,len(vars_plot)):
        fl_out.write('\multirow{1}{15em}{'+var_long_names[i][k]+'} & '+ ' & '.join(['%2d' %(ii) for ii in fracs_pos[k]*100.])+' \\ \n\hline\n')
    fl_out.close()

    

#%%
var_labels=['MAXWIND','RMW_AZIM_AVG','BASIN','CAT','TRSPD','INT_RATE_D6H','LOG_RMW','ABS_LAT','EYEWALL_GRAD','NC_GRAD','VAR_SHP','VAR_RMW','VAR_YSLP','VAR_RMW']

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

#%%

vars_corr_x = ['MAXWIND_SMTH','INT_RATE_D3H','INT_RATE_D6H','INT_RATE_D12H']
vars_corr_y = ['NC_GRAD','EYEWALL_GRAD','RESILIENCY','EYEWALL_GRAD_v_RK',\
               'DT_WNMID_SHP','DT_WNMID_DVDR',\
               'DT_WNLOW_MW','DT_WNMID_MW','DT_WNHIGH_MW',\
               'DT_VAR_EXP_WNLOW','DT_VAR_EXP_WNMID','DT_VAR_EXP_WNHIGH',\
               'SHP_TRANSFER','MW_TRANSFER','LOG_PERTURB_ANGLE_WN1']
labels_x = []
times_interp = [-24,-12,-6,0,6,12,24]

for event in list(set(list(data.VAR_VALUE[data.VAR_NAME=='EVENT']))):

    corr_matrix = np.empty([len(vars_corr_x)*len(times_interp),len(vars_corr_y)])
    for i in range(0,len(vars_corr_x)):
        var_x = vars_corr_x[i]
        labels_x.extend([var_x+'_'+str(ii)+'H' for ii in times_interp])
        inds_event = np.where(np.array(data.VAR_VALUE[data.VAR_NAME=='EVENT'])==event)[0]
        time_vect = np.array(data.VAR_VALUE[data.VAR_NAME=='DATE'])[inds_event]
        time_vect_flo = np.array([(tt-datetime.datetime(1,1,1)).total_seconds() for tt in time_vect])
#        nan_ind,varlist = remove_nan_samples(varlist)

        for j in range(0,len(vars_corr_y)):
            var_y = vars_corr_y[j]
            if var_y[0:2]=='D_':
                var_corr_y = np.gradient(smth_sig_expvar_pct(np.array(data.VAR_VALUE[data.VAR_NAME==var_y[2::]].tolist(),dtype=np.float64)[inds_event],cutoff_period=15.,t_vect = time_vect_flo)[1])
            else:
                var_corr_y = np.array(data.VAR_VALUE[data.VAR_NAME==var_y].tolist(),dtype=np.float64)[inds_event]
            
            corrs = [crosscorr(var_corr_y,np.array(data.VAR_VALUE[data.VAR_NAME==var_x])[inds_event],\
                                   lag) for lag in times_interp]
            corr_matrix[i*len(times_interp):(i+1)*len(times_interp),j] = corrs
            

    corr_matrix = corr_matrix.transpose()
    fig, ax = plt.subplots(figsize=(np.shape(corr_matrix)[1],np.shape(corr_matrix)[0]))
    im = sb.heatmap(corr_matrix,vmin=-np.nanmax(np.abs(corr_matrix)),vmax=np.nanmax(np.abs(corr_matrix)),\
                    ax=ax,annot=True,linewidths=0.5,cmap='PRGn',cbar=False)
    ax.set_xticks(np.arange(len(corr_matrix[0]))+0.5)
    ax.set_yticks(np.arange(len(corr_matrix))+0.5)
    ax.set_xticklabels(labels_x)
    ax.set_yticklabels(vars_corr_y)

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
             rotation_mode="anchor")
    plt.setp(ax.get_yticklabels(), rotation=45, ha="right",
             rotation_mode="anchor")
    ax.set_title("Covariance Matrix")
    fig.tight_layout()
    plt.savefig(path_save_figs+'correlation_matrix_life_cycle_'+event+'.png',dpi=200)
    plt.close(fig)

corr_matrix = np.empty([len(vars_corr_x)*len(times_interp),len(vars_corr_y)])
for i in range(0,len(vars_corr_x)):
    var_x = vars_corr_x[i]
    labels_x.extend([var_x+'_'+str(ii)+'H' for ii in times_interp])
    time_vect = np.array(data.VAR_VALUE[data.VAR_NAME=='DATE'])
    time_vect_flo = np.array([(tt-datetime.datetime(1,1,1)).total_seconds() for tt in time_vect])

    for j in range(0,len(vars_corr_y)):
        var_y = vars_corr_y[j]
        if var_y[0:2]=='D_':
            var_corr_y = np.gradient(smth_sig_expvar_pct(np.array(data.VAR_VALUE[data.VAR_NAME==var_y[2::]].tolist(),dtype=np.float64),cutoff_period=15.,t_vect = time_vect_flo)[1])
        else:
            var_corr_y = np.array(data.VAR_VALUE[data.VAR_NAME==var_y].tolist(),dtype=np.float64)
        corrs = [crosscorr(var_corr_y,\
                               np.array(data.VAR_VALUE[data.VAR_NAME==var_x]),\
                               lag) for lag in times_interp]
        corr_matrix[i*len(times_interp):(i+1)*len(times_interp),j] = corrs
        

corr_matrix = corr_matrix.transpose()
fig, ax = plt.subplots(figsize=(np.shape(corr_matrix)[1],np.shape(corr_matrix)[0]))
im = sb.heatmap(corr_matrix,vmin=-np.nanmax(np.abs(corr_matrix)),vmax=np.nanmax(np.abs(corr_matrix)),\
                ax=ax,annot=True,linewidths=0.5,cmap='PRGn',cbar=False)
ax.set_xticks(np.arange(len(corr_matrix[0]))+0.5)
ax.set_yticks(np.arange(len(corr_matrix))+0.5)
ax.set_xticklabels(labels_x)
ax.set_yticklabels(vars_corr_y)

plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
         rotation_mode="anchor")
plt.setp(ax.get_yticklabels(), rotation=45, ha="right",
         rotation_mode="anchor")
ax.set_title("Covariance Matrix")
fig.tight_layout()
plt.savefig(path_save_figs+'correlation_matrix_life_cycle_all_events.png',dpi=200)
plt.close(fig)


#%%

windspd = np.array(data.VAR_VALUE[data.VAR_NAME=='MAXWIND'].tolist(),dtype=np.float64)
maturity = np.array(data.VAR_VALUE[data.VAR_NAME=='MATURITY'].tolist(),dtype=np.float64)
events = np.array(data.VAR_VALUE[data.VAR_NAME=='EVENT'])
time_vect = np.array(data.VAR_VALUE[data.VAR_NAME=='DATE'])

#for smth_ref in [0.2,0.15,0.1,0.05]:
#    for cyc in list(set(events)):
#        t_vec = time_vect[events==cyc]
#        windspd_smth = smth_sig_expvar_pct(windspd[events==cyc],3,smth_ref)
#        val_thr = np.median(np.abs(np.gradient(np.gradient(windspd_smth))))
#        windspd_smth_ev = np.ma.array(windspd_smth,mask=windspd_smth*0)
#        windspd_smth_ev.mask[np.abs(np.gradient(np.gradient(windspd_smth_ev)))<val_thr] = 1
#        mw_transfer_smth = smth_sig_expvar_pct(mw_transfer[events==cyc],3,smth_ref)
#        val_thr = np.median(np.abs(np.gradient(np.gradient(mw_transfer_smth))))
#        mw_transfer_smth_ev = np.ma.array(mw_transfer_smth,mask=mw_transfer_smth*0)
#        mw_transfer_smth_ev.mask[np.abs(np.gradient(np.gradient(mw_transfer_smth_ev)))<val_thr] = 1
#        fig = plt.figure()
#        plt.plot(np.gradient(np.gradient(windspd_smth)),mw_transfer_smth,lw=0.3,c='k'),
#        plt.scatter(np.gradient(np.gradient(windspd_smth)),mw_transfer_smth,marker='^',\
#                    s=20,edgecolors='',c=[(tt-t_vec[0]).total_seconds() for tt in t_vec],cmap='Greens',\
#                    label='Correlation : '+'%.3f' %(crosscorr(np.gradient(np.gradient(windspd_smth)),mw_transfer_smth)))
#        plt.scatter(np.gradient(np.gradient(windspd_smth))[windspd_smth_ev.mask==False],\
#                    mw_transfer_smth[windspd_smth_ev.mask==False],marker='o',alpha=0.5,s=50,edgecolors='k',c='y',\
#                    label='Correlation : '+'%.3f' %(crosscorr(np.gradient(np.gradient(windspd_smth))[windspd_smth_ev.mask==False],\
#                    mw_transfer_smth[windspd_smth_ev.mask==False])))
#        plt.legend()
#        plt.grid(True)
#        plt.ylabel('MW ring homogeneization')
#        plt.xlabel('$MW_{AZ}$ second derivative')
#        plt.title(cyc)
#        plt.savefig(path_save_figs+'comp_mw_secder_vmax_'+cyc+'_smth_'+str(smth_ref)+'.png',dpi=200)
#        plt.close(fig)

cutoff_period = 15.
t_vec = time_vect
t_vec_flo = np.array([(tt-datetime.datetime(1,1,1)).total_seconds() for tt in t_vec])
windspd_smth = smth_sig_expvar_pct(windspd,cutoff_period=15.,t_vect = t_vec_flo)[1]
val_thr = np.median(np.abs(np.gradient(np.gradient(windspd_smth))))
windspd_smth_ev = np.ma.array(windspd_smth,mask=windspd_smth*0)
windspd_smth_ev.mask[np.abs(np.gradient(np.gradient(windspd_smth_ev)))<val_thr] = 1
transfers = ['MW','SHP','RMW','DVDR']
tr_names = ['$MW_{AZ}$','Eye Shape','$RMW_{AZ}$','$dV/dR_{AZ}$']
varnames = ['MW_TRANSFER_CNT','SHP_TRANSFER_CNT','RMW_TRANSFER_CNT','DVDR_TRANSFER_CNT']

for tr in range(0,len(transfers)):
    transfer = transfers[tr]
    var_transfer = np.array(data.VAR_VALUE[data.VAR_NAME==varnames[tr]].tolist(),dtype=np.float64)
    var_transfer_smth = var_transfer #smth_sig_expvar_pct(var_transfer,3,0.1)
    val_thr = np.median(np.abs(np.gradient(np.gradient(var_transfer_smth))))
#    var_transfer_smth_ev = np.ma.array(var_transfer_smth,mask=var_transfer_smth*0)
#    var_transfer_smth_ev.mask[np.abs(np.gradient(np.gradient(var_transfer_smth_ev)))<val_thr] = 1
    
    vars_sgn = []
    for varname in varnames:
        if not 'CNT' in varname:
            var = smth_sig_expvar_pct(np.array(data.VAR_VALUE[data.VAR_NAME==varname].tolist(),dtype=np.float64),cutoff_period=15.,t_vect=t_vec_flo)[1]
        else:
            var = np.array(data.VAR_VALUE[data.VAR_NAME==varname].tolist(),dtype=np.float64)
        var_sgn = np.sign(var)
        vars_sgn.append(var_sgn)
    vars_sgn = np.array(vars_sgn)
    vars_trn = vars_sgn[0:2].sum(axis=0)
    vars_rad = vars_sgn[2:4].sum(axis=0)
    inds_4pos = np.where((vars_trn==2)&(vars_rad==2))[0]
    inds_4neg = np.where((vars_trn==-2)&(vars_rad==-2))[0]
    inds_2gradpos = np.where((vars_rad==2))[0]
    inds_2gradneg = np.where((vars_rad==-2))[0]
    inds_2trnspos = np.where((vars_trn==2))[0]
    inds_2trnsneg = np.where((vars_trn==-2))[0]
    names_inds = ['4pos','2gradpos','2trnspos','4neg','2gradneg','2trnsneg']
    inds_list = [inds_4pos,inds_2gradpos,inds_2trnspos,inds_4neg,inds_2gradneg,inds_2trnsneg]
    markers = ['s','^','P','X','D','*']
    colors = ['r','y','g','r','y','g']
    sizes = [4,4,4,4,4,4]
    widths = [1,1,1,1,1,1]

    fig,ax = plt.subplots(figsize=(4,4))
    #plt.plot(np.gradient(np.gradient(windspd_smth)),var_transfer_smth,lw=0.5,c='k'),
    # Evaluate a gaussian kde on a regular grid of nbins x nbins over data extents
    secder = np.gradient(np.gradient(windspd_smth))
    t,x,y=time_vect,secder,var_transfer_smth
    nan_inds,xy_nonan = remove_nan_samples(np.array([x,y]))
    events_nonan,t,x,y = events[nan_inds==0],t[nan_inds==0],xy_nonan[0],xy_nonan[1]
    x_pert,y_pert=secder[windspd_smth_ev.mask==False],var_transfer_smth[windspd_smth_ev.mask==False]

##    m, b = np.polyfit(x, y, 1)
##    plt.plot(x, m*x + b,c='darkred',label='linear regression')
    time_lags = [-4,0,4]
    cmap = mpl.cm.get_cmap('RdBu_r')
    inds_ev = [np.where(events_nonan==kk) for kk in list(set(events_nonan))]
    corrs = []
    for tlag in range(0,len(time_lags)):
        x_interp = []
        y_interp = []
        for kev in inds_ev:
            x_interp_ev = x[kev] #np.concatenate([x[ev] for ev in inds_ev])
            y_interp_ev = np.roll(y[kev],-time_lags[tlag]) #np.concatenate([np.interp(np.array([ii.total_seconds() for ii in \
                            #(t-datetime.timedelta(hours=time_lags[tlag])-datetime.datetime(1,1,1))])[ev],\
                            #np.array([(ii-datetime.datetime(1,1,1)).total_seconds() for ii in t])[ev],y[ev]) for ev in inds_ev])
            if time_lags[tlag]<0:
                inds_del = np.arange(0,time_lags[tlag])
                x_interp_ev = np.delete(x_interp_ev,inds_del)
                y_interp_ev = np.delete(y_interp_ev,inds_del)
            elif time_lags[tlag]>0:
                inds_del = np.arange(len(kev)-time_lags[tlag],len(kev))
                x_interp_ev = np.delete(x_interp_ev,inds_del)
                y_interp_ev = np.delete(y_interp_ev,inds_del)
            x_interp.extend(x_interp_ev)
            y_interp.extend(y_interp_ev)
        x_interp = np.array(x_interp)
        y_interp = np.array(y_interp)
#       x_interp = np.concatenate([x[ev] for ev in inds_ev])
#       y_interp = np.concatenate([np.interp(np.array([ii.total_seconds() for ii in (t-datetime.timedelta(hours=time_lags[tlag])-datetime.datetime(1,1,1))])[ev],np.array([(ii-datetime.datetime(1,1,1)).total_seconds() for ii in t])[ev],y[ev]) for ev in inds_ev])
        corr_t = crosscorr(x_interp,y_interp)
        maxlim = max(np.abs(x_interp.min()),np.abs(x_interp.max()))
        absc = np.linspace(-maxlim,maxlim,15)
        nb_pnts_by_bin = 50
        inds_binned = []
        for kk in range(0,len(absc)-1):
            inds_binned.append(np.where((x_interp>=absc[kk])&(x_interp<absc[kk+1]))[0])
        widths = np.diff(absc)[0]/(len(time_lags)+1)
        means = np.ma.array([np.mean(y_interp[inds_binned[kk]]) for kk in range(0,len(absc)-1)],mask=np.copy(absc[0:-1])*0)
        medians = np.ma.array([np.median(y_interp[inds_binned[kk]]) for kk in range(0,len(absc)-1)],mask=np.copy(absc[0:-1])*0)
        qrt1 = np.ma.copy(means)
        qrt2 = np.ma.copy(means)
        for kk in range(0,len(absc)-1):
            if len(inds_binned[kk])>0:
                qrt1[kk] = np.quantile(y_interp[inds_binned[kk]],0.25)
                qrt2[kk] = np.quantile(y_interp[inds_binned[kk]],0.75)
            else:
                qrt1.mask[kk] = 1
                qrt2.mask[kk] = 1
        means.mask[np.array([len(ii) for ii in inds_binned])<nb_pnts_by_bin] = True
        medians.mask[np.array([len(ii) for ii in inds_binned])<nb_pnts_by_bin] = True
        qrt1.mask[np.array([len(ii) for ii in inds_binned])<nb_pnts_by_bin] = True
        qrt2.mask[np.array([len(ii) for ii in inds_binned])<nb_pnts_by_bin] = True
#        ax.plot(((absc[0:-1]+absc[1::])/2)[~medians.mask],medians[~medians.mask],'-o',mec='k',\
#               color=cmap(float(tlag)/(len(time_lags)-1)),label='lag='+str(time_lags[tlag])+'H (corr.='+'%.3f' %(crosscorr(x_interp,y_interp))+')')
        ax.errorbar((((absc[0:-1]+absc[1::])/2)+(tlag-len(time_lags)/2)*0.2*np.diff(absc)[0]/len(time_lags))[~medians.mask],medians[~medians.mask],\
                    yerr=np.ma.array([medians-qrt1,qrt2-medians])[:,~medians.mask],fmt='-s',capsize=3,\
                    ecolor=cmap(float(tlag)/(len(time_lags)-1)),mec='k',lw=0.5,mfc=cmap(float(tlag)/(len(time_lags)-1)),\
               color='k',label='lag='+str(time_lags[tlag])+'H (corr.='+'%.3f' %(corr_t)+')',zorder=4)
        ax.errorbar((((absc[0:-1]+absc[1::])/2)+(tlag-len(time_lags)/2)*0.2*np.diff(absc)[0]/len(time_lags))[~medians.mask],medians[~medians.mask],\
                    yerr=np.ma.array([medians-qrt1,qrt2-medians])[:,~medians.mask],fmt='none',capsize=3,\
                    ecolor='k',elinewidth=1.,zorder=3)
#            for ik in range(0,len(inds_list)):
#                plt.plot(np.gradient(np.gradient(windspd_smth))[inds_list[ik]],var_transfer_smth[inds_list[ik]],ls='',marker=markers[ik],\
#                            mec=colors[ik],mfc=(1,0,0,0),mew=1,ms=4,\
#                            label=names_inds[ik])
#                plt.plot(np.nanmedian(np.gradient(np.gradient(windspd_smth))[inds_list[ik]]),np.nanmedian(var_transfer_smth[inds_list[ik]]),ls='',marker=markers[ik],\
#                            mec=colors[ik],mfc=colors[ik],mew=1,ms=30)
#        plt.scatter(np.gradient(np.gradient(windspd_smth))[maturity>0.5],\
#                    var_transfer_smth[maturity>0.5],marker='o',alpha=0.5,s=10,edgecolors='yellow',\
#                    c='k',label='maturity>0.5 (corr='+'%.3f' %(crosscorr(np.gradient(np.gradient(windspd_smth))[maturity>0.5],var_transfer_smth[maturity>0.5]))+')')
#        plt.scatter(np.gradient(np.gradient(windspd_smth)),var_transfer_smth,marker='^',\
#                    s=20,edgecolors='',c=[(tt-t_vec[0]).total_seconds() for tt in t_vec],cmap='Reds',\
#                    label='Correlation : '+'%.3f' %(crosscorr(np.gradient(np.gradient(windspd_smth)),var_transfer_smth)))
#        plt.scatter(np.gradient(np.gradient(windspd_smth))[windspd_smth_ev.mask==False],\
#                    var_transfer_smth[windspd_smth_ev.mask==False],marker='o',alpha=0.5,s=50,edgecolors='k',c='y',\
#                    label='Correlation : '+'%.3f' %(crosscorr(np.gradient(np.gradient(windspd_smth))[windspd_smth_ev.mask==False],\
#                    var_transfer_smth[windspd_smth_ev.mask==False])))
        corrs.append(corr_t)
    
    tlag = np.abs(np.array(corrs)).argmax()
    tlag=1
    x_interp = []
    y_interp = []
    for kev in inds_ev:
        x_interp_ev = x[kev] #np.concatenate([x[ev] for ev in inds_ev])
        y_interp_ev = np.roll(y[kev],-time_lags[tlag]) #np.concatenate([np.interp(np.array([ii.total_seconds() for ii in \
                        #(t-datetime.timedelta(hours=time_lags[tlag])-datetime.datetime(1,1,1))])[ev],\
                        #np.array([(ii-datetime.datetime(1,1,1)).total_seconds() for ii in t])[ev],y[ev]) for ev in inds_ev])
        if time_lags[tlag]<0:
            inds_del = np.arange(0,time_lags[tlag])
            x_interp_ev = np.delete(x_interp_ev,inds_del)
            y_interp_ev = np.delete(y_interp_ev,inds_del)
        elif time_lags[tlag]>0:
            inds_del = np.arange(len(kev)-time_lags[tlag],len(kev))
            x_interp_ev = np.delete(x_interp_ev,inds_del)
            y_interp_ev = np.delete(y_interp_ev,inds_del)
        x_interp.extend(x_interp_ev)
        y_interp.extend(y_interp_ev)
    x_interp = np.array(x_interp)
    y_interp = np.array(y_interp)
#    x_interp = np.concatenate([x[ev] for ev in inds_ev])
#    y_interp = np.concatenate([np.interp(np.array([ii.total_seconds() for ii in (t-datetime.timedelta(hours=time_lags[tlag])-datetime.datetime(1,1,1))])[ev],np.array([(ii-datetime.datetime(1,1,1)).total_seconds() for ii in t])[ev],y[ev]) for ev in inds_ev])
    nbins=300
    k = kde.gaussian_kde([x_interp,y_interp])
    xi, yi = np.mgrid[x_interp.min():x_interp.max():nbins*1j, y_interp.min():y_interp.max():nbins*1j]
    zi = k(np.vstack([xi.flatten(), yi.flatten()]))
    # Make the plot
    cnts = ax.contourf(xi, yi, zi.reshape(xi.shape),levels=np.linspace(np.min(zi),np.max(zi),30),cmap='Greys',zorder=0)
    ax.contour(xi, yi, zi.reshape(xi.shape),levels=np.linspace(np.min(zi),np.max(zi),10),linewidths=0.5,colors='k',zorder=1)    
#    ax.scatter(x_interp,y_interp,marker='+',\
#                s=2,edgecolors='',c='darkred',alpha=0.4,zorder=2)
    xlims = np.array([cnts.allsegs[1][0][:,0].min(),cnts.allsegs[1][0][:,0].max()])
    ylims = np.array([cnts.allsegs[1][0][:,1].min(),cnts.allsegs[1][0][:,1].max()])
    
    #ax.vlines(x=absc,ymin=ylims[0],ymax=ylims[1],lw=0.5,color='grey')
    #ax.vlines(x=(absc[0:-1]+absc[1::])/2,ymin=ylims[0],ymax=ylims[1],lw=0.5,color='k')
    ax.set_xlim([-1.1*np.abs(xlims).max(),1.1*np.abs(xlims).max()])
    ax.set_ylim([-1.1*np.abs(ylims).max(),1.1*np.abs(ylims).max()])
    plt.legend(loc='upper left')
    plt.grid(True)
    plt.ylabel(tr_names[tr]+' homogeneization (lag='+str(time_lags[tlag])+'H)')
    plt.xlabel('$MW_{AZ}$ second derivative')
    plt.tight_layout()
    plt.savefig(path_save_figs+'comp_mw_secder_vmax_alldata_'+transfer+'_TRANSFER.png',dpi=200)
    plt.close(fig)

#%%

vars_corr_x = ['NC_GRAD','RESILIENCY',\
               'DT_NC_GRAD','DT_RESILIENCY',\
               'VAR_EXP_MW_LOW','VAR_EXP_MW_HIGH',\
               'DT_WNLOW_MW','DT_WNMID_MW','DT_WNHIGH_MW',\
               'SHP_TRANSFER_CNT','MW_TRANSFER_CNT']

windspd = np.array(data.VAR_VALUE[data.VAR_NAME=='MAXWIND'].tolist(),dtype=np.float64)
maturity = np.array(data.VAR_VALUE[data.VAR_NAME=='MATURITY'].tolist(),dtype=np.float64)
events = np.array(data.VAR_VALUE[data.VAR_NAME=='EVENT'])

labels_x = []
times_interp = np.array([-8,0,8])
cutoff_pers = [15.]
int_rates = ['MAXWIND','INT_RATE_D6H','INT_RATE_RATE_D6H']

best_corrs = []
best_corrs_by_ev = []
best_corrs_by_ev_pert = []
best_corrs_by_ev_calm = []
for k in range(0,len(int_rates)):
    best_corrs_ir = []
    best_corrs_ir_by_ev = []
    best_corrs_ir_by_ev_pert = []
    best_corrs_ir_by_ev_calm = []
    for i in range(0,len(vars_corr_x)):
#        fig0,axs = plt.subplots(len(list(set(events))),1,figsize=(5,2.2*len(list(set(events)))))
#        cmap1 = mpl.cm.get_cmap('Blues')
#        cmap2 = mpl.cm.get_cmap('Reds')
#        cmap3 = mpl.cm.get_cmap('Greys')
        corr_matrix = np.empty([len(times_interp),len(cutoff_pers)])
        corr_matrix_by_ev = np.empty([len(times_interp),len(cutoff_pers)])
        corr_matrix_by_ev_pert = np.empty([len(times_interp),len(cutoff_pers)])
        corr_matrix_by_ev_calm = np.empty([len(times_interp),len(cutoff_pers)])
        var_x_name = vars_corr_x[i]
        time_vec = np.array(data.VAR_VALUE[data.VAR_NAME=='DATE'].tolist())
        time_vec_flo = np.array([(tt-datetime.datetime(1,1,1)).total_seconds() for tt in time_vec])
        var_x = np.array(data.VAR_VALUE[data.VAR_NAME==var_x_name].tolist(),dtype=np.float64)
        var_y = np.array(data.VAR_VALUE[data.VAR_NAME==int_rates[k]].tolist(),dtype=np.float64)
        labels_x.extend([var_x_name+'_'+str(ii)+'H' for ii in times_interp])
        corrs_smth = np.zeros((len(cutoff_pers),len(list(set(events)))))
        corrs_smth_pert = np.zeros((len(cutoff_pers),len(list(set(events)))))
        for r in range(0,len(cutoff_pers)):
            cutoff_per = cutoff_pers[r]
            if not 'CNT' in var_x_name:
                var_x_smt = np.concatenate([smth_sig_expvar_pct(var_x[events==ev],cutoff_period=cutoff_per,t_vect=time_vec_flo[events==ev])[1] for ev in list(set(events))])
            else:
                var_x_smt = np.concatenate([var_x[events==ev] for ev in list(set(events))])
            var_y_smt = np.concatenate([smth_sig_expvar_pct(var_y[events==ev],cutoff_period=cutoff_per,t_vect=time_vec_flo[events==ev])[1] for ev in list(set(events))])
            t_reassort = np.concatenate([time_vec[events==ev] for ev in list(set(events))])
            events_reassort = np.concatenate([events[events==ev] for ev in list(set(events))])
            windspd_smth = np.concatenate([smth_sig_expvar_pct(windspd[events==ev],cutoff_period=cutoff_per,t_vect=time_vec_flo[events==ev])[1] for ev in list(set(events))])
            corrs = [crosscorr(var_y_smt,var_x_smt,lag) for lag in times_interp]
            set_events = list(set(events_reassort))
            inds_perturb_ev = [np.where(np.gradient(np.gradient(windspd_smth[events_reassort==ev]))>np.median(np.abs(np.gradient(np.gradient(windspd_smth[events_reassort==ev])))))[0] for ev in set_events]
            inds_calm_ev = [np.where(np.gradient(np.gradient(windspd_smth[events_reassort==ev]))<=np.median(np.abs(np.gradient(np.gradient(windspd_smth[events_reassort==ev])))))[0] for ev in set_events]
            corrs_events = [[crosscorr(var_y_smt[events_reassort==ev],var_x_smt[events_reassort==ev],lag) for lag in times_interp] for ev in set_events]
            corrs_events_perturb = [[crosscorr(var_y_smt[events_reassort==set_events[j]],var_x_smt[events_reassort==set_events[j]],lag,inds_subset=inds_perturb_ev[j]) for lag in times_interp] for j in range(0,len(set_events))]
            corrs_events_calm = [[crosscorr(var_y_smt[events_reassort==set_events[j]],var_x_smt[events_reassort==set_events[j]],lag,inds_subset=inds_calm_ev[j]) for lag in times_interp] for j in range(0,len(set_events))]
            corr_matrix_by_ev[:,r] = np.sum(np.array([len(np.where(events_reassort==set_events[j])[0])*np.array(corrs_events[j])/len(events_reassort) for j in range(0,len(set_events))]),axis=0)
            corr_matrix_by_ev_pert[:,r] = np.sum(np.array([len(np.where(events_reassort==set_events[j])[0])*np.array(corrs_events_perturb[j])/len(events_reassort) for j in range(0,len(set_events))]),axis=0)
            corr_matrix_by_ev_calm[:,r] = np.sum(np.array([len(np.where(events_reassort==set_events[j])[0])*np.array(corrs_events_calm[j])/len(events_reassort) for j in range(0,len(set_events))]),axis=0)
            corr_matrix[:,r] = corrs
            corrs_smth[r] = np.squeeze(np.array(corrs_events)[:,times_interp==0])
            corrs_smth_pert[r] = np.squeeze(np.array(corrs_events_perturb)[:,times_interp==0])
#            for ev in range(0,len(list(set(events)))):
#                ax1 = axs[ev]
#                var_x_smt_ev = var_x_smt[events_reassort==list(set(events))[ev]]
#                var_y_smt_ev = var_y_smt[events_reassort==list(set(events))[ev]]
#                t_ev = t_reassort[events_reassort==list(set(events))[ev]]
#                ax1.plot(t_ev,var_y_smt_ev,lw=1,c=cmap1(float(r)/len(smth_refs)))
#                ax1.plot(t_ev[inds_perturb_ev[ev]],var_y_smt_ev[inds_perturb_ev[ev]],'o',ms=2,c=cmap3(float(r)/len(smth_refs)))
#                ax2 = ax1.twinx()
#                ax2.plot(t_ev,var_x_smt_ev,lw=1,c=cmap2(float(r)/len(smth_refs)))
#                if r==len(smth_refs)-1:
#                    #ax1.set_ylim((np.min(var_y_smt_ev)-0.5*(np.max(var_y_smt_ev)-np.min(var_y_smt_ev)),np.max(var_y_smt_ev)+0.5*(np.max(var_y_smt_ev)-np.min(var_y_smt_ev))))
#                    ax1.set_ylabel(int_rates[k])
#                    #ax2.set_ylim((np.min(var_x_smt_ev)-0.5*(np.max(var_x_smt_ev)-np.min(var_x_smt_ev)),np.max(var_x_smt_ev)+0.5*(np.max(var_x_smt_ev)-np.min(var_x_smt_ev))))
#                    ax2.set_ylabel(var_x_name)
#                    ax1.set_title(list(set(events))[ev]+', corr='+'%.3f' %(np.max(np.array(corrs_smth[:,ev])))+', smth='+'%.3f' \
#                                  %(smth_refs[np.argmax(np.array(corrs_smth[:,ev]))])+', corr_pert='+'%.3f' \
#                                  %(np.max(np.array(corrs_smth_pert[:,ev])))+', smth='+'%.3f' \
#                                  %(smth_refs[np.argmax(np.array(corrs_smth_pert[:,ev]))]),fontsize=10)
#                else:
#                    ax2.set_yticks([])
#                plt.setp(ax1.get_xticklabels(), rotation=25, ha="right",
#                 rotation_mode="anchor")
#        plt.tight_layout()
#        fig0.savefig(path_save_figs+'sigs_comp_'+var_x_name+'_'+int_rates[k]+'.png',dpi=200)
#        plt.close(fig0)
        corr_matrix = corr_matrix.transpose()
        corr_matrix_by_ev = corr_matrix_by_ev.transpose()
        corr_matrix_by_ev_pert = corr_matrix_by_ev_pert.transpose()
        corr_matrix_by_ev_calm = corr_matrix_by_ev_calm.transpose()
#        fig, (ax1,ax2) = plt.subplots(2,1,figsize=(np.shape(corr_matrix)[1],np.shape(corr_matrix)[0]*2))
#        im = sb.heatmap(corr_matrix,vmin=-np.nanmax(np.abs(corr_matrix)),vmax=np.nanmax(np.abs(corr_matrix)),\
#                        ax=ax1,annot=True,linewidths=0.5,cmap='PRGn',cbar=False)
#        circ = mpl.patches.Circle(np.array(np.where(np.abs(corr_matrix)==np.abs(corr_matrix).max())).flatten()[::-1]+0.5,0.5,ec='k',fc='red',alpha=0.7)
#        ax1.add_patch(circ)
#        ax1.set_xticks(np.arange(len(corr_matrix[0]))+0.5)
#        ax1.set_yticks(np.arange(len(corr_matrix))+0.5)
#        ax1.set_xticklabels(['t'+str(ii)+'H' for ii in times_interp])
#        ax1.set_yticklabels([str(ii)+'H smoothing' for ii in smth_refs])
#        ax1.set_xlabel('Time lag')
#        ax1.set_ylabel('Temporal smoothing reference')
#        plt.setp(ax1.get_xticklabels(), rotation=45, ha="right",
#                 rotation_mode="anchor")
#        plt.setp(ax1.get_yticklabels(), rotation=45, ha="right",
#                 rotation_mode="anchor")
#        im = sb.heatmap(corr_matrix_by_ev,vmin=-np.nanmax(np.abs(corr_matrix_by_ev)),vmax=np.nanmax(np.abs(corr_matrix_by_ev)),\
#                        ax=ax2,annot=True,linewidths=0.5,cmap='PRGn',cbar=False)
#        circ = mpl.patches.Circle(np.array(np.where(np.abs(corr_matrix_by_ev)==np.abs(corr_matrix_by_ev).max())).flatten()[::-1]+0.5,0.5,ec='k',fc='red',alpha=0.7)
#        ax2.add_patch(circ)
#        ax2.set_xticks(np.arange(len(corr_matrix_by_ev[0]))+0.5)
#        ax2.set_yticks(np.arange(len(corr_matrix_by_ev))+0.5)
#        ax2.set_xticklabels(['t'+str(ii)+'H' for ii in times_interp])
#        ax2.set_yticklabels([str(ii)+'H smoothing' for ii in smth_refs])
#        ax2.set_xlabel('Time lag')
#        ax2.set_ylabel('Temporal smoothing reference')
#        plt.setp(ax2.get_xticklabels(), rotation=45, ha="right",
#                 rotation_mode="anchor")
#        plt.setp(ax2.get_yticklabels(), rotation=45, ha="right",
#                 rotation_mode="anchor")
#        ax2.set_title('Correlation Matrix between '+var_x_name+' and '+int_rates[k]+', corr. by event')
#        fig.tight_layout()
#        plt.savefig(path_save_figs+'correlation_matrix_life_cycle_all_events_'+var_x_name+'_'+int_rates[k]+'.png',dpi=200)
#        plt.close(fig)
        best_corrs_ir.append(np.concatenate((np.array(np.where(np.abs(corr_matrix)==np.abs(corr_matrix).max())).flatten()[::-1],corr_matrix[np.where(np.abs(corr_matrix)==np.abs(corr_matrix).max())])))
        best_corrs_ir_by_ev.append(np.concatenate((np.array(np.where(np.abs(corr_matrix_by_ev)==np.abs(corr_matrix_by_ev).max())).flatten()[::-1],corr_matrix_by_ev[np.where(np.abs(corr_matrix_by_ev)==np.abs(corr_matrix_by_ev).max())])))
        best_corrs_ir_by_ev_pert.append(np.concatenate((np.array(np.where(np.abs(corr_matrix_by_ev_pert)==np.abs(corr_matrix_by_ev_pert).max())).flatten()[::-1],corr_matrix_by_ev_pert[np.where(np.abs(corr_matrix_by_ev_pert)==np.abs(corr_matrix_by_ev_pert).max())])))
        best_corrs_ir_by_ev_calm.append(np.concatenate((np.array(np.where(np.abs(corr_matrix_by_ev_calm)==np.abs(corr_matrix_by_ev_calm).max())).flatten()[::-1],corr_matrix_by_ev_calm[np.where(np.abs(corr_matrix_by_ev_calm)==np.abs(corr_matrix_by_ev_calm).max())])))
    best_corrs.append(best_corrs_ir)
    best_corrs_by_ev.append(best_corrs_ir_by_ev)
    best_corrs_by_ev_pert.append(best_corrs_ir_by_ev_pert)
    best_corrs_by_ev_calm.append(best_corrs_ir_by_ev_calm)

best_corrs = np.array(best_corrs)
best_corrs_by_ev = np.array(best_corrs_by_ev)
best_corrs_by_ev_pert = np.array(best_corrs_by_ev_pert)
best_corrs_by_ev_calm = np.array(best_corrs_by_ev_calm)

fig, ax = plt.subplots(figsize=(np.shape(best_corrs)[0]*2,np.shape(best_corrs)[1]))

sb.heatmap(best_corrs[:,:,2].transpose(),vmin=-1,vmax=1,ax=ax,annot=False,linewidths=0.5,cmap='PRGn',cbar=False)
for i in range(0,len(best_corrs)):
    for j in range(0,len(best_corrs[0])):
        annots = ax.annotate('t'+str(times_interp[int(best_corrs[i,j,0])])+'H\n'+str(cutoff_pers[int(best_corrs[i,j,1])])+\
                             ' smoothing\n'+'%.3f' %(best_corrs[i,j,2]),(i+0.5,j+0.5),ha='center',va='center')
ax.set_xlim((0,len(best_corrs)))
ax.set_ylim((0,len(best_corrs[0])+1))
ax.set_xticks(np.arange(0,len(best_corrs))+0.5)
ax.set_yticks(np.arange(0,len(best_corrs[0]))+0.5)
ax.set_xticklabels(int_rates)
ax.set_yticklabels(vars_corr_x)
ax.set_xlabel('Intensification rate')
ax.set_ylabel('Parameter')
plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
         rotation_mode="anchor")
plt.setp(ax.get_yticklabels(), rotation=45, ha="right",
         rotation_mode="anchor")
ax.set_title('Best correlations between intensification\n rates and extracted variables')
fig.tight_layout()
plt.savefig(path_save_figs+'summary_best_correlations_smth01.png',dpi=200)
plt.close(fig)


fig, ax = plt.subplots(figsize=(np.shape(best_corrs_by_ev)[0]*2,np.shape(best_corrs_by_ev)[1]))

sb.heatmap(best_corrs_by_ev[:,:,2].transpose(),vmin=-1,vmax=1,ax=ax,annot=False,linewidths=0.5,cmap='PRGn',cbar=False)
for i in range(0,len(best_corrs_by_ev)):
    for j in range(0,len(best_corrs_by_ev[0])):
        annots = ax.annotate('t'+str(times_interp[int(best_corrs_by_ev[i,j,0])])+'H\n'+str(cutoff_pers[int(best_corrs_by_ev[i,j,1])])+\
                             ' smoothing\n'+'%.3f' %(best_corrs_by_ev[i,j,2]),(i+0.5,j+0.5),ha='center',va='center')
ax.set_xlim((0,len(best_corrs_by_ev)))
ax.set_ylim((0,len(best_corrs_by_ev[0])+1))
ax.set_xticks(np.arange(0,len(best_corrs_by_ev))+0.5)
ax.set_yticks(np.arange(0,len(best_corrs_by_ev[0]))+0.5)
ax.set_xticklabels(int_rates)
ax.set_yticklabels(vars_corr_x)
ax.set_xlabel('Intensification rate')
ax.set_ylabel('Parameter')
plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
         rotation_mode="anchor")
plt.setp(ax.get_yticklabels(), rotation=45, ha="right",
         rotation_mode="anchor")
ax.set_title('Best correlations between intensification\n rates and extracted variables')
fig.tight_layout()
plt.savefig(path_save_figs+'summary_best_correlations_by_ev_smth01.png',dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(np.shape(best_corrs_by_ev_pert)[0]*2,np.shape(best_corrs_by_ev_pert)[1]))

sb.heatmap(best_corrs_by_ev_pert[:,:,2].transpose(),vmin=-1,vmax=1,ax=ax,annot=False,linewidths=0.5,cmap='PRGn',cbar=False)
for i in range(0,len(best_corrs_by_ev_pert)):
    for j in range(0,len(best_corrs_by_ev_pert[0])):
        annots = ax.annotate('t'+str(times_interp[int(best_corrs_by_ev_pert[i,j,0])])+'H\n'+str(cutoff_pers[int(best_corrs_by_ev_pert[i,j,1])])+\
                             ' smoothing\n'+'%.3f' %(best_corrs_by_ev_pert[i,j,2]),(i+0.5,j+0.5),ha='center',va='center')
ax.set_xlim((0,len(best_corrs_by_ev_pert)))
ax.set_ylim((0,len(best_corrs_by_ev_pert[0])+1))
ax.set_xticks(np.arange(0,len(best_corrs_by_ev_pert))+0.5)
ax.set_yticks(np.arange(0,len(best_corrs_by_ev_pert[0]))+0.5)
ax.set_xticklabels(int_rates)
ax.set_yticklabels(vars_corr_x)
ax.set_xlabel('Intensification rate')
ax.set_ylabel('Parameter')
plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
         rotation_mode="anchor")
plt.setp(ax.get_yticklabels(), rotation=45, ha="right",
         rotation_mode="anchor")
ax.set_title('Best correlations between intensification\n rates and extracted variables')
fig.tight_layout()
plt.savefig(path_save_figs+'summary_best_correlations_by_ev_pert_smth01.png',dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(np.shape(best_corrs_by_ev_calm)[0]*2,np.shape(best_corrs_by_ev_calm)[1]))

sb.heatmap(best_corrs_by_ev_calm[:,:,2].transpose(),vmin=-1,vmax=1,ax=ax,annot=False,linewidths=0.5,cmap='PRGn',cbar=False)
for i in range(0,len(best_corrs_by_ev_calm)):
    for j in range(0,len(best_corrs_by_ev_calm[0])):
        annots = ax.annotate('t'+str(times_interp[int(best_corrs_by_ev_calm[i,j,0])])+'H\n'+str(cutoff_pers[int(best_corrs_by_ev_calm[i,j,1])])+\
                             'H smoothing\n'+'%.3f' %(best_corrs_by_ev_calm[i,j,2]),(i+0.5,j+0.5),ha='center',va='center')
ax.set_xlim((0,len(best_corrs_by_ev_calm)))
ax.set_ylim((0,len(best_corrs_by_ev_calm[0])+1))
ax.set_xticks(np.arange(0,len(best_corrs_by_ev_calm))+0.5)
ax.set_yticks(np.arange(0,len(best_corrs_by_ev_calm[0]))+0.5)
ax.set_xticklabels(int_rates)
ax.set_yticklabels(vars_corr_x)
ax.set_xlabel('Intensification rate')
ax.set_ylabel('Parameter')
plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
         rotation_mode="anchor")
plt.setp(ax.get_yticklabels(), rotation=45, ha="right",
         rotation_mode="anchor")
ax.set_title('Best correlations between intensification\n rates and extracted variables')
fig.tight_layout()
plt.savefig(path_save_figs+'summary_best_correlations_by_ev_calm.png',dpi=200)
plt.close(fig)

#%%

varnames = ['DT_NC_GRAD','DT_RESILIENCY','MW_TRANSFER_CNT','SHP_TRANSFER_CNT']
time_vect = np.array(data.VAR_VALUE[data.VAR_NAME=='DATE'])
time_vect_flo = np.array([(tt-datetime.datetime(1,1,1)).total_seconds() for tt in time_vect])

for cutoff_per in [15.]:

    time_lags = [-16, -12,-8,-4,0,4,8,12,16]
    inds_ev = [np.where(events==kk) for kk in list(set(events))]
    fig,(ax1,ax2) = plt.subplots(2,1,figsize=(10,10))
    fig2,(ax11,ax12) = plt.subplots(2,1,figsize=(10,10))
    cmap = mpl.cm.get_cmap('BrBG')
    
    for t_i in range(0,len(time_lags)):
        lag = time_lags[t_i]
        windspd_smth = smth_sig_expvar_pct(windspd,cutoff_period=15.,t_vect=time_vect_flo)[1]
        #inds_lagged = []
        windspd_smth = np.concatenate([windspd_smth[ev] for ev in inds_ev])
        vars_sgn = []
        for varname in varnames:
            if not 'CNT' in varname:
                var = smth_sig_expvar_pct(np.array(data.VAR_VALUE[data.VAR_NAME==varname].tolist(),dtype=np.float64),cutoff_period=15.,t_vect=time_vect_flo)[1]
            else:
                var = np.array(data.VAR_VALUE[data.VAR_NAME==varname].tolist(),dtype=np.float64)
            var = np.concatenate([np.interp(np.array([ii.total_seconds() for ii in (time_vect-datetime.timedelta(hours=time_lags[t_i])-\
                datetime.datetime(1,1,1))])[ev],np.array([(ii-datetime.datetime(1,1,1)).total_seconds() for ii in time_vect])[ev],var[ev]) for ev in inds_ev])
            var_sgn = np.sign(var)
            vars_sgn.append(var_sgn)
        vars_sgn = np.array(vars_sgn)
        vars_trn = vars_sgn[0:2].sum(axis=0)
        vars_rad = vars_sgn[2:4].sum(axis=0)
        inds_4pos = np.where((vars_trn==2)&(vars_rad==2))[0]
        inds_4neg = np.where((vars_trn==-2)&(vars_rad==-2))[0]
        inds_2gradpos = np.where((vars_rad==2))[0]
        inds_2gradneg = np.where((vars_rad==-2))[0]
        inds_2trnspos = np.where((vars_trn==2))[0]
        inds_2trnsneg = np.where((vars_trn==-2))[0]
        names_inds = ['4pos','2gradpos','2trnspos','4neg','2gradneg','2trnsneg']
        inds_list = [inds_4pos,inds_2gradpos,inds_2trnspos,inds_4neg,inds_2gradneg,inds_2trnsneg]
        ax1.bar(np.arange(0,len(inds_list))+float(t_i)/(len(time_lags)+1),[float(len(np.where(np.gradient(windspd_smth)[inds_list[kk]]>0)[0]))/len(inds_list[kk]) \
                for kk in range(0,len(inds_list))],width=1./(len(time_lags)+2),color=cmap(float(t_i)/(len(time_lags)-1)),ec='k',label='lag='+'%1d' %(time_lags[t_i]))
        ax2.bar(np.arange(0,len(inds_list))+float(t_i)/(len(time_lags)+1),[float(len(np.where(np.gradient(np.gradient(windspd_smth))[inds_list[kk]]>0)[0]))/len(inds_list[kk]) \
                for kk in range(0,len(inds_list))],width=1./(len(time_lags)+2),color=cmap(float(t_i)/(len(time_lags)-1)),ec='k',label='lag='+'%1d' %(time_lags[t_i]))

        ax11.bar(np.arange(0,len(inds_list))+float(t_i)/(len(time_lags)+1),[np.nanmedian(np.gradient(windspd_smth)[inds_list[kk]]) \
                for kk in range(0,len(inds_list))],width=1./(len(time_lags)+2),color=cmap(float(t_i)/(len(time_lags)-1)),ec='k',label='lag='+'%1d' %(time_lags[t_i]))
        ax12.bar(np.arange(0,len(inds_list))+float(t_i)/(len(time_lags)+1),[np.nanmedian(np.gradient(np.gradient(windspd_smth))\
                [inds_list[kk]]) for kk in range(0,len(inds_list))],width=1./(len(time_lags)+2),color=cmap(float(t_i)/(len(time_lags)-1)),ec='k',label='lag='+'%1d' %(time_lags[t_i]))

    ax1.grid(True)
    ax1.legend(loc='upper right', fontsize=10,ncol=4)
    ax1.set_xticks(np.arange(0,len(inds_list)))
    ax1.set_xticklabels([names_inds[ii]+' ('+str(len(inds_list[ii]))+')' for ii in range(0,len(names_inds))])
    ax1.set_ylabel('Fraction of positive intensifications')
    plt.setp(ax1.get_xticklabels(), rotation=45, ha="right",
             rotation_mode="anchor")
    xlims =ax1.get_xlim()
    ax1.hlines(y=0.5,xmin=xlims[0],xmax=xlims[1],color='k')
    ax1.set_xlim(xlims)
    ax2.grid(True)
    ax2.legend(loc='upper right', fontsize=10,ncol=4)
    ax2.set_xticks(np.arange(0,len(inds_list)))
    ax2.set_xticklabels([names_inds[ii]+' ('+str(len(inds_list[ii]))+')' for ii in range(0,len(names_inds))])
    ax2.set_ylabel('Fraction of re-intensifications')
    plt.setp(ax2.get_xticklabels(), rotation=45, ha="right",
             rotation_mode="anchor")
    xlims =ax2.get_xlim()
    ax2.hlines(y=0.5,xmin=xlims[0],xmax=xlims[1],color='k')
    ax2.set_xlim(xlims)
    fig.tight_layout()
    fig.savefig(path_save_figs+'bars_mean_der_secder_smth_'+str(cutoff_per)+'_frac.png',dpi=400)
    plt.close(fig)

    ax11.grid(True)
    ax11.legend(loc='upper right', fontsize=10,ncol=4)
    ax11.set_xticks(np.arange(0,len(inds_list)))
    ax11.set_xticklabels([names_inds[ii]+' ('+str(len(inds_list[ii]))+')' for ii in range(0,len(names_inds))])
    ax11.set_ylabel('Average \nIntensification rate')
    plt.setp(ax11.get_xticklabels(), rotation=45, ha="right",
             rotation_mode="anchor")
    ax12.grid(True)
    ax12.legend(loc='upper right', fontsize=10,ncol=4)
    ax12.set_xticks(np.arange(0,len(inds_list)))
    ax12.set_xticklabels([names_inds[ii]+' ('+str(len(inds_list[ii]))+')' for ii in range(0,len(names_inds))])
    ax12.set_ylabel('Average Intensity \nsecond derivative')
    plt.setp(ax12.get_xticklabels(), rotation=45, ha="right",
             rotation_mode="anchor")
    fig2.tight_layout()
    fig2.savefig(path_save_figs+'bars_mean_der_secder_smth_'+str(cutoff_per)+'.png',dpi=400)
    plt.close(fig2)
    
#%%
vars_corr_x = ['DT_NC_GRAD','DT_RESILIENCY',\
               'SHP_TRANSFER_CNT','MW_TRANSFER_CNT']

windspd = np.array(data.VAR_VALUE[data.VAR_NAME=='MAXWIND'].tolist(),dtype=np.float64)
maturity = np.array(data.VAR_VALUE[data.VAR_NAME=='MATURITY'].tolist(),dtype=np.float64)
events = np.array(data.VAR_VALUE[data.VAR_NAME=='EVENT'])
time_vect = np.array(data.VAR_VALUE[data.VAR_NAME=='DATE'])
labels_x = []
smth_refs = [0.1]
int_rates = ['MAXWIND','INT_RATE_D6H','INT_RATE_RATE_D6H']

varnames = np.array(['MW_TRANSFER_CNT','SHP_TRANSFER_CNT'])#,'DT_WNHIGH_MW','DT_WNHIGH_SHP'])#,'MW_TRANSFER_CNT+SHP_TRANSFER_CNT'])
varlongnames = np.array(np.copy(varnames),dtype='S70')
for kk in range(0,len(varnames)):
    varname = varnames[kk]
    if not '+' in varname:
        varlongnames[kk] = np.array(data.VAR_LONG_NAME[data.VAR_NAME==varname].tolist())[0]
    else:
        varlongnames[kk] = ' \n+ '.join([np.array(data.VAR_LONG_NAME[data.VAR_NAME==name].tolist())[0] for name in varname.split('+')])

ct_per = 15.

time_lags = np.arange(-12,13,1)
inds_ev = [np.where(events==kk) for kk in np.sort(list(set(events)))]

[ylim1,ylim2,ylim11,ylim12] = [[],[],[],[]]
windspd_cc = np.concatenate([windspd[ev] for ev in inds_ev])
time_cc = np.concatenate([time_vect[ev] for ev in inds_ev])
time_cc_flo = np.array([(tt-datetime.datetime(1,1,1)).total_seconds() for tt in time_cc])
events_cc = np.concatenate([events[ev] for ev in inds_ev])
inds_ev_cc = [np.where(events_cc==kk) for kk in np.sort(list(set(events_cc)))]
windspd_smth_cc = np.concatenate([smth_sig_expvar_pct(windspd_cc[ev],cutoff_period=ct_per,t_vect=time_cc_flo[ev])[1] for ev in inds_ev_cc])
#inds_lagged = []
der = np.concatenate([np.gradient(windspd_smth_cc[ev]) for ev in inds_ev_cc])
secder = np.concatenate([np.gradient(np.gradient(windspd_smth_cc[ev])) for ev in inds_ev_cc])

pk_refs = ['intensity','int_der','int_secder']
names_pk_refs = ['$V_{MAX}$','$\dot{V_{MAX}}$','$\ddot{V_{MAX}}$']
vars_pk_refs = [windspd_smth_cc,der,secder]

for vv in range(0,len(vars_pk_refs)):

    var_ref = vars_pk_refs[vv]
    var_dot = np.concatenate([np.gradient(var_ref[ev]) for ev in inds_ev_cc])
    inds_pks_sd = np.where((var_dot[1::]<0)&(var_dot[0:-1]>=0))[0]
    inds_trs_sd = np.where((var_dot[1::]>0)&(var_dot[0:-1]<=0))[0]
    
    var_pks_ref = np.ma.array(np.zeros((len(inds_pks_sd),len(time_lags))),mask = np.zeros((len(inds_pks_sd),len(time_lags))))
    var_trs_ref = np.ma.array(np.zeros((len(inds_trs_sd),len(time_lags))),mask = np.zeros((len(inds_trs_sd),len(time_lags))))
    
    for i_pk in range(0,len(inds_pks_sd)):
        ind_pk = inds_pks_sd[i_pk]
        var_pks_ref[i_pk] = np.array([np.roll(var_ref,-lag)[ind_pk] for lag in time_lags])
        events_pk = np.array([np.roll(events_cc,-lag)[ind_pk] for lag in time_lags])
        var_pks_ref.mask[i_pk][events_pk!=events_pk[time_lags==0]] = True
    
    
    for i_tr in range(0,len(inds_trs_sd)):
        ind_tr = inds_trs_sd[i_tr]
        var_trs_ref[i_tr] = np.array([np.roll(var_ref,-lag)[ind_tr] for lag in time_lags])
        events_tr = np.array([np.roll(events_cc,-lag)[ind_tr] for lag in time_lags])
        var_trs_ref.mask[i_tr][events_tr!=events_tr[time_lags==0]] = True
    
    
    vars_pks = []
    for varname in varnames:
        if '+' in varname:
            var = np.sum(np.array([np.concatenate([smth_sig_expvar_pct(np.array(data.VAR_VALUE[data.VAR_NAME==varname.split('+')[kk]].tolist(),dtype=np.float64)[ev],\
                        cutoff_period=ct_per,t_vect=time_cc_flo[ev])[1] for ev in inds_ev]) for kk in range(0,len(varname.split('+')))]),axis=0)
        elif not 'CNT' in varname:
            var = np.concatenate([smth_sig_expvar_pct(np.array(data.VAR_VALUE[data.VAR_NAME==varname].tolist(),dtype=np.float64)[ev],\
                                                      cutoff_period=ct_per,t_vect=time_cc_flo[ev])[1] for ev in inds_ev])
        else:
            var = np.concatenate([np.array(data.VAR_VALUE[data.VAR_NAME==varname].tolist(),dtype=np.float64)[ev] for ev in inds_ev])
        var_pks = np.ma.array(np.zeros((len(inds_pks_sd),len(time_lags))),mask = np.zeros((len(inds_pks_sd),len(time_lags))))
        for i_pk in range(0,len(inds_pks_sd)):
            ind_pk = inds_pks_sd[i_pk]
            var_pks[i_pk] = np.array([np.roll(var,-lag)[ind_pk] for lag in time_lags])
            events_pk = np.array([np.roll(events_cc,-lag)[ind_pk] for lag in time_lags])
            var_pks.mask[i_pk][events_pk!=events_pk[time_lags==0]] = True
            var_pks.mask[np.isnan(var_pks)] = True
        vars_pks.append(var_pks)
    
    
    vars_trs = []
    for varname in varnames:
        if '+' in varname:
            var = np.sum([np.concatenate([smth_sig_expvar_pct(np.array(data.VAR_VALUE[data.VAR_NAME==varname.split('+')[kk]].tolist(),dtype=np.float64)[ev],\
                        cutoff_period=ct_per,t_vect=time_cc_flo[ev])[1] for ev in inds_ev]) for kk in range(0,len(varname.split('+')))],axis=0)
        elif not 'CNT' in varname:
            var = np.concatenate([smth_sig_expvar_pct(np.array(data.VAR_VALUE[data.VAR_NAME==varname].tolist(),dtype=np.float64)[ev],\
                                                      cutoff_period=ct_per,t_vect=time_cc_flo[ev])[1] for ev in inds_ev])
        else:
            var = np.concatenate([np.array(data.VAR_VALUE[data.VAR_NAME==varname].tolist(),dtype=np.float64)[ev] for ev in inds_ev])
        var_trs = np.ma.array(np.zeros((len(inds_trs_sd),len(time_lags))),mask = np.zeros((len(inds_trs_sd),len(time_lags))))
        for i_tr in range(0,len(inds_trs_sd)):
            ind_tr = inds_trs_sd[i_tr]
            var_trs[i_tr] = np.array([np.roll(var,-lag)[ind_tr] for lag in time_lags])
            events_tr = np.array([np.roll(events_cc,-lag)[ind_tr] for lag in time_lags])
            var_trs.mask[i_tr][events_tr!=events_tr[time_lags==0]] = True
            var_trs.mask[np.isnan(var_trs)] = True
        vars_trs.append(var_trs)
    
    labels = np.concatenate([[names_pk_refs[vv]],varlongnames])
    
    mat_pks = np.ma.concatenate((np.ma.array([var_pks_ref]),np.ma.array(vars_pks)))
    mat_trs = np.ma.concatenate((np.ma.array([var_trs_ref]),np.ma.array(vars_trs)))
    
    inds_bs = np.array([np.random.choice(np.arange(0,len(var_pks_ref)),int(0.8*len(var_pks_ref)),replace=False) \
                        for k in range(0,100)])

#    means_pks = np.ma.median(mat_pks,axis=1)
    means_pks = np.zeros(np.shape(mat_pks[:,0,:]))
    cnf_95_pks = np.zeros((np.shape(mat_pks)[0],np.shape(mat_pks)[2],2))
    for m in range(0,np.shape(mat_pks)[0]):
        for n in range(0,np.shape(mat_pks)[2]):
            median,cnf_interval = cmp_bootstrap_interval(mat_pks[m,inds_bs,n])
            means_pks[m,n] = median
            cnf_95_pks[m,n] = cnf_interval

    means_trs = np.zeros(np.shape(mat_trs[:,0,:]))
    cnf_95_trs = np.zeros((np.shape(mat_trs)[0],np.shape(mat_trs)[2],2))
    for m in range(0,np.shape(mat_trs)[0]):
        for n in range(0,np.shape(mat_trs)[2]):
            median,cnf_interval = cmp_bootstrap_interval(mat_trs[m,inds_bs,n])
            means_trs[m,n] = median
            cnf_95_trs[m,n] = cnf_interval

    means_pks_std = np.transpose(np.transpose(means_pks)/np.max(np.abs(means_pks),axis=1))
    means_pks_std[labels=='$V_{MAX}$'] = np.transpose((np.transpose(means_pks[labels=='$V_{MAX}$'])-np.min(means_pks[labels=='$V_{MAX}$'],\
                  axis=1))/(np.max(means_pks[labels=='$V_{MAX}$'],axis=1)-np.min(means_pks[labels=='$V_{MAX}$'],axis=1)))
    means_trs = np.ma.median(mat_trs,axis=1)
    means_trs_std = np.transpose(np.transpose(means_trs)/np.max(np.abs(means_trs),axis=1))
    means_trs_std[labels=='$V_{MAX}$'] = np.transpose((np.transpose(means_trs[labels=='$V_{MAX}$'])-np.min(means_trs[labels=='$V_{MAX}$'],\
                  axis=1))/(np.max(means_trs[labels=='$V_{MAX}$'],axis=1)-np.min(means_trs[labels=='$V_{MAX}$'],axis=1)))
    stds_pks = np.ma.std(mat_pks,axis=1)
    std_trs = np.ma.std(mat_trs,axis=1)
    qrt1_pks = np.array([[np.quantile(mat_pks[ii,:,kk][mat_pks[ii,:,kk].mask==False],0.25) for kk in range(0,np.shape(mat_pks)[2])]\
                 for ii in range(0,len(mat_pks))])
    qrt2_pks = np.array([[np.quantile(mat_pks[ii,:,kk][mat_pks[ii,:,kk].mask==False],0.75) for kk in range(0,np.shape(mat_pks)[2])]\
                 for ii in range(0,len(mat_pks))])
    qrt1_trs = np.array([[np.quantile(mat_trs[ii,:,kk][mat_trs[ii,:,kk].mask==False],0.25) for kk in range(0,np.shape(mat_trs)[2])]\
                 for ii in range(0,len(mat_trs))])
    qrt2_trs = np.array([[np.quantile(mat_trs[ii,:,kk][mat_trs[ii,:,kk].mask==False],0.75) for kk in range(0,np.shape(mat_trs)[2])]\
                 for ii in range(0,len(mat_trs))])
    cnt_sgn_pks = np.array([[float(len(np.where(mat_pks[ii,:,kk][~mat_pks[ii,:,kk].mask]>0)[0]))/len(mat_pks[ii,:,kk]\
                             [~mat_pks[ii,:,kk].mask])-0.5 for kk in range(0,len(time_lags))] for ii in range(0,len(mat_pks))])
    annot_sgn_pks = np.array([[float(len(np.where(mat_pks[ii,:,kk][~mat_pks[ii,:,kk].mask]>0)[0]))/len(mat_pks[ii,:,kk]\
                             [~mat_pks[ii,:,kk].mask]) for kk in range(0,len(time_lags))] for ii in range(0,len(mat_pks))])
    cnt_sgn_trs = np.array([[float(len(np.where(mat_trs[ii,:,kk][~mat_trs[ii,:,kk].mask]>0)[0]))/len(mat_trs[ii,:,kk]\
                             [~mat_trs[ii,:,kk].mask])-0.5 for kk in range(0,len(time_lags))] for ii in range(0,len(mat_trs))])
    annot_sgn_trs = np.array([[float(len(np.where(mat_trs[ii,:,kk][~mat_trs[ii,:,kk].mask]>0)[0]))/len(mat_trs[ii,:,kk]\
                             [~mat_trs[ii,:,kk].mask]) for kk in range(0,len(time_lags))] for ii in range(0,len(mat_trs))])

    cmap='RdBu_r'

    fig, ax = plt.subplots(figsize=(np.shape(means_pks_std)[1],np.shape(means_pks_std)[0]))
    im = sb.heatmap(means_pks_std,vmin=-np.ma.max(np.abs(means_pks_std)),vmax=np.ma.max(np.abs(means_pks_std)),\
                    ax=ax,annot=means_pks,linewidths=0.5,cmap=cmap,cbar=False)
    ax.set_xticks(np.arange(len(means_pks_std[0]))+0.5)
    ax.set_yticks(np.arange(len(means_pks_std))+0.5)
    ax.set_xticklabels([str(l) for l in time_lags])
    ax.set_yticklabels(labels)

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
             rotation_mode="anchor")
    plt.setp(ax.get_yticklabels(), rotation=45, ha="right",
             rotation_mode="anchor")
    ax.set_title("Covariance Matrix")
    fig.tight_layout()
    plt.savefig(path_save_figs+'heatmap_mean_values_pks_'+pk_refs[vv]+'.png',dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(np.shape(means_trs_std)[1],np.shape(means_trs_std)[0]))
    im = sb.heatmap(means_trs_std,vmin=-np.ma.max(np.abs(means_trs_std)),vmax=np.ma.max(np.abs(means_trs_std)),\
                    ax=ax,annot=means_trs,linewidths=0.5,cmap=cmap,cbar=False)
    ax.set_xticks(np.arange(len(means_trs_std[0]))+0.5)
    ax.set_yticks(np.arange(len(means_trs_std))+0.5)
    ax.set_xticklabels([str(l) for l in time_lags])
    ax.set_yticklabels(labels)

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
             rotation_mode="anchor")
    plt.setp(ax.get_yticklabels(), rotation=45, ha="right",
             rotation_mode="anchor")
    ax.set_title("Covariance Matrix")
    fig.tight_layout()
    plt.savefig(path_save_figs+'heatmap_mean_values_trs_'+pk_refs[vv]+'.png',dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(np.shape(cnt_sgn_pks)[1],np.shape(cnt_sgn_pks)[0]))
    im = sb.heatmap(cnt_sgn_pks,vmin=-np.ma.max(np.abs(cnt_sgn_pks)),vmax=np.ma.max(np.abs(cnt_sgn_pks)),\
                    ax=ax,annot=annot_sgn_pks,linewidths=0.5,cmap=cmap,cbar=False)
    ax.set_xticks(np.arange(len(cnt_sgn_pks[0]))+0.5)
    ax.set_yticks(np.arange(len(cnt_sgn_pks))+0.5)
    ax.set_xticklabels([str(l) for l in time_lags])
    ax.set_yticklabels(labels)

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
             rotation_mode="anchor")
    plt.setp(ax.get_yticklabels(), rotation=45, ha="right",
             rotation_mode="anchor")
    ax.set_title("Covariance Matrix")
    fig.tight_layout()
    plt.savefig(path_save_figs+'heatmap_sgn_count_pks_'+pk_refs[vv]+'.png',dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(np.shape(cnt_sgn_trs)[1],np.shape(cnt_sgn_trs)[0]))
    im = sb.heatmap(cnt_sgn_trs,vmin=-np.ma.max(np.abs(cnt_sgn_trs)),vmax=np.ma.max(np.abs(cnt_sgn_trs)),\
                    ax=ax,annot=annot_sgn_trs,linewidths=0.5,cmap=cmap,cbar=False)
    ax.set_xticks(np.arange(len(cnt_sgn_trs[0]))+0.5)
    ax.set_yticks(np.arange(len(cnt_sgn_trs))+0.5)
    ax.set_xticklabels([str(l) for l in time_lags])
    ax.set_yticklabels(labels)

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
             rotation_mode="anchor")
    plt.setp(ax.get_yticklabels(), rotation=45, ha="right",
             rotation_mode="anchor")
    ax.set_title("Covariance Matrix")
    fig.tight_layout()
    plt.savefig(path_save_figs+'heatmap_sgn_count_trs_'+pk_refs[vv]+'.png',dpi=200)
    plt.close(fig)

    fig,axs = plt.subplots(len(means_pks),1,figsize=(6,3*len(means_pks)))
    colors = ['g','m','orange','red','darkblue','purple']
    for kk in range(0,len(means_pks)):
            
        axs[kk].plot(time_lags,means_pks[kk],'k',lw=4,zorder=3)
        for pk in range(0,len(inds_pks_sd)):
            axs[kk].plot(time_lags,mat_pks[kk,pk],c=colors[kk],lw=2,alpha=0.3,zorder=1)
        if labels[kk]!='$V_{MAX}$':
            axs[kk].set_ylim((-1.5*max(np.abs(means_pks[kk].min()),np.abs(means_pks[kk].max())),\
                               1.5*max(np.abs(means_pks[kk].min()),np.abs(means_pks[kk].max()))))
        else:
            axs[kk].set_ylim((0.8*means_pks[kk].min(),1.2*means_pks[kk].max()))
        axs[kk].grid(True)
        axs[kk].set_ylabel(labels[kk])
    fig.tight_layout()
    plt.savefig(path_save_figs+'curves_lags_around_pks_'+pk_refs[vv]+'.png',dpi=200)
    plt.close(fig)

    fig,axs = plt.subplots(len(means_trs),1,figsize=(6,3*len(means_trs)))
    colors = ['g','m','orange','red','darkblue','purple']
    for kk in range(0,len(means_trs)):
        axs[kk].plot(time_lags,means_trs[kk],'k',lw=4,zorder=3)
        for tr in range(0,len(inds_trs_sd)):
            axs[kk].plot(time_lags,mat_trs[kk,tr],c=colors[kk],lw=2,alpha=0.3,zorder=1)
        if labels[kk]!='$V_{MAX}$':
            axs[kk].set_ylim((-1.5*max(np.abs(means_trs[kk].min()),np.abs(means_trs[kk].max())),\
                               1.5*max(np.abs(means_trs[kk].min()),np.abs(means_trs[kk].max()))))
        else:
            axs[kk].set_ylim((0.8*means_trs[kk].min(),1.2*means_trs[kk].max()))
        axs[kk].grid(True)
        axs[kk].set_ylabel(labels[kk])
    fig.tight_layout()
    plt.savefig(path_save_figs+'curves_lags_around_trs_'+pk_refs[vv]+'.png',dpi=200)
    plt.close(fig)

    inds_lims_pk = time_lags[np.where((np.gradient(means_pks[0])[0:-1]<0)&(np.gradient(means_pks[0])[1::]>=0))[0]]
    inds_lims_tr = time_lags[np.where((np.gradient(means_trs[0])[0:-1]>=0)&(np.gradient(means_trs[0])[1::]<0))[0]]
    if len(inds_lims_pk)>1:
        inds_lims_pk = [inds_lims_pk[np.abs(inds_lims_pk)==np.sort(np.abs(inds_lims_pk))[0]],\
                        inds_lims_pk[np.abs(inds_lims_pk)==np.sort(np.abs(inds_lims_pk))[1]]]
        inds_lims_pk = np.array([np.min(inds_lims_pk),np.max(inds_lims_pk)])
    if len(inds_lims_tr)>1:
        inds_lims_tr = [inds_lims_tr[np.abs(inds_lims_tr)==np.sort(np.abs(inds_lims_tr))[0]],\
                        inds_lims_tr[np.abs(inds_lims_tr)==np.sort(np.abs(inds_lims_tr))[1]]]
        inds_lims_tr = np.array([np.min(inds_lims_tr),np.max(inds_lims_tr)])

    figmpk,axmpk = plt.subplots(figsize=(6,4))
    figmtr,axmtr = plt.subplots(figsize=(6,4))
    colors_m=['k','darkgreen','darkred','darkblue','darkorange']

    #axmpk.errorbar(time_lags,means_pks[0],yerr=np.array([means_pks[0]-qrt1_pks[0],qrt2_pks[0]-means_pks[0]]),c=colors_m[0])
    axmpk.plot(time_lags,means_pks[0],c=colors_m[0],label=names_pk_refs[vv])
    axmpk.plot(time_lags,qrt1_pks[0],c=colors_m[0],ls='--')
    axmpk.plot(time_lags,qrt2_pks[0],c=colors_m[0],ls='--')
    axmpk.fill_between(time_lags,cnf_95_pks[0,:,0],cnf_95_pks[0,:,1],color=colors_m[0],alpha=0.05)
    axm2pk = axmpk.twinx()
    for kk in range(1,len(means_pks)):
        #axm2pk.errorbar(time_lags,means_pks[kk],yerr=np.array([means_pks[kk]-qrt1_pks[kk],qrt2_pks[kk]-means_pks[kk]]),c=colors_m[kk])
        axm2pk.plot(time_lags,means_pks[kk],c=colors_m[kk],label=varlongnames[kk-1].split('for ')[-1])
        axm2pk.plot(time_lags,qrt1_pks[kk],c=colors_m[kk],ls='--')
        axm2pk.plot(time_lags,qrt2_pks[kk],c=colors_m[kk],ls='--')
        axm2pk.fill_between(time_lags,cnf_95_pks[kk,:,0],cnf_95_pks[kk,:,1],color=colors_m[kk],alpha=0.05)
    if len(inds_lims_pk)>1:
        xlims = axmpk.get_xlim()
        axmpk.axvspan(xlims[0],inds_lims_pk[0],color='grey',alpha=0.7)
        axmpk.axvspan(inds_lims_pk[1],xlims[1],color='grey',alpha=0.7)
        axmpk.set_xlim(xlims)
    if vv>0:
        axmpk.set_ylim((-1.1*max(np.abs(qrt1_pks[0]).max(),np.abs(qrt2_pks[0]).max()),\
                        1.1*max(np.abs(qrt1_pks[0]).max(),np.abs(qrt2_pks[0]).max())))
    axmpk.set_ylabel(labels[0])
    axm2pk.set_ylabel('WN low to high energy transfer')
    axm2pk.legend()
    axm2pk.set_ylim((-1.1*max(np.abs(qrt1_pks[1::]).max(),np.abs(qrt2_pks[1::]).max()),\
                     1.1*max(np.abs(qrt1_pks[1::]).max(),np.abs(qrt2_pks[1::]).max())))
    axmpk.grid(True)
    axmpk.set_xlabel('Time lag around peak (h)')
    axmpk.set_title(names_pk_refs[vv]+' peaks')
    figmpk.tight_layout()
    figmpk.savefig(path_save_figs+'curves_lags_around_pks_error_bars_'+pk_refs[vv]+'.png',dpi=200)
    plt.close(figmpk)

    #axmtr.errorbar(time_lags,means_trs[0],yerr=np.array([means_pks[0]-qrt1_trs[0],qrt2_trs[0]-means_pks[0]]),c=colors_m[0])
    axmtr.plot(time_lags,means_trs[0],c=colors_m[0],label=names_pk_refs[vv])
    axmtr.plot(time_lags,qrt1_trs[0],c=colors_m[0],ls='--')
    axmtr.plot(time_lags,qrt2_trs[0],c=colors_m[0],ls='--')
    axmtr.fill_between(time_lags,cnf_95_trs[0,:,0],cnf_95_trs[0,:,1],color=colors_m[0],alpha=0.05)
    axm2tr = axmtr.twinx()
    for kk in range(1,len(means_trs)):
        #axm2tr.errorbar(time_lags,means_trs[kk],yerr=np.array([means_trs[kk]-qrt1_trs[kk],qrt2_trs[kk]-means_trs[kk]]),c=colors_m[kk])
        axm2tr.plot(time_lags,means_trs[kk],c=colors_m[kk],label=varlongnames[kk-1].split('for ')[-1])
        axm2tr.plot(time_lags,qrt1_trs[kk],c=colors_m[kk],ls='--')
        axm2tr.plot(time_lags,qrt2_trs[kk],c=colors_m[kk],ls='--')
        axm2tr.fill_between(time_lags,cnf_95_trs[kk,:,0],cnf_95_trs[kk,:,1],color=colors_m[kk],alpha=0.05)
    if len(inds_lims_tr)>1:
        xlims = axmtr.get_xlim()
        axmtr.axvspan(xlims[0],inds_lims_tr[0],color='grey',alpha=0.7)
        axmtr.axvspan(inds_lims_tr[1],xlims[1],color='grey',alpha=0.7)
        axmtr.set_xlim(xlims)
    if vv>0:
        axmtr.set_ylim((-1.1*max(np.abs(qrt1_trs[0]).max(),np.abs(qrt2_trs[0]).max()),\
                        1.1*max(np.abs(qrt1_trs[0]).max(),np.abs(qrt2_trs[0]).max())))
    axmtr.set_ylabel(labels[0])
    axm2tr.set_ylabel('WN low to high energy transfer')
    axm2tr.legend()
    axm2tr.set_ylim((-1.1*max(np.abs(qrt1_trs[1::]).max(),np.abs(qrt2_trs[1::]).max()),\
                     1.1*max(np.abs(qrt1_trs[1::]).max(),np.abs(qrt2_trs[1::]).max())))
    axmtr.grid(True)
    axmtr.set_xlabel('Time lag around trough (h)')
    axmtr.set_title(names_pk_refs[vv]+' troughs')
    figmtr.tight_layout()
    figmtr.savefig(path_save_figs+'curves_lags_around_trs_error_bars_'+pk_refs[vv]+'.png',dpi=200)
    plt.close(figmtr)

#%%

file_bt_ibtracs = '/home/datawork-cersat-public/project/shoc/best_tracks/IBTrACS.ALL.v04r00.nc'
path_bt_atcf = '/home/datawork-cersat-public/archive/provider/noaa/mirrors/ftp.emc.ncep.noaa.gov/wd20vxt/hwrf-init/decks/'
nc = nc4.Dataset(file_bt_ibtracs,'r','NETCDF4')
names = np.array([''.join(line[line.mask==False].data) for line in nc.variables['name'][:]])
iso_time = nc.variables['iso_time'][:].data
years = np.array([int(np.array([''.join(iso_time[iii][0])])[0][0:4]) for iii in range(0,len(iso_time))])
#years = nc.variables['season'][:].data
IDs = np.array([''.join(line[0][line[0].mask==False].data) for line in nc.variables['usa_atcf_id'][:]])
IDs = np.array(['b'+ID.lower() for ID in IDs])

ids = np.array(data.VAR_VALUE[data.VAR_NAME=='ID'].tolist())
windspd = np.array(data.VAR_VALUE[data.VAR_NAME=='MAXWIND_SMTH'].tolist(),dtype=np.float64)
maturity = np.array(data.VAR_VALUE[data.VAR_NAME=='MATURITY'].tolist(),dtype=np.float64)
events = np.array(data.VAR_VALUE[data.VAR_NAME=='EVENT'])
time_vect = np.array(data.VAR_VALUE[data.VAR_NAME=='DATE'])
lons_eye = np.array(data.VAR_VALUE[data.VAR_NAME=='LON'].tolist(),dtype=np.float64)
lats_eye = np.array(data.VAR_VALUE[data.VAR_NAME=='LAT'].tolist(),dtype=np.float64)
trspds = np.array(data.VAR_VALUE[data.VAR_NAME=='TRSPD'].tolist(),dtype=np.float64)
rmws = np.array(data.VAR_VALUE[data.VAR_NAME=='RMW'].tolist(),dtype=np.float64)
vars_mw_h = np.array(data.VAR_VALUE[data.VAR_NAME=='VAR_EXP_MW_HIGH'].tolist(),dtype=np.float64)
vars_mw_l = np.array(data.VAR_VALUE[data.VAR_NAME=='VAR_EXP_MW_LOW'].tolist(),dtype=np.float64)
trs_mw = np.array(data.VAR_VALUE[data.VAR_NAME=='MW_TRANSFER'].tolist(),dtype=np.float64)
trs_mw_cnt = np.array(data.VAR_VALUE[data.VAR_NAME=='MW_TRANSFER_CNT'].tolist(),dtype=np.float64)
nc_grads = np.array(data.VAR_VALUE[data.VAR_NAME=='NC_GRAD'].tolist(),dtype=np.float64)
resils = np.array(data.VAR_VALUE[data.VAR_NAME=='RESILIENCY'].tolist(),dtype=np.float64)


rmses = []

rmses_txt = open('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/rmses_events_bt_comp.txt','w')
rmses_txt.write('Event | Track | Translation Speed | Max. Wind | RMW\n')
rmses_txt_norm = open('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/rmses_events_bt_norm_comp.txt','w')
rmses_txt_norm.write('Event | Track | Translation Speed | Max. Wind | RMW\n')

for cyc in list(set(events)):

    inds_ev = np.where(events==cyc)[0]
    date = time_vect[inds_ev[0]]
    year = date.year
    i_cyc = np.where((names==cyc)&(years==year))[0]
    basincd,bt_infos = extract_infos_bt(cyc,date,file_bt_ibtracs,nc,i_cyc,path_bt_atcf,type_bt='ibtracs',ibt_agency='usa')

    vmax_bt = bt_infos['INTENS_VECT']
    time_bt = bt_infos['TIME_VECT']
    inds_bt_nomsk = np.where(vmax_bt.mask==False)[0]
    time_deltas = np.array([(tt-time_bt[0]).total_seconds()%(6*3600.) for tt in time_bt[inds_bt_nomsk]])
    inds_bt_6h = inds_bt_nomsk[time_deltas==0.]
    time_bt = bt_infos['TIME_VECT']
    lons_eye_bt = bt_infos['XEYE_VECT']
    lats_eye_bt = bt_infos['YEYE_VECT']
    vmax_bt = bt_infos['INTENS_VECT']
    trspd_bt = bt_infos['TRSPD_VECT']
    rmw_bt = bt_infos['RMW_VECT']

    inds_ev_bt = np.array([np.where(time_vect==time_bt[ii])[0][0] for ii in range(0,len(time_bt)) if len(np.where(time_vect==time_bt[ii])[0])>0])
    inds_bt = np.array([np.where(time_bt==time_vect[ii])[0][0] for ii in range(0,len(time_vect)) if len(np.where(time_bt==time_vect[ii])[0])>0])
    lons_eye_ev_bt = lons_eye[inds_ev_bt]
    lats_eye_ev_bt = lats_eye[inds_ev_bt]
    time_ev_bt = time_vect[inds_ev_bt]
    vmax_ev_bt = windspd[inds_ev_bt]
    trspd_ev_bt = trspds[inds_ev_bt]
    rmw_ev_bt = rmws[inds_ev_bt]
    lons_eye_ev = lons_eye[inds_ev]
    lats_eye_ev = lats_eye[inds_ev]
    time_ev = time_vect[inds_ev]
    vmax_ev = windspd[inds_ev]
    trspd_ev = trspds[inds_ev]
    rmw_ev = rmws[inds_ev]
    inds_ev_bt_6h = np.array([np.where(time_ev_bt==time_bt[ii])[0][0] for ii in inds_bt_6h if len(np.where(time_ev_bt==time_bt[ii])[0])>0])

    lons_eye_bt[lons_eye_bt<0]+=360
    lons_eye_ev_bt[lons_eye_ev_bt<0]+=360
    fig_crash_test,ax_crash_test = plt.subplots()
    map = def_map(lons_eye_ev_bt,lats_eye_ev_bt,5,5)
    def_map_objects(map,5,5)
    xx_bt,yy_bt = map(lons_eye_bt,lats_eye_bt)
    fig_crash_test.tight_layout()
    figsize = fig_crash_test.get_size_inches()/(fig_crash_test.get_size_inches().max())
    plt.close(fig_crash_test)
    fig,ax = plt.subplots(figsize=(5,4))#5*figsize)
    map = def_map(lons_eye_ev_bt,lats_eye_ev_bt,5,5)
    def_map_objects(map,5,5,rotate_labels=20)
    xx_bt,yy_bt = map(lons_eye_bt,lats_eye_bt)
    xx,yy = map(lons_eye_ev_bt,lats_eye_ev_bt)
    track_bt = plot_track(xx_bt,yy_bt,vmax_bt,map,sc_inds=inds_bt_6h,subset=1,kwargs_for_scatter={'s':10,'edgecolors':'','linewidths':0.5,'label':'Best Track (IBTrACs)'},kwargs_for_plot={'c':'grey','lw':1})
    track_wrf = plot_track(xx,yy,vmax_ev_bt,map,sc_inds=inds_ev_bt_6h,subset=1,kwargs_for_scatter={'edgecolors':'k','s':12,'linewidths':0.5,'label':'WRF'},kwargs_for_plot={'c':'k','lw':1})

    for pt in range(0,len(xx)):
        map.plot([xx[pt],xx_bt[time_bt==time_ev_bt[pt]]],[yy[pt],yy_bt[time_bt==time_ev_bt[pt]]],'k',lw=0.2)
    
    handles = [(track_bt[0],track_bt[1][0]),(track_wrf[0],track_wrf[1][0])]
    labels = ['Best Track (IBTrACs)','WRF']
    ax.set_xlabel('Longitude ($^{\circ}$)',labelpad=25)
    ax.set_ylabel('Latitude ($^{\circ}$)',labelpad=45)
    ax.set_title(cyc)
    ax.legend(handles,labels,loc='lower left',fontsize='small')
    fig.tight_layout()
    fig.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/comp_track_'+cyc+'.png',dpi=400)
    plt.close(fig)

    c_mw='green'
    c_rmw='red'
    
    inds_bt_6h_window = np.where((time_bt>time_ev_bt[0]-datetime.timedelta(hours=12))&\
                                 (time_bt<time_ev_bt[-1]+datetime.timedelta(hours=12)))
    
    fs_leg = 6
    fs_lab = 7
    lp_lab = 4
    fig,(ax,ax1) = plt.subplots(2,1,figsize=(4,3.5))
    ax.plot(time_bt[inds_bt_6h_window],vmax_bt[inds_bt_6h_window],'-',c='grey',lw=0.5,zorder=1)
    ax.scatter(time_bt[inds_bt_6h_window],vmax_bt[inds_bt_6h_window],linewidths=0.5,s=12,c=c_mw,label='Best-track',zorder=3)
    ax.plot(time_ev,vmax_ev,'-',c='k',lw=0.5,zorder=1)
    ax.scatter(time_ev_bt,vmax_ev_bt,linewidths=0.5,s=12,c=c_mw,edgecolors='k',label='WRF',zorder=3)
    ax.set_xlabel('Date',labelpad=lp_lab,fontsize=fs_lab)
    ax.set_ylabel('Maximum Intensity \n($m.s^{-1}$)',fontsize=fs_lab,labelpad=lp_lab)
    ax.set_ylim((min(vmax_ev_bt.min(),vmax_bt[inds_bt_6h_window].min())-5,max(vmax_ev_bt.max(),vmax_bt[inds_bt_6h_window].max())+5))
    ax.legend(loc='lower right',fontsize=fs_leg)
    xlims = ax.get_xlim()
    labels = ['TD','TS','cat. 1','cat. 2','cat. 3','cat. 4','cat. 5','cat. 6']
    windvals = np.array([0,34,64,83,96,114,135,200])/1.944
    colors_cat = ['deepskyblue','aqua','lightyellow','gold','darkorange','orangered','firebrick',c_rmw]
    ax.grid(True,lw=0.5)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right",
                         rotation_mode="anchor",fontsize=fs_lab)
    plt.setp(ax.get_yticklabels(),fontsize=fs_lab)
    ax1.plot(time_bt[inds_bt_6h_window],rmw_bt[inds_bt_6h_window],'-',c='grey',lw=0.5,zorder=1)
    ax1.scatter(time_bt[inds_bt_6h_window],rmw_bt[inds_bt_6h_window],linewidths=0.5,s=12,c=c_rmw,label='Best-track',zorder=3)
    ax1.plot(time_ev,rmw_ev,'-',c='k',lw=0.5,zorder=1)
    ax1.scatter(time_ev_bt,rmw_ev_bt,linewidths=0.5,s=12,c=c_rmw,edgecolors='k',label='WRF',zorder=3)
    ax1.set_xlabel('Date',labelpad=lp_lab,fontsize=fs_lab)
    ax1.set_ylabel('RMW (km)',labelpad=lp_lab,fontsize=fs_lab)
    ax1.set_xlim(ax1.get_xlim())
    ax1.legend(loc='lower right',fontsize=fs_leg)
    ax1.grid(True,lw=0.5)
    plt.setp(ax1.get_xticklabels(), rotation=20, ha="right",
                         rotation_mode="anchor",fontsize=fs_lab)
    plt.setp(ax1.get_yticklabels(),fontsize=fs_lab)
    ax1.set_ylim((min(rmw_ev_bt.min(),rmw_bt[inds_bt_6h_window].min())-5,max(rmw_ev_bt.max(),rmw_bt[inds_bt_6h_window].max())+5))
    ax.set_title(cyc)
    fig.tight_layout()
    fig.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/comp_caracs_'+cyc+'.png',dpi=400)
    plt.close(fig)
    
    rmses.append([cyc+' | '+"{:.2e}".format(rmse_norm(np.sqrt(xx_bt[inds_bt]**2+yy_bt[inds_bt]**2),np.sqrt(xx**2+yy**2))/len(inds_bt))\
                  +' | '+"{:.2e}".format(rmse_norm(trspd_bt[inds_bt],trspd_ev_bt)/len(inds_bt))+' | '+"{:.2e}".format(rmse_norm(vmax_bt[inds_bt],vmax_ev_bt)/len(inds_bt))\
                  +' | '+"{:.2e}".format(rmse_norm(rmw_bt[inds_bt],rmw_ev_bt)/len(inds_bt))])    

    rmses_txt.write(cyc+' | '+"{:.2e}".format(rmse_norm(np.sqrt(xx_bt[inds_bt]**2+yy_bt[inds_bt]**2),np.sqrt(xx**2+yy**2)))\
                  +' | '+"{:.2e}".format(rmse_norm(trspd_bt[inds_bt],trspd_ev_bt))+' | '+"{:.2e}".format(rmse_norm(vmax_bt[inds_bt],vmax_ev_bt))\
                  +' | '+"{:.2e}".format(rmse_norm(rmw_bt[inds_bt],rmw_ev_bt))+'\n')
    
    rmses_txt_norm.write(cyc+' | '+"{:.2e}".format(rmse_norm(np.sqrt(xx_bt[inds_bt]**2+yy_bt[inds_bt]**2),np.sqrt(xx**2+yy**2))/len(inds_bt))\
                  +' | '+"{:.2e}".format(rmse_norm(trspd_bt[inds_bt],trspd_ev_bt)/len(inds_bt))+' | '+"{:.2e}".format(rmse_norm(vmax_bt[inds_bt],vmax_ev_bt)/len(inds_bt))\
                  +' | '+"{:.2e}".format(rmse_norm(rmw_bt[inds_bt],rmw_ev_bt)/len(inds_bt))+'\n')

rmses_txt.close()
rmses_txt_norm.close()


    

#%%

def make_patch_spines_invisible(ax):
    ax.set_frame_on(True)
    ax.patch.set_visible(False)
    for sp in ax.spines.values():
        sp.set_visible(False)

cyc = 'FANI'
t_vec_ev = time_vect[events==cyc]
t_vec_flo = np.array([(tt-datetime.datetime(1,1,1)).total_seconds() for tt in t_vec_ev])
windspd_ev = windspd[events==cyc]
rmw_ev = rmws[events==cyc]
var_mw_h_ev = vars_mw_h[events==cyc]
var_mw_l_ev = vars_mw_l[events==cyc]
tr_mw_ev = trs_mw[events==cyc]
tr_mw_cnt_ev = trs_mw_cnt[events==cyc]
nc_grad_ev = nc_grads[events==cyc]
resil_ev = resils[events==cyc]

smth_ref = 0.1

windspd_smth_ev = smth_sig_expvar_pct(windspd_ev,cutoff_period=15.,t_vect=t_vec_flo)[1]
rmw_smth_ev = smth_sig_expvar_pct(rmw_ev,cutoff_period=15.,t_vect=t_vec_flo)[1]
var_mw_h_smth_ev = smth_sig_expvar_pct(var_mw_h_ev,cutoff_period=15.,t_vect=t_vec_flo)[1]
var_mw_l_smth_ev = smth_sig_expvar_pct(var_mw_l_ev,cutoff_period=15.,t_vect=t_vec_flo)[1]
nc_grad_smth_ev = smth_sig_expvar_pct(nc_grad_ev,cutoff_period=15.,t_vect=t_vec_flo)[1]
resil_smth_ev = smth_sig_expvar_pct(resil_ev,cutoff_period=15.,t_vect=t_vec_flo)[1]

fig,ax = plt.subplots(figsize=(8,3))
p1 = ax.plot(t_vec_ev,rmw_ev,c='darkgreen',lw=1,alpha=0.5,label='RMW, raw',zorder=1)
#p1 = ax.scatter(t_vec_ev,rmw_ev,marker='X',edgecolors='k',c='k',s=5,zorder=1)
p2 = ax.plot(t_vec_ev,rmw_smth_ev,c='darkgreen',lw=2,label='RMW, smoothed',zorder=2)
#p2 = ax.scatter(t_vec_ev,rmw_smth_ev,marker='X',edgecolors='k',c='green',s=20,label='RMW, smoothed',zorder=3)
ax.set_xlabel('Date')
ax.set_ylabel('RMW (km)')
ax.spines['right'].set_color('darkgreen')
ax.yaxis.label.set_color('darkgreen')
ax.tick_params(axis='y', colors='darkgreen')
ax1 = ax.twinx()
p3 = ax1.plot(t_vec_ev,windspd_ev,c='dimgrey',alpha=0.5,lw=1,zorder=0)
#p3 = ax1.scatter(t_vec_ev,windspd_ev,edgecolors='k',linewidths=0.5,c='dimgrey',s=2,label='$V_{MAX}$, raw',zorder=0)
p4 = ax1.plot(t_vec_ev,windspd_smth_ev,c='dimgrey',lw=2,zorder=4)
#p4 = ax1.scatter(t_vec_ev,windspd_smth_ev,edgecolors='k',c='dimgrey',s=10,zorder=5,label='$V_{MAX}$, smoothed')
ax1.spines['right'].set_color('dimgrey')
ax1.yaxis.label.set_color('dimgrey')
ax1.tick_params(axis='y', colors='dimgrey')
ax1.set_ylabel('$V_{MAX} (m.s^{-1})$')
lines = [p1[0], p2[0], p3[0], p4[0]]
ax.legend(lines, [l.get_label() for l in lines],loc='upper right',fontsize='x-small')
ax.grid(True)
xlims = ax.get_xlim()
fig.tight_layout()
fig.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/vmax_rmw_smth_'+cyc+'.png',dpi=400)
plt.close(fig)

fig,ax = plt.subplots(figsize=(8,3))
ax1 = ax.twinx()
ax1.spines['right'].set_color('dimgrey')
ax1.yaxis.label.set_color('dimgrey')
ax1.tick_params(axis='y', colors='dimgrey')
ax2 = ax.twinx()
ax2.spines["right"].set_position(("axes",1.15))
make_patch_spines_invisible(ax2)
ax2.spines["right"].set_visible(True)
ax2.spines['right'].set_color('green')
ax2.yaxis.label.set_color('green')
ax2.tick_params(axis='y', colors='green')
#ax1.plot(t_vec_ev,windspd_ev,c='dimgrey',lw=0.2,zorder=0)
#p3 = ax1.scatter(t_vec_ev,windspd_ev,edgecolors='k',linewidths=0.5,c='dimgrey',s=2,label='$V_{MAX}$, raw',zorder=0)
p4 = ax1.plot(t_vec_ev,windspd_smth_ev,c='dimgrey',lw=3,label='$V_{MAX}$, smoothed',zorder=0)
#p4 = ax1.scatter(t_vec_ev,windspd_smth_ev,edgecolors='k',c='dimgrey',s=10,label='$V_{MAX}$, smoothed',zorder=0)
ax1.set_ylabel('$V_{MAX} (m.s^{-1})$')
ax.plot(t_vec_ev,var_mw_l_ev,c='darkblue',lw=1,alpha=0.5,zorder=1)
p1 = ax.plot(t_vec_ev,var_mw_l_smth_ev,c='darkblue',lw=3,label='$MW_{AZ}$ % of exp. var., low WNs (1&2)',zorder=1)
#p1 = ax.scatter(t_vec_ev,var_mw_l_smth_ev,marker='X',edgecolors='k',c='blue',s=20,zorder=3)
ax.plot(t_vec_ev,var_mw_h_ev,c='darkred',lw=1,alpha=0.5,zorder=1)
p2 = ax.plot(t_vec_ev,var_mw_h_smth_ev,c='darkred',lw=3,label='$MW_{AZ}$ % of exp. var., high WNs (5-180)',zorder=1)
#p2 = ax.scatter(t_vec_ev,var_mw_h_smth_ev,marker='X',edgecolors='k',c='red',s=20,label='$MW_{AZ}$ % of exp. var., high WNs (5-180)',zorder=4)
ax.set_xlabel('Date')
ax.set_ylabel('$MW_{AZ}$ % of explained variance')
p5 = ax2.scatter(t_vec_ev,tr_mw_ev,marker='s',edgecolors='k',c='green',s=20,label='$MW_{AZ}$ homogeneization (discrete)',zorder=8)
#ax2.plot(t_vec_ev,tr_mw_cnt_ev,c='green',lw=1,zorder=9)
#p6 = ax2.scatter(t_vec_ev,tr_mw_cnt_ev,edgecolors='k',c='green',s=15,label='$MW_{AZ}$ transfer, continuous',zorder=10)
ax2.set_xlabel('Date')
ax2.set_ylabel('$MW_{AZ}$ low to high WNs transfer')
lines = [p1[0], p2[0], p4[0], p5]
ax.legend(lines, [l.get_label() for l in lines],loc='upper right',fontsize=4,ncol=3)
ax.grid(True)
ax.set_xlim(xlims)
fig.tight_layout()
fig.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/vars_smth_'+cyc+'.png',dpi=400)
plt.close(fig)

fig,ax = plt.subplots(figsize=(8,3))
p1 = ax.plot(t_vec_ev,tr_mw_cnt_ev,c='darkgreen',lw=2,label='$MW_{AZ}$ homogeneization')
#p1 = ax.scatter(t_vec_ev,tr_mw_cnt_ev,marker='X',edgecolors='k',c='darkgreen',s=15,label='$MW_{AZ}$ homogeneization (continuous)')
ax.set_xlabel('Date')
ax.set_ylabel('$MW_{AZ}$ low to high WNs transfer')
ax.spines['right'].set_color('darkgreen')
ax.yaxis.label.set_color('darkgreen')
ax.tick_params(axis='y', colors='darkgreen')
ax.legend(loc='upper left', fontsize='small')
ax1 = ax.twinx()
p3 = ax1.plot(t_vec_ev,windspd_ev,c='dimgrey',lw=1,label='$V_{MAX}$, raw',zorder=0)
#p3 = ax1.scatter(t_vec_ev,windspd_ev,edgecolors='k',linewidths=0.5,c='dimgrey',s=2,label='$V_{MAX}$, raw',zorder=0)
p4 = ax1.plot(t_vec_ev,windspd_smth_ev,c='dimgrey',lw=2,label='$V_{MAX}$, smoothed',zorder=4)
#p4 = ax1.scatter(t_vec_ev,windspd_smth_ev,edgecolors='k',c='dimgrey',s=10,zorder=5,label='$V_{MAX}$, smoothed')
ax1.spines['right'].set_color('dimgrey')
ax1.yaxis.label.set_color('dimgrey')
ax1.tick_params(axis='y', colors='dimgrey')
ax1.set_ylabel('$V_{MAX} (m.s^{-1})$')
lines = [p1[0], p3[0], p4[0]]
ax.legend(lines, [l.get_label() for l in lines],loc='upper right',fontsize='x-small')
ax.grid(True)
ax.set_xlim(xlims)
fig.tight_layout()
fig.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/transfer_smth_'+cyc+'.png',dpi=400)
plt.close(fig)

fig,ax = plt.subplots(figsize=(8,3))
p1 = ax.plot(t_vec_ev,nc_grad_ev,c='darkgreen',lw=1,label='Near-core average\n grad. (raw)')
#p1 = ax.scatter(t_vec_ev,nc_grad_ev,marker='X',edgecolors='w',c='k',s=5,label='Near-core average\n grad. (raw)')
p2 = ax.plot(t_vec_ev,nc_grad_smth_ev,c='darkgreen',label='Near-core average\n grad. (smooth)',lw=2)
#p2 = ax.scatter(t_vec_ev,nc_grad_smth_ev,marker='X',edgecolors='k',c='green',s=20,label='Near-core average\n grad. (smooth)')
ax.set_xlabel('Date',fontsize=10)
ax.set_ylabel('Near-core average\n gradient ($m.s^{-1}.km^{-1}$)', fontsize=10)
ax.spines['right'].set_color('darkgreen')
ax.yaxis.label.set_color('darkgreen')
ax.tick_params(axis='y', colors='darkgreen')
ax1 = ax.twinx()
p3 = ax1.plot(t_vec_ev,windspd_ev,c='dimgrey',lw=1,label='$V_{MAX}$, raw',zorder=0)
#p3 = ax1.scatter(t_vec_ev,windspd_ev,edgecolors='k',linewidths=0.5,c='dimgrey',s=2,label='$V_{MAX}$, raw',zorder=0)
p4 = ax1.plot(t_vec_ev,windspd_smth_ev,c='dimgrey',lw=2,label='$V_{MAX}$, smoothed',zorder=4)
#p4 = ax1.scatter(t_vec_ev,windspd_smth_ev,edgecolors='k',c='dimgrey',s=10,zorder=5,label='$V_{MAX}$, smoothed')
ax1.spines['right'].set_color('dimgrey')
ax1.yaxis.label.set_color('dimgrey')
ax1.tick_params(axis='y', colors='dimgrey')
ax1.set_ylabel('$V_{MAX} (m.s^{-1})$',fontsize=10)
lines = [p1[0], p2[0], p3[0], p4[0]]
ax.legend(lines, [l.get_label() for l in lines],loc='upper right',fontsize='x-small')
ax.grid(True)
ax.set_xlim(xlims)
fig.tight_layout()
fig.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/ncgrad_smth_'+cyc+'.png',dpi=400)
plt.close(fig)

fig,ax = plt.subplots(figsize=(8,3))
p1 = ax.plot(t_vec_ev,resil_ev,c='darkgreen',label='Near-core resiliency (raw)',lw=1)
#p1 = ax.scatter(t_vec_ev,resil_ev,marker='X',edgecolors='w',c='k',s=5,label='Near-core resiliency (raw)')
p2 = ax.plot(t_vec_ev,resil_smth_ev,c='darkgreen',label='Near-core resiliency (smooth)',lw=2)
#p2 = ax.scatter(t_vec_ev,resil_smth_ev,marker='X',edgecolors='k',c='green',s=20,label='Near-core resiliency (smooth)')
ax.set_xlabel('Date')
ax.set_ylabel('Near-core resiliency')
ax.spines['right'].set_color('darkgreen')
ax.yaxis.label.set_color('darkgreen')
ax.tick_params(axis='y', colors='darkgreen')
ax1 = ax.twinx()
p3 = ax1.plot(t_vec_ev,windspd_ev,c='dimgrey',lw=1,label='$V_{MAX}$, raw',zorder=0)
#p3 = ax1.scatter(t_vec_ev,windspd_ev,edgecolors='k',linewidths=0.5,c='dimgrey',s=2,label='$V_{MAX}$, raw',zorder=0)
p4 = ax1.plot(t_vec_ev,windspd_smth_ev,c='dimgrey',lw=2,label='$V_{MAX}$, smoothed',zorder=4)
#p4 = ax1.scatter(t_vec_ev,windspd_smth_ev,edgecolors='k',c='dimgrey',s=10,zorder=5,label='$V_{MAX}$, smoothed')
ax1.spines['right'].set_color('dimgrey')
ax1.yaxis.label.set_color('dimgrey')
ax1.tick_params(axis='y', colors='dimgrey')
ax1.set_ylabel('$V_{MAX} (m.s^{-1})$')
lines = [p1[0], p2[0], p3[0], p4[0]]
ax.legend(lines, [l.get_label() for l in lines],loc='upper right',fontsize='x-small')
ax.grid(True)
ax.set_xlim(xlims)
fig.tight_layout()
fig.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/resil_smth_'+cyc+'.png',dpi=400)
plt.close(fig)

#%%


print('plots generated, stats OK !')
for i in range(0,np.shape(best_corrs_by_ev)[1]):
    print vars_corr_x[i]+' : '+'t'+str(times_interp[int(best_corrs_by_ev_calm[best_corrs_by_ev[:,:,2].argmax(axis=0)[i],i,0])])+\
    'H, '+str(smth_refs[int(best_corrs_by_ev_calm[best_corrs_by_ev[:,:,2].argmax(axis=0)[i],i,1])])+\
    'H smoothing, '+'%.3f' %(best_corrs_by_ev_calm[best_corrs_by_ev[:,:,2].argmax(axis=0)[i],i,2])+\
    ', '+int_rates[best_corrs_by_ev[:,:,2].argmax(axis=0)[i]]


#%%

def set_lims_axis(v,thr=0.05,zero_lim=False):
    v = v[~np.isnan(v)]
    if (np.min(v)<0) & (np.max(v)>0):
        lim = np.max(np.abs(v))
        return [-(lim+2.*thr*lim),lim+2.*thr*lim]
    elif zero_lim:
        return [0.,np.max(v)+thr*(np.max(v)-np.min(v))]
    else:
        return [np.min(v)-thr*(np.max(v)-np.min(v)),np.max(v)+thr*(np.max(v)-np.min(v))]
    
varnames = ['MAXWIND_SMTH','SHP_TRANSFER_CNT','MW_TRANSFER_CNT']

varlongnames = [data.VAR_LONG_NAME[data.VAR_NAME==name].tolist()[0] for name in varnames]
variables = [np.array(data.VAR_VALUE[data.VAR_NAME==name].tolist(),dtype=np.float64) for name in varnames]
windspd = np.array(data.VAR_VALUE[data.VAR_NAME=='MAXWIND_SMTH'].tolist(),dtype=np.float64)
var_exp_mw = np.array(data.VAR_VALUE[data.VAR_NAME=='VAR_EXP_MW_HIGH'].tolist(),dtype=np.float64)
maturity = np.array(data.VAR_VALUE[data.VAR_NAME=='MATURITY'].tolist(),dtype=np.float64)
events = np.array(data.VAR_VALUE[data.VAR_NAME=='EVENT'])
time_vect = np.array(data.VAR_VALUE[data.VAR_NAME=='DATE'])
set_events = list(set(events))
dates_beg = [[datetime.datetime(2018,8,19,2),datetime.datetime(2018,8,21,12)],[],[],[datetime.datetime(2019,4,30,10)],[],[],[]]
dates_end = [[datetime.datetime(2018,8,20,6),datetime.datetime(2018,8,22,6)],[],[],[datetime.datetime(2019,5,2,10)],[],[],[]]


for ev in range(0,len(set_events)):
    
    cyc = set_events[ev]

    inds_ev = np.where(events==cyc)[0]
    tvect_ev_secs = np.array([(time_vect[kk]-time_vect[0]).total_seconds() for kk in inds_ev])
    tvect_ev = time_vect[inds_ev]
    if dates_beg[ev]!=[]:
        for ev_i in range(0,len(dates_beg[ev])):
            
            inds_ph_ev = np.where((tvect_ev>dates_beg[ev][ev_i])&(tvect_ev<dates_end[ev][ev_i]))[0]
            t_ev = tvect_ev_secs
            timestep = np.diff(t_ev)[0]
        
            windspd_smth_ev = smth_sig_expvar_pct(windspd[inds_ev],cutoff_period=15.,t_vect=t_ev)[1]
            int_rate_ev =  np.gradient(windspd_smth_ev)
            int_secder_ev = np.gradient(np.gradient(windspd_smth_ev))
        
            variables_ev = np.array([var_k[inds_ev] for var_k in variables]) #np.concatenate(([var_k[inds_ev] for var_k in variables],[int_rate_ev,int_secder_ev]))
            labels_cmp = ['intensity','int_rate','int_secder']
            vars_cmp = [windspd_smth_ev,int_rate_ev,int_secder_ev]
            varlongnames_cmp = ['$V_{MAX}$','$\dot{V_{MAX}}$','$\ddot{V_{MAX}}$']
            varnames_ev = varnames #np.concatenate((varnames,['int_rate','int_secder']))
            varlongnames_ev = varlongnames #np.concatenate((varlongnames,['$\dot{V_{MAX}}$','$\ddot{V_{MAX}}$']))
        
            for j in range(0,len(vars_cmp)):
                for k in range(0,len(variables_ev)):
        
                    var_k_ev = variables_ev[k]
                    sig = var_k_ev
                    varname_k = varnames_ev[k]
                    var_cmp = vars_cmp[j]
#                    fft = scp.fftpack.fft(sig)
#                    amp = 2. / t_ev.size * np.abs(fft)
#                    freq = np.abs(scp.fftpack.fftfreq(t_ev.size, d=timestep))
#                    amp = amp[0:len(amp)/2]
#                    freq = freq[0:len(freq)/2]
#                    fig1,ax = plt.subplots(figsize=(5,4))
#                    ax.plot(freq,amp,'-+',c='g')
#                    ax.set_ylabel('Energy spectrum')
#                    axt = ax.twinx()
#                    axt.plot(freq,np.cumsum(amp)/np.sum(amp),'-+',c='r')
#                    axt.set_ylabel('Cumulated Sum of Amplitudes')
#                    ylims=axt.get_ylim()
#                    fig2,ax2 = plt.subplots(figsize=(6,4.5))
#                    ax2.plot(t_ev,sig,c='k',lw=0.3,zorder=0)
#                    c=5
#                
#                    if not 'TRANSFER' in varname_k:
#                        for cutoff_frac in [0.3,0.4]:
#                            c-=1
#                            fs = 1/np.diff(t_ev)[0]
#                            cutoff = freq[np.where(np.cumsum(amp)/np.sum(amp)>cutoff_frac)[0].min()]
#                            axt.vlines(x=cutoff,ymin=ylims[0],ymax=ylims[1])
#                            #cutoff = freq[int(cutoff_frac*len(freq))]
#                            normal_cutoff,sig_flt = smth_sig_expvar_pct(sig,expvar_frac=cutoff_frac,t_vect=t_ev)
#                            ax2.plot(t_ev,sig_flt,label='Butterworth, frac='+'%.2f' %(cutoff_frac)+', cutoff period='+'%.2f' %((1/cutoff)/3600.)+'H, norm. cutoff freq='+'%.3f' %(normal_cutoff),lw=3,alpha=0.7,ls='-.',zorder=c)
#                    ax2.legend()
#                    #fig2.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/smth_butter_'+varname_k+'.png',dpi=200)
#                    #fig1.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/smth_butter_freq'+varname_k+'.png',dpi=200)
#                    plt.close(fig1)
#                    plt.close(fig2)
                
                    fig3,ax3 = plt.subplots(figsize=(5,3))
                    #if k>=1:
                    ax3t = ax3.twinx()
                    ax3t.spines['right'].set_color('green')
                    ax3t.yaxis.label.set_color('green')
                    ax3t.tick_params(axis='y', colors='green')
                    ax3t.set_ylabel(varlongnames_cmp[j])
                    ax3t.plot(tvect_ev[inds_ph_ev],var_cmp[inds_ph_ev],c='green',\
                              lw=3,zorder=0,label=varlongnames_cmp[j])
                    ax3t.legend(fontsize=10,loc='upper right')
                    if 'TRANSFER' in varname_k:
                        ax3.plot(tvect_ev[inds_ph_ev],sig[inds_ph_ev],c='k',lw=3,zorder=1,label='WN transfer')
                    else:
                        ax3.plot(tvect_ev[inds_ph_ev],sig[inds_ph_ev],c='k',lw=0.3,zorder=1,label='raw signal')
                        c=5
                        for cutoff_period in [15.]:
                            c-=1
                            #fs = 1/np.diff(t_ev)[0]
                            #cutoff = freq[np.abs(freq-1./(3600.*cutoff_period)).argmin()]
                            #cutoff_frac = (np.cumsum(amp)/np.sum(amp))[np.abs(freq-1./(3600.*cutoff_period)).argmin()]
                            #axt.vlines(x=cutoff,ymin=ylims[0],ymax=ylims[1])
                            normal_cutoff,sig_flt = smth_sig_expvar_pct(sig,cutoff_period=cutoff_period,t_vect=t_ev)
                            ax3.plot(tvect_ev[inds_ph_ev],sig_flt[inds_ph_ev],lw=3,c='k',alpha=0.8,ls='-',zorder=c,label='smoothed signal') #,label='Butterworth exp. var. frac='+'%.2f' %(cutoff_frac)+'\n cutoff period='+'%.2f' %((1/cutoff)/3600.)+'H')
                    ax3.legend(fontsize=10,loc='upper left')
                    if k>=6:
                        ax3.set_ylim(set_lims_axis(sig))
                        ax3t.set_ylim(set_lims_axis(var_cmp))
                    varlongname_k = varlongnames_ev[k]
                    if len(varlongname_k)>4:
                        varlongname_splt = varlongname_k.split(' ')
                        varlongname_k = ' '.join(varlongname_splt[0:len(varlongname_splt)/2])+'\n'+' '.join(varlongname_splt[len(varlongname_splt)/2::])
                    ax3.set_ylabel(varlongname_k)
                    plt.setp(ax3.get_xticklabels(), rotation=-20, ha="left",
                                         rotation_mode="anchor")
                    ax3.grid(True)
                    fig3.tight_layout()
                    if k>=6:
                        fig3.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/smth_butter_'+cyc+'_'+str(ev_i)+'_'+varname_k+'_'+labels_cmp[j]+'_periods.png',dpi=200)
                    else:
                        fig3.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/smth_butter_'+cyc+'_'+str(ev_i)+'_'+varname_k+'_'+labels_cmp[j]+'_periods.png',dpi=200)        
                    plt.close(fig3)

#%%

IDs = np.array(data.VAR_VALUE[data.VAR_NAME=='ID'],dtype='S30')
dates = np.array(data.VAR_VALUE[data.VAR_NAME=='DATE'])
events = np.array(data.VAR_VALUE[data.VAR_NAME=='EVENT'])

cm_cyc = make_cmap(['k','darkslategrey','teal','darkturquoise',\
'turquoise','darkgreen','olive','gold','darkorange','orangered','firebrick','m','magenta','pink','white'])

#cm_cyc = 'Blues'

ids = ['LANE_20180821_200000','LANE_20180821_210000','LANE_20180821_220000','LANE_20180821_230000',\
       'LANE_20180822_000000','LANE_20180822_010000','LANE_20180822_020000','LANE_20180822_030000',\
       'LANE_20180822_040000','LANE_20180822_050000','LANE_20180822_060000']
for i in range(0,len(ids)):
    id_i = ids[i]
    lon_eye = np.array(data.VAR_VALUE[data.VAR_NAME=='LON'].tolist(),dtype=np.float32)[IDs==id_i][0]
    lat_eye = np.array(data.VAR_VALUE[data.VAR_NAME=='LAT'].tolist(),dtype=np.float32)[IDs==id_i][0]
    
    nc = nc4.Dataset('/home/datawork-cersat-public/project/shoc/model_processing_leo/simus_moving_nest/'+\
                     'WRF/data/cartesian_fields/cartesian_fields_'+id_i+'.nc','r')
    lon = nc.variables['LON'][:][0]
    lat = nc.variables['LAT'][:][0]
    windspd = nc.variables['WINDSPD_10'][:][0]
    map_extent = 0.5
    inds_extent = np.where((np.abs(lat-lat_eye)<map_extent)&(np.abs(lon-lon_eye)<map_extent))
    vmin = 0. #windspd[inds_extent].min()
    vmax = 61. #windspd[inds_extent].max()
    fig,ax = plt.subplots(figsize=(4,3))
    map = def_map(lon_eye,lat_eye,map_extent,map_extent)
    def_map_objects(map,2,2)
    xx,yy = map(lon,lat)
    map.contourf(xx,yy,windspd,vmin=vmin,vmax=vmax,levels=np.linspace(windspd.min(),windspd.max(),50),cmap=cm_cyc)
    map.contour(xx,yy,windspd,vmin=vmin,vmax=vmax,levels=np.linspace(windspd.min(),windspd.max(),20),colors='k',linewidths=0.1)
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size = "2%", pad=0.1)
    cbar = mpl.colorbar.ColorbarBase(cax, cmap=cm_cyc, ticks = (np.arange(vmin,vmax,10)/float(vmax-vmin)),extend='both')
    cbar.set_ticklabels(['%2d' %(ii) for ii in np.arange(vmin,vmax,10)])
    cbar.ax.set_ylabel('Wind Speed (m/s)',fontsize=12)
    ax.set_title('WRF, '+dates[IDs==id_i][0].strftime('%Y/%m/%d, %H:%M:%S')+' ('+events[IDs==id_i][0]+')')
    fig.tight_layout()
    fig.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/'+id_i+'_snapshot.png',dpi=200)
    plt.close(fig)

