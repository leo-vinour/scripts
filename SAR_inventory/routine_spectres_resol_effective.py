#!/usr/bin/env python2
# -*- coding: utf-8 -*-

""" Routine de calcul des spectres d'images SAR et sorties WRF pour calcul de la résolution effective """


import sys
import os
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/')
from data_process_lib import extract_infos_bt, basin_code_name, open_SAR_image, open_WRF_file, generate_output_file_netcdf
from basic_functions import list_of_sigs_2_array_interp
import subprocess
import numpy as np
import datetime
import pandas as pds
from get_lists_and_bt_infos import get_lists_and_bt_infos
from fonctions_spectre import compute_spec_on_segments,make_wind_field
import matplotlib.pyplot as plt
import matplotlib as mpl
import netCDF4 as nc4
import csv

cmap = mpl.cm.get_cmap('jet')



fls_sar_all_stored = ['/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/c39e79a/default/reports/shoc_dailyupdate_names/sarwingL2X/ConcatprocessOk.csv']
file_bt_ibtracs = '/home/datawork-cersat-public/project/shoc/best_tracks/IBTrACS.ALL.v04r00.nc'
path_bt_atcf = '/home/datawork-cersat-public/archive/provider/noaa/mirrors/ftp.emc.ncep.noaa.gov/wd20vxt/hwrf-init/decks/'

### Listing Generation ###

# generate SAR listing #

s1_list = []
rs2_list = []
with open(fls_sar_all_stored[0]) as csvfile:
    spamreader = csv.reader(csvfile)
    line_count = 0
    for row in spamreader:
        if line_count==0:
            line_count = line_count+1
        else:
            line_count = line_count+1
            file_nc = row[0]
            if file_nc.split('/')[14][0:2]=='S1':
                s1_list.append(file_nc)
            elif file_nc.split('/')[11]=='RS2':
                rs2_list.append(file_nc)

listing_SAR = np.concatenate((s1_list,rs2_list))

# generate WRF listing #

files_output = '/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/'
files_model_outputs = '/home/datawork-cersat-public/project/shoc/outputs_model/'
proc_name_all = 'simus_moving_nest'
fls_model_d1 = np.array(subprocess.check_output('ls '+files_output+'*/outputs_frc_wrf/wrfout_d03_concat_*all.nc',shell=True).split('\n')[0:-1])
fls_model_d2 = np.array(subprocess.check_output('ls '+files_output+'*/outputs_frc_wrf/wrfout_d03_concat_*all.nc',shell=True).split('\n')[0:-1])
fls_model_d3 = np.array(subprocess.check_output('ls '+files_output+'*/outputs_frc_wrf/wrfout_d03_concat_*all.nc',shell=True).split('\n')[0:-1])

time_vectors_alldomains = []
model_files_alldomains = []
for fls_model in [fls_model_d1,fls_model_d2,fls_model_d3]:
    time_limits = [[],[],[],[],[],[],[],[],[],[],[]] #[datetime.datetime(2018,8,17,20,0,0),datetime.datetime(2018,8,24,0,0,0)],[],[]]
    
    time_vectors = []
    model_files = []
    for i in range(0,len(fls_model)):
        ncfl = nc4.Dataset(fls_model[i],'r')
        time_vect = np.array([datetime.datetime.strptime(''.join(ii),'%Y-%m-%d_%H:%M:%S') for ii in ncfl.variables['Times'][:]])
        if time_limits[i] != []:
            inds = np.where((time_vect>=time_limits[i][0]+datetime.timedelta(hours=6))&(time_vect<=time_limits[i][1]-datetime.timedelta(hours=6)))[0]
        else:
            inds = np.where((time_vect>time_vect[0]+datetime.timedelta(hours=6))&(time_vect<time_vect[-1]-datetime.timedelta(hours=6)))[0]
        #inds = inds[::6]
        time_vectors.extend(time_vect[inds])
        model_files.extend(np.repeat(fls_model[i],len(time_vect[inds])))
        ncfl.close()
    time_vectors_alldomains.append(time_vectors)
    model_files_alldomains.append(model_files)

[time_steps_WRF_d1,time_steps_WRF_d2,time_steps_WRF_d3] = time_vectors_alldomains
    
[listing_WRF_d1,listing_WRF_d2,listing_WRF_d3] = model_files_alldomains

listings = [listing_SAR,listing_WRF_d3,listing_WRF_d3,listing_WRF_d3,\
            listing_WRF_d2,listing_WRF_d2,listing_WRF_d2,\
            listing_WRF_d1,listing_WRF_d1,listing_WRF_d1]

time_steps = [[],time_steps_WRF_d3,time_steps_WRF_d3,time_steps_WRF_d3,\
            time_steps_WRF_d2,time_steps_WRF_d2,time_steps_WRF_d2,\
            time_steps_WRF_d1,time_steps_WRF_d1,time_steps_WRF_d1]

types_listings = ['SAR','WRF_d3','WRF_d3','WRF_d3','WRF_d2','WRF_d2','WRF_d2','WRF_d1','WRF_d1','WRF_d1']
ylims_spc = [[-10,10],[-150,10]]

vins = ['wind_speed','wind_speed','U10','V10','wind_speed','U10','V10','wind_speed','U10','V10']

redo=False
for l in range(0,len(listings)):
    
    list_fields = listings[l]
    type_list = types_listings[l]
    #ylims = ylims_spc[l]
        
    if (not redo)&(os.path.isfile('/home/datawork-cersat-public/project/shoc/SAR_processing_leo/spectra/'+type_list+'_'+vins[l]+'_spectra.nc')):
        ncfl_spcs = nc4.Dataset('/home/datawork-cersat-public/project/shoc/SAR_processing_leo/spectra/'+type_list+'_'+vins[l]+'_spectra.nc','r')
        k_range_zonal_allimgs = ncfl_spcs.variables['K_ZONAL'][0]
        s_mean_zonal_allimgs = ncfl_spcs.variables['SPECTRA_ZONAL'][0]
        k_range_merid_allimgs = ncfl_spcs.variables['K_MERIDIONAL'][0]
        s_mean_merid_allimgs = ncfl_spcs.variables['SPECTRA_MERIDIONAL'][0]
    
    else:
    
        
        k_range_max_zonal_all = []
        s_mean_zonal_all = []
        k_range_max_merid_all = []
        s_mean_merid_all = []
        ids = []
        
        for i in range(0,len(list_fields)):
            print(str(i)+'/'+str(len(list_fields)))
            fl = list_fields[i]
            if type_list=='SAR':
                lon,lat,windspd,winddir,nrcs,nd,filt = open_SAR_image(fl)
                wf = make_wind_field(lon,lat,windspd)
            elif 'WRF' in type_list:
                lon,lat,windspd,winddir,psfc,[u10,v10] = open_WRF_file(fl,time_steps[l][i],addvars=['U10','V10'])
                wf = make_wind_field(lon,lat,windspd,addvars={'U10':u10,'V10':v10})
#            print len(np.where(wf.mask==1)[0])
            
            if len(np.where(wf.mask==0)[0])>0:
                    
                if type_list=='SAR':
                    ids.append(fl.split('/')[-2])
                elif 'WRF' in type_list:
                    ids.append(fl.split('/')[-3]+'_'+time_steps[l][i].strftime('%Y%m%d_%H%M%S'))
                    
                vin = [vins[l]]
                
                # COMPUTE SPECTRA ON EACH SEGMENT (variable in size)
                
                k_allseg, s_allseg, ind_allseg, len_allseg = compute_spec_on_segments('zonal', wf, vin)
                
                k_range_max_zonal,s_allseg_zonal = list_of_sigs_2_array_interp(k_allseg,s_allseg)
                s_mean_zonal = np.nanmedian(np.real(s_allseg_zonal),axis=0)
                
                if k_range_max_zonal.max()>5.:
                    print(str(i)+', '+fl.split('/')[-2])
                
                k_range_max_zonal_all.append(k_range_max_zonal)
                s_mean_zonal_all.append(s_mean_zonal)
                
                k_allseg, s_allseg, ind_allseg, len_allseg = compute_spec_on_segments('meridional', wf, vin)
                
                k_range_max_merid,s_allseg_merid = list_of_sigs_2_array_interp(k_allseg,s_allseg)
                s_mean_merid = np.nanmedian(np.real(s_allseg_merid),axis=0)
                
                k_range_max_merid_all.append(k_range_max_merid)
                s_mean_merid_all.append(s_mean_merid)
        
        k_range_zonal_allimgs,s_mean_zonal_allimgs = list_of_sigs_2_array_interp(k_range_max_zonal_all,s_mean_zonal_all)
        k_range_merid_allimgs,s_mean_merid_allimgs = list_of_sigs_2_array_interp(k_range_max_merid_all,s_mean_merid_all)
        
        infos_spectra = {'ID':ids,'K_ZONAL':k_range_zonal_allimgs,'SPECTRA_ZONAL':s_mean_zonal_allimgs,'K_MERIDIONAL':k_range_merid_allimgs,'SPECTRA_MERIDIONAL':s_mean_merid_allimgs}
        pd_dict_spc = pds.DataFrame(data=[infos_spectra])
        generate_output_file_netcdf(pd_dict_spc,'/home/datawork-cersat-public/project/shoc/SAR_processing_leo/','spectra',type_list+'_'+vins[l])
    
    

    
    fig = plt.figure(figsize=(10,6))
    ax = plt.subplot2grid( (6, 8), (1, 1), rowspan=5, colspan=5)
    #ax.plot(k_range_max,np.array([kk**(-5/3) for kk in k_range_max]),lw=1.,ls='-.',c='k',label='$k^{-5/3}$')
#    for i in range(0,len(s_mean_zonal_allimgs)):
#        ax.plot(k_range_zonal_allimgs[0:-1],20*np.log10(np.abs(s_mean_zonal_allimgs[i]))[0:-1],lw=1.,ls='-.',c=cmap(float(i)/len(s_mean_zonal_allimgs)),alpha=0.5,label=s1_list[i].split('/')[-2])
#        ax.plot(k_range_merid_allimgs[0:-1],20*np.log10(np.abs(s_mean_merid_allimgs[i]))[0:-1],lw=1.,ls='--',c=cmap(float(i)/len(s_mean_merid_allimgs)),alpha=0.5)
    
    ax.plot(k_range_zonal_allimgs,np.abs(np.nanmedian(s_mean_zonal_allimgs,axis=0)),ls='-',c='k',label='WRF (d03)')
    ax.plot(k_range_zonal_allimgs,k_range_zonal_allimgs**(-5./3.),ls='--',c='k',label='$k^{-5/3}$')
    #ax.plot(k_range_merid_allimgs,20*np.log10(np.abs(np.nanmedian(s_mean_merid_allimgs,axis=0))),ls='--',c='g',label='average meridional')

    ax.fill_between(k_range_zonal_allimgs,np.abs(np.nanpercentile(s_mean_zonal_allimgs,30,axis=0)),\
                    np.abs(np.nanpercentile(s_mean_zonal_allimgs,70,axis=0)),alpha=0.1,facecolor='k')
#    ax.fill_between(k_range_merid_allimgs,np.abs(np.nanpercentile(s_mean_merid_allimgs,30,axis=0)),\
#                    np.abs(np.nanpercentile(s_mean_merid_allimgs,70,axis=0)),alpha=0.1,facecolor='g')
    ax.set_xscale('log')
    ax.set_yscale('log')
    #ax.set_yscale('log')
    ax.legend(loc='lower left',fontsize=14)
    #ax.set_ylim(ylims)
    ax1 = ax.twiny()
    newpos   = np.asarray([1000.,500.,250.,125.,50.,25.,10.,5.,2.])   # position of the xticklabels in the old x-axis
    newpos_k = 2*np.pi/newpos
    ylimites = ax.get_ylim()
    for _i in newpos_k:
        ax1.plot([_i, _i],ylimites,'k--', linewidth=0.5)
    ax1.set_xscale('log')
    xlims = ax.get_xlim()
    ax1.set_xticks(newpos_k)
    ax1.set_xticklabels([str(int(xt)) for xt in newpos],fontsize=14)
    ax1.set_xlim(xlims)
    ax1.xaxis.set_ticks_position('top') # set the position of the second x-axis to bottom
    ax1.xaxis.set_label_position('top') # set the position of the second x-axis to bottom
    ax1.set_xlabel('$\lambda (km)$', fontsize=14)
    ax.set_ylim(ylimites)
    #ax.set_title(type_list)
    ax.set_xlabel('$k (m^{-1})$', fontsize=14)
    ax.set_ylabel('E (k)', fontsize=14)
    fig.tight_layout()
    fig.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/spectrum_resolution_'+type_list+'_'+vins[l]+'.png',dpi=200)
    plt.close(fig)
    