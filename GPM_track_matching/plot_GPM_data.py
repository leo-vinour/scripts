#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Thu Apr 26 15:09:15 2018

@author: lvinour
"""

%matplotlib qt

import sys  
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/')


import os
import numpy as np
from extract_track import extract_track
import datetime
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import cmocean.cm as cm
from reverse_cm import reverse_colourmap
from data_import_lib import read_netcdf_wrf_2D, extend_mask, mask_data_3D, read_netcdf_GPM
from data_process_lib import track_eye, define_POLYGON, extract_GPM_near_eye, open_SAR_image
from data_plot_lib import def_map, def_map_objects, plot_track, def_map_3D, make_cmap
from get_lists_and_bt_infos import get_lists_and_bt_infos
import subprocess


path_bt_atcf = '/home/datawork-cersat-public/archive/provider/noaa/mirrors/ftp.emc.ncep.noaa.gov/wd20vxt/hwrf-init/decks/'

update_ibtracs = False
if update_ibtracs:
    """ update IBTRACS file """
    os.system('rm /home/datawork-cersat-public/project/shoc/best_tracks/IBTrACS.ALL.v04r00.nc*')
    os.system('wget -q -P /home/datawork-cersat-public/project/shoc/best_tracks/ https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r00/access/netcdf/IBTrACS.ALL.v04r00.nc')

file_bt_ibtracs = '/home/datawork-cersat-public/project/shoc/best_tracks/IBTrACS.ALL.v04r00.nc'

fls_stored = ['/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/cb8b2ea/cmod5n_ms1ahw+ecmwf1h/reports/shoc_2015_names/sarwingL2X/owiList_comments.txt',\
              '/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/cb8b2ea/cmod5n_ms1ahw+ecmwf1h/reports/shoc_2016_names/sarwingL2X/owiList_comments.txt',\
              '/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/cb8b2ea/cmod5n_ms1ahw+ecmwf1h/reports/shoc_2017_names/sarwingL2X/owiList_comments.txt',\
              '/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/cb8b2ea/cmod5n_ms1ahw+ecmwf1h/reports/shoc_2018_names/sarwingL2X/owiList_comments.txt']
fls_s1_stored = ['/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/97e0720/cmod5n_ms1ahw+ecmwf1h/reports/shoc_all_GRDH_names/sarwingL2X/concatReport.csv']
fls_rs2_stored = ['/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/62776b9/ecmwf3h+nesz_patch/reports/shoc_rs2_names/sarwingL2X/ConcatprocessOk.csv']
fls_all_stored = ['/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/6bc9df9/default/reports/shoc_dailyupdate_names/sarwingL2X/ConcatprocessOk.csv']
fls_all_stored = ['/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/c39e79a/default/reports/shoc_dailyupdate_names/sarwingL2X/ConcatprocessOk.csv']
#fls_all_stored = ['/home/lvinour/Documents/ConcatprocessOk_test.csv']
proc_name_all = 'mean_div_signal_for_fft_allfiles_3km'

cm_cyc = make_cmap(['k','darkslategrey','teal','darkturquoise',
                                'turquoise','paleturquoise','lightcyan','azure','ivory','gold','darkorange','orangered','firebrick','m','magenta'])
           
#fls_s1_stored = ['/home/cercache/public/ftp/project/sarwing/processings/2fbc363/nesz_patch/reports/shoc_dailyupdate_names/sarwingL2X/ConcatprocessOk.csv']
#%% 1. make file lists for L2C and L2M modes (L2M = same data at lower resolution used for several processing steps)

[s1_list,rs2_list],[s1_l2m_list,rs2_l2m_list],[cycnames_s1,cycnames_rs2],[cycnames_long_s1,cycnames_long_rs2],\
[dates_s1,dates_rs2],[basins_s1,basins_rs2],[infos_bt_s1,infos_bt_rs2] = get_lists_and_bt_infos(fls_all_stored,file_bt_ibtracs,path_bt_atcf)
#
infos_bt = infos_bt_rs2
file_sar = rs2_list[0]
curl_r = reverse_colourmap(cm.curl,'curl_r')
delta_r = reverse_colourmap(cm.delta,'delta_r')


file_list = '/home/datawork-cersat-public/project/shoc/scripts/GPM_track_matching/recap_GPM_3D_LESTER_ep_2016.txt'

fl = open(file_list,'r')
records = fl.readlines()
fl.close()

path_sar = '/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/c39e79a/default/RS2/L2C/VV_VH/2016/242/RS2_OK95020_PK836018_DK767447_SCWA_20160829_022730_VV_VH_SGF/RS2__OWI_CC_20160829T022730_20160829T023009_45455_82CF2/post_processing/nclight_L2M/rs2--owi-cm-20160829t022730-20160829t023009-00003-82CF2_sw.nc'
path_wrf = '/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/LESTER/leo/'

for i in range(0,len(records)):
    file_GPM = records[i].split(' ')[0]
    lon_eye_bt,lat_eye_bt,spd_bt,rmw_bt,r34_bt,trspd_bt,dir_trck_bt,date_trck,lons_trck,lats_trck,winds_bt = \
    infos_bt[i]['X_EYE'],infos_bt[i]['Y_EYE'],infos_bt[i]['SPD'],infos_bt[i]['RMW'],infos_bt[i]['R34'],infos_bt[i]['TRSPD'],\
    infos_bt[i]['STORM_DIR'],infos_bt[i]['TIME_VECT'],infos_bt[i]['XEYE_VECT'],infos_bt[i]['YEYE_VECT'],infos_bt[i]['INTENS_VECT']

    cyclone_name = records[i].split(' ')[1].split('\n')[0]
#    track, spd, pres, time, basin, RMW, R34, track_file= extract_track(cyclone_name)
#    date_trck = []
#    for ii in time:
#        date_trck.append(datetime.datetime(int(ii[0:4]),int(ii[4:6]),int(ii[6:8]),int(ii[8:10])))
#    date_trck = np.asarray(date_trck)
#    lons_trck = np.asarray(track[0])
#    lons_trck[lons_trck<0] = lons_trck[lons_trck<0]+360
#    lats_trck = np.asarray(track[1])
    date_t, lats, lons, precipTotRate, alti = read_netcdf_GPM(file_GPM)

    beg = np.where(date_t-date_trck==np.min(date_t-date_trck[date_t-date_trck>datetime.timedelta(0)]))[0][0]
    end = np.where(date_trck-date_t==np.min(date_trck[date_trck-date_t>datetime.timedelta(0)]-date_t))[0][0]
    POLYGON = define_POLYGON([lats_trck[beg],lats_trck[end]],[lons_trck[beg],lons_trck[end]])
    lons,lats,precipTotRate,alti = extract_GPM_near_eye(POLYGON,lons,lats,precipTotRate,alti)
    lon_sar,lat_sar,windspd_sar,winddir_sar,nrcs_sar,nd_sar,FB_sar = open_SAR_image(file_sar,ftype='new')

    if len(precipTotRate) != 0:
        """ plot """
    
        norm = colors.LogNorm(vmin = np.min(precipTotRate),vmax = np.max(precipTotRate))
        fig = plt.figure(figsize = (15,15))
        
        
        ax,map,bounds = def_map_3D(fig,lons,lats,1,1)
        
        parallels = np.arange(np.floor(np.min(lats)),np.floor(np.max(lats)+2),(np.floor(np.max(lats)+2)-np.floor(np.min(lats)))/4)
        meridians = np.arange(np.floor(np.min(lons)),np.floor(np.max(lons)+2),(np.floor(np.max(lons)+2)-np.floor(np.min(lons)))/4)
        mer_m,par_m = map(meridians,parallels)
        
        xx_trck,yy_trck = map(lons_trck,lats_trck)
        xx_sar,yy_sar = map(lon_sar,lat_sar)
        track = ax.plot(xx_trck,yy_trck,'-o',c ='black',mfc = 'green',zdir = 'z',zs = 0,zorder = 5, label = 'Cyclone Track')
        plt.title('Level 2 Combined GPM 3D Rain data for cyclone '+cyclone_name+', '+datetime.datetime.strftime(date_t,'%d/%m/%y, %H:%M:%S'))
        #sar_acq = ax.contourf(xx_sar,yy_sar,windspd_sar,cmap=cm_cyc,zs=0,zdir='z',label='SAR wind field')
        xx,yy = map(lons,lats)
        precipTotRate.mask[precipTotRate==0.]=1
        plt.scatter(np.asarray(yy),np.asarray(alti),c=precipTotRate,cmap=cm.delta_r,norm=norm,zdir='x',zs = bounds[0][0],marker='o',lw=0,s=2)
        plt.scatter(np.asarray(xx),np.asarray(alti),c=precipTotRate,cmap=cm.delta_r,norm=norm,zdir='y',zs = bounds[2][1],marker='o',lw=0,s=2)
        plt.scatter(np.asarray(xx),np.asarray(yy),c=precipTotRate,cmap=cm.delta_r,norm=norm,zdir='z',zs = 0,marker='o',lw=0,s=2)
        scat = ax.scatter(np.asarray(xx),np.asarray(yy),np.asarray(alti),s=10,c=np.asarray(precipTotRate),cmap=cm.delta_r,norm=norm,depthshade = True,marker='o', \
                   lw=0,zorder=0,label = '2B DPR-GMI Combined GPM data')
        ax.legend(loc=3,prop={'size':15})
        ax.set_xlabel('Longitude (degrees)')
        ax.set_ylabel('Latitude (degrees)')
        ax.set_zlabel('Altitude (kilometers)')
        xxmin,yymin = map(np.min(lons)-1,np.min(lats)-1)
        xxmax,yymax = map(np.max(lons)+1,np.max(lats)+1)
        ax.set_xlim([xxmin,xxmax])
        ax.set_ylim([yymin,yymax])
        ax.set_zlim([0,np.nanmax(alti)])
        ax.set_yticks(par_m)
        ax.set_yticklabels(parallels)
        ax.set_xticks(mer_m)
        ax.set_xticklabels(meridians)
        ax.view_init(elev=70)
        cax = plt.gca()
        cmap = plt.colorbar(scat,fraction=0.02)
        cmap.ax.set_ylabel('Precipitation Total Rate (mm/hr)')
        plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/precip_gpm_'+datetime.datetime.strftime(date_t,'%d%m%y_%H%M%S')+'.png')
        plt.close(fig)
    
    