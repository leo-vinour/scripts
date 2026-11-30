#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Tue Jun 11 15:38:51 2019

@author: lvinour
"""

import sys
import os
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/')
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
#import cmocean
import matplotlib
import manga_cm
import datetime
import scipy as scp
from basic_functions import *
from data_process_lib import *
from extract_sar_image_info import orig_file_ref
from polylabel import polylabel
from data_process_lib import haversine, open_SAR_image, track_eye_sar, center_eye, mask_outlier_points, mask_hetero, cart2pol_sar, \
RiMW_SAR, shape_extractions, check_pnt_in_field, extract_waveN_fields,comp_rmw_mw,mask_interp_azim_vect,get_dVdR,extract_wind_contour,\
comp_dist_pnt_border,proc_research_eye,get_avg_azim_wind,sliding_outlier_detection,gradient_xlen,sig_proc,maquantile,fft_spec,rmv_npts,rmv_outside_field
from basic_functions import dist_km2deg, dist_deg,smth_butter,tonan_outliers,mask_outliers,interp_nan,smth_sig_expvar_pct
from data_plot_lib import def_map,def_map_objects,make_cmap
mangacm = manga_cm.manga_cm()
import shapely.geometry as shp
import pandas as pd
import scipy.interpolate as interp
import sklearn.preprocessing as skprepro
import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/')
import subprocess
#from plot_eye_SAR_carac import plot_eye_SAR_carac
#from extract_shear_from_gdas import extract_shear_from_GDAS
from make_sar_database_recap import plot_recap_sar_database
from get_lists_and_bt_infos import get_lists_and_bt_infos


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
fls_all_stored = ['/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/c39e79a/default/reports/shoc_dailyupdate_names/sarwingL2X/ConcatprocessOk_all.csv']
#fls_all_stored = ['/home/lvinour/Documents/ConcatprocessOk_test.csv']
proc_name_all = 'mean_div_signal_for_fft_allfiles_3km'
path_proc = '/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/c39e79a/default/'

#fls_s1_stored = ['/home/cercache/public/ftp/project/sarwing/processings/2fbc363/nesz_patch/reports/shoc_dailyupdate_names/sarwingL2X/ConcatprocessOk.csv']
#%% 1. make file lists for L2C and L2M modes (L2M = same data at lower resolution used for several processing steps)

[s1_list,rs2_list],[s1_l2m_list,rs2_l2m_list],[cycnames_s1,cycnames_rs2],[cycnames_long_s1,cycnames_long_rs2],\
[dates_s1,dates_rs2],[basins_s1,basins_rs2],[infos_bt_s1,infos_bt_rs2] = get_lists_and_bt_infos(fls_all_stored,file_bt_ibtracs,path_bt_atcf)
#
#process_name = proc_name_all
#path_out_SST = '/home/datawork-lops-siam-moawi/DATA/TC_MUR_SST/'
#path_out_saves_s1 = '/home/datawork-cersat-public/project/shoc/SAR_processing_leo/'+process_name+'/S1/data/'
#path_out_saves_rs2 = '/home/datawork-cersat-public/project/shoc/SAR_processing_leo/'+process_name+'/RS2/data/'
#
#sst_cur_s1,sst_CW_s1 = extract_sst_cw('S1',s1_list,infos_bt_s1,path_out_SST,path_out_saves_s1,redo=0)
#sst_cur_rs2,sst_CW_rs2 = extract_sst_cw('RS2',rs2_list,infos_bt_rs2,path_out_SST,path_out_saves_rs2,redo=0)
#
#path_out_GDAS = '/home/datawork-lops-siam-moawi/DATAREF/GDAS_grib/'
#path_out_saves_s1 = '/home/datawork-cersat-public/project/shoc/SAR_processing_leo/'+process_name+'/S1/data/'
#path_out_saves_rs2 = '/home/datawork-cersat-public/project/shoc/SAR_processing_leo/'+process_name+'/RS2/data/'

#shear_s1 = extract_shear_from_GDAS(s1_list,infos_bt_s1,path_out_GDAS,path_out_saves_s1,redo=0)
#shear_rs2 = extract_shear_from_GDAS(rs2_list,infos_bt_rs2,path_out_GDAS,path_out_saves_rs2,redo=0)

#%% plot

make_plot_recap_database = False

if make_plot_recap_database == True:

    image_list = np.concatenate((s1_list,rs2_list))
    dates_list = np.concatenate((dates_s1,dates_rs2))
    basins_list = np.concatenate((basins_s1,basins_rs2))
    cycnames_list = np.concatenate((cycnames_long_s1,cycnames_long_rs2))
    plot_recap_sar_database(image_list,dates_list,basins_list,cycnames_list,file_bt_ibtracs)


#%% ------------------------------------------------------------------------------------------- %%#
##  ------------------------------ SAR image information --------------------------------------  ##
##  -------------------------------------------------------------------------------------------  ##


#%% S1

outpath_gen = '/home/datawork-cersat-public/project/shoc/SAR_processing_leo/'
redo_sort=0

fl_out = '/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/recap_S1_data_from_img.txt'
process_name = proc_name_all+'/S1'

redo_mask_outliers,redo_track_eye,redo_center_eye,redo_polar_conv,redo_azim_spec,redo_fit_ellipses,redo_2D_asym_field,redo_plot_recap,\
redo_plot_life_cycle = 0,1,1,1,1,1,1,1,1
do_steps = 11
redos = [redo_mask_outliers,redo_track_eye,redo_center_eye,redo_polar_conv,redo_azim_spec,redo_fit_ellipses,redo_2D_asym_field,\
         redo_plot_recap,redo_plot_life_cycle]

#%%

#safes_plot = np.array(['S1A_EW_OWIM_CM_20190216T072052_20190216T072256_025951_02E3FF'])
safes_plot = np.array(['S1A_EW_OWIM_CM_20190207T020834_20190207T021051_025817_02DF33',\
                       'S1A_EW_OWIM_CM_20190216T072052_20190216T072256_025951_02E3FF',\
                       'S1A_EW_OWIM_CM_20160901T202925_20160901T203108_012864_0144F0',\
                       'S1A_EW_OWIM_CM_20160905T103205_20160905T103509_012916_0146B3',\
                       'S1A_IW_OWIH_CM_20190920T130548_20190920T130734_029105_034DBE',\
                       'S1A_EW_OWIM_CM_20180907T213205_20180907T213409_023598_029225',\
                       'S1A_EW_OWIM_CM_20180928T093504_20180928T093708_023897_029BC7',\
                       'S1A_EW_OWIM_CM_20181009T142906_20181009T143110_024060_02A122',\
                       'S1A_EW_OWIM_CM_20190706T030714_20190706T030900_027991_03292B',\
                       'S1B_EW_OWIM_CM_20190803T032245_20190803T032443_017416_020C12',\
                       'S1A_EW_OWIM_CM_20190329T140231_20190329T140436_026553_02F9EC'])
#safes_plot = np.array([st.split('/')[-2] for st in s1_l2m_list[np.where(['_CM_' in safe for safe in s1_l2m_list])[0]]])
safes_plot = np.array([st.split('/')[-2] for st in subprocess.check_output('ls '+path_proc+'*/*/*/*/*/*/*/*000003*.nc',shell=True).split('\n')[0:-1]])
#safes_plot = np.array(['S1A_EW_OWIM_CM_20190207T020834_20190207T021051_025817_02DF33',\
#                       'S1A_EW_OWIM_CM_20181009T142906_20181009T143110_024060_02A122',\
#                       'S1A_EW_OWIM_CM_20190706T030714_20190706T030900_027991_03292B',\
#                       'S1A_IW_OWIH_CM_20190920T130548_20190920T130734_029105_034DBE'])
#safes_plot = np.array(['S1A_EW_OWIM_CM_20190216T072052_20190216T072256_025951_02E3FF',\
#                       'S1A_EW_OWIM_CM_20190329T140231_20190329T140436_026553_02F9EC'])
#safes_plot = np.array(['RS2__OWI_CM_20170804T211741_20170804T211857_50325_0B25E'])
safes_plot = np.array(['S1A_EW_OWIM_CM_20160827T205158_20160827T205454_012791_014285'])
safes_plot = np.array(['S1A_EW_OWIM_CM_20180928T093504_20180928T093708_023897_029BC7'])
safes_plot = np.array(['S1A_EW_OWIM_CM_20201102T220236_20201102T220406_035075_0417BC'])
#
#safes_plot = np.array(['S1A_IW_OWIH_CM_20190809T100111_20190809T100316_028491_033873',
#                       'S1A_EW_OWIM_CM_20180928T093504_20180928T093708_023897_029BC7',
#                       'S1A_EW_OWIM_CM_20160827T205158_20160827T205454_012791_014285',
#                       'S1A_EW_OWIM_CM_20190216T072052_20190216T072256_025951_02E3FF',
#                       'S1A_EW_OWIM_CC_20200316T020118_20200316T020322_031694_03A788'])
imlist,infos_bt,cycnames,dos,ii_beg,ii_end = s1_l2m_list,infos_bt_s1,cycnames_s1,do_steps,'beg','end'
#imlist,infos_bt,cycnames,dos,ii_beg,ii_end = rs2_l2m_list,infos_bt_rs2,cycnames_s1,do_steps,'beg','end'

if ii_beg=='beg' :
    ii_beg = 0
if ii_end=='end' :
    ii_end = len(imlist)
outpath_gen_loc = outpath_gen+process_name+'/'
SAR_infos_dict = pd.DataFrame(data=[{}])
redos_0 = np.copy(redos)

redos = redos_0
inds_match = [np.where(np.array([st.split('/')[-2] for st in imlist])==ii)[0][0] for ii in safes_plot]
len_x = np.zeros(len(inds_match))+2.
#len_x = [1.7,0.7]
#
#[pos_eye_fx,rmw_fx,rmw_bt_fx,vmax_fx,vmax_bt_fx] = [[[164.18983, -15.164221], [68.46464, -23.48821]],
# [[70.56571585358584], [90.56389538819175]],
# [[42.596], [53.708]],
# [[45.305714], [51.579998]],
# [[36.008232], [32.92181]]]
# 
# [[[53.24882, -12.142135],
# [-127.63085, 16.477945],
# [-136.1875, 18.274157],
# [-108.7483, 22.629494]],
# [[39.183081394055215],
# [87.079027360897],
# [92.77590551982357],
# [19.670053271545616]],
# [[38.627575], [92.6], [74.82423], [18.52]],
# [[39.22286], [43.880005], [28.205715], [29.914288]],
# [[34.024063], [32.15792], [23.148148], [34.37643]]]
#
#[pos_eye_fx,rmw_fx,rmw_bt_fx,vmax_fx,vmax_bt_fx] = [[[130.42671, 29.49225]],
# [[66.68620810620362]],
# [[47.97006]],
# [[41.42857]],
# [[37.55144]]]

##for i in range(0,len(imlist)):
pos_eye_fx = np.zeros(len(inds_match))
rmw_fx = np.zeros(len(inds_match))
vmax_fx = np.zeros(len(inds_match))
rmw_bt_fx = np.zeros(len(inds_match))
vmax_bt_fx = np.zeros(len(inds_match))
for ind in range(0,len(inds_match)):
    i = inds_match[ind]
    print str(i+1)+'/'+str(len(imlist))
    ncfl = '/'.join(imlist[i].split('/')[0:-1])
    if not os.path.isdir(outpath_gen_loc+'data/'+ncfl.split('/')[-1]):
        os.system('mkdir '+outpath_gen_loc+'data/'+ncfl.split('/')[-1])
    if not os.path.isdir(outpath_gen_loc+'plots/'+ncfl.split('/')[-1]):
        os.system('mkdir '+outpath_gen_loc+'plots/'+ncfl.split('/')[-1])
    orig_file_ref(outpath_gen_loc+'data/'+ncfl.split('/')[-1]+'/',imlist[i])
    ncfile = subprocess.check_output('find '+ncfl+'/*owi*.nc',shell=True).split('\n')[0:-1][0]
    date_beg = datetime.datetime.strptime(ncfile.split('/')[-1].split('-')[4],'%Y%m%dT%H%M%S')
    date_end = datetime.datetime.strptime(ncfile.split('/')[-1].split('-')[5],'%Y%m%dT%H%M%S')
    cycname = cycnames[i]
    SAR_info_dict = {'ID':ncfl.split('/')[-1],'EYE_POS':np.nan,'MAXWIND':np.nan,'RIMW':np.nan,'RMW':np.nan,'MASK_H':np.nan, 'HETERO_RATIO':np.nan,'FFTS':np.nan,'INTEGRALS':np.nan,\
                 'R34':np.nan,'RMAXWND':np.nan,'WNDS':np.nan,'EYE_SLP_1':np.nan,'EYE_SLP_SMTH_1':np.nan,
                 'EYE_SLP_2':np.nan,'EYE_SLP_SMTH_2':np.nan,'RADIUS':np.nan,\
                 'AZIM':np.nan,'LON_POL':np.nan,'LAT_POL':np.nan,'LOCS':np.nan,'LOCS_SMTH':np.nan,'EL_SHP':np.nan,\
                 'EL_MAXWND':np.nan,'EL_WR':np.nan,'FRAC_PTS_WR':np.nan,'ERR_WR_STD':np.nan,'LON_POL_BESS':np.nan,\
                 'LAT_POL_BESS':np.nan,'POWERS_WN_RADIAL_DISTRIB':np.nan,'ANGLES_WN_RADIAL_DISTRIB':np.nan,\
                 'WINDSPD_POL_CMPNTS':np.nan,'DIFF_WINDMAX_SIDES':np.nan,'ERROR_MESSAGE':np.nan}
    if ((cycname != 'no_name') & (np.abs(date_end-date_beg)<=datetime.timedelta(minutes=10)) & \
    (infos_bt[i]['SPD']*1.944>=20.)):
        lon_eye_bt,lat_eye_bt,spd_bt,rmw_bt,r34_bt,trspd_bt,dir_trck_bt,time_bt,lons_bt,lats_bt,winds_bt = \
        infos_bt[i]['X_EYE'],infos_bt[i]['Y_EYE'],infos_bt[i]['SPD'],infos_bt[i]['RMW'],infos_bt[i]['R34'],infos_bt[i]['TRSPD'],\
        infos_bt[i]['STORM_DIR'],infos_bt[i]['TIME_VECT'],infos_bt[i]['XEYE_VECT'],infos_bt[i]['YEYE_VECT'],infos_bt[i]['INTENS_VECT']
        r34_bt = np.mean(r34_bt)
        if rmw_bt_fx[ind]!=0.:
            rmw_bt = rmw_bt_fx[ind][0]
        ftype='new'
        lon,lat,windspd_noflt,winddir,nrcs,nd,FB = open_SAR_image(ncfile,ftype=ftype)
        lon_l2m,lat_l2m,windspd_l2m,winddir_l2m,nrcs_l2m,nd_l2m,FB_l2m = open_SAR_image(imlist[i],ftype=ftype)
        windspd = windspd_noflt
        if len(np.where(windspd.mask==False)[0])==0:
            windspd[0,0]=0
    
        print 'Max. Wind : '+str(np.ma.max(windspd)*1.944)
        
        if rmw_bt < 0:
            rmw_bt = 50
        radmax = 3*rmw_bt
    
        i_far_bt,j_far_bt = np.where(haversine(lon,lat,lon_eye_bt,lat_eye_bt)>radmax)
        i_close_bt,j_close_bt = np.where(haversine(lon,lat,lon_eye_bt,lat_eye_bt)<=radmax)
    
        q_pts_masked_near_eye = float(len(np.where(windspd.mask[i_close_bt,j_close_bt]==True)[0]))/float(np.size(windspd[i_close_bt,j_close_bt])+1)
        windspd_near_bt = windspd.copy()
        windspd_near_bt.mask[i_far_bt,j_far_bt] = True
    
        q_onland = float(len(np.where(windspd.mask)[0]))/np.size(windspd)
    
        if ((len(np.where(np.isinf(lon)==True)[0])==0) & (np.ma.max(windspd)*1.944>20.) & (len(np.where(windspd_near_bt.mask!=True)[0])!=0)\
            & (q_pts_masked_near_eye<=0.5)) & (q_onland<0.4):
            dist_bt_img = check_pnt_in_field(lon,lat,windspd,lon_eye_bt,lat_eye_bt)
            if (dist_bt_img<=15):
    #                    try:
                print 'Computing mask of heterogeneity and removing outliers...'
                if dos >= 1:
                    lon,lat,windspd,variables,outpath,safe=lon,lat,windspd,[nd,nrcs],outpath_gen_loc,ncfl.split('/')[-1]
                    wspdcop = windspd.copy()
                    grad = np.sqrt((np.gradient(wspdcop)[0]**2+np.gradient(wspdcop)[1]**2))
                    wspdcop.mask = grad.mask
                    diffs = np.ma.zeros(np.shape(wspdcop))
                    diffs.mask = wspdcop.mask.copy()
                    for (ii,jj,window) in sliding_outlier_detection(wspdcop,1,ni=1,nj=1):
                        center = window[1,1]
                        window_nocenter = window.copy()
                        window_nocenter.mask[np.array([1,0,0,2,2]),np.array([1,0,2,0,2])]=True
                        if ((window.tolist() != 0) & (np.ma.mean(window.mask)<1.)):
                            diffs[ii,jj]=np.ma.abs(center-np.ma.mean(window_nocenter))
                    diffs_msk = mask_outliers(diffs,m=50)
                    wspdcop.mask = diffs_msk.mask
            #        diff_line = np.ma.diff(wspdcop,axis=0)
            #        diff_line=np.vstack((diff_line,diff_line[-1]))
            #        diff_line.mask = wspdcop.mask
                    diff_col = np.ma.diff(wspdcop,axis=1)
                    diff_col = np.column_stack((diff_col,diff_col[:,-1]))
                    diff_col.mask = wspdcop.mask
            #        lines_out = tonan_outliers(np.ma.mean(diff_line,axis=1),m=10)
                    columns_out = tonan_outliers(np.ma.mean(diff_col,axis=0),m=10)
                    msk_test_2 = wspdcop.mask.copy()*0
            #        msk_test_2[np.where(np.isnan(lines_out))] = True
                    msk_test_2[:,np.where(np.isnan(columns_out))] = True
            #        wspdcop.mask[np.where(np.isnan(lines_out))] = True
                    wspdcop.mask[:,np.where(np.isnan(columns_out))] = True
                    vars_out = [wspdcop]
                    for var in variables:
                        varcop = var.copy()
                        varcop.mask = wspdcop.mask
                        vars_out.append(varcop)
                    [windspd,nd,nrcs],mask_flt = mask_outlier_points(lon,lat,windspd,[nd,nrcs],outpath_gen_loc,\
                                                                    ncfl.split('/')[-1],redo=redos[0])
                    windspd_l2m.mask = mask_flt
                print 'Localizing Cyclone eye...'
                if dos >= 2:
                    
                    lon,lat,windspd,variables,FB,lon_eye,lat_eye,rad,outpath,safe = lon,lat,windspd,[nd],FB,lon_eye_bt,lat_eye_bt,\
                            max(4*rmw_bt,r34_bt),outpath_gen_loc,ncfl.split('/')[-1]
                    
                    i_near_eye,j_near_eye = np.where(haversine(lon,lat,lon_eye,lat_eye)<=rad)
                    wspdcop = windspd.copy()
                    msk = wspdcop.mask
                    msk_hetero = 1-FB
                    #msk_hetero[i_near_eye,j_near_eye]=0
                    msk[msk_hetero==1]=1
                    wspdcop.mask=msk
                    vars_out = [wspdcop]
                    for var in variables:
                        varcop = var.copy()
                        varcop.mask = wspdcop.mask
                        vars_out.append(varcop)
                
                    msk_rad = msk_hetero.copy()*0
                    msk_rad[i_near_eye,j_near_eye]=1
                    
                    [windspd_hetero_msk,nd_hetero_msk],mask_h = mask_hetero(lon,lat,windspd,[nd],FB,lon_eye_bt,lat_eye_bt,\
                    max(4*rmw_bt,r34_bt),outpath_gen_loc,ncfl.split('/')[-1],plot=False)
                    
                    lon,lat,lon_eye_fg,lat_eye_fg,spd,nd,rad,outpath,safe= lon,lat,lon_eye_bt,lat_eye_bt,windspd_hetero_msk,nd_hetero_msk,\
                            max(2*rmw_bt,r34_bt/2),outpath_gen_loc,ncfl.split('/')[-1]
                    
                    dist_search_1 = rad
                    var = spd
                    i_close,j_close = np.where((haversine(lon,lat,lon_eye_fg,lat_eye_fg)<=dist_search_1))
                    var_no_outl = var.copy()
                    var_no_outl[var_no_outl.mask==True] = np.nan
                    var_no_outl[np.where(var>=np.nanquantile(var_no_outl[i_close,j_close],1.-200./np.size(var_no_outl)))] = np.nan
                    i_hwind,j_hwind = np.ma.where((var_no_outl >= np.nanquantile(var_no_outl[haversine(lon,lat,lon_eye_fg,lat_eye_fg)<=dist_search_1],0.9)) & \
                                                  (haversine(lon,lat,lon_eye_fg,lat_eye_fg)<=dist_search_1))
                    i_eye_h = int(np.floor(np.ma.mean(i_hwind)))
                    j_eye_h = int(np.floor(np.ma.mean(j_hwind)))
                    lon_eye_hwnd = lon[i_eye_h,j_eye_h]
                    lat_eye_hwnd = lat[i_eye_h,j_eye_h]
                    dist_search_2 = max(rad/2,1.5*haversine(lon_eye_hwnd,lat_eye_hwnd,lon_eye_fg,lat_eye_fg))
                    lon_eye,lat_eye,i_lwind,j_lwind,n_iter,lons_eye,lats_eye = proc_research_eye(lon,lat,spd,lon_eye_hwnd,lat_eye_hwnd,dist_search_2)
                    i_iter = 0
                    locs_eye_proc = [[lon_eye,lat_eye,lons_eye,lats_eye,dist_search_2]]
                    error_flag='Center OK'
                    while(min(haversine(lon_eye,lat_eye,lon_eye_hwnd,lat_eye_hwnd),haversine(lon_eye,lat_eye,lon_eye_fg,lat_eye_fg))>rad/2):
                        i_iter+=1
                        if i_iter > 10:
                            lon_eye,lat_eye = lon_eye_fg,lat_eye_fg
                            error_flag='Too much iterations, pos=default' 
                            break
                        dist_search_2 = dist_search_2*0.8
                        lon_eye,lat_eye,i_lwind,j_lwind,n_iter,lons_eye_sch,lats_eye_sch = proc_research_eye(lon,lat,spd,lon_eye_hwnd,lat_eye_hwnd,dist_search_2)
                        locs_eye_proc.append([lon_eye,lat_eye,lons_eye_sch,lats_eye_sch,dist_search_2])
                    if (haversine(lon_eye,lat_eye,lon_eye_hwnd,lat_eye_hwnd)>10*haversine(lon_eye_hwnd,lat_eye_hwnd,lon_eye_fg,lat_eye_fg)):
                        error_flag='center too far from high wind area'
                    msk_hwind = spd*0
                    msk_lwind = spd*0
                    msk_hwind[np.ma.where(haversine(lon,lat,lon_eye_fg,lat_eye_fg)<=dist_search_1)]=1
                    msk_lwind[np.ma.where(haversine(lon,lat,lon_eye_hwnd,lat_eye_hwnd)<=dist_search_2)]=1

                    
                    lon_eye_old,lat_eye_old,error_flag_tracking = track_eye_sar(lon,lat,lon_eye_bt,lat_eye_bt,windspd_hetero_msk,\
                    max(2*rmw_bt,r34_bt/2),outpath_gen_loc,ncfl.split('/')[-1],redo=redos[1])
                    
                    [windspd,nd,nrcs],mask_h = mask_hetero(lon,lat,windspd,[nd,nrcs],FB,lon_eye_old,lat_eye_old,\
                    max(2*rmw_bt,r34_bt/2),outpath_gen_loc,ncfl.split('/')[-1],plot=False)
                    
                    windspd_l2m = interp.griddata((np.indices(np.shape(windspd_l2m))[0][~windspd_l2m.mask].ravel(),\
                                                   np.indices(np.shape(windspd_l2m))[1][~windspd_l2m.mask].ravel()),\
                                                   windspd_l2m[~windspd_l2m.mask].ravel(),(np.indices(np.shape(windspd_l2m))[0],\
                                                   np.indices(np.shape(windspd_l2m))[1]),'nearest')
                print 'Re-centering eye...'
                if dos >= 3:
                    
                    lon,lat,lon_eye,lat_eye,windspd,outpath,safe = lon,lat,lon_eye_old,lat_eye_old,windspd,outpath_gen_loc,ncfl.split('/')[-1]
                    land=windspd.mask
                    
                    windspd_flt = rmv_npts(windspd,300,'high')
                    
                    # create an arbitrary polar grid and project the wind field on it #
                    
                    r_vect = np.linspace(0,3,301,endpoint=True)
                    theta_vect = np.linspace(0,360,361,endpoint=True)
                    lon_pol = []
                    lat_pol = []
                    for r in r_vect:
                        thetar = theta_vect*np.pi/180.
                        lon_pol.append(lon_eye+r*np.cos(thetar))
                        lat_pol.append(lat_eye+r*np.sin(thetar))
                    lon_pol = np.array(lon_pol)
                    lat_pol = np.array(lat_pol)
                    windspd_pol = interp.griddata((lon.ravel(),lat.ravel()),windspd_flt.ravel(),(lon_pol,lat_pol),'nearest')

                    # mask points outside the SAR field from the polar grid #
                    
                    windspd_pol = rmv_outside_field(lon,lat,lon_pol,lat_pol,windspd_pol)
                    windspd_pol.mask[np.isnan(windspd_pol)]=True
                    
                    lon_pol_old,lat_pol_old,windspd_pol_old = lon_pol.copy(),lat_pol.copy(),windspd_pol.copy()
                    # compute the eye shape azimuthal distribution #
                    """ method with several contour values """
                    
                    # first, we find wind values that will be used as references for finding the eye shape contour. These values are found #
                    # by retrieving the wind value at the radius of maximum radial gradient in the eyewall, and taking ten values of wind  #
                    # lower than this value #
                    
                    # take azimuths of highest wind (0.995<wind<0.999 quantiles) #
                    thetas_hwinds = np.array(list(set(np.ma.where((windspd_pol>=maquantile(windspd_pol,0.995)) & (windspd_pol<=maquantile(windspd_pol,0.999)))[1].tolist())))
                    az_maxwind = int(np.median(thetas_hwinds))
                    contour_values = []
                    inds_maxgrd = []
                    for theta_vmax in thetas_hwinds:
                        
                        # for each of these high wind azimuths, retrieve the radial profile, smooth it #
                        windspd_az_vmax = get_avg_azim_wind(windspd_pol.copy(),theta_vmax,3)
                        windspd_az_vmax_smth = smth_sig_expvar_pct(windspd_az_vmax,expvar_frac=0.6)
                        # retrieve the smoothed "sliding" gradient of the profile #
                        windspd_azim_grd = gradient_xlen(windspd_az_vmax_smth,5)
                        
                        # retrieve radius of maximum wind on this profile #
                        rmaxwnd_vmax = r_vect[np.where(windspd_az_vmax==np.max(windspd_az_vmax))[0][0]]
                        
                        # find the position of maximum gradient between 0.1*rmw_az & rmw_az, to avoid large gradient artifacts in the eye and far from the eye (rain signatures for instance). #
                        i_maxgrd = np.where(windspd_azim_grd == np.max(windspd_azim_grd[(r_vect <= rmaxwnd_vmax) & (r_vect >= rmaxwnd_vmax/10.)]))[0][0]
                        inds_maxgrd.append(i_maxgrd)
                        
                        # take reference wind value as wind value corresponding to this max. gradient position #
                        wind_value_contour = windspd_az_vmax_smth[i_maxgrd]
                        contour_values.append(wind_value_contour)
                    
                    inds_maxgrd_old = np.copy(inds_maxgrd)
                    thetas_hwinds_old = np.copy(thetas_hwinds)
                    # define 10 reference wind values based on : the mean of all max. gradient matching wind values from previous loop (max. threshold) and the 0.1 quantile of a smoothed high wind profile #
                    wind_values_contours = np.linspace(np.quantile(smth_sig_expvar_pct(windspd_pol[:,az_maxwind],expvar_frac=0.3,per_bool=False) \
                    [0:np.array(inds_maxgrd)[0]],0.1),np.mean(contour_values),10)
                    
                    # for each of these values, we stock : the corresponding closed contour; the number of non-masked points in the retrieved contour; 
                    # the standard deviation and STD of the gradient of the extracted closed contour #
                    r_vect_refine = np.linspace(0,3,30000)
                    nb_pnts = []
                    list_rads_shp = []
                    stds = []
                    stds_grad = []
                    for windval in wind_values_contours:
                        # extract the closed contour with mask where the contour could not be closed with sufficient continuity in the signal #
                        rads_shp = extract_wind_contour(windval,windspd_pol,r_vect,theta_vect,r_vect_refine,az_maxwind)
                        nb_pnts.append(float(len(np.where(rads_shp.mask==False)[0]))/len(rads_shp))
                        stds.append(np.std(sig_proc(rads_shp,expvar_frac=0.99,t_vect=theta_vect,norm='mean_div',per_bool=True,rm_outl_bool=False,m=20,sliding_bool=True,window_size=20)[0]))
                        stds_grad.append(np.std(np.gradient(sig_proc(rads_shp,expvar_frac=0.99,t_vect=theta_vect,norm='mean_div',per_bool=True,rm_outl_bool=False,m=20,sliding_bool=True,window_size=20)[0])))
                        list_rads_shp.append(rads_shp)
            
                    # defined an empirical score for each contour as the sum of : 
                    # - its index i.e. its distance from the center (we favour countours further from the center that estimate larger eye shape)
                    # - its score in terms of STD (we favour low STDs to avoid distorted signals)
                    # - its score in terms of STD of the gradient (we favour low gradient STD to avoid signals with high variability that often traduce local artifacts)
                    lons_cnt_shp_old = [[lon_eye+list_rads_shp[j][ii]*np.cos(theta_vect[ii]*np.pi/180) for ii in range(0,len(theta_vect))] for j in range(0,len(list_rads_shp))]
                    lats_cnt_shp_old = [[lat_eye+list_rads_shp[j][ii]*np.sin(theta_vect[ii]*np.pi/180) for ii in range(0,len(theta_vect))] for j in range(0,len(list_rads_shp))]
                   
                    rks = np.zeros(len(wind_values_contours))
                    rks_std = np.zeros(len(wind_values_contours))
                    rks_std_grad = np.zeros(len(wind_values_contours))
                    for i in range(0,len(wind_values_contours)):
                        rks_std[i] = np.where(np.argsort(stds)==i)[0]
                        rks_std_grad[i] = np.where(np.argsort(stds_grad)==i)[0]
                    rks = len(wind_values_contours)-np.arange(0,len(wind_values_contours))+rks_std+rks_std_grad
                    
                    # the final contour is the one with the best rank, taken from the signal being more than 70% complete (50% if none is found)
                    for frac in [0.7,0.5]:
                        if any(np.array(nb_pnts)>frac):
                            list_rads_shp_frac = np.ma.array(list_rads_shp)[np.array(nb_pnts)>frac]
                            #stds_frac = np.array(stds)[np.array(nb_pnts)>frac]
                            rads_shp = list_rads_shp_frac[np.max(np.where(rks[np.array(nb_pnts)>frac]==rks[np.array(nb_pnts)>frac].min())[0])]
                            break
                    rads_shp[rads_shp.mask==True]=np.nan
                    
                    # smooth the eye shape with a Butterworth filter
                    rads_shp_flt = smth_sig_expvar_pct(rads_shp,expvar_frac=0.4,per_bool=True)
                    
                    # compute longitudes and latitudes of the eye shape distribution #
                    lons_shp_old = [lon_eye+rads_shp[i]*np.cos(theta_vect[i]*np.pi/180) for i in range(0,len(theta_vect))]
                    lats_shp_old = [lat_eye+rads_shp[i]*np.sin(theta_vect[i]*np.pi/180) for i in range(0,len(theta_vect))]
                    
                    lons_shp = [lon_eye+rads_shp_flt[i]*np.cos(theta_vect[i]*np.pi/180) for i in range(0,len(theta_vect))]
                    lats_shp = [lat_eye+rads_shp_flt[i]*np.sin(theta_vect[i]*np.pi/180) for i in range(0,len(theta_vect))]
                    
                    lons_shp_smth_old,lats_shp_smth_old = lons_shp,lats_shp
                    #redefine the center as the centroid of the eye shape polygon #
                    poly_shp = shp.Polygon(np.column_stack([lons_shp,lats_shp]))
                    lon_eye_new = poly_shp.centroid.x
                    lat_eye_new = poly_shp.centroid.y
                    
                    #if centered position is outside the eye shape (i.e. distorted eye shape), define the re-centered eye as the pole of inaccessibility
                    if not poly_shp.contains(poly_shp.centroid):
                        lon_eye_new = polylabel(poly_shp).x
                        lat_eye_new = polylabel(poly_shp).y
                    
                    [xx_new,yy_new]=np.array(np.where(np.sqrt((lon-lon_eye_new)**2+(lat-lat_eye_new)**2)==np.min(np.sqrt((lon-lon_eye_new)**2+(lat-lat_eye_new)**2))))[:,0]
                    if np.sum(land[xx_new-1:xx_new+2,yy_new-1:yy_new+2])>8:
                        [lon_eye_new,lat_eye_new]=[lon_eye,lat_eye]
                    
                    
                    
                    lon_eye,lat_eye,rmw_raw = center_eye(lon,lat,lon_eye_old,lat_eye_old,windspd,outpath_gen_loc,\
                                                 ncfl.split('/')[-1],redo=redos[2],plot=True)
                    if pos_eye_fx[ind]!=[]:
                        [lon_eye,lat_eye] = pos_eye_fx[ind]
                    #lon_eye_l2m,lat_eye_l2m = center_eye(lon_l2m,lat_l2m,lon_eye_l2m,lat_eye_l2m,windspd_l2m,max(rmw_bt,r34_bt/3),\
                    #outpath_gen_loc,ncfl_l2m.split('/')[-1],redo=redos[5])                
                #lon_eye_shape,lat_eye_shape = eye_shaping(lon,lat,windspd_near_bt)
                dist_eye_border = comp_dist_pnt_border(lon,lat,windspd,lon_eye,lat_eye)
                len1 = np.shape(lon)[0]
                len2 = np.shape(lon)[1]
                p=2               
                step_grid_center = dist_deg(lon[len1/p,len2/p],\
                                   lat[len1/p,len2/p],lon[len1/p+1,len2/p+1],lat[len1/p+1,len2/p+1])/np.sqrt(2)
                while windspd.mask[len1/p,len2/p] :
                    p *= 2
                    step_grid_center = dist_deg(lon[len1/p,len2/p],\
                                       lat[len1/p,len2/p],lon[len1/p+1,len2/p+1],lat[len1/p+1,len2/p+1])/np.sqrt(2)
    
                max_0 = windspd[haversine(lon,lat,lon_eye,lat_eye)<=2*rmw_bt]
                #max_1 = np.max(windspd[haversine(lon,lat,lon_eye,lat_eye)<=3*rmw_bt],axis=1)
                max_0[np.isnan(tonan_outliers(max_0-smth_butter(tonan_outliers(max_0,m=20),3,0.05),m=10))] = np.nan
    #                    max_1[np.isnan(tonan_outliers(max_1-smth_butter(tonan_outliers(max_1,m=5),3,0.05),m=10))] = np.nan
                maxwind_estim = np.nanmax(max_0)
                windspd.mask[windspd>maxwind_estim] = True
                i_eye,j_eye = np.where(np.sqrt((lon-lon_eye)**2+(lat-lat_eye)**2)==np.min((np.sqrt((lon-lon_eye)**2+(lat-lat_eye)**2))))
                nb_lines_masked_around_eye = np.array([float(len(np.where(np.mean(windspd.mask,axis=1)[i_eye[0]-30:i_eye[0]]>0.95)[0]))/30,
                                              float(len(np.where(np.mean(windspd.mask,axis=1)[i_eye[0]:i_eye[0]+30]>0.95)[0]))/30])
                if ((np.max(windspd)*1.944 >= 17.) & (dist_eye_border >= 5*step_grid_center) & (len(np.where(nb_lines_masked_around_eye>0.5)[0])==0)):
                    if dos >= 4:
                        hetero_ratio = 1-np.mean(FB)
                        eye_pos = np.array([lon_eye,lat_eye])
    
                        if rmw_bt > 0:
                            rmw_raw = rmw_bt
                        else:
                            rmw_raw = haversine(lon_eye,lat_eye,lon[np.where(windspd==np.max(windspd))],lat[np.where(windspd==np.max(windspd))])[0]
                        
                        radius = np.arange(0,10*dist_km2deg(lon_eye,lat_eye,rmw_raw),step_grid_center)
    
                        azim = np.linspace(0,360,360+1,endpoint=True)
                        print 'Converting to polar coordinates...'
                        try:
                            lon_pol,lat_pol,[windspd_pol,FB_pol] = cart2pol_sar(radius,azim,lon_eye,lat_eye,lon,lat,dir_trck_bt, \
                                            [windspd,FB],outpath_gen_loc,ncfl.split('/')[-1],'nearest',redo=redos[3],plot=True)
                            rimw = RiMW_SAR(lon_eye,lat_eye,radius,azim,windspd_pol)
                        except:
                            lon_pol,lat_pol,[windspd_pol,FB_pol] = cart2pol_sar(radius,azim,lon_eye,lat_eye,lon,lat,dir_trck_bt, \
                                            [windspd,FB],outpath_gen_loc,ncfl.split('/')[-1],'nearest',redo=1,plot=True)
                            rimw = RiMW_SAR(lon_eye,lat_eye,radius,azim,windspd_pol)
                            redos = [0,0,0,0,1,1,1,1,1]
    #                            lon_pol_l2m,lat_pol_l2m,[windspd_pol_l2m] = cart2pol_sar(radius,azim,lon_eye,lat_eye,lon_l2m,lat_l2m, \
    #                                            [windspd_l2m],outpath_gen_loc,ncfl.split('/')[-1],'nearest',redo=redos[3],plot=False)
                        print 'Computing RMW ...'
                        
                    if dos >=5:
                        print 'Searching for secondary eyewall...'
    
                        #bool_secondary_eyewall = secondary_eyewalls(radius,azim,lon_pol,lat_pol,windspd_pol,lon_eye,lat_eye,outpath_gen_loc,ncfl,ncfl.split('/')[-1],redo=1)
                        #print bool_secondary_eyewall
    
    
                    if dos >= 6:
                        print 'Extracting azimuthal shape and properties...'
                        #r34,rmaxwnd_deg,rmaxwnd_m,wnds,qdt_r34_deg,qdt_r34_m,qdt_maxwind = R34_maxwnd_SAR(radius,azim,lon_eye,\
                        #lat_eye,lon_pol,lat_pol,windspd_pol,theta,rimw)
                            
                        radius,azim,lon_eye,lat_eye,dir_trck,lon_pol,lat_pol,windspd_pol,theta,outpath,safe=radius,azim,lon_eye,lat_eye,dir_trck_bt,lon_pol, \
                                    lat_pol,windspd_pol,dir_trck_bt,outpath_gen_loc,ncfl.split('/')[-1]
                            
                        r_vect,theta_vect = radius,azim
                        thetas_hwinds = np.array(list(set(np.ma.where((windspd_pol>=maquantile(windspd_pol,0.995)) & (windspd_pol<=maquantile(windspd_pol,0.999)))[1].tolist())))
                        az_maxwind = int(np.median(thetas_hwinds))
                        contour_values = []
                        inds_maxgrd = []
                        fig,ax = plt.subplots(figsize=(5,5))
                        [plt.plot(radius,smth_butter(windspd_pol[:,j],3,0.05),c='grey',alpha=0.5,lw=0.2,zorder=0) for j in range(0,len(windspd_pol[0]))]
                        for theta_vmax in thetas_hwinds :
                            windspd_az_vmax = get_avg_azim_wind(windspd_pol.copy(),theta_vmax,3)
                            windspd_az_vmax_smth = smth_butter(windspd_az_vmax,3,0.05)
                            windspd_azim_grd = gradient_xlen(windspd_az_vmax_smth,5)
                            rmaxwnd_vmax = r_vect[np.where(windspd_az_vmax==np.max(windspd_az_vmax))[0][0]]
                            i_maxgrd = np.where(windspd_azim_grd == np.max(windspd_azim_grd[(r_vect <= rmaxwnd_vmax) & (r_vect >= rmaxwnd_vmax/10.)]))[0][0]
                            inds_maxgrd.append(i_maxgrd)
                            wind_value_contour = windspd_az_vmax_smth[i_maxgrd]
                            contour_values.append(wind_value_contour)
                            if theta_vmax==thetas_hwinds[0]:
                                ax.plot(radius,windspd_az_vmax_smth,c='lime',alpha=0.5,lw=0.5,zorder=0,label='smoothed profiles in maximum wind area')
                                ax.plot(radius[i_maxgrd],windspd_az_vmax_smth[i_maxgrd],'P',mec='k',mfc='w',ms=8,zorder=3,label='location of maximal gradient')
                            else:
                                ax.plot(radius,windspd_az_vmax_smth,c='lime',alpha=0.5,lw=0.5,zorder=0)
                                ax.plot(radius[i_maxgrd],windspd_az_vmax_smth[i_maxgrd],'P',mec='k',mfc='w',ms=8,zorder=3)                            
                        wind_values_contours = np.linspace(np.quantile(smth_butter(windspd_pol[:,az_maxwind],3,0.02,per_bool=False) \
                        [0:np.array(inds_maxgrd)[0]],0.1),np.mean(contour_values),10)
                        ax.hlines(wind_values_contours,0,rmaxwnd_vmax,colors='k',linewidths=0.5,linestyles='--',label='wind values used for shape retrieval')
                        ax.hlines(wind_values_contours[-1],0,rmaxwnd_vmax,colors='crimson',linewidths=1.,label='selected value')
                        plt.legend()
                        plt.xlim((0,rmaxwnd_vmax))
                        plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/profiles_eye_shape.png',dpi=200)
                        r_vect_refine = np.linspace(0,3,30000)
                        nb_pnts = []
                        list_rads_shp = []
                        variances = []
                        for windval in wind_values_contours:
                            rads_shp = extract_wind_contour(windval,windspd_pol,r_vect,theta_vect,r_vect_refine,az_maxwind)
                            nb_pnts.append(float(len(np.where(rads_shp.mask==False)[0]))/len(rads_shp))
                            variances.append(np.var(sig_proc(rads_shp,expvar_frac=0.99,t_vect=theta_vect,norm='mean_div',per_bool=True,rm_outl_bool=False,m=20,sliding_bool=True,window_size=20)[0]))
                            list_rads_shp.append(rads_shp)
                    
                    #    if len(np.where(np.array(nb_pnts)>0.5)[0])<1:
                    #        wind_values_contours = np.linspace(np.quantile(smth_butter(windspd_pol[:,az_maxwind],3,0.02,per_bool=False) \
                    #                            [0:np.array(inds_maxgrd)[0]],0.25),np.quantile(smth_butter(windspd_pol[:,az_maxwind],3,0.02,per_bool=False) \
                    #                            [0:np.array(inds_maxgrd)[0]],0.5),5)
                    #        for windval in wind_values_contours:
                    #            rads_shp = extract_wind_contour(windval,windspd_pol,r_vect,theta_vect,r_vect_refine,az_maxwind)
                    #            nb_pnts.append(float(len(np.where(rads_shp.mask==False)[0]))/len(rads_shp))
                    #            list_rads_shp.append(rads_shp)
                        for frac in [0.7,0.5]:
                            if any(np.array(nb_pnts)>frac):
                                list_rads_shp_frac = [list_rads_shp[ii] for ii in np.where(np.array(nb_pnts)>frac)[0]]
                                variances_frac = np.array(variances)[np.array(nb_pnts)>frac]
                                #rads_shp = list_rads_shp_frac[np.array(variances_frac).argmin()]
                                rads_shp = list_rads_shp[np.where(np.array(nb_pnts)>frac)[0][-1]]
                                break
                        
                        rshp=rads_shp
                        
                        lons_shp = [lon_eye+rshp[ii]*np.cos(dir_trck+azim[ii]*np.pi/180) for ii in range(0,len(azim))]
                        lats_shp = [lat_eye+rshp[ii]*np.sin(dir_trck+azim[ii]*np.pi/180) for ii in range(0,len(azim))]
                        
                        locs_shp = np.array([lons_shp,lats_shp])
                        rshp_interp = interp.griddata(azim[np.where(np.isnan(rshp)==False)],rshp[np.where(np.isnan(rshp)==False)],azim,'linear')
                        
                        rmaxwnd,rmaxwnd_m,maxwnd = comp_rmw_mw(radius,azim,lon_pol,lat_pol,windspd_pol,lon_eye,lat_eye,rshp_interp,m=10)
                        
                        r34 = []
                        yslp_1 = []
                        yslp_2 = []
                        radius_refine = np.linspace(np.min(radius),np.max(radius),30000)
                        area_comp_dvdr = []
                        for j in range(0,len(azim)):
                            windspd_azim = get_avg_azim_wind(windspd_pol,j,3)
                            if len(np.where(windspd_azim.mask==False)[0])>2:
                                wind_value = 34*0.574
                                try:
                                    windspd_azim_nomsk = interp.griddata(radius[~windspd_azim.mask],windspd_azim[~windspd_azim.mask],radius,'cubic')
                                except:
                                    windspd_azim_nomsk = interp.griddata(radius[~windspd_azim.mask],windspd_azim[~windspd_azim.mask],radius,'linear')
                                windspd_azim_nomsk = interp.griddata(radius[~np.isnan(windspd_azim_nomsk)],windspd_azim[~np.isnan(windspd_azim_nomsk)],radius,'nearest')
                                windspd_azim_interp = np.ma.array(interp.griddata(radius,windspd_azim_nomsk,radius_refine,'cubic'))
                                windspd_azim_interp.mask = radius_refine*0
                                windspd_azim_interp = mask_interp_azim_vect(radius,windspd_azim,radius_refine,windspd_azim_interp)
                                q_pts_masked_j = float(len(np.where(windspd_azim_interp[windspd_azim_interp.argmax()::].mask==True)[0]))/float(len(windspd_azim_interp[windspd_azim_interp.argmax()::]))
                                if (q_pts_masked_j < 0.9) & (not np.isnan(rshp_interp[j])):
                                    rmaxwnd_j = rmaxwnd[j]
                                    if not rmaxwnd.mask[j]:
                                        slp_eyewall_j_1,slp_eyewall_j_2,masked_windrad = get_dVdR(lon_eye,lat_eye,lon_pol,lat_pol,j,radius,windspd_azim,rmaxwnd_j)
                                    else:
                                        slp_eyewall_j_1,slp_eyewall_j_2,masked_windrad = np.nan,np.nan,radius*np.nan
                                    windspd_azim_interp.mask[np.where(radius_refine<rmaxwnd_j)]=True
                                    i_above_rmaxwnd = np.where(radius_refine > rmaxwnd_j)
                                    if np.size(np.ma.where(np.ma.abs(np.ma.array(windspd_azim_interp[i_above_rmaxwnd]-(wind_value)))<=1.))>1:
                                        if windspd_azim_interp[i_above_rmaxwnd].mask[np.where(radius_refine[i_above_rmaxwnd]==np.min(radius_refine[i_above_rmaxwnd][np.ma.where(np.ma.abs(np.ma.array( \
                                                               windspd_azim_interp[i_above_rmaxwnd]-(wind_value)))<=1.)]))[0]+1]==False:
                                            r34.append(np.min(radius_refine[i_above_rmaxwnd][np.ma.where(np.ma.abs(np.ma.array(windspd_azim_interp[i_above_rmaxwnd]-(wind_value)))<=1.)]))
                                        else:
                                            r34.append(np.nan)
                                    else:
                                        if len(np.where(windspd_azim_interp[i_above_rmaxwnd].mask==False)[0])==0:
                                            r34.append(np.nan)
                                        else:
                                            if ((np.ma.min(np.abs(np.ma.array(windspd_azim_interp[i_above_rmaxwnd]-(wind_value))))<=1.) & (np.abs(np.ma.array(windspd_azim_interp[i_above_rmaxwnd]- \
                                               (wind_value))).argmin()!=len(radius_refine[i_above_rmaxwnd])-1)):
                                                if windspd_azim_interp[i_above_rmaxwnd].mask[np.abs(np.ma.array(windspd_azim_interp[i_above_rmaxwnd]-(wind_value))).argmin()+1]==False:
                                                    r34.append(radius_refine[i_above_rmaxwnd][np.abs(np.ma.array(windspd_azim_interp[i_above_rmaxwnd]-(wind_value))).argmin()])
                                                else:
                                                    r34.append(np.nan)
                                            else:
                                                r34.append(np.nan)
                                    area_comp_dvdr.append(masked_windrad)
                                    yslp_1.append(slp_eyewall_j_1)
                                    yslp_2.append(slp_eyewall_j_2)
                                else:
                                    area_comp_dvdr.append(radius*np.nan)
                                    yslp_1.append(np.nan)
                                    yslp_2.append(np.nan)
                                    r34.append(np.nan)
                            else:
                                area_comp_dvdr.append(radius*np.nan)
                                yslp_1.append(np.nan)
                                yslp_2.append(np.nan)
                                r34.append(np.nan)
                
                        area_comp_dvdr = np.ma.transpose(np.ma.array(area_comp_dvdr,mask=np.array(area_comp_dvdr)*0))
                        area_comp_dvdr.mask[np.isnan(area_comp_dvdr)]=True
                        yslp_1 = np.array(yslp_1)
                        yslp_2 = np.array(yslp_2)
                        r34 = tonan_outliers(np.array(r34),m=10)
                
                        if len(np.where(np.isnan(r34)==0)[0])==0:
                            r34=np.ones_like(r34).data
                
                        butter0,butter1 = 3,0.05
                        expvar_frac_smth = 0.4
                        vars_flt = []
                        vars_ffts = []
                        lonlat_smth = []
                        for var in [rshp,rmaxwnd,r34,maxwnd,yslp_1,yslp_2]:
                            [var_norm_flt,var_flt] = sig_proc(var,expvar_frac=expvar_frac_smth,t_vect=azim,norm='std_div',per_bool=True,rm_outl_bool=True,m=20,sliding_bool=True,window_size=20)
                            lons_smth = np.array([lon_eye+var_flt[ii]*np.cos(dir_trck+azim[ii]*np.pi/180) for ii in range(0,len(azim))])
                            lats_smth = np.array([lat_eye+var_flt[ii]*np.sin(dir_trck+azim[ii]*np.pi/180) for ii in range(0,len(azim))])
                            
                            if (len(np.where(var!=rshp)[0])==0) | (len(np.where(var!=rmaxwnd)[0])==0):
                                lons = np.array([lon_eye+var[ii]*np.cos(dir_trck+azim[ii]*np.pi/180) for ii in range(0,len(azim))])
                                lats = np.array([lat_eye+var[ii]*np.sin(dir_trck+azim[ii]*np.pi/180) for ii in range(0,len(azim))])
                                poly_shp = shp.Polygon(np.column_stack([lons_smth,lats_smth]))
                                lon_eye_new = poly_shp.centroid.x
                                lat_eye_new = poly_shp.centroid.y
                                if not poly_shp.contains(poly_shp.centroid):
                                    lon_eye_new = polylabel(poly_shp).x
                                    lat_eye_new = polylabel(poly_shp).y
                                var_centered = np.sqrt((lons-lon_eye_new)**2+(lats-lat_eye_new)**2)
                                [var_norm_flt_centered,var_flt_centered] = sig_proc(var_centered,expvar_frac=expvar_frac_smth,norm='mean_div',per_bool=True,rm_outl_bool=True,m=20,sliding_bool=True,window_size=20)
                                
                                freq,fftransform,azim_pks,azim_pks_energy,integral,f90,e90,i_sec,int_main,int_sec = fft_spec(azim,var_norm_flt_centered)
                                variance = np.var(var_norm_flt_centered)
                                vars_flt.append([var_norm_flt_centered,var_flt_centered])
                                vars_ffts.append([freq,fftransform,azim_pks,azim_pks_energy,integral,variance])
                            else:
                                freq,fftransform,azim_pks,azim_pks_energy,integral,f90,e90,i_sec,int_main,int_sec = fft_spec(azim,var_norm_flt)
                                variance = np.var(var_norm_flt)
                                vars_flt.append([var_norm_flt,var_flt])
                                vars_ffts.append([freq,fftransform,azim_pks,azim_pks_energy,integral,variance])
                            
                            lonlat_smth.append([lons_smth,lats_smth])
                        
                        [[rshp_norm_flt,rshp_flt],[rmaxwnd_norm_flt,rmaxwnd_flt],[r34_norm_flt,r34_flt],[maxwnd_norm_flt,maxwnd_flt],[yslp_norm_flt_1,yslp_flt_1],\
                         [yslp_norm_flt_2,yslp_flt_2]] = vars_flt
                        [[freq,fft_shp,azim_pks_shp,azim_pks_energy_shp,integral_shp,variance_shp],\
                         [freq,fft_rmw,azim_pks_rmw,azim_pks_energy_rmw,integral_rmw,variance_rmw],\
                         [freq,fft_r34,azim_pks_r34,azim_pks_energy_r34,integral_r34,variance_r34],\
                         [freq,fft_mwnd,azim_pks_mwnd,azim_pks_energy_mwnd,integral_mwnd,variance_mwnd],\
                         [freq,fft_yslp_1,azim_pks_yslp_1,azim_pks_energy_yslp_1,integral_yslp_1,variance_yslp_1],\
                         [freq,fft_yslp_2,azim_pks_yslp_2,azim_pks_energy_yslp_2,integral_yslp_2,variance_yslp_2]] = vars_ffts
                        [[lons_shp_smth,lats_shp_smth],[lons_rmw_smth,lats_rmw_smth],[lons_r34_smth,lats_r34_smth],[lons_mw_smth,lats_mw_smth],\
                         [lons_yslp_1_smth,lats_yslp_smth_1],[lons_yslp_2_smth,lats_yslp_smth_2]] = lonlat_smth
                        
                        if len(np.where(r34!=1.)[0])==0:
                            r34 = r34*np.nan
                            r34_norm_flt = r34_norm_flt*np.nan
                            r34_flt = r34.copy()
                            fft_r34 = fft_r34*np.nan
                            azim_pks_r34 = azim_pks_r34*np.nan
                            azim_pks_energy_r34 = azim_pks_energy*np.nan
                            integral_r34 = integral_r34*np.nan
                            variance_r34 = variance_r34*np.nan
                            lons_r34_smth = (np.array(lons_r34_smth)*np.nan).tolist()
                            lats_r34_smth = (np.array(lats_r34_smth)*np.nan).tolist()
                        
                        locs_shp_smth = np.array([lons_shp_smth,lats_shp_smth])
                        lons_rmw = [lon_eye+rmaxwnd[ii]*np.cos(dir_trck+azim[ii]*np.pi/180) for ii in range(0,len(azim))]
                        lats_rmw = [lat_eye+rmaxwnd[ii]*np.sin(dir_trck+azim[ii]*np.pi/180) for ii in range(0,len(azim))]
                        locs_rmw = np.array([lons_rmw,lats_rmw])
                        locs_rmw_smth = np.array([lons_rmw_smth,lats_rmw_smth])
                        lons_r34 = [lon_eye+r34[ii]*np.cos(dir_trck+azim[ii]*np.pi/180) for ii in range(0,len(azim))]
                        lats_r34 = [lat_eye+r34[ii]*np.sin(dir_trck+azim[ii]*np.pi/180) for ii in range(0,len(azim))]
                        locs_r34 = np.array([lons_r34,lats_r34])
                        locs_r34_smth = np.array([lons_r34_smth,lats_r34_smth])
                        
                        freqs = [freq,freq,freq,freq,freq,freq]
                        ffts = [fft_shp,fft_rmw,fft_r34,fft_mwnd,fft_yslp_1,fft_yslp_2]
                        azim_pks = [azim_pks_shp,azim_pks_rmw,azim_pks_r34,azim_pks_mwnd,azim_pks_yslp_1,azim_pks_yslp_2]
                        azim_pks_energy = [azim_pks_energy_shp,azim_pks_energy_rmw,azim_pks_energy_r34,azim_pks_energy_mwnd,azim_pks_energy_yslp_1,azim_pks_energy_yslp_2]
                        integral = [integral_shp,integral_rmw,integral_r34,integral_mwnd,integral_yslp_1,integral_yslp_2]
                        variance = [variance_shp,variance_rmw,variance_r34,variance_mwnd,variance_yslp_1,variance_yslp_2]
                        locs = [locs_shp,locs_rmw,locs_r34]
                        locs_smth = [locs_shp_smth,locs_rmw_smth,locs_r34_smth]
                        rmaxwnd,rmaxwnd_m,rshp,r34,wnds,wnds_smth,eye_slp_1,eye_slp_2,eye_slp_smth_1,eye_slp_smth_2,locs,locs_smth,ffts,integrals\
                        = shape_extractions(radius,azim,lon_eye,lat_eye,dir_trck_bt,lon_pol,\
                        lat_pol,windspd_pol,outpath_gen_loc,ncfl.split('/')[-1],redo=1)
                        
                        
                        nb_comps_rq = 181
                        dist_eye_border = comp_dist_pnt_border(lon_pol,lat_pol,windspd_pol,lon_eye,lat_eye)
                        len_add_dim = len(np.where(radius>=dist_eye_border)[0])
                        windspd_pol_bs = windspd_pol[radius<dist_eye_border]
                        lon_pol_bs = lon_pol[radius<dist_eye_border]
                        lat_pol_bs = lat_pol[radius<dist_eye_border]
                        radius_bs = radius[radius<dist_eye_border]
                        windspd_pol_bs_cmpnts = []
                        means_by_radii = []
                        windspd_pol_bs_smth_nonan = []
                        powers_rad = []
                        angles_rad = []
                        i_rmaxwnd = np.mean(windspd_pol_bs,axis=1).argmax()
                        for r in range(0,len(radius_bs)):
                            windspd_r = windspd_pol_bs[r].data
                            windspd_r[windspd_pol_bs[r].mask==True]=np.nan
                            mean_r = np.nanmean(windspd_r)
                            
                            if not np.isnan(mean_r):
                                windspd_r = interp_nan(windspd_r)
                            else:
                                windspd_r = np.zeros(windspd_r.shape)
                            windspd_r_flt = windspd_r
                            windspd_r_norm_flt = windspd_r - mean_r
                
                            windspd_pol_bs_smth_nonan.append(windspd_r_flt)
                            freq = scp.fftpack.fftfreq(windspd_r_flt.size, d=(azim[1]-azim[0])/len(azim))
                            ii = freq >= 0
                            freq = freq[ii]
                            fft = np.fft.fft(windspd_r_flt)
                            fft_nomean = np.fft.fft(windspd_r_norm_flt)
                            powers_rad.append(np.abs(fft_nomean[0:len(fft_nomean)/2+1])**2./len(fft_nomean[0:len(fft_nomean)/2+1])**2)
                            angles_rad.append(np.angle(fft[0:len(fft)/2+1],deg=True))
                            windspd_r_components = np.array([fft[j]*np.exp(2*np.pi*1j*j*np.arange(len(fft))/len(windspd_r_flt))/len(windspd_r_flt) for j in range(0,len(fft))])
                            windspd_pol_bs_cmpnts.append(windspd_r_components.transpose())
                            means_by_radii.append(mean_r)
                        powers_rad = np.ma.array(powers_rad)[:,0:nb_comps_rq+1]
                        powers_rad.mask = powers_rad*0
                        powers_rad_maskedin = powers_rad.copy()
                        powers_rad_maskedin.mask[radius_bs<radius_bs[i_rmaxwnd]] = 1
                        angles_rad = np.array(angles_rad)[:,0:nb_comps_rq+1]
                        windspd_pol_bs_cmpnts = np.transpose(np.array(windspd_pol_bs_cmpnts),(2,0,1))
                        windspd_pol_bs_cmpnts_nomsk = []
                        windspd_pol_bs_cmpnts_nomsk_sclrads = []
                        windspd_pol_bs_cmpnts_msk = []
                
                        for ii in range(0,len(windspd_pol_bs_cmpnts)):
                            windspd_pol_bs_cmpnts_ii = np.ma.array(windspd_pol_bs_cmpnts[ii].copy())
                            windspd_pol_bs_cmpnts_msk_ii = np.ma.array(windspd_pol_bs_cmpnts[ii].copy())
                            windspd_pol_bs_cmpnts_msk_ii.mask = windspd_pol_bs.mask
                            windspd_pol_bs_cmpnts_nomsk.append(np.real(windspd_pol_bs_cmpnts_ii))
                            windspd_pol_bs_cmpnts_nomsk_sclrads.append([skprepro.minmax_scale(np.real(windspd_pol_bs_cmpnts_ii)[jj],feature_range=(-1,1)) for jj in range(0,len(windspd_pol_bs_cmpnts_ii))])
                            windspd_pol_bs_cmpnts_msk.append(np.real(windspd_pol_bs_cmpnts_msk_ii))
                
                        windspd_pol_bs_cmpnts = 2*np.ma.array(windspd_pol_bs_cmpnts_nomsk)[0:nb_comps_rq+1]
                        mpl.rc('xtick', labelsize=10)
                        mpl.rc('ytick', labelsize=10)
                        RAD = haversine(lon_eye,lat_eye,lon_pol_bs,lat_pol_bs)
                        AZ = np.tile(azim,(len(radius_bs),1))
                        rimw = RAD[int(np.mean(np.argmax(windspd_pol_bs_cmpnts_nomsk[0],axis=0)))]
                        x_ct = RAD/rimw*np.cos(AZ*np.pi/180)
                        y_ct = RAD/rimw*np.sin(AZ*np.pi/180)


                        radius_normalized,powers_WN_radial_distrib,angles_WN_radial_distrib,windspd_pol_cmpnts,diff_windmax_sides = extract_waveN_fields(radius,\
                                    azim,lon_pol,lat_pol,windspd_pol,lon_eye,lat_eye,rimw,dir_trck_bt,outpath_gen_loc,\
                                    ncfl.split('/')[-1],redo=redos[6],plot=True)  
                        
            rmw_raw = rmaxwnd[wnds.argmax()]
            rmw_raw_m = rmaxwnd_m[wnds.argmax()]
            loc_rmw_raw = locs[1][:,wnds.argmax()]
            rmw_avg = radius[windspd_pol.mean(axis=1).argmax()]

            rmw_avg_m = np.mean(haversine(lon_eye,lat_eye,lon_pol[windspd_pol.mean(axis=1).argmax(),:],lat_pol[windspd_pol.mean(axis=1).argmax(),:]))
            if rmw_fx[ind]!=[]:
                rmw_avg_m = rmw_fx[ind][0]
                rmw_avg = dist_km2deg(lon_eye,lat_eye,rmw_avg_m)
                
#            thetas_hwinds = np.array(list(set(np.ma.where((windspd_pol>=maquantile(windspd_pol,0.995)) & (windspd_pol<=maquantile(windspd_pol,0.999)))[1].tolist())))
            wnds_20max = np.sort(np.array([(ii[0],ii[1]) for ii in np.column_stack((azim,wnds))],dtype=[('azim',float),('wnds',float)]),order='wnds')[::-1][0:20]['azim']
            azims_hwinds = thetas_hwinds
            mean_prf_hwinds = windspd_pol[:,thetas_hwinds].mean(axis=1)
            pos_rmw_hwinds = mean_prf_hwinds.argmax()
            rmw_hwinds = radius[pos_rmw_hwinds]
            rmw_hwinds_m = haversine(lon_eye,lat_eye,lon_pol[pos_rmw_hwinds,thetas_hwinds],lat_pol[pos_rmw_hwinds,thetas_hwinds]).mean()
            mask_pixels = diffs_msk.mask
            mask_columns = msk_test_2
            msk_hetero_rad = msk_rad+msk_hetero
            msk_lwind = windspd.copy()*0
            msk_lwind[i_lwind,j_lwind]=True
            msk_hwind = windspd.copy()*0
            msk_hwind[i_hwind,j_hwind]=True
            msk_radius_hetero = spd*0
            msk_radius_hwnd = spd*0
            msk_radius_lwnd = spd*0
            msk_radius_hetero[np.ma.where(haversine(lon,lat,lon_eye_bt,lat_eye_bt)<=2*dist_search_1)]=1
            msk_radius_hwnd[np.ma.where(haversine(lon,lat,lon_eye_bt,lat_eye_bt)<=dist_search_1)]=1
            msk_radius_lwnd[np.ma.where(haversine(lon,lat,lon_eye_hwnd,lat_eye_hwnd)<=dist_search_2)]=1
            msks_radii_proc_eye = []
            for kk in range(0,len(lons_eye)):
                msk = spd*0
                msk[np.ma.where(haversine(lon,lat,lons_eye[kk],lats_eye[kk])<=dist_search_2)]=1
                msks_radii_proc_eye.append(msk)
            rshp_m = haversine(locs[0][0],locs[0][1],lon_eye,lat_eye)
            rshp_m
            rshp_m_smth = haversine(locs_smth[0][0],locs_smth[0][1],lon_eye,lat_eye)
            rmw_m_smth = haversine(locs_smth[1][0],locs_smth[1][1],lon_eye,lat_eye)
            rmw_m = haversine(locs[1][0],locs[1][1],lon_eye,lat_eye)
            r34_m = haversine(locs[2][0],locs[2][1],lon_eye,lat_eye)
            r34_m_smth = haversine(locs_smth[2][0],locs_smth[2][1],lon_eye,lat_eye)
            
            lons_cnt_shp = [[lon_eye+list_rads_shp[j][ii]*np.cos(dir_trck+azim[ii]*np.pi/180) for ii in range(0,len(azim))] for j in range(0,len(list_rads_shp))]
            lats_cnt_shp = [[lat_eye+list_rads_shp[j][ii]*np.sin(dir_trck+azim[ii]*np.pi/180) for ii in range(0,len(azim))] for j in range(0,len(list_rads_shp))]
            
            cm_cyc = make_cmap(['dimgrey','dimgrey','silver','bisque','tan','darkgoldenrod','peru','goldenrod','y','olivedrab',\
                                'darkgreen','seagreen','c','darkcyan','teal','darkslategray','lavender','w'])
            
            cm_cyc = make_cmap(['midnightblue','darkblue','darkslategrey','dimgray','steelblue','slategrey','slategray','lightskyblue','darkgrey','darkgray','lightblue','lightgrey','gainsboro','lavender','ghostwhite','ivory','gold','orangered','firebrick'])
            
            
            cm_cyc = make_cmap(['navy','blue','darkslategrey','steelblue','cornflowerblue','darkgrey','lightsteelblue','lightskyblue','lightgrey','lightblue','powderblue','gainsboro','lavender','azure','ghostwhite','ivory','gold','orangered','firebrick'])
            
            cm_cyc = make_cmap(['k','darkslategrey','teal','darkturquoise',
                                'turquoise','paleturquoise','lightcyan','azure','ivory','gold','darkorange','orangered','firebrick','m','magenta'])
            
            lons_outl = lon[np.where(mask_pixels==True)]
            lats_outl = lat[np.where(mask_pixels==True)]
            fig,axs = plt.subplots(4,1,figsize=(4,8))
            sigs = [rshp,rmaxwnd,maxwnd,yslp_1]
            labs = ['Eye shape','RMW','$V_{MAX}$','$dV/dR_{AZ}$']
            for ii in range(0,len(sigs)):
                if ii==0:
                    axs[ii].set_title(ncfl.split('/')[-1],fontsize=6)
                axs[ii].hist(sigs[ii][~np.isnan(sigs[ii])],bins=20,edgecolor='k',color='grey')
                axs[ii].set_xlabel(labs[ii])
            fig.tight_layout()
            fig.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/hists_sigs/hist_4sigs_'+ncfl.split('/')[-1]+'.png',dpi=200)
            plt.close(fig)
            fig,ax = plt.subplots(figsize=(10,10))
            plt.axis('off')
            plt.title(cycname+', '+date_beg.strftime('%Y/%m/%d, %H:%M:%S'),fontsize=20)
            map = def_map(lon_eye,lat_eye,len_x[ind],len_x[ind])
            def_map_objects(map,4,4,tickfontsize=10)
            xx,yy = map(lon,lat)
            xx_pol,yy_pol = map(lon_pol,lat_pol)
            xx_eye_old,yy_eye_old = map(lon_eye_old,lat_eye_old)
            xx_eye_bt,yy_eye_bt = map(lon_eye_bt,lat_eye_bt)
            xx_eye_hwnd,yy_eye_hwnd = map(lon_eye_hwnd,lat_eye_hwnd)
            xx_eye,yy_eye = map(lon_eye,lat_eye)
            xx_shp,yy_shp = map(locs[0][0],locs[0][1])
            xx_shp_sm,yy_shp_sm = map(locs_smth[0][0],locs_smth[0][1])
            xx_cnt_shp,yy_cnt_shp = np.transpose(np.array([map(lons_cnt_shp[ii],lats_cnt_shp[ii]) for ii in range(0,len(lons_cnt_shp))]),(1,0,2))
            wndfield = map.contourf(xx_pol,yy_pol,windspd_pol,int(np.floor((np.max(windspd_pol)-np.min(windspd_pol)))),cmap='gray',zorder=1)
            #map.contour(xx_pol,yy_pol,windspd_pol,10,colors='dimgrey',linewidths=0.2,zorder=2)
            fltcol = map.contour(xx,yy,mask_columns,1,colors='grey',linewidths=4)
            map.plot(xx_eye_bt,yy_eye_bt,'o',mec='w',mfc='r',ms=12,label='best-track TC center',zorder=8)
            #map.plot(xx_outl,yy_outl,'X',mec='k',mfc='w',markersize=10,label='Filtered pixels')
            fltcol.collections[0].set_label('Filtered columns')
            hwind_center = map.plot(xx_eye_hwnd,yy_eye_hwnd,'o',mec='k',mfc='magenta',ms=12,label='high wind \npoints barycenter',zorder=9)
            #cs1 = map.contourf(xx,yy,msk_hwind,1,hatches=[None,None,'//'],colors=['none'],extend='both')
            lwind_center = map.plot(xx_eye_old,yy_eye_old,'o',mec='k',mfc='skyblue',ms=12,label='TC center \nbefore re-centering',zorder=9)
            #cs2 = map.contourf(xx,yy,msk_lwind,1,hatches=[None,None,'\\\\'],colors=['none'],extend='both')
            map.plot(xx_eye,yy_eye,'o',mec='k',mfc='gold',ms=12,label='TC center',zorder=10)
            map.plot(xx_cnt_shp[0],yy_cnt_shp[0],c='lightgreen',zorder=5,lw=2.,label='eye shape contours\n before selection')
            [map.plot(xx_cnt_shp[ii],yy_cnt_shp[ii],c='lightgreen',zorder=5,lw=2.) for ii in range(1,len(xx_cnt_shp))]
            map.plot(xx_shp,yy_shp,c='gold',zorder=7,linewidth=2.,label='selected raw\n eye shape')
            #map.plot(xx_,yy_rmw,c='maroon',ls='--',lw=2,label='RMW')
            map.plot(xx_shp_sm,yy_shp_sm,c='w',zorder=6,linewidth=4.,label='smooth eye\n shape')
            #map.plot(xx_rmw_sm,yy_rmw_sm,c='yellow',lw=1.5)
            plt.legend(loc='lower left',ncol=2,fontsize=9)
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size = "2%", pad=0.1)
            cbar = mpl.colorbar.ColorbarBase(cax, cmap='gray', ticks = np.arange(0,90,10)/float(80),extend='both')
            cbar.set_ticklabels(['%2d' %(ii) for ii in np.arange(0,90,10)])
            cbar.ax.set_ylabel('Wind Speed ($m.s^{-1}$)',fontsize=14)
            plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/recap_case_'+ncfl.split('/')[-1]+'.png',dpi=200)
            lons_rmw,lats_rmw = locs_smth[1]
            lon_rmw,lat_rmw = loc_rmw_raw
            rmw_bt_deg = dist_km2deg(lon_eye_bt,lat_eye_bt,rmw_bt)
            lons_rmw_bt = lon_eye+rmw_bt_deg*np.cos(azim)
            lats_rmw_bt = lat_eye+rmw_bt_deg*np.sin(azim)
            lons_rmw_raw = lon_eye+rmw_raw*np.cos(azim)
            lats_rmw_raw = lat_eye+rmw_raw*np.sin(azim)
            lons_rmw_hwinds = lon_eye+rmw_hwinds*np.cos(azim)
            lats_rmw_hwinds = lat_eye+rmw_hwinds*np.sin(azim)
            lons_rmw_avg = lon_eye+rmw_avg*np.cos(azim)
            lats_rmw_avg = lat_eye+rmw_avg*np.sin(azim)
            int_rate_bt = (winds_bt[np.abs(time_bt-date_beg).argmin()+1]-winds_bt[np.abs(time_bt-date_beg).argmin()]+\
                                    winds_bt[np.abs(time_bt-date_beg).argmin()]-winds_bt[np.abs(time_bt-date_beg).argmin()-1])/\
                                    (time_bt[np.abs(time_bt-date_beg).argmin()+1]-time_bt[np.abs(time_bt-date_beg).argmin()]).total_seconds()*24*3600
            dt_bt = (time_bt[np.abs(time_bt-date_beg).argmin()]-date_beg).total_seconds()/3600
            fs_leg = 10
            fs_lab = 12
            fs_ttl = 16
            handles = []
            labels = []
            fig,ax = plt.subplots(figsize=(6,5))
            plt.axis('off')
            plt.title(cycname+', '+date_beg.strftime('%Y/%m/%d, %H:%M:%S'),fontsize=fs_ttl)
            map = def_map(lon_eye,lat_eye,2*rmaxwnd.max(),2*rmaxwnd.max())
            def_map_objects(map,4,4,tickfontsize=fs_lab)
            xx,yy = map(lon,lat)
            xx_pol,yy_pol = map(lon_pol,lat_pol)
            xx_eye,yy_eye = map(lon_eye,lat_eye)
            xx_rmw,yy_rmw = map(lons_rmw,lats_rmw)
            xx_rmw_pos,yy_rmw_pos = map(lon_rmw,lat_rmw)
            xx_rmw_bt_c,yy_rmw_bt_c = map(lons_rmw_bt,lats_rmw_bt)
            xx_rmw_raw_c,yy_rmw_raw_c = map(lons_rmw_raw,lats_rmw_raw)
            xx_rmw_avg_c,yy_rmw_avg_c = map(lons_rmw_avg,lats_rmw_avg)
            xx_rmw_hwinds_c,yy_rmw_hwinds_c = map(lons_rmw_hwinds,lats_rmw_hwinds)
            wndfield = map.contourf(xx_pol,yy_pol,windspd_pol,int(np.floor((np.max(windspd_pol)-np.min(windspd_pol)))),cmap=cm_cyc,zorder=1)
            eye = map.plot(xx_eye,yy_eye,'o',mec='k',mfc='gold',ms=10.,label='TC center',zorder=10)
            handles.extend([eye[0]])
            labels.extend(['TC center'])
            rmw_cnt = map.plot(xx_rmw,yy_rmw,'lime',lw=2.,ls='--',label='$V_{MAX}$ contour',zorder=15)
            handles.extend([rmw_cnt[0]])
            labels.extend(['$V_{MAX}$ contour'])
#            map.plot(xx_rmw_pos,yy_rmw_pos,'o',ms=20.,mec='k',mfc='salmon',label='Max. Wind position', zorder=15)
            map.plot(xx_rmw_bt_c,yy_rmw_bt_c,'.',ms=2.,c='navy',label='BT RMW = '+'%.3f' %(rmw_bt),zorder=9)
#            map.plot(xx_rmw_raw_c,yy_rmw_raw_c,'.',lw=0.5,c='fuchsia',label='"Raw" RMW = '+'%.3f' %(rmw_raw_m),zorder=9)
            map.plot(xx_rmw_avg_c,yy_rmw_avg_c,'.',ms=2.,c='yellow',label='Extracted RMW = '+'%.3f' %(rmw_avg_m),zorder=9)
            handles.extend([mpl.lines.Line2D([0], [0], color='yellow', lw=2),
                mpl.lines.Line2D([0], [0], color='navy', lw=2)])
            labels.extend(['Extracted RMW','BT RMW'])
#            for theta_hw in thetas_hwinds:
#                if theta_hw==0:
#                    plt.plot(xx_pol[0:windspd_pol[:,theta_hw].argmax(),theta_hw],yy_pol[0:windspd_pol[:,theta_hw].argmax(),theta_hw],c='k',ls='--',lw=0.8,label='high wind azimuths')
#                else:
#                    plt.plot(xx_pol[0:windspd_pol[:,theta_hw].argmax(),theta_hw],yy_pol[0:windspd_pol[:,theta_hw].argmax(),theta_hw],c='k',ls='--',lw=0.8)
#            map.plot(xx_rmw_hwinds_c,yy_rmw_hwinds_c,'.',lw=0.5,c='blue',label='High wind profiles RMW = '+'%.3f' %(rmw_hwinds_m),zorder=9)

            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="2%", pad=0.02)
            cbar=plt.colorbar(wndfield,cax=cax)
            cbar.set_label('Wind Speed ($m.s^{-1}$)',fontsize=fs_lab)
            ax.legend(handles,labels,loc='upper right',fontsize=fs_leg,ncol=2)
            if vmax_bt_fx[ind]!=[]:
                ax.annotate('$V_{MAX_{SAR}}$='+'%.2f' %(vmax_fx[ind][0])+', $V_{MAX_{BT}}$='+'%.2f' %(vmax_bt_fx[ind][0])+\
                        '\n $RMW_{SAR}$='+'%.2f' %(rmw_bt)+', $RMW_{BT}$='+'%.2f' %(rmw_avg_m),\
                        xy=(0.02,0.02),ha='left',va='bottom',bbox=dict(facecolor='w', alpha=0.5),xycoords='axes fraction',\
                        fontsize=fs_leg)
#            ax.annotate('$\Delta$t with BT='+'%.1f' %(dt_bt)+'H, $dV_{MAX}/dt$='+'%.1f' %(int_rate_bt)+'$m.s^{-1}.day^{-1}$',\
#                        xy=(0.02,0.02),ha='left',va='bottom',bbox=dict(facecolor='w', alpha=0.5),xycoords='axes fraction',\
#                    fontsize=fs_leg)
            fig.tight_layout()
            fig.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/rmw_comps/summary_rmw_'+ncfl.split('/')[-1]+'_avg.png',dpi=200)
            print('saved figure')
            plt.close(fig)
            radius_km = haversine(lon_pol,lat_pol,lon_eye,lat_eye).mean(axis=1)
            fig,ax = plt.subplots(figsize=(4,3))
            ax.plot(radius_km,windspd_pol.mean(axis=1),c='k',label='Mean Radial Profile')
            ylims = ax.get_ylim()
            ax.vlines(x=rmw_avg_m,ymin=ylims[0],ymax=ylims[1],linestyle='--',color='r',label='RMW')
            ax.legend(loc='upper right')
            ax.set_xlim((0,4*rmw_avg_m))
            ax.set_xlabel('Distance from center (km)')
            ax.set_ylabel('Wind Speed ($m.s^{-1}$)')
            ax.set_ylim(ylims)
            fig.tight_layout()
            fig.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/rmw_comps/avg_prof_'+ncfl.split('/')[-1]+'.png',dpi=200)
            plt.close(fig)
   
   
#%%
            
            fig,ax = plt.subplots(figsize=(20,10))
            
            plt.axis('off')
            
            gs = mpl.gridspec.GridSpec(nrows=1, ncols=2)
            ax1 = fig.add_subplot(gs[0:1,0:1])
            map = def_map(lon_eye_old,lat_eye_old,3.,3.)
            def_map_objects(map,5,5,tickfontsize=10)
            xx,yy = map(lon,lat)
            xx_eye_bt,yy_eye_bt = map(lon_eye_bt,lat_eye_bt)
            #xx_outl,yy_outl = map(lons_outl,lats_outl)
            
            wndfield = map.contourf(xx,yy,windspd,int(np.floor((np.max(windspd)-np.min(windspd)))),cmap=cm_cyc,zorder=1)
            map.contour(xx,yy,windspd,10,colors='dimgrey',linewidths=0.2,zorder=2)
            fltcol = map.contour(xx,yy,mask_columns,1,colors='navy',linewidths=4)
            hetmsk = map.contour(xx,yy,msk_hetero,1,colors='grey',linewidths=3)
            radmask = map.contour(xx,yy,msk_rad,1,colors='k',linestyles='--',linewidths=2)
            hwind_rad = map.contour(xx,yy,msk_radius_hwnd,1,colors='red',linestyles='--',linewidths=4)
            radmask.collections[0].set_label('TC center research area \n($max(4RMW_{BT},R34_{BT})$)')
            hwind_rad.collections[0].set_label('high wind research radius \n($max(2RMW_{BT},R34_{BT}/2)$)')
            map.plot(xx_eye_bt,yy_eye_bt,'o',mec='w',mfc='r',ms=12,label='best-track TC center')
            #map.plot(xx_outl,yy_outl,'X',mec='k',mfc='w',markersize=10,label='Filtered pixels')
            
            fltcol.collections[0].set_label('Filtered columns')
            hetmsk.collections[0].set_label('heterogeneity mask')
            
            plt.legend(fontsize='x-large',loc='lower left',ncol=2)
            
            divider = make_axes_locatable(ax1)
            cax = divider.append_axes("right", size="2%", pad=0.02)
            cbar=plt.colorbar(wndfield,cax=cax)
            cbar.set_label('Wind Speed ($m.s^{-1}$)',fontsize=22)
            
            #divider = make_axes_locatable(ax1)
            #cax = divider.append_axes("right", size = "2%", pad=0.1)
            #cbar = mpl.colorbar.ColorbarBase(cax, cmap=cm_cyc, ticks = (np.arange(0,80,10)/float(70)),extend='both')
            #cbar.set_ticklabels(['%2d' %(ii) for ii in np.arange(0,80,10)])
            #cbar.ax.set_ylabel('Wind Speed ($m.s^{-1}$)',fontsize=22)
            
            ax2 = fig.add_subplot(gs[0:1,1:2])
            
            map = def_map(lon_eye,lat_eye,1.2,1.2)
            def_map_objects(map,5,5,tickfontsize=10)
            xx,yy = map(lon,lat)
            xx_eye,yy_eye = map(lon_eye_old,lat_eye_old)
            xx_eye_new,yy_eye_new = map(lon_eye,lat_eye)
            xx_shp,yy_shp = map(lons_shp,lats_shp)
            xx_eye_hwnd,yy_eye_hwnd = map(lon_eye_hwnd,lat_eye_hwnd)
            
            wndfield2 = map.contourf(xx,yy,windspd,int(np.floor((np.max(windspd)-np.min(windspd)))),vmin=wndfield.zmin,vmax=wndfield.zmax,cmap=cm_cyc,zorder=1)
            map.contour(xx,yy,windspd,10,colors='dimgrey',linewidths=0.2,zorder=2)
            
            hwind_rad = map.contour(xx,yy,msk_radius_hwnd,1,colors='red',linestyles='--',linewidths=4)
            hwind_area = map.contourf(xx,yy,msk_hwind,1,colors=[[1.,1.,1.,0.],[0.7,0.7,0.7,0.4]])
            hwind_area = map.contour(xx,yy,msk_hwind,1,colors='crimson',linewidths=2)
            hwind_center = map.plot(xx_eye_hwnd,yy_eye_hwnd,'o',mec='k',mfc='magenta',ms=12,label='high wind \npoints barycenter')
            #cs1 = map.contourf(xx,yy,msk_hwind,1,hatches=[None,None,'//'],colors=['none'],extend='both')
            lwind_rad = map.contour(xx,yy,msk_radius_lwnd,1,colors='purple',linestyles='--',linewidths=4)
            lwind_area = map.contourf(xx,yy,msk_lwind,1,colors=[[1.,1.,1.,0.],[0.9,0.9,0.9,0.4]])
            lwind_area = map.contour(xx,yy,msk_lwind,1,colors='lightgray',linewidths=2)
            lwind_center = map.plot(xx_eye,yy_eye,'o',mec='k',mfc='skyblue',ms=12,label='TC center \nbefore re-centering')
            #cs2 = map.contourf(xx,yy,msk_lwind,1,hatches=[None,None,'\\\\'],colors=['none'],extend='both')
            shape = map.plot(xx_shp,yy_shp,'k',linewidth=3.,label='Eye shape estimation \nfor re-centering')
            tc_center = map.plot(xx_eye_new,yy_eye_new,'o',mec='k',mfc='gold',ms=12,label='TC center final position')
            
            lwind_rad.collections[0].set_label('low wind \nresearch radius')
            hwind_rad.collections[0].set_label('high wind \nresearch radius')
            lwind_area.collections[0].set_label('low wind area')
            hwind_area.collections[0].set_label('high wind area')
            #
            #artists1, labels1 = cs1.legend_elements()
            #artists2, labels2 = cs2.legend_elements()
            #
            #hh=[hwind_rad,hwind_area,hwind_center,lwind_rad,lwind_area,lwind_center,shape,tc_center]
            #ax2.legend([hwind_rad.patches[0],hwind_area.patches[0],hwind_center.patches[0],lwind_rad.patches[0],
            #            lwind_area.patches[0],lwind_center.patches[0],shape,tc_center.patches[0]],
            #            [H.get_label() for H in hh],fontsize='x-large',loc='lower left',ncol=2)
            
            handles,labels = ax2.get_legend_handles_labels()
            #
            handles = [handles[4], handles[5], handles[0],handles[6], handles[7], handles[1],handles[2], handles[3]]
            labels = [labels[4], labels[5], labels[0],labels[6], labels[7], labels[1],labels[2], labels[3]]
            
            plt.legend(handles,labels,fontsize='x-large',loc='lower left',ncol=2)
            
            
            divider = make_axes_locatable(ax2)
            cax = divider.append_axes("right", size="2%", pad=0.02)
            cbar=plt.colorbar(wndfield,cax=cax)
            cbar.set_label('Wind Speed ($m.s^{-1}$)',fontsize=22)
            
            #divider = make_axes_locatable(ax2)
            #cax = divider.append_axes("right", size = "2%", pad=0.1)
            #cbar = mpl.colorbar.ColorbarBase(cax, cmap=cm_cyc, ticks = (np.arange(0,80,10)/float(70)),extend='both')
            #cbar.set_ticklabels(['%2d' %(ii) for ii in np.arange(0,80,10)])
            #cbar.ax.set_ylabel('Wind Speed ($m.s^{-1}$)',fontsize=22)
            
            plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/procedure_eye_loc_'+ncfl.split('/')[-1]+'.png',dpi=200)
            
#%%
            
            fig,ax = plt.subplots(figsize=(10,10))
            
            plt.axis('off')
            
            map = def_map(lon,lat,0.,0.)
            def_map_objects(map,5,5,tickfontsize=10)
            xx,yy = map(lon,lat)
            xx_eye_bt,yy_eye_bt = map(lon_eye_bt,lat_eye_bt)
            #xx_outl,yy_outl = map(lons_outl,lats_outl)
            windspd_plot = windspd_noflt
            windspd_plot.mask[windspd_plot>150.]=1
            wndfield = map.contourf(xx,yy,windspd_plot,int(np.floor((np.max(windspd_plot)-np.min(windspd_plot)))),cmap='gray',zorder=1)
            #map.contour(xx,yy,windspd,10,colors='dimgrey',linewidths=0.2,zorder=2)
            fltpnts = map.contour(xx,yy,diffs_msk.mask,1,colors='lime',linewidths=2)
            fltcol = map.contour(xx,yy,mask_columns,1,colors='lightblue',linewidths=2)
            hetmsk = map.contour(xx,yy,msk_hetero,1,colors='red',linewidths=2)            
            cs1 = map.contourf(xx,yy,msk_hetero,1,hatches=['////',None,None],colors=['none'],edgecolors='red',extend='both')
            hetero_rad = map.contour(xx,yy,msk_radius_hetero,1,colors='orange',linestyles='--',linewidths=2)
            hetero_rad.collections[0].set_label('$max(RMW_{ATCF},R34_{ATCF})$')
            map.plot(xx_eye_bt,yy_eye_bt,'o',mec='k',mfc='y',ms=12,label='$C_{ATCF}$')
            #map.plot(xx_outl,yy_outl,'X',mec='k',mfc='w',markersize=10,label='Filtered pixels')
            
            fltpnts.collections[0].set_label('Filtered pixels')
            fltcol.collections[0].set_label('Filtered columns')
            hetmsk.collections[0].set_label('heterogeneity mask')
            
            plt.legend(fontsize='large',loc='lower left',ncol=1)
            
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="2%", pad=0.02)
            cbar=plt.colorbar(wndfield,cax=cax)
            cbar.set_label('Wind Speed ($m.s^{-1}$)',fontsize=22)
            fig.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/tc_center_research_preproc_'+ncfl.split('/')[-1]+'.png',dpi=200)
            plt.close(fig)
            
#%%
            fig,ax = plt.subplots(figsize=(10,10))
            
            plt.axis('off')
            
            map = def_map(lon_eye,lat_eye,3.,3.)
            def_map_objects(map,5,5,tickfontsize=10)
            xx,yy = map(lon,lat)
            xx_eye_bt,yy_eye_bt = map(lon_eye_bt,lat_eye_bt)
            xx_eye_hwnd,yy_eye_hwnd = map(lon_eye_hwnd,lat_eye_hwnd)
            xx_eye_old,yy_eye_old = map(lon_eye_old,lat_eye_old)
            xx_eyes,yy_eyes = map(lons_eye,lats_eye)
            #xx_outl,yy_outl = map(lons_outl,lats_outl)
            windspd_plot = windspd_noflt
            windspd_plot.mask[windspd_plot>150.]=1
            wndfield = map.contourf(xx,yy,windspd_plot,int(np.floor((np.max(windspd_plot)-np.min(windspd_plot)))),cmap='gray',zorder=1)
            map.plot(xx_eye_bt,yy_eye_bt,'o',mec='k',mfc='y',ms=12,label='$C_{ATCF}$')
            hwind_rad = map.contour(xx,yy,msk_radius_hwnd,1,colors='y',linestyles='--',linewidths=2)
            lwind_rad = map.contour(xx,yy,msk_radius_lwnd,1,colors='pink',linestyles='--',linewidths=2)
            hwind_area = map.contourf(xx,yy,msk_hwind,1,colors=[[1.,1.,1.,0.],[0.7,0.7,0.7,0.4]])
            hwind_area = map.contour(xx,yy,msk_hwind,1,colors='m',linewidths=2)
            hwind_center = map.plot(xx_eye_hwnd,yy_eye_hwnd,'o',mec='k',mfc='pink',ms=12,label='$C_{HW}$')
            #cs1 = map.contourf(xx,yy,msk_hwind,1,hatches=[None,None,'//'],colors=['none'],extend='both')
            lwind_area = map.contourf(xx,yy,msk_lwind,1,colors=[[1.,1.,1.,0.],[0.9,0.9,0.9,0.4]])
            lwind_area = map.contour(xx,yy,msk_lwind,1,colors='darkgreen',linewidths=2)
            cmap = mpl.cm.get_cmap('Greens')
            colors = [cmap(q) for q in np.linspace(0.5,0.75,len(xx_eyes))]
            for kk in range(0,len(xx_eyes)):
                if kk==len(xx_eyes)-1:
                    map.plot(xx_eyes[kk],yy_eyes[kk],'x',c=colors[kk],ms=15)
                elif kk==0:
                    map.plot(xx_eyes[kk],yy_eyes[kk],'x',c=colors[kk],ms=15,label='$C_{LW_{i}}$')
                    lwind_i_rad = map.contour(xx,yy,msks_radii_proc_eye[kk],1,colors=[colors[kk]],linestyles='--',linewidths=2)
                else:
                    map.plot(xx_eyes[kk],yy_eyes[kk],'x',c=colors[kk],ms=15)
                    map.contour(xx,yy,msks_radii_proc_eye[kk],1,colors=[colors[kk]],linestyles='--',linewidths=2)
                    
            lwind_center = map.plot(xx_eye_old,yy_eye_old,'o',mec='k',mfc='green',ms=12,label='final $C_{LW}$')
                    
            #cs2 = map.contourf(xx,yy,msk_lwind,1,hatches=[None,None,'\\\\'],colors=['none'],extend='both')
            
            hwind_rad.collections[0].set_label('R1')
            lwind_rad.collections[0].set_label('R2')
            lwind_area.collections[0].set_label('low wind points inside R2')
            hwind_area.collections[0].set_label('high wind points inside R1')
            lwind_i_rad.collections[0].set_label('$R2_{i}$')
            
            plt.legend(fontsize='large',loc='lower left',ncol=2)
            
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="2%", pad=0.02)
            cbar=plt.colorbar(wndfield,cax=cax)
            cbar.set_label('Wind Speed ($m.s^{-1}$)',fontsize=22)
            fig.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/tc_center_research_recursion_'+ncfl.split('/')[-1]+'.png',dpi=200)
            plt.close(fig)
            
#%%
            fig,ax = plt.subplots(figsize=(10,10))
            plt.axis('off')
            plt.title(cycname+', '+date_beg.strftime('%Y/%m/%d, %H:%M:%S'),fontsize=20)
            map = def_map(lon_eye,lat_eye,1.,1.)
            def_map_objects(map,4,4,tickfontsize=10)
            xx,yy = map(lon,lat)
            xx_pol,yy_pol = map(lon_pol_old,lat_pol_old)
            xx_eye_old,yy_eye_old = map(lon_eye_old,lat_eye_old)
            xx_eye_bt,yy_eye_bt = map(lon_eye_bt,lat_eye_bt)
            xx_eye_hwnd,yy_eye_hwnd = map(lon_eye_hwnd,lat_eye_hwnd)
            xx_eye,yy_eye = map(lon_eye,lat_eye)
            xx_shp,yy_shp = map(lons_shp_old,lats_shp_old)
            xx_shp_sm,yy_shp_sm = map(lons_shp_smth_old,lats_shp_smth_old)
            xx_cnt_shp,yy_cnt_shp = np.transpose(np.array([map(lons_cnt_shp_old[ii],lats_cnt_shp_old[ii]) for ii in range(0,len(lons_cnt_shp_old))]),(1,0,2))
            wndfield = map.contourf(xx_pol,yy_pol,windspd_pol_old,int(np.floor((np.max(windspd_pol_old)-np.min(windspd_pol_old)))),cmap='gray',zorder=1)
            #map.contour(xx_pol,yy_pol,windspd_pol,10,colors='dimgrey',linewidths=0.2,zorder=2)
            lwind_center = map.plot(xx_eye_old,yy_eye_old,'o',mec='k',mfc='green',ms=12,label='$C_{LW}$',zorder=9)
            #cs2 = map.contourf(xx,yy,msk_lwind,1,hatches=[None,None,'\\\\'],colors=['none'],extend='both')
            map.plot(xx_eye,yy_eye,'o',mec='k',mfc='red',ms=12,label='$C_{SAR}$',zorder=10)
            map.plot(xx_cnt_shp[0],yy_cnt_shp[0],c='pink',zorder=5,lw=2.,label='$R_{k}(\\theta)$')
            cmap = mpl.cm.get_cmap('Reds')
            colors = [cmap(q) for q in np.linspace(0.2,0.5,len(xx_cnt_shp))]
            [map.plot(xx_cnt_shp[ii],yy_cnt_shp[ii],c=colors[ii],zorder=5,lw=2.) for ii in range(1,len(xx_cnt_shp))]
            map.plot(xx_shp,yy_shp,c='red',zorder=7,linewidth=3.,label='selected $R_{k}(\\theta)$')
            #map.plot(xx_,yy_rmw,c='maroon',ls='--',lw=2,label='RMW')
            map.plot(xx_shp_sm,yy_shp_sm,c='k',zorder=8,linewidth=2.,label='selected $R_{k}(\\theta)$ after smoothing')
            for kk in range(0,len(thetas_hwinds_old)):
                theta_h = thetas_hwinds_old[kk]
                if kk==0:
                    map.plot(xx_pol[:,theta_h],yy_pol[:,theta_h],'--m',lw=1.,alpha=0.5,zorder=15.,label='$\\theta_{HW}$')
                    map.plot(xx_pol[inds_maxgrd_old[kk],theta_h],yy_pol[inds_maxgrd_old[kk],theta_h],'s',ms=6.,c='w',mec='k',mew=1.,zorder=16.,label='max(dV/dR)')
                else:
                    map.plot(xx_pol[:,theta_h],yy_pol[:,theta_h],'--m',lw=1.,alpha=0.5,zorder=15.)
                    map.plot(xx_pol[inds_maxgrd_old[kk],theta_h],yy_pol[inds_maxgrd_old[kk],theta_h],'s',ms=6.,c='w',mec='k',mew=1.,zorder=16.)
            #map.plot(xx_rmw_sm,yy_rmw_sm,c='yellow',lw=1.5)
            ax.legend(loc='lower left',ncol=3,fontsize='large')
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size = "2%", pad=0.1)
            cbar = mpl.colorbar.ColorbarBase(cax, cmap='gray', ticks = np.arange(0,90,10)/float(80),extend='both')
            cbar.set_ticklabels(['%2d' %(ii) for ii in np.arange(0,90,10)])
            cbar.ax.set_ylabel('Wind Speed ($m.s^{-1}$)',fontsize=14)
            plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/tc_center_research_recenter_'+ncfl.split('/')[-1]+'.png',dpi=200)
            plt.close(fig)

#%%
            fig,ax = plt.subplots(figsize=(8,3))
            plt.title('Comparison of contours $R_{k}(\\theta)$ scores')
            plt.grid(True)
            ax.plot(np.arange(0,len(rks)),len(rks)-np.arange(0,len(rks)),'-o',c='k',label='$k$')
            ax.plot(np.arange(0,len(rks)),rks_std,'-o',c='lightblue',label='$k_{\\sigma}$')
            ax.plot(np.arange(0,len(rks)),rks_std_grad,'-o',c='lightgreen',label='$k_{\sigma_{\partial R}}$')
            ax.plot(np.arange(0,len(rks)),rks,'-o',c='red',label='S(k)')
            ax.plot(np.arange(0,len(rks))[rks.argmin()],rks.min(),'s',mec='k',c='red',ms=12,label='selected contour (min(S(k)))')
            ax.set_xticks(np.arange(0,len(rks)))
            ax.set_xticklabels([str(kk) for kk in np.arange(0,len(rks))+1])
            ax.set_xlabel('contour k')
            ax.set_ylabel('score')
            ax.legend(loc='upper right',fontsize='large')
            plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/tc_center_research_scores_'+ncfl.split('/')[-1]+'.png',dpi=200)
            plt.close(fig)

#%%
#            
#            fs_leg = 10
#            fs_lab = 12
#            fig,ax = plt.subplots(figsize=(18,5))
#            plt.axis('off')
#            gs = mpl.gridspec.GridSpec(nrows=2,ncols=3)
#            ax1 = fig.add_subplot(gs[0:2,0:1])          
#            map = def_map(lon_eye,lat_eye,0.4,0.4)#len_x[ind],len_x[ind])
#            def_map_objects(map,4,4,tickfontsize=10)
#            xx,yy = map(lon_pol,lat_pol)
#            xx_eye,yy_eye = map(lon_eye,lat_eye)
#            xx_shp,yy_shp = map(locs[0][0],locs[0][1])
#            #xx_rmw,yy_rmw = map(locs[1][0],locs[1][1])
#            #xx_r34,yy_r34 = map(locs[2][0],locs[2][1])
#            xx_shp_sm,yy_shp_sm = map(locs_smth[0][0],locs_smth[0][1])
#            xx_cnt_shp,yy_cnt_shp = np.transpose(np.array([map(lons_cnt_shp[ii],lats_cnt_shp[ii]) for ii in range(0,len(lons_cnt_shp))]),(1,0,2))
#            #xx_rmw_sm,yy_rmw_sm = map(locs_smth[1][0],locs_smth[1][1])
#            #xx_r34_sm,yy_r34_sm = map(locs_smth[2][0],locs_smth[2][1])
#            
#            handles,labels = [],[]
#            wndfield = map.contourf(xx,yy,windspd_pol,int(np.floor((np.max(windspd_pol)-np.min(windspd_pol)))),cmap=cm_cyc,zorder=1)
#            map.contour(xx,yy,windspd_pol,10,colors='dimgrey',linewidths=0.2,zorder=2)
#            tc_center = map.plot(xx_eye,yy_eye,'o',mec='k',mfc='gold',ms=12,label='TC center')
#            shp_cnts = map.plot(xx_cnt_shp[0],yy_cnt_shp[0],c='navy',zorder=4,lw=1.5,label='eye shape contours\n before selection')
#            [map.plot(xx_cnt_shp[ii],yy_cnt_shp[ii],c='navy',zorder=4,lw=1.5) for ii in range(1,len(xx_cnt_shp))]
#            map.plot(xx[int(np.abs(radius-rmw_avg).argmin()*1.2),thetas_hwinds],yy[int(np.abs(radius-rmw_avg).argmin()*1.2),thetas_hwinds],\
#                        'o',ms='4',c='k',label='high wind azimuths')
#            
#            shp_raw = map.plot(xx_shp,yy_shp,c='darkgreen',zorder=6,linewidth=4.,label='selected raw\n eye shape')
#            #map.plot(xx_,yy_rmw,c='maroon',ls='--',lw=2,label='RMW')
#            shp_smt = map.plot(xx_shp_sm,yy_shp_sm,c='lime',zorder=5,linewidth=12.,alpha=0.5,label='smooth eye\n shape')
#            #map.plot(xx_rmw_sm,yy_rmw_sm,c='yellow',lw=1.5)
#            handles = [tc_center[0],shp_cnts[0],mpl.lines.Line2D([0], [0], color='k', lw=4),shp_raw[0],shp_smt[0]]
#            labels = ['TC center','eye shape contours\n before selection','high wind azimuths','selected raw\n eye shape',\
#                      'smooth eye\n shape']
#            
#            plt.legend(handles,labels,loc='lower left',ncol=2,fontsize=fs_leg)
#            
#            divider = make_axes_locatable(ax1)
#            cax = divider.append_axes("right", size = "2%", pad=0.1)
#            cbar = mpl.colorbar.ColorbarBase(cax, cmap=cm_cyc, ticks = (np.arange(0,80,10)/float(70)),extend='both')
#            cbar.set_ticklabels(['%2d' %(ii) for ii in np.arange(0,80,10)])
#            cbar.ax.set_ylabel('Wind Speed ($m.s^{-1}$)',fontsize=fs_lab)
#            #plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/shape_extract_nolegend.png',dpi=200)
#            
#            
#            radial_profile = windspd_pol.mean(axis=1)
#            radial_profile_ic = np.ma.copy(radial_profile)
#            radial_profile_nc = np.ma.copy(radial_profile)
#            radial_profile_ic.mask[radial_profile_ic.argmax()::]=True
#            radial_profile_ic.mask[np.gradient(radial_profile_ic)<0]=True
#            radial_profile_ic.mask[np.gradient(radial_profile_ic)<np.ma.min(np.gradient(radial_profile_ic))+0.2*(np.ma.max(np.gradient(radial_profile_ic))-np.ma.min(np.gradient(radial_profile_ic)))]=True
#            if len(np.where(radial_profile_ic[0:np.gradient(radial_profile_ic).argmax()].mask)[0])>0:
#                radial_profile_ic.mask[0:np.max(np.where(radial_profile_ic[0:np.gradient(radial_profile_ic).argmax()].mask)[0])] = True
#            radial_profile_ic.mask[np.isnan(radial_profile_ic)]=True
#            radial_profile_ic.mask[radial_profile_ic.argmax()::]=True
#            radial_profile_nc.mask[0:radial_profile_nc.argmax()]=True
#            radial_profile_nc.mask[np.gradient(radial_profile_nc)>0]=True
#            radial_profile_nc.mask[(radius/rmw_avg)>3*(radius/rmw_avg)[radial_profile.argmax()]]=True
#            radial_profile_nc_msk = radial_profile_nc.mask
#            
#            ax2 = fig.add_subplot(gs[0:2,1:2])
#            ax2.plot((radius/rmw_avg),radial_profile,c='k',lw=4,zorder=0,label='mean profile')
#            ax2.plot((radius/rmw_avg),radial_profile_ic,c='limegreen',lw=3,label='eyewall profile',zorder=2)
#            ax2.plot((radius/rmw_avg),radial_profile_nc,c='r',lw=3,label='near-core profile',zorder=2)
#            ax2.axvspan(0,(radius/rmw_avg)[radial_profile_ic.argmin()],color='b',alpha=0.3,label='eye area')
#            ax2.axvspan((radius/rmw_avg)[radial_profile_ic.argmin()],(radius/rmw_avg)[radial_profile_ic.argmax()],color='limegreen',alpha=0.3,label='eyewall area')
#            ax2.axvspan((radius/rmw_avg)[radial_profile.argmax()],3*(radius/rmw_avg)[radial_profile.argmax()],color='r',alpha=0.3,label='near-core area')
#            ax2.set_xlim((0,5))
#            #ax2.plot(azim,rshp_m,c='k',lw=1,label='raw')
#            ax2.set_xlabel('Normalized Radius',fontsize=fs_lab)
#            ax2.set_ylabel('Wind Speed ($m.s^{-1}$)',fontsize=fs_lab)
#            #ax2.annotate('Radius of Max. Wind speed \nradial gradient (i.e. eye shape, km)',xy=(0.02, 0.96),xycoords='axes fraction',ha='left',va='top',bbox=dict(facecolor='w',alpha=0.6))
#            plt.grid(True)
#            plt.legend(loc='lower right',ncol=2,fontsize=fs_leg)
#            
#            
#            ax3 = fig.add_subplot(gs[0:1,2:3])
#            ax3.plot(azim,rshp_m_smth,c='lime',lw=8,alpha=0.5,label='smooth')
#            ax3.plot(azim,rshp_m,c='darkgreen',lw=3,label='raw')
#            ax3.set_xlabel('Azimuth (degrees)',fontsize=fs_lab)
#            ax3.set_ylabel('Eye Shape \nRadius (km)',fontsize=fs_lab)
#            #ax2.annotate('Radius of Max. Wind speed \nradial gradient (i.e. eye shape, km)',xy=(0.02, 0.96),xycoords='axes fraction',ha='left',va='top',bbox=dict(facecolor='w',alpha=0.6))
#            plt.grid(True)
#            plt.legend(loc='upper left',fontsize=fs_leg)
#            
#            ax4 = fig.add_subplot(gs[1:2,2:3])
#            ax4.stem(freq,fft_shp,'k',basefmt=' ')
#            ax4.fill_between(freq,fft_shp,color='k',alpha=0.3)
#            ax4.plot(freq,fft_shp,'o',mec='k',mfc='r')
#            ax4.set_xticks(np.arange(0,20,2))
#            ax4.set_xlabel('Frequency (i.e. WN)',fontsize=fs_lab)
#            ax4.set_ylabel('Spectral Energy',fontsize=fs_lab)
#            ax4.set_xlim((0,15))
#            plt.grid(True)
#            #plt.legend(loc='upper left')
#            #
#            #ax4 = fig.add_subplot(gs[1:2,3:5])
#            #ax4.plot(azim,yslp_1,c='k',label='raw')
#            #ax4.plot(azim,yslp_flt_1,c='c',label='smooth')
#            #ax4.set_xlabel('Azimuth (degrees)')
#            #ax4.set_ylabel('$dV/dR_{AZ}$')
#            ##ax2.annotate('Radius of Max. Wind speed \nradial gradient (i.e. eye shape, km)',xy=(0.02, 0.96),xycoords='axes fraction',ha='left',va='top',bbox=dict(facecolor='w',alpha=0.6))
#            #plt.grid(True)
#            #plt.legend(loc='upper left')
#            #
#            #ax5 = fig.add_subplot(gs[1:2,5:7])
#            #ax5.stem(freq,fft_yslp_1,'k',basefmt=' ')
#            #ax5.fill_between(freq,fft_yslp_1,color='k',alpha=0.3)
#            #ax5.plot(freq,fft_yslp_1,'o',mec='k',mfc='r')
#            #ax5.set_xticks(np.arange(0,20,2))
#            #ax5.set_xlabel('Frequency (i.e. WN)')
#            #ax5.set_ylabel('Spectral Energy')
#            #ax5.set_xlim((0,15))
#            #plt.grid(True)
#            #plt.legend()
#            plt.subplots_adjust(hspace=0.5,wspace = 0.5)
#            plt.tight_layout()
#            
#            plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/shape_extraction_'+ncfl.split('/')[-1]+'.png',dpi=200)

#%%
#
#fig,ax = plt.subplots(figsize=(10,10))
#gs = mpl.gridspec.GridSpec(nrows=2,ncols=6)
#plt.axis('off')
#ax1 = fig.add_subplot(gs[0:2,0:2])
#map = def_map(lon_eye,lat_eye,0.2,0.2)
#def_map_objects(map,4,4,tickfontsize=10)
#xx,yy = map(lon_pol,lat_pol)
#xx_shp,yy_shp = map(locs_smth[0][0],locs_smth[0][1])
#xx_cnt_shp,yy_cnt_shp = np.transpose(np.array([map(lons_cnt_shp[ii],lats_cnt_shp[ii]) for ii in range(0,len(lons_cnt_shp))]),(1,0,2))
#
#wndfield = map.contourf(xx,yy,windspd_pol,int(np.floor((np.max(windspd_pol)-np.min(windspd_pol)))),cmap=cm_cyc,zorder=1)
#map.contour(xx,yy,windspd_pol,10,colors='dimgrey',linewidths=0.2,zorder=2)
#
#divider = make_axes_locatable(ax1)
#cax = divider.append_axes("right", size = "2%", pad=0.1)
#cbar = mpl.colorbar.ColorbarBase(cax, cmap=cm_cyc, ticks = (np.arange(0,80,10)/float(70)),extend='both')
#cbar.set_ticklabels(['%2d' %(ii) for ii in np.arange(0,80,10)])
#cbar.ax.set_ylabel('Wind Speed ($m.s^{-1}$)',fontsize=14)
#
#avg_prof = windspd_pol.mean(axis=1)
#radius_scaled = radius/radius[windspd_pol.mean(axis=1).argmax()]
#radius_vector_km = haversine(lon_eye,lat_eye,lon_eye+radius,lats_eye+radius*0)
#rmw_wn0 = radius_vector_km[avg_prof.argmax()]
#rad_scaled = radius_vector_km/rmw_wn0
#radius_km_scaled = interp.griddata(rad_scaled,radius_vector_km,radius_scaled,'linear')
#
#radial_prof_ic = np.ma.copy(avg_prof)
#radial_prof_nc = np.ma.copy(avg_prof)
#radial_prof_ic.mask[radial_prof_ic.argmax()::]=True
#radial_prof_ic.mask[np.gradient(radial_prof_ic)<0]=True
#radial_prof_ic.mask[np.gradient(radial_prof_ic)<np.ma.min(np.gradient(radial_prof_ic))+0.2*(np.ma.max(np.gradient(radial_prof_ic))-np.ma.min(np.gradient(radial_prof_ic)))]=True
#if len(np.where(radial_prof_ic[0:np.gradient(radial_prof_ic).argmax()].mask)[0])>0:
#    radial_prof_ic.mask[0:np.max(np.where(radial_prof_ic[0:np.gradient(radial_prof_ic).argmax()].mask)[0])] = True
#radial_prof_ic.mask[np.isnan(radial_prof_ic)]=True
#radial_prof_ic.mask[radial_prof_ic.argmax()::]=True
#
#radial_prof_nc.mask[0:radial_prof_nc.argmax()]=True
#radial_prof_nc.mask[np.gradient(radial_prof_nc)>0]=True
#radial_prof_nc.mask[radius_scaled>3*radius_scaled[avg_prof.argmax()]]=True
#radial_prof_nc_msk = radial_prof_nc.mask
#radial_prof_nc_smth = np.ma.array(smth_butter(radial_prof_nc,3,0.1),mask=radial_prof_nc_msk)
#comp_chavas = (radial_prof_ic[np.max(np.where(radial_prof_ic.mask==False)[0])]-radial_prof_ic[np.min(np.where(radial_prof_ic.mask==False)[0])])/\
#(radius_km_scaled[np.max(np.where(radial_prof_ic.mask==False)[0])]-radius_km_scaled[np.min(np.where(radial_prof_ic.mask==False)[0])])-\
#avg_prof.max()/radius_km_scaled[avg_prof.argmax()]
#
#ax2 = fig.add_subplot(gs[0:2,2:6])
#ax2.plot(radius_scaled,avg_prof)
#ax2.plot([0,1],[0,windspd_pol.mean(axis=1).max()])
#ax2.set_xlim((0,3))
#ax2.plot(radius_scaled,avg_prof,c='k',lw=4)
#ax2.plot(radius_scaled,radial_prof_ic,c='y',lw=3,label='eyewall profile')
#ax2.plot(radius_scaled,radial_prof_nc,c='r',lw=3,label='near-core profile')
#ax2.axvspan(0,radius_scaled[radial_prof_ic.argmin()],color='b',alpha=0.3,label='eye area')
#ax2.axvspan(radius_scaled[radial_prof_ic.argmin()],radius_scaled[radial_prof_ic.argmax()],color='y',alpha=0.3,label='eyewall area')
#ax2.axvspan(radius_scaled[avg_prof.argmax()],3*radius_scaled[avg_prof.argmax()],color='r',alpha=0.3,label='near-core area')
#
##plt.plot([r_eye_0[ii],r_eye_1[ii]],[V_eye_0[ii],V_eye_1[ii]],c='blue')
#
##plt.plot([0,radius_scaled[avg_prof.argmax()]],[0,np.max(avg_prof)],c='fuchsia',label='Rankine approx.')
#ax2.legend(loc='lower right',fontsize='large')
#ax2.set_xlim((0,3.2*radius_scaled[avg_prof.argmax()]))
#ax2.set_xlabel('Radius (km)')
#ax2.set_ylabel('Azimuthally-averaged Wind Speed ($m.s^{-1}$)')
#ax2.set_ylim((0,np.max(avg_prof)+5))
#plt.grid(True)
#
#plt.tight_layout()
#
#
#
#map.plot(xx_cnt_shp[0],yy_cnt_shp[0],c='midnightblue',zorder=5,lw=0.8,label='eye shape contours\n before selection')
#[map.plot(xx_cnt_shp[ii],yy_cnt_shp[ii],c='midnightblue',zorder=5,lw=0.8) for ii in range(1,len(xx_cnt_shp))]
#
#
##%%
#
#fig,ax = plt.subplots(figsize=(10,10))
#gs = mpl.gridspec.GridSpec(nrows=4,ncols=4)
#plt.axis('off')
#ax1 = fig.add_subplot(gs[0:4,0:4])
#map = def_map(el_wr[0][0],el_wr[0][1],0.3,0.3)
#def_map_objects(map,5,5,tickfontsize=10)
#
#xx,yy = map(lon_pol,lat_pol)
#xx_eye,yy_eye = map(lon_eye,lat_eye)
#xx_shp,yy_shp = map(locs[0][0],locs[0][1])
#xx_rmw,yy_rmw = map(locs[1][0],locs[1][1])
#xx_eye_el,yy_eye_el = map(el_shp[2],el_shp[3])
#windvals = [i[7][0] for i in el_wr]
#
#wndfield = map.contourf(xx,yy,windspd_pol,int(np.floor((np.max(windspd_pol)-np.min(windspd_pol)))),cmap=cm_cyc,zorder=1)
#cnts_f = map.contourf(xx,yy,windspd_pol,levels=windvals,cmap=cm_cyc,linewidths=0.2,vmin=np.min(windspd_pol),vmax = np.max(windspd_pol),zorder=0)
#cnts = map.contour(xx,yy,windspd_pol,levels=windvals,cmap=cm_cyc,linewidths=0.2,vmin=np.min(windspd_pol),vmax = np.max(windspd_pol),zorder=0)
#map.contour(xx,yy,windspd_pol,10,colors='dimgrey',linewidths=0.2,zorder=2)
#
#colors = np.array([mpl.colors.rgb2hex(ii.get_color()[0]) for ii in cnts.collections])
#for i in range(0,len(el_wr),2):
#    color = colors[i]
#    xx_sig,yy_sig = map(el_wr[i][0],el_wr[i][1])
#    xx_el,yy_el = map(el_wr[i][2],el_wr[i][3])
#    poly = Polygon(np.column_stack((xx_el,yy_el)),facecolor=color,alpha=0.3,zorder=i+2)
#    a,b,h,k,tau = el_wr[i][5]
#    xx_majax,yy_majax = map([h+a*np.cos(tau),h-a*np.cos(tau)],[k+a*np.sin(tau),k-a*np.sin(tau)])
#    xx_elcen,yy_elcen = map(h,k)
#    ax1.add_patch(poly)
#    map.plot(xx_sig,yy_sig,'--',c='k',lw=0.5,zorder=i+2)
#    map.plot(xx_sig[::15],yy_sig[::15],'o',markersize=4,mec='k',mfc=color,zorder=i+2)
#    map.plot(xx_el,yy_el,lw=3,c='k',zorder=i+2)    
#    map.plot(xx_el,yy_el,lw=2,c=color,zorder=i+2)
#    map.plot(xx_majax,yy_majax,lw=3,c='k',zorder=i+2)
#    map.plot(xx_majax,yy_majax,lw=2,c=color,zorder=i+2)
#    map.plot(xx_elcen,yy_elcen,'o',mec='k',mfc=color,zorder=i+2)
#
#divider = make_axes_locatable(ax1)
#cax = divider.append_axes("right", size = "2%", pad=0.1)
#cbar = mpl.colorbar.Colorbar(cax, cnts_f, ticks = windvals, boundaries=windvals)
#cbar.set_ticklabels(['%.2f' %(ii) for ii in windvals])
#cbar.ax.set_ylabel('Wind values for ellipse fitting ($m.s^{-1}$)',fontsize=22)
#plt.savefig('/home/datawork-cersat-public/project/shoc/scripts/figures_article/ellipse_fitting.png')
#
#
#frac_pts_ell = np.array([i[6][0] for i in el_wr])
#err_ell = np.array([i[4][0] for i in el_wr])
#angle_ell = np.array([i[5][4] for i in el_wr])*180/np.pi
#angle_ell = harmonize_orientation(angle_ell)
#error_cumul_ell = (np.max(err_ell)-err_ell)*(1-frac_pts_ell)
#
#
#fig,ax = plt.subplots(figsize=(10,10),sharex=True)
#gs = mpl.gridspec.GridSpec(nrows=3,ncols=1)
#plt.axis('off')
#ax1 = fig.add_subplot(gs[0:1,0:1])
#ax1.plot(windvals,angle_ell,'grey',zorder=1)
#ax1.scatter(windvals,angle_ell,c=colors,edgecolors='k',zorder=2,s=60)
#ax1.set_ylabel('Ellipse orientation\n(degrees north from east)')
#ax1.set_yticklabels(['%.2f' %(ii) for ii in np.linspace(np.min(angle_ell),np.max(angle_ell),4)],fontsize=15)
#ax1.set_xticklabels([])
#plt.grid(True)
#ax2 = fig.add_subplot(gs[1:2,0:1])
#ax2.plot(windvals,frac_pts_ell,'grey',zorder=1)
#ax2.scatter(windvals,frac_pts_ell,c=colors,edgecolors='k',zorder=2,s=60)
#ax2.set_ylabel('Fraction of missing \npoints for the fitting (%)')
#ax2.set_yticklabels(['%.2f' %(ii) for ii in np.linspace(np.min(frac_pts_ell),np.max(frac_pts_ell),4)],fontsize=15)
#ax2.set_xticklabels([])
#plt.grid(True)
#ax3 = fig.add_subplot(gs[2:3,0:1])
#ax3.plot(windvals,err_ell,'grey',zorder=1)
#ax3.scatter(windvals,err_ell,c=colors,edgecolors='k',zorder=2,s=60)
#ax3.set_ylabel('Mean distance between\nellipse and fitted signal (km)')
#ax3.set_yticklabels(['%.2f' %(ii) for ii in np.linspace(np.min(err_ell),np.max(err_ell),4)],fontsize=15)
#ax3.set_xticks(windvals)
#ax3.set_xticklabels(['%.2f' %(ii) for ii in windvals],fontsize=15)
#plt.grid(True)
#plt.xlabel('Wind value for ellipse fitting ($m.s^{-1}$)')
#
#
#
##        for ii in range(0,np.shape(windspd_pol_cmpnts_msk)[0]/2):
##            fig = plt.figure()
##            plt.pcolormesh(x_ct,y_ct,windspd_pol_cmpnts_msk[ii],cmap = cmocean.cm.speed)
##            plt.title('WN '+str(ii))
##            plt.savefig(outpath+'plots/'+ncfl.split('/'  )[-1]+'/2D_field_WN_'+str(ii)+'_'+safe+'.png')
##            plt.close(fig)
##        
##        
##        inds = [[0,10],[0,20],[0,30],[0,40],[0,80],[0,100],[100,180],[10,50]]
##        for ii in range(0,len(inds)):
##            fig = plt.figure()
##            plt.pcolormesh(x_ct,y_ct,np.sum(windspd_pol_cmpnts_msk[inds[ii][0]:inds[ii][1]],0),cmap = 'ocean')
##            plt.colorbar()
##            plt.title('WNs '+str(inds[ii][0])+' to '+str(inds[ii][1]))
##            plt.axis('equal')
##            plt.grid(True)
##            plt.savefig(outpath+'plots/'+ncfl.split('/')[-1]+'/2D_field_WNs_'+str(inds[ii][0])+'_'+str(inds[ii][1])+safe+'.png')
##            
##            plt.close(fig)
#windspd_pol_bs_cmpnts_msk = windspd_pol_bs_cmpnts.copy()
#lim_rad = 4
#if len(np.where((x_ct > lim_rad) & (y_ct > lim_rad))[0])>0:
#    r_ext,a_ext = np.where((x_ct > lim_rad) & (y_ct > lim_rad))
#    windspd_pol_bs.mask[r_ext,a_ext]=True
#    windspd_pol_bs_cmpnts_msk[:,r_ext,a_ext]=True
#fig, ax = plt.subplots(figsize=(20,10),sharex=True,sharey=True)
#plt.axis('off')
#gs = mpl.gridspec.GridSpec(nrows=2, ncols=4)
#ax0 = fig.add_subplot(gs[0:1,0:1])
#ax0.set_title('Original Wind Field')
#wndfield = ax0.contourf(x_ct,y_ct,windspd_pol_bs,int(np.floor((np.max(windspd_pol_bs)-np.min(windspd_pol_bs)))),cmap=cm_cyc,zorder=1)
#ax0.contour(x_ct,y_ct,windspd_pol_bs,10,colors='dimgrey',linewidths=0.2,zorder=2)
#ax0.arrow(0,0,5*np.cos(dir_trck),5*np.sin(dir_trck),head_width=0.4,head_length=1.5,facecolor='k')
#circle = mpl.patches.Circle((0,0),1,ls='--',lw=2,color='k',fill=False)
#ax0.add_patch(circle)
#ax0.set_xlim(left=-lim_rad,right=lim_rad)
#ax0.set_ylim(bottom=-lim_rad,top=lim_rad)
#ax0.set_xlabel('Radius/RMW')
#ax0.set_ylabel('Radius/RMW')
#divider = make_axes_locatable(ax0)
#cax = divider.append_axes("right", size = "2%", pad=0.1)
#ticks_cbar = np.linspace(np.min(windspd_pol_bs),np.max(windspd_pol_bs),5)
#cbar = mpl.colorbar.Colorbar(cax,wndfield,ticks=ticks_cbar)
##cbar.set_ticklabels(['%.2f' %(ii) for ii in windvals])
#cbar.ax.set_ylabel('Wind Speed ($m.s^{-1}$)')
#inds_plots = [1,2,3,4,5,6,7]
#for ii in [0,1,2,3,4,5,6]:
#    ax = fig.add_subplot(gs[inds_plots[ii]])
#    ax.set_title('Wave Number '+'%1d' %(ii))
#    pcol = ax.pcolormesh(x_ct,y_ct,windspd_pol_bs_cmpnts_msk[ii],cmap=cm_cyc,zorder=0)
#    ax.contour(x_ct,y_ct,windspd_pol_bs_cmpnts_msk[ii],10,colors='dimgrey',linewidths=0.2,zorder=2)
#    ax.annotate('Mean percentage of \nexplained variance \nfor r>RMW : '+'%.2f' \
#                %(np.ma.mean([powers_rad[jj,ii]/np.ma.sum(powers_rad[jj])*100 for jj in range(0,len(powers_rad))])),xy=(0.96, 0.96), \
#                xycoords='axes fraction',ha='right',va='top',bbox=dict(fc='white',alpha=0.8))
#    ax.arrow(0,0,5*np.cos(dir_trck),5*np.sin(dir_trck),head_width=0.4,head_length=1.5,facecolor='k')
#    circle = mpl.patches.Circle((0,0),1,ls='--',lw=2,color='k',fill=False)
#    ax.add_patch(circle)
#    ax.set_xlim(left=-lim_rad,right=lim_rad)
#    ax.set_ylim(bottom=-lim_rad,top=lim_rad)
#    ax.set_xlabel('Radius/RMW')
#    ax.set_ylabel('Radius/RMW')
#    divider = make_axes_locatable(ax)
#    cax = divider.append_axes("right", size = "2%", pad=0.1)
#    ticks_cbar = np.linspace(np.min(windspd_pol_bs_cmpnts_msk[ii]),np.max(windspd_pol_bs_cmpnts_msk[ii]),5)
#    cbar = mpl.colorbar.Colorbar(cax, pcol, ticks = ticks_cbar)
#    #cbar.set_ticklabels(['%.2f' %(ii) for ii in windvals])
#    cbar.ax.set_ylabel('Amplitude ($m.s^{-1}$)')
#plt.tight_layout()
#plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wn2D.png')
#
##%%
#
#left = -2
#right = 2
#bottom = -2
#top = 2
#
#fig, ax = plt.subplots(figsize=(20,6),sharex=True,sharey=True)
#plt.axis('off')
#gs = mpl.gridspec.GridSpec(nrows=4, ncols=4)
#ax0 = fig.add_subplot(gs[0:4,0:1])
#ax0.set_title('Original Wind Field')
#wndfield = ax0.contourf(x_ct,y_ct,windspd_pol_bs,int(np.floor((np.max(windspd_pol_bs)-np.min(windspd_pol_bs)))),cmap=cm_cyc,zorder=1)
#ax0.contour(x_ct,y_ct,windspd_pol_bs,10,colors='dimgrey',linewidths=0.2,zorder=2)
#ax0.arrow(0,0,5*np.cos(dir_trck),5*np.sin(dir_trck),head_width=0.4,head_length=1.5,facecolor='k')
#circle = mpl.patches.Circle((0,0),1,ls='--',lw=2,color='k',fill=False)
#ax0.add_patch(circle)
#ax0.set_xlim(left=left,right=right)
#ax0.set_ylim(bottom=bottom,top=top)
#ax0.set_xlabel('R*')
#ax0.set_ylabel('R*')
#ax0.axis('equal')
#divider = make_axes_locatable(ax0)
#cax = divider.append_axes("right", size = "2%", pad=0.1)
#ticks_cbar = np.linspace(np.min(windspd_pol_bs),np.max(windspd_pol_bs),5)
#cbar = mpl.colorbar.Colorbar(cax,wndfield,ticks=ticks_cbar)
##cbar.set_ticklabels(['%.2f' %(ii) for ii in windvals])
#cbar.ax.set_ylabel('Wind Speed ($m.s^{-1}$)')
#for k in range(0,3):
#    ax1 = fig.add_subplot(gs[0:2,k+1:k+2])
#    ax1.set_title('Wavenumber '+str(k+1))
#    wind = windspd_pol_bs_cmpnts[k+1]
#    maxval = max(np.abs(np.min(wind)),np.abs(np.max(wind)))
#    wndfield = ax1.contourf(x_ct,y_ct,wind,levels=np.linspace(-maxval,maxval,40),\
#                            vmin=-maxval,vmax=maxval,cmap=cm_cyc,zorder=1)
#    ax1.contour(x_ct,y_ct,wind,levels=[0.],colors='k',linewidths=1.5,zorder=2)
#    ax1.arrow(0,0,5*np.cos(dir_trck),5*np.sin(dir_trck),head_width=0.4,head_length=1.5,facecolor='k')
#    circle = mpl.patches.Circle((0,0),1,ls='--',lw=2,color='k',fill=False)
#    ax1.add_patch(circle)
#    ax1.set_xlim(left=left,right=right)
#    ax1.set_ylim(bottom=bottom,top=top)
#    ax1.set_xlabel('R*')
#    ax1.set_ylabel('R*')
#    ax1.axis('equal')
#    divider = make_axes_locatable(ax1)
#    cax = divider.append_axes("right", size = "5%", pad=0.1)
#    ticks_cbar = np.linspace(-maxval,maxval,5)
#    cbar = mpl.colorbar.Colorbar(cax,wndfield,ticks=ticks_cbar)
#    #cbar.set_ticklabels(['%.2f' %(ii) for ii in windvals])
#    cbar.ax.set_ylabel('Amplitude ($m.s^{-1}$)')
#    ax2 = fig.add_subplot(gs[2:3,k+1:k+2])
#    ax2.plot(radius_bs/radius_bs[windspd_pol_bs.mean(axis=1).argmax()],powers_rad[:,k+1],c='k')
#    ylims = ax2.get_ylim()
#    ax2.vlines(x=1.,ymin=ylims[0],ymax=ylims[1],linestyles='--')
#    ax2.set_ylim(ylims)
#    ax2.set_xlabel('R*')
#    ax2.set_ylabel('Amplitude')
#    ax3 = fig.add_subplot(gs[3:4,k+1:k+2])
#    ax3.plot(radius_bs/radius_bs[windspd_pol_bs.mean(axis=1).argmax()],angles_rad[:,k+1],c='k')
#    ylims = ax3.get_ylim()
#    ax3.vlines(x=1.,ymin=ylims[0],ymax=ylims[1],linestyles='--')
#    ax3.set_ylim(ylims)
#    ax3.set_xlabel('R*')
#    ax3.set_ylabel('Phase')
#plt.tight_layout()
#plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wn2D_apps.png')
#plt.close(fig)
#
#eta_levels = np.array([1.0000,0.9974,0.9948,0.9919,0.9882,0.9845,0.9801,0.9753,0.9705,0.9647,0.9587,0.9525,0.9451,0.9377,0.9294,0.9201,0.9108,0.9004,0.8897,0.8785,0.8634,0.8437,0.8135,0.7833,0.7377,0.6837,0.6327,0.5846,0.5396,0.4971,0.4570,0.4193,0.3839,0.3506,0.3193,0.2900,0.2625,0.2369,0.2128,0.1904,0.1695,0.1499,0.1316,0.1147,0.0989,0.0842,0.0706,0.0581,0.0465,0.0358,0.0259,0.0168,0.0084,0.0008,0.0000])[::-1]
#
##
#

