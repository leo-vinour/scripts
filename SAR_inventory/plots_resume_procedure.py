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
from mpl_toolkits.basemap import Basemap
import matplotlib as mpl
import matplotlib.colors as cols
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.collections import PolyCollection
#import cmocean
import matplotlib
import matplotlib.cm as cm
import matplotlib.ticker as ticker
import netCDF4 as nc4
import manga_cm
import datetime
import cmocean
from basic_functions import *
from data_process_lib import *
from extract_sar_image_info import orig_file_ref
from data_plot_lib import def_map,def_map_objects,make_cmap,plot_colourline,make_colorbar
mangacm = manga_cm.manga_cm()
import seaborn as sb
import shapely.geometry as shp
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection
import pandas as pd

import sys
import os
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/')
from data_process_lib import extract_infos_bt, basin_code_name
import subprocess
import numpy as np
import datetime
import csv
#from plot_eye_SAR_carac import plot_eye_SAR_carac
from check_box import yes_no
from extract_sst_cw import extract_sst_cw
from extract_sar_image_info import extract_sar_image_info
#from extract_shear_from_gdas import extract_shear_from_GDAS
from make_sar_database_recap import plot_recap_sar_database
import netCDF4 as nc4
from get_lists_and_bt_infos import get_lists_and_bt_infos


#%%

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

#%% 1. make file lists for L2C and L2M modes (L2M = same data at lower resolution used for several processing steps)

[s1_list,rs2_list],[s1_l2m_list,rs2_l2m_list],[cycnames_s1,cycnames_rs2],[cycnames_long_s1,cycnames_long_rs2],\
[dates_s1,dates_rs2],[basins_s1,basins_rs2],[infos_bt_s1,infos_bt_rs2] = get_lists_and_bt_infos(fls_all_stored,file_bt_ibtracs,path_bt_atcf)


outpath_gen = '/home/datawork-cersat-public/project/shoc/SAR_processing_leo/'
redo_sort=0

fl_out = '/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/recap_S1_data_from_img.txt'
process_name = proc_name_all+'/S1'

redo_mask_outliers,redo_track_eye,redo_center_eye,redo_polar_conv,redo_azim_spec,redo_fit_ellipses,redo_2D_asym_field,redo_plot_recap,\
redo_plot_life_cycle = 1,1,1,1,0,0,0,0,1

do_steps = 5

redos = [redo_mask_outliers,redo_track_eye,redo_center_eye,redo_polar_conv,redo_azim_spec,redo_fit_ellipses,redo_2D_asym_field,\
         redo_plot_recap,redo_plot_life_cycle]


#%%
do_steps = 10

imlist,infos_bt,cycnames,dos,ii_beg,ii_end = s1_l2m_list,infos_bt_s1,cycnames_s1,do_steps,'beg','end'
imlist,infos_bt,cycnames,dos,ii_beg,ii_end = rs2_list,infos_bt_rs2,cycnames_rs2,do_steps,'beg','end'

safes_plot = np.array(['S1A_EW_OWIM_CM_20190216T072052_20190216T072256_025951_02E3FF',\
                       'S1A_EW_OWIM_CM_20190329T140231_20190329T140436_026553_02F9EC'])
#safes_plot = np.array(['RS2__OWI_CM_20170804T211741_20170804T211857_50325_0B25E'])
#safes_plot = np.array(['S1A_EW_OWIM_CM_20160827T205158_20160827T205454_012791_014285'])

safes_plot = np.array(['S1A_EW_OWIM_CM_20180928T093504_20180928T093708_023897_029BC7'])
safes_plot = np.array(['S1A_EW_OWIM_CC_20180818T150300_20180818T150604_023302_0288C3'])
safes_plot = np.array(['RS2__OWI_CC_20160829T022730_20160829T023009_45455_82CF2'])
#                       'S1A_EW_OWIM_CM_20160827T205158_20160827T205454_012791_014285',\
#safes_plot = np.array(['S1A_EW_OWIM_CC_20200316T020118_20200316T020322_031694_03A788'])
imlist,infos_bt,cycnames,dos,ii_beg,ii_end = s1_l2m_list,infos_bt_s1,cycnames_s1,do_steps,'beg','end'
imlist,infos_bt,cycnames,dos,ii_beg,ii_end = rs2_list,infos_bt_rs2,cycnames_rs2,do_steps,'beg','end'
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
pos_eye_fx = [[],[]]
rmw_fx = [[],[]]
vmax_fx = [[],[]]
rmw_bt_fx = [[],[]]
vmax_bt_fx = [[],[]]
for ind in range(0,1):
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
        if rmw_bt_fx[ind]!=[]:
            rmw_bt = rmw_bt_fx[ind][0]
        lon,lat,windspd,winddir,nrcs,nd,FB_2 = open_SAR_image(ncfile,ftype='new')
        lon_l2m,lat_l2m,windspd_l2m,winddir_l2m,nrcs_l2m,nd_l2m,FB_2_l2m = open_SAR_image(imlist[i])
    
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
            if (dist_bt_img<=5):
    #                    try:
                print 'Computing mask of heterogeneity and removing outliers...'
                if dos >= 1:
                    lon,lat,windspd_raw,variables,outpath,safe=lon,lat,windspd,[nd,nrcs],outpath_gen_loc,ncfl.split('/')[-1]
                    windspd=windspd_raw.copy()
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
                    
                    lon,lat,windspd,variables,FB,lon_eye,lat_eye,rad,outpath,safe = lon,lat,windspd,[nd],FB_2,lon_eye_bt,lat_eye_bt,\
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
                    
                    [windspd_hetero_msk,nd_hetero_msk],mask_h = mask_hetero(lon,lat,windspd,[nd],FB_2,lon_eye_bt,lat_eye_bt,\
                    max(4*rmw_bt,r34_bt),outpath_gen_loc,ncfl.split('/')[-1],plot=False)
                    
                    lon,lat,lon_eye_bt,lat_eye_bt,spd,nd,rad,outpath,safe= lon,lat,lon_eye_bt,lat_eye_bt,windspd_hetero_msk,nd_hetero_msk,\
                            max(2*rmw_bt,r34_bt/2),outpath_gen_loc,ncfl.split('/')[-1]
                    
                    dist_search_1 = rad
    
                    var = spd
                    i_close,j_close = np.where((haversine(lon,lat,lon_eye_bt,lat_eye_bt)<=dist_search_1))
                    var_no_outl = var.copy()
                    var_no_outl[var_no_outl.mask==True] = np.nan
                    var_no_outl[np.where(var>=np.nanquantile(var_no_outl[i_close,j_close],1.-200./np.size(var_no_outl)))] = np.nan
            
                    i_hwind,j_hwind = np.ma.where((var_no_outl >= np.nanquantile(var_no_outl[haversine(lon,lat,lon_eye_bt,lat_eye_bt)<=dist_search_1],0.9)) & \
                                                  (haversine(lon,lat,lon_eye_bt,lat_eye_bt)<=dist_search_1))
                    i_eye_h = int(np.floor(np.ma.mean(i_hwind)))
                    j_eye_h = int(np.floor(np.ma.mean(j_hwind)))
                    lon_eye_hwnd = lon[i_eye_h,j_eye_h]
                    lat_eye_hwnd = lat[i_eye_h,j_eye_h]
            
                    dist_search_2 = max(rad/2,1.5*haversine(lon_eye_hwnd,lat_eye_hwnd,lon_eye_bt,lat_eye_bt))
            
                    lon_eye,lat_eye,i_lwind,j_lwind,n_iter,lons_eye,lats_eye = proc_research_eye(lon,lat,spd,lon_eye_hwnd,lat_eye_hwnd,dist_search_2)
                    i_iter = 0
            
                    locs_eye_proc = [[lon_eye,lat_eye,lons_eye,lats_eye,dist_search_2]]
    
                    while(min(haversine(lon_eye,lat_eye,lon_eye_hwnd,lat_eye_hwnd),haversine(lon_eye,lat_eye,lon_eye_bt,lat_eye_bt))>rad/2):
                        i_iter+=1
                        if i_iter > 10:
                            lon_eye,lat_eye = lon_eye_bt,lat_eye_bt
                            break
                        dist_search_2 = dist_search_2*0.8
                        lon_eye,lat_eye,i_lwind,j_lwind,n_iter,lons_eye,lats_eye = proc_research_eye(lon,lat,spd,lon_eye_hwnd,lat_eye_hwnd,dist_search_2)
                        locs_eye_proc.append([lon_eye,lat_eye,lons_eye_sch,lats_eye_sch,dist_search_2])
                    msk_hwind = spd*0
                    msk_lwind = spd*0
                    msk_hwind[np.ma.where(haversine(lon,lat,lon_eye_bt,lat_eye_bt)<=dist_search_1)]=1
                    msk_lwind[np.ma.where(haversine(lon,lat,lon_eye_hwnd,lat_eye_hwnd)<=dist_search_2)]=1
    
                    
                    lon_eye_old,lat_eye_old,error_flag_tracking = track_eye_sar(lon,lat,lon_eye_bt,lat_eye_bt,windspd_hetero_msk,\
                    max(2*rmw_bt,r34_bt/2),outpath_gen_loc,ncfl.split('/')[-1],redo=redos[1])
                    
                    [windspd,nd,nrcs],mask_h = mask_hetero(lon,lat,windspd,[nd,nrcs],FB_2,lon_eye_old,lat_eye_old,\
                    max(2*rmw_bt,r34_bt/2),outpath_gen_loc,ncfl.split('/')[-1],plot=False)
                    
                    windspd_l2m = interp.griddata((np.indices(np.shape(windspd_l2m))[0][~windspd_l2m.mask].ravel(),\
                                                   np.indices(np.shape(windspd_l2m))[1][~windspd_l2m.mask].ravel()),\
                                                   windspd_l2m[~windspd_l2m.mask].ravel(),(np.indices(np.shape(windspd_l2m))[0],\
                                                   np.indices(np.shape(windspd_l2m))[1]),'nearest')
                print 'Re-centering eye...'
                if dos >= 3:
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
                        hetero_ratio = 1-np.mean(FB_2)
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
                                            [windspd,FB_2],outpath_gen_loc,ncfl.split('/')[-1],'nearest',redo=redos[3],plot=True)
                            rimw = RiMW_SAR(lon_eye,lat_eye,radius,azim,windspd_pol)
                        except:
                            lon_pol,lat_pol,[windspd_pol,FB_pol] = cart2pol_sar(radius,azim,lon_eye,lat_eye,lon,lat,dir_trck_bt, \
                                            [windspd,FB_2],outpath_gen_loc,ncfl.split('/')[-1],'nearest',redo=1,plot=True)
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
            msk_radius_hwnd = spd*0
            msk_radius_lwnd = spd*0
            msk_radius_hwnd[np.ma.where(haversine(lon,lat,lon_eye_bt,lat_eye_bt)<=dist_search_1)]=1
            msk_radius_lwnd[np.ma.where(haversine(lon,lat,lon_eye_hwnd,lat_eye_hwnd)<=dist_search_2)]=1
            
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

#%%
fig,ax = plt.subplots(figsize=(7,5*float((lat.max()-lat.min())/(lon.max()-lon.min()))))

nrcs_plt=ax.contourf(nrcs.data,cmap='Greys',locator=ticker.LogLocator(),levels = np.linspace(nrcs.min(),nrcs.max(),300))
ax.contour(nrcs,colors='k',alpha=0.5,linewidths=0.4,levels=np.linspace(nrcs.min(),nrcs.max(),30))
ax.set_xlabel('Range',fontsize=16)
ax.set_ylabel('Azimuth',fontsize=16)
plt.axis('equal')

cbar = make_colorbar(nrcs_plt,ax)
cbar.ax.set_ylabel('Normalized Radar Cross Section',fontsize=14)
ticks_cbar = cbar.get_ticks()
cbar.set_ticklabels(['%.3f' %(tck) for tck in ticks_cbar])
fig.tight_layout()
plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/nrcs_'+ncfl.split('/')[-1]+'.png',dpi=200)
plt.close(fig)

fig,ax = plt.subplots(figsize=(5,5))
map = def_map(lon_eye,lat_eye,4.,4.)
def_map_objects(map,5,5)
xx,yy = map(lon,lat)
xx_eye,yy_eye = map(lon_eye,lat_eye)
xx_bt,yy_bt = map(lons_bt,lats_bt)

ax.set_xlabel('Longitude ($^{\circ}$)',fontsize=10,labelpad=30)
ax.set_ylabel('Latitude ($^{\circ}$)',fontsize=10,labelpad=45)
wind_plt=ax.contourf(xx,yy,windspd,cmap=cm_cyc,levels=np.linspace(windspd.min(),windspd.max(),50))
#ax.contour(xx,yy,windspd,colors='k',linewidths=0.1,levels=np.linspace(0,65,20))
#center=ax.scatter(xx_eye,yy_eye,s=60,alpha=0.6,marker='X',c='darkred',edgecolors='k')
#track=plot_track(xx_bt,yy_bt,winds_bt,map)
#ax.legend((center,track[0]),('extracted center','best-track'))
cbar = make_colorbar(wind_plt,ax)
cbar.ax.set_ylabel('Wind Speed (m/s)',fontsize=10)
fig.tight_layout()

plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wind_field_'+ncfl.split('/')[-1]+'.png',dpi=400)
plt.close(fig)

fig,ax = plt.subplots(figsize=(7,5*float((lat.max()-lat.min())/(lon.max()-lon.min()))))
map = def_map(lon,lat,0.5,0.5)
def_map_objects(map,5,5)
xx,yy = map(lon,lat)
xx_eye,yy_eye = map(lon_eye,lat_eye)
xx_bt,yy_bt = map(lons_bt,lats_bt)

ax.set_xlabel('Longitude ($^{\circ}$)',fontsize=16,labelpad=30)
ax.set_ylabel('Latitude ($^{\circ}$)',fontsize=16,labelpad=45)
wind_grd = np.sqrt(np.gradient(windspd_raw,axis=0)**2+np.gradient(windspd_raw,axis=1)**2)
wind_grd.mask[wind_grd>500]=True
wind_grd.mask[wind_grd==0.]=True
wind_plt=ax.contourf(xx,yy,wind_grd,cmap='Greys',norm=mpl.colors.LogNorm(vmin=wind_grd.min(),vmax=wind_grd.max()))#,levels=np.linspace(wind_grd.min(),wind_grd.max(),50))
cn=ax.contour(xx,yy,FB,colors='red',linewidths=0.1,levels=[0.,0.5,1.])
cs=ax.contourf(xx,yy,FB,colors='None',linewidths=0.,levels=[0.,0.5,1.,1.5],hatches=[None,'//',None,None])
for i, collection in enumerate(cs.collections):
    collection.set_edgecolor('red')
handles=[[cn.collections[0],cs.collections[0]]]
labels=['Heterogeneity mask']
#ax.legend(handles,labels,loc='upper right')
#center=ax.scatter(xx_eye,yy_eye,s=60,alpha=0.6,marker='X',c='darkred',edgecolors='k')
#track=plot_track(xx_bt,yy_bt,winds_bt,map)
#ax.legend((center,track[0]),('extracted center','best-track'))
cbar = make_colorbar(wind_plt,ax)
cbar.ax.set_ylabel('Wind Speed Gradient',fontsize=14)
#ticks_cbar = cbar.get_ticks()
#cbar.set_ticklabels(['%.3f' %(tck) for tck in ticks_cbar])
fig.tight_layout()

plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wind_field_raw_'+ncfl.split('/')[-1]+'.png',dpi=400)
plt.close(fig)

#%%
fig,ax = plt.subplots(figsize=(10,10))

xlim = 1.5
#for azim in range(0,360,10):
azimuth=320
elev=np.linspace(40,70,36)[azimuth/10]
plt.axis('off')

axes = fig.gca(projection ='3d')
axes.pbaspect = [1.,1.,0.3]
#axes.contour(lon,lat,nanwindspd)
nanwindspd = np.copy(windspd.data)
nanwindspd[windspd.mask] = np.nan
nanwindspd[(lon>lon_eye+xlim)|(lon<lon_eye-xlim)|(lat>lat_eye+xlim)|(lat<lat_eye-xlim)] = np.nan
nanwindspd_pol = np.copy(windspd_pol.data)
nanwindspd_pol[windspd_pol.mask] = np.nan
nanwindspd_pol[(lon_pol>lon_eye+xlim)|(lon_pol<lon_eye-xlim)|(lat_pol>lat_eye+xlim)|(lat_pol<lat_eye-xlim)] = np.nan

area_in_rmw = (haversine(lon_pol,lat_pol,lon_eye,lat_eye)>haversine(locs_smth[1][0],locs_smth[1][1],lon_eye,lat_eye))
area_in_3rmw = (haversine(lon_pol,lat_pol,lon_eye,lat_eye)<3*haversine(locs_smth[1][0],locs_smth[1][1],lon_eye,lat_eye))
windspd_pol_in_ew = np.ma.copy(windspd_pol)
windspd_pol_in_ew.mask[area_in_rmw] = True
windspd_pol_in_ew.mask[np.ma.indices(windspd_pol_in_ew.shape)[0]<windspd_pol_in_ew.argmin(axis=0)] = True
windspd_pol_ew = np.ma.copy(windspd_pol_in_ew)
windspd_pol_ew.mask[np.ma.indices(windspd_pol_in_ew.shape)[0]>np.gradient(np.gradient(windspd_pol_ew,axis=0),axis=0).argmax(axis=0)] = True
windspd_pol_ew.mask[np.ma.indices(windspd_pol_in_ew.shape)[0]<np.gradient(np.gradient(windspd_pol_ew,axis=0),axis=0).argmin(axis=0)] = True
windspd_pol_ew[windspd_pol_ew.mask] = np.nan
windspd_pol_ew = windspd_pol_ew.data
windspd_pol_ew[(lon_pol>lon_eye+xlim)|(lon_pol<lon_eye-xlim)|(lat_pol>lat_eye+xlim)|(lat_pol<lat_eye-xlim)] = np.nan
windspd_pol_nc = np.ma.copy(windspd_pol)
windspd_pol_nc.mask[~area_in_rmw] = True
windspd_pol_nc.mask[~area_in_3rmw] = True
windspd_pol_nc[windspd_pol_nc.mask] = np.nan
windspd_pol_nc = windspd_pol_nc.data
windspd_pol_nc[(lon_pol>lon_eye+xlim)|(lon_pol<lon_eye-xlim)|(lat_pol>lat_eye+xlim)|(lat_pol<lat_eye-xlim)] = np.nan

#axes.plot_surface(lon, lat, nanwindspd,vmin=windspd.min(),vmax=windspd.max(),cmap=cm_cyc) 
#axes.set_zlim((windspd.min(),windspd.max()))
X,Y,Z = lon,lat,nanwindspd
v_field = axes.contourf(X, Y, Z, 60, zdir='z',cmap='Greys',alpha=0.5,zorder=0.1)
#ew_field = axes.contour(lon_pol, lat_pol, windspd_pol_ew, 80, zdir='z',colors='y',alpha=1.,zorder=0.2,label='Eyewall Area')
#nc_field = axes.contourf(lon_pol, lat_pol, windspd_pol_nc, 1, zdir='z',colors='none',hatches='\\',zorder=0.2,label='Near-core area')
#colors=[(0.5,0,0.5,1)]
#for i, collection in enumerate(nc_field.collections):
#    collection.set_edgecolor(colors[i % len(colors)])
#for collection in nc_field.collections:
#    collection.set_linewidth(0.)
#axes.contour(X, Y, Z,15, zdir='z',cmap=cm_cyc,linewidths=1.,zorder=0.1)
#cset = axes.contourf(X, Y, Z, zdir='z', offset=-1, cmap=cm_cyc)
#cset = axes.contour(X, Y, Z, zdir='x', offset=-1, cmap=cm_cyc)
#cset = axes.contour(X, Y, Z, zdir='y', offset=1, cmap=cm_cyc)
axes.plot(lons_rmw,lats_rmw,maxwnd,zdir='z',lw=2,c='fuchsia',zorder=0.9)
axes.plot(lons_rmw_smth,lats_rmw_smth,maxwnd_flt,ls='-.',zdir='z',lw=3,c='crimson',label = 'max. wind contour',zorder=0.95)
axes.plot(lons_shp_smth,lats_shp_smth,np.array([windspd_pol[np.sqrt((lons_shp_smth-lon_pol)**2+\
        (lats_shp_smth-lat_pol)**2).argmin(axis=0)[ii],ii] for ii in range(0,len(rshp))]),lw=3,ls='-.',c='lime',zorder=0.9)
axes.plot(lons_shp,lats_shp,np.array([windspd_pol[np.sqrt((lons_shp-lon_pol)**2+\
        (lats_shp-lat_pol)**2).argmin(axis=0)[ii],ii] for ii in range(0,len(rshp))]),lw=2,c='limegreen',label='eye shape',zorder=0.9)
axes.plot(lon_pol[:,maxwnd_flt.argmax()],lat_pol[:,maxwnd_flt.argmax()],nanwindspd_pol[:,maxwnd_flt.argmax()],ls='-',\
                  c='cyan',lw=3,label='radial profile at \nmax. wind azimuth',zorder=0.95)
for az in range(0,360,10):
    if az==0:
        axes.plot(lon_pol[:,az],lat_pol[:,az],nanwindspd_pol[:,az],ls='--',\
              c='grey',lw=0.5,zorder=0.8,label='radial profiles')
    else:    
        axes.plot(lon_pol[:,az],lat_pol[:,az],nanwindspd_pol[:,az],ls='--',\
                  c='grey',lw=0.5,zorder=0.8)

#axes.plot(np.concatenate((-radius,radius)),np.concatenate((nanwindspd_pol[:,maxwnd_flt.argmax()],nanwindspd_pol[:,maxwnd_flt.argmax()+180])), zs=0, zdir='y',c='k', label='points in (x,z)')

axes.scatter(lon_pol[0,0],lat_pol[0,0],windspd_pol[0,0],marker='X',edgecolors='k',c='red',s=150,label='TC center',zorder=12)
#cset = axes.contour(X, Y, Z, zdir='x', cmap=cm_cyc)
#cset = axes.contour(X, Y, Z, zdir='y', cmap=cm_cyc)
axes.set_xlim3d((lon_eye-xlim,lon_eye+xlim))
axes.set_ylim3d((lat_eye-xlim,lat_eye+xlim))
axes.set_zlim3d((windspd.min(),windspd.max()))
axes.view_init(elev=45, azim=azimuth)
axes.set_xlabel('Longitude ($^{\circ}$)',labelpad=15)
axes.set_ylabel('Latitude ($^{\circ}$)',labelpad=15)
axes.set_zlabel('Wind Speed ($m.s^{-1}$)',labelpad=15)
plt.legend(loc='lower left')
fig.tight_layout(h_pad=1)
#cbar = make_colorbar(v_field,ax)
#cbar.ax.set_ylabel('Wind Speed (m/s)',fontsize=14)
plt.tight_layout()
plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/3D_wind_field_'+ncfl.split('/')[-1]+'azim_'+str(azimuth)+'.png',dpi=400)
plt.close(fig)

#%%

fig,ax = plt.subplots(figsize=(6,6))
fs_lab=8

gs = mpl.gridspec.GridSpec(nrows=3,ncols=2)
plt.axis('off')
ax1 = fig.add_subplot(gs[0:1,0:1])
ax1.plot(azim,rshp_m,c='k',lw=0.5)
ax1.plot(azim,rshp_m_smth,c='limegreen',lw=2.)
ax1.set_xlabel('Azimuth ($^{\circ}$)',fontsize=fs_lab)
ax1.set_ylabel('Eye shape \nradius (km)',fontsize=fs_lab)

ax2 = fig.add_subplot(gs[1:2,0:1])
ax2.plot(azim,yslp_1,c='k',lw=0.5)
ax2.plot(azim,yslp_flt_1,c='darkgreen',lw=2.)
ax2.set_xlabel('Azimuth ($^{\circ}$)',fontsize=fs_lab)
ax2.set_ylabel('Eyewall radial \ngradient \n($m.s^{-1}.km^{-1}$)',fontsize=fs_lab)

ax3 = fig.add_subplot(gs[0:1,1:2])
ax3.plot(azim,rmw_m,c='k',lw=0.5)
ax3.plot(azim,rmw_m_smth,c='crimson',lw=2.)
ax3.set_xlabel('Azimuth ($^{\circ}$)',fontsize=fs_lab)
ax3.set_ylabel('RMW \ndistribution \n(km)',fontsize=fs_lab)

ax4 = fig.add_subplot(gs[1:2,1:2])
ax4.plot(azim,maxwnd,c='k',lw=0.5)
ax4.plot(azim,maxwnd_flt,c='purple',lw=2.)
ax4.set_xlabel('Azimuth ($^{\circ}$)',fontsize=fs_lab)
ax4.set_ylabel('Max. wind \ndistribution\n ($m.s^{-1}$)',fontsize=fs_lab)

ax5 = fig.add_subplot(gs[2:3,0:2])

radial_prof = np.ma.mean(windspd_pol,axis=1)
radius_km = haversine(lon_eye,lat_eye,lon_eye+radius,lat_eye+radius)
radius_km_scaled = radius_km/radius_km[radial_prof.argmax()]
radial_prof_ic = np.ma.copy(radial_prof)
radial_prof_nc = np.ma.copy(radial_prof)
radial_prof_ic.mask[radial_prof_ic.argmax()::]=True
radial_prof_ic.mask[np.gradient(radial_prof_ic)<0]=True
radial_prof_ic.mask[np.gradient(radial_prof_ic)<np.ma.min(np.gradient(radial_prof_ic))+0.2*(np.ma.max(np.gradient(radial_prof_ic))-np.ma.min(np.gradient(radial_prof_ic)))]=True
if len(np.where(radial_prof_ic[0:np.gradient(radial_prof_ic).argmax()].mask)[0])>0:
    radial_prof_ic.mask[0:np.max(np.where(radial_prof_ic[0:np.gradient(radial_prof_ic).argmax()].mask)[0])] = True
radial_prof_ic.mask[np.isnan(radial_prof_ic)]=True
radial_prof_ic.mask[radial_prof_ic.argmax()::]=True
#grad_nc = np.ma.mean(np.gradient(radial_prof_ic)/np.gradient(radius_km_scaled))

radial_prof_nc.mask[0:radial_prof_nc.argmax()]=True
radial_prof_nc.mask[np.gradient(radial_prof_nc)>0]=True
radial_prof_nc.mask[radius_km_scaled>3*radius_km_scaled[radial_prof.argmax()]]=True
radial_prof_nc_msk = radial_prof_nc.mask
radial_prof_nc_smth = np.ma.array(smth_butter(radial_prof_nc,3,0.1),mask=radial_prof_nc_msk)

ax5.plot(radius_km,radial_prof_ic,c='orange',lw=4.,label='Eyewall wind profile')
ax5.plot(radius_km,radial_prof_nc,c='b',lw=4.,label='Near-core wind profile')
ax5.plot(radius_km,radial_prof,c='k',lw=2.,label='Average wind profile')
ax5.axvline(x=radius_km[radial_prof.argmax()],c='k',lw=1.,ls='--',label='RMW')
ax5.legend(fontsize=fs_lab-1)
ax5.set_xlabel('Radius (km)',fontsize=fs_lab)
ax5.set_ylabel('Wind Speed (m/s)',fontsize=fs_lab)

plt.tight_layout()
plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/extracted_signals_'+ncfl.split('/')[-1]+'.png',dpi=400)
plt.close(fig)

#mean_grad_nc_2.append(np.ma.mean((np.gradient(radial_prof_nc_smth)/
#np.gradient(radius_km_scaled))[0:np.nanargmin(np.abs(radius_km_scaled-2*radius_km_scaled[radial_prof_nc_smth.argmax()]))]))

