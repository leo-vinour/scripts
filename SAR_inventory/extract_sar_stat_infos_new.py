#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Mon Nov  5 08:10:05 2018

@author: Leo VINOUR

This script is the main script for extracting and storing information about the SAR images database.
1st part : make image lists
2nd part : extract best-track, SST and shear information
3rd part : Make recap plot for database information before processing
4th & 5th parts : extract information from S1 and RS2 and run script for visual assessment of processing results
6th part : store data to a text file, for statistical analysis

"""

import sys
import os
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/')
from extract_sar_image_info import extract_sar_image_info
from get_lists_and_bt_infos import get_lists_and_bt_infos


path_bt_atcf = '/home/datawork-cersat-public/archive/provider/noaa/mirrors/ftp.emc.ncep.noaa.gov/wd20vxt/hwrf-init/decks/'

update_ibtracs = False
if update_ibtracs:
    """ update IBTRACS file """
    os.system('rm /home/datawork-cersat-public/project/shoc/best_tracks/IBTrACS.ALL.v04r00.nc*')
    os.system('wget -q -P /home/datawork-cersat-public/project/shoc/best_tracks/ https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r00/access/netcdf/IBTrACS.ALL.v04r00.nc')

file_bt_ibtracs = '/home/datawork-cersat-public/project/shoc/best_tracks/IBTrACS.ALL.v04r00.nc'

fls_all_stored = ['/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/c39e79a/default/reports/shoc_dailyupdate_names/sarwingL2X/ConcatprocessOk.csv']
proc_name_all = 'mean_div_signal_for_fft_allfiles_3km'


#fls_s1_stored = ['/home/cercache/public/ftp/project/sarwing/processings/2fbc363/nesz_patch/reports/shoc_dailyupdate_names/sarwingL2X/ConcatprocessOk.csv']
#%% 1. make file lists for L2C and L2M modes (L2M = same data at lower resolution used for several processing steps)

[s1_list,rs2_list],[s1_l2m_list,rs2_l2m_list],[cycnames_s1,cycnames_rs2],[cycnames_long_s1,cycnames_long_rs2],\
[dates_s1,dates_rs2],[basins_s1,basins_rs2],[infos_bt_s1,infos_bt_rs2] = get_lists_and_bt_infos(fls_all_stored,file_bt_ibtracs,path_bt_atcf)

#%% ------------------------------------------------------------------------------------------- %%#
##  ------------------------------ SAR image information --------------------------------------  ##
##  -------------------------------------------------------------------------------------------  ##


#%% S1

outpath_gen = '/home/datawork-cersat-public/project/shoc/SAR_processing_leo/'
redo_sort=0

fl_out = '/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/recap_S1_data_from_img.txt'
process_name = proc_name_all+'/S1'

redo_mask_outliers,redo_track_eye,redo_center_eye,redo_polar_conv,redo_azim_spec,redo_fit_ellipses,redo_2D_asym_field,redo_plot_recap,\
redo_plot_life_cycle = 1,1,1,1,1,1,1,1,1
do_steps = 5
redos = [redo_mask_outliers,redo_track_eye,redo_center_eye,redo_polar_conv,redo_azim_spec,redo_fit_ellipses,redo_2D_asym_field,\
         redo_plot_recap,redo_plot_life_cycle]

SAR_infos_s1_dict = extract_sar_image_info(s1_l2m_list,infos_bt_s1,cycnames_s1,fl_out,outpath_gen,process_name,redos,do_steps,\
                                      ii_beg=52,ii_end='end',ssts=[],cws=[],ftype='new')


#%% RS2

outpath_gen = '/home/datawork-cersat-public/project/shoc/SAR_processing_leo/'
redo_sort=0

fl_out = '/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/recap_RS2_data_from_img.txt'
process_name = proc_name_all+'/RS2'


redo_mask_outliers,redo_track_eye,redo_center_eye,redo_polar_conv,redo_azim_spec,redo_fit_ellipses,redo_2D_asym_field,redo_plot_recap,\
redo_plot_life_cycle = 1,1,1,1,1,1,1,1,1
do_steps = 5
redos = [redo_mask_outliers,redo_track_eye,redo_center_eye,redo_polar_conv,redo_azim_spec,redo_fit_ellipses,redo_2D_asym_field,\
         redo_plot_recap,redo_plot_life_cycle]

SAR_infos_rs2_dict = extract_sar_image_info(rs2_l2m_list,infos_bt_rs2,cycnames_rs2,fl_out,outpath_gen,process_name,redos,do_steps,\
                                       ii_beg='beg',ii_end='end')
