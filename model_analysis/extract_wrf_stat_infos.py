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
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/model_analysis/')
from data_process_lib import generate_MP4,comp_wrf_to_bt
import subprocess
import numpy as np
import datetime
#from plot_eye_SAR_carac import plot_eye_SAR_carac
from extract_model_info import extract_model_step_info, extract_WRF_main_props
import netCDF4 as nc4
import matplotlib
matplotlib.use('Agg')

print('IMPORT OK')
path_bt_atcf = '/home/datawork-cersat-public/archive/provider/noaa/mirrors/ftp.emc.ncep.noaa.gov/wd20vxt/hwrf-init/decks/'

update_ibtracs = False
if update_ibtracs:
    """ update IBTRACS file """
    os.system('rm /home/datawork-cersat-public/project/shoc/best_tracks/IBTrACS.ALL.v04r00.nc*')
    os.system('wget -q -P /home/datawork-cersat-public/project/shoc/best_tracks/ https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r00/access/netcdf/IBTrACS.ALL.v04r00.nc')

file_bt_ibtracs = '/home/datawork-cersat-public/project/shoc/best_tracks/IBTrACS.ALL.v04r00.nc'

files_output = '/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/'
files_model_outputs = '/home/datawork-cersat-public/project/shoc/outputs_model/'
proc_name_all = 'simus_moving_nest'
fls_model = np.array(subprocess.check_output('ls '+files_output+'*/outputs_frc_wrf*/wrfout_d03_concat_*all.nc',shell=True).split('\n')[0:-1])

time_limits = [[],[],[],[],[],[],[],[],[],[],[]] #[datetime.datetime(2018,8,17,20,0,0),datetime.datetime(2018,8,24,0,0,0)],[],[]]

#%%

generate_video_outputs = False

if generate_video_outputs :
    for file_wrf in fls_model :
        output_video = files_model_outputs+file_wrf.split('/')[-3]+'_simu.avi'
        generate_MP4(file_wrf,output_video)


#%%

generate_diag_wrf_best_track = True

basins = []
cats_bt = []
if generate_diag_wrf_best_track:
    for i in range(0,len(fls_model)) :
	print(fls_model[i])
        basin,cat_bt = comp_wrf_to_bt(fls_model[i],file_bt_ibtracs,path_bt_atcf,time_limits[i],files_model_outputs,plot=True)
        basins.append(basin)
        cats_bt.append(cat_bt)

#%% 1. make file lists for L2C and L2M modes (L2M = same data at lower resolution used for several processing steps)

cycnames = []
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
    cycnames.extend(np.repeat(fls_model[i].split('/')[-3],len(time_vect[inds])))
    basins.extend(np.repeat(basins[i],len(time_vect[inds])))
    ncfl.close()

time_steps = time_vectors


#%%

outpath_gen = '/home/datawork-cersat-public/project/shoc/model_processing_leo/'
redo_sort=0

fl_out = '/home/datawork-cersat-public/project/shoc/scripts/model_analysis/recap_WRF_data.txt'
process_name = proc_name_all+'/WRF'

redo_mask_outliers,redo_track_eye,redo_center_eye,redo_polar_conv,redo_azim_spec,redo_fit_ellipses,redo_2D_asym_field,redo_plot_recap,\
redo_plot_life_cycle = 0,1,1,1,1,1,1,1,1
do_steps = 10
redos = [redo_mask_outliers,redo_track_eye,redo_center_eye,redo_polar_conv,redo_azim_spec,redo_fit_ellipses,redo_2D_asym_field,\
         redo_plot_recap,redo_plot_life_cycle]

ii_beg=118

extract_model_step_info(model_files,time_steps,cycnames,basins,outpath_gen,process_name,redos,do_steps,ii_beg=ii_beg,ii_end='end')

