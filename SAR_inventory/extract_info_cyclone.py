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
from data_process_lib import extract_infos_bt, basin_code_name
import subprocess
import numpy as np
import datetime
import csv
#from plot_eye_SAR_carac import plot_eye_SAR_carac
from check_box import yes_no
from extract_sst_cw import extract_sst_cw
from extract_sar_image_info import extract_sar_image_info
from extract_shear_from_gdas import extract_shear_from_GDAS
from make_sar_database_recap import plot_recap_sar_database
import netCDF4 as nc4


path_bt_atcf = '/home/datawork-cersat-public/archive/provider/noaa/mirrors/ftp.emc.ncep.noaa.gov/wd20vxt/hwrf-init/decks/'
file_bt_ibtracs = '/home/datawork-cersat-public/project/shoc/best_tracks/IBTrACS.ALL.v04r00.nc'

fls_stored = ['/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/cb8b2ea/cmod5n_ms1ahw+ecmwf1h/reports/shoc_2015_names/sarwingL2X/owiList_comments.txt',\
              '/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/cb8b2ea/cmod5n_ms1ahw+ecmwf1h/reports/shoc_2016_names/sarwingL2X/owiList_comments.txt',\
              '/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/cb8b2ea/cmod5n_ms1ahw+ecmwf1h/reports/shoc_2017_names/sarwingL2X/owiList_comments.txt',\
              '/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/cb8b2ea/cmod5n_ms1ahw+ecmwf1h/reports/shoc_2018_names/sarwingL2X/owiList_comments.txt']

fls_s1_stored = ['/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/97e0720/cmod5n_ms1ahw+ecmwf1h/reports/shoc_all_GRDH_names/sarwingL2X/concatReport.csv']
fls_rs2_stored = ['/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/62776b9/ecmwf3h+nesz_patch/reports/shoc_rs2_names/sarwingL2X/ConcatprocessOk.csv']

proc_name_all = 'mean_div_signal_for_fft'

#fls_s1_stored = ['/home/cercache/public/ftp/project/sarwing/processings/2fbc363/nesz_patch/reports/shoc_dailyupdate_names/sarwingL2X/ConcatprocessOk.csv']
#%% 1. make file lists for L2C and L2M modes (L2M = same data at lower resolution used for several processing steps)


s1_list = []
cycnames_s1 = []
years_s1 = []

with open(fls_s1_stored[0]) as csvfile:
    spamreader = csv.reader(csvfile)
    line_count = 0
    for row in spamreader:
        if line_count==0:
            line_count = line_count+1
        else:
            line_count = line_count+1
            file_nc = row[1]
            year = int(file_nc.split('/')[15])
            cycname = row[0].split(' ')[0]
            if cycname[2] in np.array(['0','1','2','3','4','5','6','7','8','9']):
                if len(cycname) < 8:
                    cycname = 'b'+cycname[0:2]+'0'+cycname[2::]
                else :
                    cycname = 'b'+cycname
            s1_list.append(file_nc)
            cycnames_s1.append(cycname)
            years_s1.append(year)

         
rs2_list = []
cycnames_rs2 = []
years_rs2 = []

with open(fls_rs2_stored[0]) as csvfile:
    spamreader = csv.reader(csvfile)
    line_count = 0
    for row in spamreader:
        if line_count==0:
            line_count = line_count+1
        else:
            line_count = line_count+1
            file_nc = row[0]
            year = int(file_nc.split('/')[-2].split('_')[4][0:4])
            cycname = row[1].split(' ')[0]
            if cycname[2] in np.array(['0','1','2','3','4','5','6','7','8','9']):
                if len(cycname) < 8:
                    cycname = 'b'+cycname[0:2]+'0'+cycname[2::]
                else :
                    cycname = 'b'+cycname
            rs2_list.append(file_nc)
            cycnames_rs2.append(cycname)
            years_rs2.append(year)

#
#s1_list = []
#cycnames_s1 = []
#years_s1 = []
#rs2_list = []
#cycnames_rs2 = []
#years_rs2 = []
#
#with open(fls_s1_stored[0]) as csvfile:
#    spamreader = csv.reader(csvfile)
#    line_count = 0
#    for row in spamreader:
#        if line_count==0:
#            line_count = line_count+1
#        else:
#            if row[0].split('/')[10]!='RS2':
#                line_count = line_count+1
#                file_nc = row[0]
#                year = int(file_nc.split('/')[15])
#                cycname = row[1].split(' ')[0]
#                if cycname[2] in np.array(['0','1','2','3','4','5','6','7','8','9']):
#                    if len(cycname) < 8:
#                        cycname = 'b'+cycname[0:2]+'0'+cycname[2::]
#                    else :
#                        cycname = 'b'+cycname
#                s1_list.append(file_nc)
#                cycnames_s1.append(cycname)
#                years_s1.append(year)
#            else:
#                line_count = line_count+1
#                file_nc = row[0]
#                year = int(file_nc.split('/')[-2].split('_')[4][0:4])
#                cycname = row[1].split(' ')[0]
#                if cycname[2] in np.array(['0','1','2','3','4','5','6','7','8','9']):
#                    if len(cycname) < 8:
#                        cycname = 'b'+cycname[0:2]+'0'+cycname[2::]
#                    else :
#                        cycname = 'b'+cycname
#                rs2_list.append(file_nc)
#                cycnames_rs2.append(cycname)
#                years_rs2.append(year)
            
s1_l2m_list = []

for fi in s1_list:
    try:
        cmd="""echo """ + fi + """ | sed 's/L2C/L2M/' | sed 's/CC/CM/' | xargs dirname | xargs -IPATH bash -c 'ls PATH/*-000025-*.nc'"""
        fl = subprocess.check_output(cmd,shell=True).split('\n')[0]
        s1_l2m_list.append(fl)
    except :
        s1_l2m_list.append(fi)
    
rs2_l2m_list = []

for fi in rs2_list:
    try:
        cmd="""echo """ + fi + """ | sed 's/L2C/L2M/' | sed 's/CC/CM/' | xargs dirname | xargs -IPATH bash -c 'ls PATH/*-00025-*.nc'"""
        fl = subprocess.check_output(cmd,shell=True).split('\n')[0]
        rs2_l2m_list.append(fl)
    except :
        s1_l2m_list.append(fi)


#%% --------------------------------------------------------------------------------------------- %%#
##  -----------------------  Best-track, SST and shear information ------------------------------  ##
##  ---------------------------------------------------------------------------------------------  ##

outpath_gen = '/home/datawork-cersat-public/project/shoc/SAR_processing_leo/'

nc = nc4.Dataset(file_bt_ibtracs,'r','NETCDF4')
names = np.array([''.join(line[line.mask==False].data) for line in nc.variables['name'][:]])
years = nc.variables['season'][:].data
IDs = np.array([''.join(line[0][line[0].mask==False].data) for line in nc.variables['usa_atcf_id'][:]])
IDs = np.array(['b'+ID.lower() for ID in IDs])

dates_s1 = []
cycnames_long_s1 = []
basins_s1 = []
infos_bt_s1 = []

for i in range(0,len(s1_list)):
    fl_nc = s1_list[i]
    cycname = cycnames_s1[i]
    date = datetime.datetime.strptime(fl_nc.split('/')[-2].split('_')[4],'%Y%m%dT%H%M%S')
    if cycname[0]=='b':
        i_cyc = np.where(cycname==IDs)[0]
    else:
        i_cyc = np.where((cycname==names) & (date.year==years))[0]
    if len(i_cyc)>0:
        if cycname != 'no':
            print str(i)+' : ibtracs'
            basincd,infos_bt = extract_infos_bt(cycname,date,file_bt_ibtracs,nc,i_cyc,path_bt_atcf,type_bt='ibtracs')
            basin = basin_code_name(basincd)
        else:
            basin = 'Unknown'
            infos_bt = ['Unknown']
    else:
        if cycname != 'no':
            basincd,infos_bt = extract_infos_bt(cycname,date,file_bt_ibtracs,nc,i_cyc,path_bt_atcf,type_bt='atcf')
            print str(i)+' : atcf'
            basin = basin_code_name(basincd)
        else:
            basin = 'Unknown'
            infos_bt = ['Unknown']
    if infos_bt['PRES']<0 :
        if cycname != 'no':
            basincd,infos_bt = extract_infos_bt(cycname,date,file_bt_ibtracs,nc,i_cyc,path_bt_atcf,type_bt='atcf')
            print str(i)+' : atcf'
            basin = basin_code_name(basincd)
        else:
            basin = 'Unknown'
            infos_bt = ['Unknown']
    cycnames_long_s1.append(cycname+'_'+basincd+'_'+str(date.year))
    dates_s1.append(datetime.datetime.strftime(date,'%Y/%m/%d, %H:%M:%S'))
    basins_s1.append(basin)
    infos_bt_s1.append(infos_bt)

dates_rs2 = []
cycnames_long_rs2 = []
basins_rs2 = []
infos_bt_rs2 = []

for i in range(0,len(rs2_list)):
    fl_nc = rs2_list[i]
    cycname = cycnames_rs2[i]
    date = datetime.datetime.strptime(fl_nc.split('/')[-2].split('_')[4],'%Y%m%dT%H%M%S')
    if cycname[0]=='b':
        i_cyc = np.where(cycname==IDs)[0]
    else:
        i_cyc = np.where((cycname==names) & (date.year==years))[0]
    if len(i_cyc)>0:
        if cycname != 'no':
            print str(i)+' : ibtracs'
            basincd,infos_bt = extract_infos_bt(cycname,date,file_bt_ibtracs,nc,i_cyc,path_bt_atcf,type_bt='ibtracs')
            basin = basin_code_name(basincd)
        else:
            basin = 'Unknown'
            infos_bt = ['Unknown']
    else:
        if cycname != 'no':
            basincd,infos_bt = extract_infos_bt(cycname,date,file_bt_ibtracs,nc,i_cyc,path_bt_atcf,type_bt='atcf')
            print str(i)+' : atcf'
            basin = basin_code_name(basincd)
        else:
            basin = 'Unknown'
            infos_bt = ['Unknown']
    if infos_bt['PRES']<0 :
        if cycname != 'no':
            basincd,infos_bt = extract_infos_bt(cycname,date,file_bt_ibtracs,nc,i_cyc,path_bt_atcf,type_bt='atcf')
            print str(i)+' : atcf'
            basin = basin_code_name(basincd)
        else:
            basin = 'Unknown'
            infos_bt = ['Unknown']   
    cycnames_long_rs2.append(cycname+'_'+basincd+'_'+str(date.year))
    dates_rs2.append(datetime.datetime.strftime(date,'%Y/%m/%d, %H:%M:%S'))
    basins_rs2.append(basin)
    infos_bt_rs2.append(infos_bt)

nc.close() 

process_name = proc_name_all
path_out_SST = '/home/datawork-lops-siam-moawi/DATA/TC_MUR_SST/'
path_out_saves_s1 = '/home/datawork-cersat-public/project/shoc/SAR_processing_leo/'+process_name+'/S1/data/'
path_out_saves_rs2 = '/home/datawork-cersat-public/project/shoc/SAR_processing_leo/'+process_name+'/RS2/data/'

sst_cur_s1,sst_CW_s1 = extract_sst_cw('S1',s1_list,infos_bt_s1,path_out_SST,path_out_saves_s1,redo=0)
sst_cur_rs2,sst_CW_rs2 = extract_sst_cw('RS2',rs2_list,infos_bt_rs2,path_out_SST,path_out_saves_rs2,redo=0)

path_out_GDAS = '/home/datawork-lops-siam-moawi/DATAREF/GDAS_grib/'
path_out_saves_s1 = '/home/datawork-cersat-public/project/shoc/SAR_processing_leo/'+process_name+'/S1/data/'
path_out_saves_rs2 = '/home/datawork-cersat-public/project/shoc/SAR_processing_leo/'+process_name+'/RS2/data/'

shear_s1 = extract_shear_from_GDAS(s1_list,infos_bt_s1,path_out_GDAS,path_out_saves_s1,redo=0)
shear_rs2 = extract_shear_from_GDAS(rs2_list,infos_bt_rs2,path_out_GDAS,path_out_saves_rs2,redo=0)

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
redo_plot_life_cycle = 0,0,0,0,0,0,0,0,0
do_steps = 10
redos = [redo_mask_outliers,redo_track_eye,redo_center_eye,redo_polar_conv,redo_azim_spec,redo_fit_ellipses,redo_2D_asym_field,\
         redo_plot_recap,redo_plot_life_cycle]

SAR_infos_s1_dict = extract_sar_image_info(s1_list,s1_l2m_list,infos_bt_s1,cycnames_s1,fl_out,outpath_gen,process_name,redos,do_steps,\
                                      ii_beg='beg',ii_end='end',ssts=sst_cur_s1,cws=sst_CW_s1,shears=shear_s1)

var_labels = ['MAXWIND_IMG','RMW_IMG','HETERO_RATIO','E_WN1','E_WN2','E_WN3','E_WN4','E_WN5','INT_SPEC_SHP','INT_SPEC_RMW','INT_SPEC_R34', \
              'INT_SPEC_MW','MEAN_EYE_SLP','MAXWIND_BT','RMW_BT','TRSPD','INT_RATE', 'ACCEL','INT_PHASE','SST','CW','SHEAR','DIFF_BT_RMW', \
              'DIFF_BT_MWND']

indices_no_error = np.where(SAR_infos_s1_dict.ERROR_MESSAGE.values == 'none')[0]


fl_out = open(outpath_gen+process_name+'/'+'eye_pos_S1.txt','w')

for ii in range(0,len(SAR_infos_s1_dict)):
    if SAR_infos_s1_dict.ERROR_MESSAGE.values[ii] == 'none':
        fl_out.write(cycnames_s1[ii]+'   '+s1_list[ii].split('/')[-2]+'   ('+str(SAR_infos_s1_dict.EYE_POS.values[ii][0])+', '+str(SAR_infos_s1_dict.EYE_POS.values[ii][1])+')\n')


fl_out.close()


outfile = outpath_gen+process_name+'/'+'out_error_msgs.txt'
error_messages = SAR_infos_s1_dict.ERROR_MESSAGE.values

fl = open(outfile,'w')
for i in range(0,len(SAR_infos_s1_dict)):
    if error_messages[i]=='none':
        fl.write(s1_list[i]+';  eye position : ('+'%.3f' %(SAR_infos_s1_dict.EYE_POS.values[i][0])+', '+'%.3f' %(SAR_infos_s1_dict.EYE_POS.values[i][1])+');   BT file : '+\
                 infos_bt_s1[i]['BT_SCFILE']+'\n')
    else:
        fl.write(s1_list[i]+';  error message : '+error_messages[i]+';  BT file : '+infos_bt_s1[i]['BT_SCFILE']+'\n')

fl.close()


if redo_sort == 1:


    no_keep = np.zeros_like(np.arange(0,len(s1_list)))
    bad_processing = np.zeros_like(np.arange(0,len(s1_list)))
    double_eyes = np.zeros_like(np.arange(0,len(s1_list)))
    eye_vortices = np.zeros_like(np.arange(0,len(s1_list)))
    stat_db = np.zeros_like(np.arange(0,len(s1_list)))
    
    for i in range(0,len(s1_list)):
        path_save = outpath_gen+process_name+'/'+'plots/'
        nc_s1 = '/'.join(s1_list[i].split('/')[0:-1])
        if os.path.isfile(path_save+nc_s1.split('/')[-1]+'/recap_extractions_'+nc_s1.split('/')[-1]+'.png'):
            flimg = path_save+nc_s1.split('/')[-1]+'/recap_extractions_'+nc_s1.split('/')[-1]+'.png'
            if yes_no(flimg,'statistical analysis OK ?'):
                stat_db[i]=1.
            else:
                bad_processing[i]=1.
    
    stat_db = np.ones_like(np.arange(0,len(s1_list)))
    stat_db[(no_keep==1) | (bad_processing==1)]=0
    inds_selected_s1 = np.zeros_like(np.arange(0,len(s1_list)))
    inds_selected_s1[indices_no_error] = 1
    inds_selected_s1[stat_db==0] = 0

else:
    
    no_keep = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, \
                        0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, \
                        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, \
                        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, \
                        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, \
                        0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, \
                        0, 0, 0, 0, 0, 0, 1])
    bad_processing = np.array([0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1,\
                               0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0,\
                               0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0,\
                               0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0,\
                               0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0,\
                               0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1,\
                               0, 0, 0, 0, 1, 0, 0])
    double_eyes = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
          0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0,
          0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
          0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
          0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0,
          0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
          0, 0, 0, 0, 0, 0, 1])
    eye_vortices = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
          1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0,
          0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1,
          1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1,
          0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0,
          0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0,
          0, 1, 0, 0, 0, 0, 0])

    stat_db = np.ones_like(np.arange(0,len(s1_list)))
    stat_db[(no_keep==1) | (bad_processing==1)]=0
    inds_selected_s1 = np.zeros_like(np.arange(0,len(s1_list)))
    inds_selected_s1[indices_no_error] = 1
    inds_selected_s1[stat_db==0] = 0



outfile0 = outpath_gen+process_name+'/'+'files_rejected.txt'
outfile1 = outpath_gen+process_name+'/'+'files_bad_processing.txt'
outfile2 = outpath_gen+process_name+'/'+'files_double_eyes.txt'
outfile3 = outpath_gen+process_name+'/'+'files_eye_vortices.txt'

fl0 = open(outfile0,'w')
fl1 = open(outfile1,'w')
fl2 = open(outfile2,'w')
fl3 = open(outfile3,'w')
for i in range(0,len(SAR_infos_s1_dict)):
    path_save = outpath_gen+process_name+'/'+'plots/'
    nc_s1 = '/'.join(s1_list[i].split('/')[0:-1])
    flimg = path_save+nc_s1.split('/')[-1]+'/recap_extractions_'+nc_s1.split('/')[-1]+'.png'
    if no_keep[i]==1:
        fl0.write(s1_list[i]+';  recap file : '+flimg+';   BT file : '+infos_bt_s1[i]['BT_SCFILE']+'\n')
    if bad_processing[i]==1:
        fl1.write(s1_list[i]+';  recap file : '+flimg+');   BT file : '+infos_bt_s1[i]['BT_SCFILE']+'\n')
    if double_eyes[i]==1:
        fl2.write(s1_list[i]+';  recap file : '+flimg+');   BT file : '+infos_bt_s1[i]['BT_SCFILE']+'\n')
    if eye_vortices[i]==1:
        fl3.write(s1_list[i]+';  recap file : '+flimg+');   BT file : '+infos_bt_s1[i]['BT_SCFILE']+'\n')

fl0.close()
fl1.close()
fl2.close()
fl3.close()

#%% RS2

outpath_gen = '/home/datawork-cersat-public/project/shoc/SAR_processing_leo/'
redo_sort=0

fl_out = '/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/recap_RS2_data_from_img.txt'
process_name = proc_name_all+'/RS2'

#test_list = np.array(rs2_list)[[44,69,39,6]]

redo_mask_outliers,redo_track_eye,redo_center_eye,redo_polar_conv,redo_azim_spec,redo_fit_ellipses,redo_2D_asym_field,redo_plot_recap,\
redo_plot_life_cycle = 1,1,1,1,1,1,1,1,1
redo_mask_outliers,redo_track_eye,redo_center_eye,redo_polar_conv,redo_azim_spec,redo_fit_ellipses,redo_2D_asym_field,redo_plot_recap,\
redo_plot_life_cycle = 0,0,0,0,0,0,0,0,0
do_steps = 10
redos = [redo_mask_outliers,redo_track_eye,redo_center_eye,redo_polar_conv,redo_azim_spec,redo_fit_ellipses,redo_2D_asym_field,\
         redo_plot_recap,redo_plot_life_cycle]
i_beg = np.where(np.array(rs2_list)=='/home/cercache/public/ftp/project/sarwing/processings/0068153/ecmwf3h+nesz_patch/RS2/L2C/VV_VH/2016/191/RS2_OK99999_PK999999_DK999999_XXXX_20160709_144141_VV_VH_SGF/RS2__OWI_CC_20160709T144141_20160709T144257_44733_E08D0/rs2--owi-cc-20160709t144141-20160709t144257-44733-E08D0.nc')[0]

SAR_infos_rs2_dict = extract_sar_image_info(rs2_list,rs2_l2m_list,infos_bt_rs2,cycnames_rs2,fl_out,outpath_gen,process_name,redos,do_steps,\
                                       ii_beg='beg',ii_end='end',ssts=sst_cur_rs2,cws=sst_CW_rs2,shears=shear_rs2)

var_labels = ['MAXWIND_IMG','RMW_IMG','HETERO_RATIO','E_WN1','E_WN2','E_WN3','E_WN4','E_WN5','INT_SPEC_SHP','INT_SPEC_RMW','INT_SPEC_R34','INT_SPEC_MW','MEAN_EYE_SLP',\
              'MAXWIND_BT','RMW_BT','TRSPD','INT_RATE','ACCEL','INT_PHASE','SST','CW','SHEAR','DIFF_BT_RMW','DIFF_BT_MWND']


indices_no_error = np.where(SAR_infos_rs2_dict.ERROR_MESSAGE.values == 'none')[0]


fl_out = open(outpath_gen+process_name+'/'+'eye_pos_rs2.txt','w')

for ii in range(0,len(SAR_infos_rs2_dict)):
    if SAR_infos_rs2_dict.ERROR_MESSAGE.values[ii] == 'none':
        fl_out.write(cycnames_rs2[ii]+'   '+rs2_list[ii].split('/')[-2]+'   ('+str(SAR_infos_rs2_dict.EYE_POS.values[ii][0])+', '+str(SAR_infos_rs2_dict.EYE_POS.values[ii][1])+')\n')


fl_out.close()


outfile = outpath_gen+process_name+'/'+'out_error_msgs.txt'
error_messages = SAR_infos_rs2_dict.ERROR_MESSAGE.values

fl = open(outfile,'w')
for i in range(0,len(SAR_infos_rs2_dict)):
    if error_messages[i]=='none':
        fl.write(rs2_list[i]+';  eye position : ('+'%.3f' %(SAR_infos_rs2_dict.EYE_POS.values[i][0])+', '+'%.3f' %(SAR_infos_rs2_dict.EYE_POS.values[i][1])+');   BT file : '+\
                 infos_bt_rs2[i]['BT_SCFILE']+'\n')
    else:
        fl.write(rs2_list[i]+';  error message : '+error_messages[i]+';  BT file : '+infos_bt_rs2[i]['BT_SCFILE']+'\n')

fl.close()


if redo_sort == 1:

    no_keep = np.zeros_like(np.arange(0,len(rs2_list)))
    bad_processing = np.zeros_like(np.arange(0,len(rs2_list)))
    double_eyes = np.zeros_like(np.arange(0,len(rs2_list)))
    eye_vortices = np.zeros_like(np.arange(0,len(rs2_list)))
    stat_db = np.zeros_like(np.arange(0,len(rs2_list)))
    
    for i in range(0,len(rs2_list)):
        path_save = outpath_gen+process_name+'/'+'plots/'
        nc_rs2 = '/'.join(rs2_list[i].split('/')[0:-1])
        if os.path.isfile(path_save+nc_rs2.split('/')[-1]+'/recap_extractions_'+nc_rs2.split('/')[-1]+'.png'):
            flimg = path_save+nc_rs2.split('/')[-1]+'/recap_extractions_'+nc_rs2.split('/')[-1]+'.png'
            if yes_no(flimg,'statistical analysis OK ?'):
                stat_db[i]=1.
            else:
                bad_processing[i]=1.
    stat_db = np.ones_like(np.arange(0,len(rs2_list)))
    stat_db[(no_keep==1) | (bad_processing==1)]=0
    inds_selected_rs2 = np.zeros_like(np.arange(0,len(rs2_list)))
    inds_selected_rs2[indices_no_error] = 1
    inds_selected_rs2[stat_db==0] = 0

else:
    
    no_keep = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0,
                               0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0,
                               0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0,
                               0, 1, 0, 0, 0, 0, 0, 0, 0, 1])
    bad_processing = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0,
                               0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0,
                               0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0,
                               0, 1, 0, 0, 0, 0, 0, 0, 0, 1])
    double_eyes = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0,
                               0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0,
                               0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0,
                               0, 1, 0, 0, 0, 0, 0, 0, 0, 1])
    eye_vortices = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0,
                               0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0,
                               0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0,
                               0, 1, 0, 0, 0, 0, 0, 0, 0, 1])

    stat_db = np.ones_like(np.arange(0,len(rs2_list)))
    stat_db[(bad_processing==1) | (error_messages!='none')]=0
    inds_selected_rs2 = np.zeros_like(np.arange(0,len(rs2_list)))
    inds_selected_rs2[indices_no_error] = 1
    inds_selected_rs2[stat_db==0] = 0



outfile0 = outpath_gen+process_name+'/'+'files_rejected.txt'
outfile1 = outpath_gen+process_name+'/'+'files_bad_processing.txt'
outfile2 = outpath_gen+process_name+'/'+'files_double_eyes.txt'
outfile3 = outpath_gen+process_name+'/'+'files_eye_vortices.txt'

fl0 = open(outfile0,'w')
fl1 = open(outfile1,'w')
fl2 = open(outfile2,'w')
fl3 = open(outfile3,'w')
for i in range(0,len(SAR_infos_rs2_dict)):
    path_save = outpath_gen+process_name+'/'+'plots/'
    nc_rs2 = '/'.join(rs2_list[i].split('/')[0:-1])
    flimg = path_save+nc_rs2.split('/')[-1]+'/recap_extractions_'+nc_rs2.split('/')[-1]+'.png'
    if no_keep[i]==1:
        fl0.write(rs2_list[i]+';  recap file : '+flimg+');   BT file : '+infos_bt_rs2[i]['BT_SCFILE']+'\n')
    if bad_processing[i]==1:
        fl1.write(rs2_list[i]+';  recap file : '+flimg+');   BT file : '+infos_bt_rs2[i]['BT_SCFILE']+'\n')
    if double_eyes[i]==1:
        fl2.write(rs2_list[i]+';  recap file : '+flimg+');   BT file : '+infos_bt_rs2[i]['BT_SCFILE']+'\n')
    if eye_vortices[i]==1:
        fl3.write(rs2_list[i]+';  recap file : '+flimg+');   BT file : '+infos_bt_rs2[i]['BT_SCFILE']+'\n')

fl0.close()
fl1.close()
fl2.close()
fl3.close()


#%% saving output files


files_list_slct = np.concatenate((np.array(s1_list)[inds_selected_s1==1],np.array(rs2_list)[inds_selected_rs2==1]))
cycnames_slct = np.concatenate((np.array(cycnames_s1)[inds_selected_s1==1],np.array(cycnames_rs2)[inds_selected_rs2==1]))
dates_slct = np.concatenate((np.array(dates_s1)[inds_selected_s1==1],np.array(dates_rs2)[inds_selected_rs2==1]))
basins_slct = np.concatenate((np.array(basins_s1)[inds_selected_s1==1],np.array(basins_rs2)[inds_selected_rs2==1]))
infos_bt_slct = list(np.array(infos_bt_s1)[inds_selected_s1==1])
infos_bt_slct.extend(np.array(infos_bt_rs2)[inds_selected_rs2==1])
infos_bt_slct = np.array(infos_bt_slct)
shear_slct = np.concatenate((np.array(shear_s1)[inds_selected_s1==1],np.array(shear_rs2)[inds_selected_rs2==1]),axis=0)
sst_cur_slct = np.concatenate((np.array(sst_cur_s1)[inds_selected_s1==1],np.array(sst_cur_rs2)[inds_selected_rs2==1]),axis=0)
sst_CW_slct = np.concatenate((np.array(sst_CW_s1)[inds_selected_s1==1],np.array(sst_CW_rs2)[inds_selected_rs2==1]),axis=0)

#SAR_infos_slct = SAR_infos_slct
#SAR_infos_slct = np.array([np.array(ii) for ii in SAR_infos_slct])

process_name = proc_name_all

nb_img_slct = len(files_list_slct)

if not os.path.isdir('/home/datawork-cersat-public/project/shoc/SAR_stat_analysis/'+process_name):
    os.system('mkdir -p ' + '/home/datawork-cersat-public/project/shoc/SAR_stat_analysis/'+process_name)


fl_recap_sar_data = '/home/datawork-cersat-public/project/shoc/SAR_stat_analysis/'+process_name+'/recap_SAR_data_from_img_selected.txt'
fl_nc_sar_data = '/home/datawork-cersat-public/project/shoc/SAR_stat_analysis/'+process_name+'/recap_SAR_data_from_img_selected.nc'

maxlen_radius = max(np.max([np.shape(ii)[0] for ii in SAR_infos_s1_dict.RADIUS.values[inds_selected_s1==1]]),
               np.max([np.shape(ii)[0] for ii in SAR_infos_rs2_dict.RADIUS.values[inds_selected_rs2==1]]))
maxlen_rad_bess = max(np.max([np.shape(ii)[1] for ii in SAR_infos_s1_dict.WINDSPD_POL_CMPNTS.values[inds_selected_s1==1]]),
               np.max([np.shape(ii)[1] for ii in SAR_infos_rs2_dict.WINDSPD_POL_CMPNTS.values[inds_selected_rs2==1]]))
maxlen_t_bt = np.max([np.shape(info_bt['TIME_VECT'])[0] for info_bt in infos_bt_slct])

if os.path.isfile(fl_nc_sar_data):
    os.system('rm '+fl_nc_sar_data)


dataset = nc4.Dataset(fl_nc_sar_data,'w',format='NETCDF4')

dtype = np.dtype([('date', 'f4'),('station_name','S12')])
dataset.createDimension('cnt',nb_img_slct)
dataset.createDimension('val',1)
dataset.createDimension('tup',2)
dataset.createDimension('qdts',4)
dataset.createDimension('tt_shear',len(shear_slct[0][0]))
dataset.createDimension('az',np.shape(SAR_infos_s1_dict.AZIM.values[np.where(inds_selected_s1==1)[0][0]])[0])
dataset.createDimension('freq',np.shape(SAR_infos_s1_dict.FFTS.values[np.where(inds_selected_s1==1)[0][0]])[2])
dataset.createDimension('rad',maxlen_radius)
dataset.createDimension('rad_bess',maxlen_rad_bess)
dataset.createDimension('t_bt',maxlen_t_bt)
dataset.createDimension('nsigs',np.shape(SAR_infos_s1_dict.FFTS.values[np.where(inds_selected_s1==1)[0][0]])[1])
#dataset.createDimension('wind_ranges',np.shape(SAR_infos_s1_dict.EL_WR.values[np.where(inds_selected_s1==1)[0][0]])[0])
char_type = dataset.createCompoundType(dtype,'strunlim')


pdt_ID = dataset.createVariable('ID','S12',('cnt','val'))
cyc_name = dataset.createVariable('cycname','S12',('cnt','val'))
date = dataset.createVariable('date','S12',('cnt','val'))
basin = dataset.createVariable('basin','S12',('cnt','val'))
eye_lon_bt = dataset.createVariable('eye_lon_bt',np.float32,('cnt','val'))
eye_lat_bt = dataset.createVariable('eye_lat_bt',np.float32,('cnt','val'))
max_spd_bt = dataset.createVariable('max_spd_bt',np.float32,('cnt','val'))
cat_safsimp = dataset.createVariable('cat_safsimp','S12',('cnt','val'))
dir_trck_bt = dataset.createVariable('dir_trck_bt',np.float32,('cnt','val'))
min_pres_bt = dataset.createVariable('min_pres_bt',np.float32,('cnt','val'))
rmw_bt = dataset.createVariable('rmw_bt',np.float32,('cnt','val'))
r34_bt = dataset.createVariable('r34_bt',np.float32,('cnt','qdts'))
trspd = dataset.createVariable('trspd',np.float32,('cnt','val'))
int_rate = dataset.createVariable('int_rate',np.float32,('cnt','val'))
anticipated_int_rate = dataset.createVariable('atcp_int_rate',np.float32,('cnt','val'))
int_rate_smth = dataset.createVariable('int_rate_smooth',np.float32,('cnt','val'))
int_rate_rate_smth = dataset.createVariable('int_rate_rate_smooth',np.float32,('cnt','val'))
int_rate_pres = dataset.createVariable('int_rate_pres',np.float32,('cnt','val'))
trspd_rate = dataset.createVariable('trspd_rate',np.float32,('cnt','val'))
dtime_windpeak = dataset.createVariable('time_dist_windpeak',np.float32,('cnt','val'))
life_cycle_phase = dataset.createVariable('life_cycle_phase',np.float32,('cnt','val'))
time_vec = dataset.createVariable('time_bt','S12',('cnt','t_bt'))
int_vec = dataset.createVariable('int_vec_bt',np.float32,('cnt','t_bt'))
shear_dates = dataset.createVariable('shear_dates','S12',('cnt','tt_shear'))
shear_values = dataset.createVariable('shear_values',np.float32,('cnt','tt_shear'))
SST_R100km = dataset.createVariable('SST_R100km',np.float32,('cnt','val'))
SST_R200km = dataset.createVariable('SST_R200km',np.float32,('cnt','val'))
CW_R100km = dataset.createVariable('CW_R100km',np.float32,('cnt','val'))
CW_R200km = dataset.createVariable('CW_R200km',np.float32,('cnt','val'))

lon_eye_img = dataset.createVariable('lon_eye_img',np.float32,('cnt','val'))
lat_eye_img = dataset.createVariable('lat_eye_img',np.float32,('cnt','val'))
max_spd_img = dataset.createVariable('max_spd_img',np.float32,('cnt','val'))
maxwind_distrib = dataset.createVariable('maxwind_distrib',np.float32,('cnt','az'))
lon_pol = dataset.createVariable('lon_pol',np.float32,('cnt','rad','az'))
lat_pol = dataset.createVariable('lat_pol',np.float32,('cnt','rad','az'))
windspd_pol = dataset.createVariable('windspd_pol',np.float32,('cnt','rad','az'))
rimw = dataset.createVariable('rimw',np.float32,('cnt','val'))
rmw_img = dataset.createVariable('rmw_img',np.float32,('cnt','val'))
rmw_distrib = dataset.createVariable('rmw_distrib',np.float32,('cnt','az'))
mean_eyewall_slp_1 = dataset.createVariable('mean_eyewall_slp_1',np.float32,('cnt','val'))
mean_eyewall_slp_2 = dataset.createVariable('mean_eyewall_slp_2',np.float32,('cnt','val'))
eye_slps_1 = dataset.createVariable('eye_slps_1',np.float32,('cnt','az'))
eye_slps_2 = dataset.createVariable('eye_slps_2',np.float32,('cnt','az'))
radius = dataset.createVariable('radius_vector',np.float32,('cnt','rad'))
radial_profile = dataset.createVariable('radial_profile',np.float32,('cnt','rad'))
hetero_ratio = dataset.createVariable('hetero_ratio',np.float32,('cnt','val'))
error_msg = dataset.createVariable('error_message','S12',('cnt'))
scfl = dataset.createVariable('source_file','S12',('cnt'))

fft = dataset.createGroup('Azimuthal_Analysis')
frequencies = fft.createVariable('frequencies',np.float32,('cnt','freq'))
power_levels_WN_sigs = fft.createVariable('power_levels_WN_sigs',np.float32,('cnt','nsigs','freq'))
integral_value_sigs =  fft.createVariable('integral_value_sigs',np.float32,('cnt','nsigs'))
variance_value_sigs =  fft.createVariable('variance_value_sigs',np.float32,('cnt','nsigs'))

eye = dataset.createGroup('Eye_Properties')
center_wind = eye.createVariable('wind_value_eye_center',np.float32,('cnt'))
avg_eye_wind = eye.createVariable('average_wind_eye',np.float32,('cnt'))
var_eye_wind = eye.createVariable('variance_wind_eye',np.float32,('cnt'))
#
#ell_fitting = dataset.createGroup('Ellipse_Fitting')
#ellipse_wr_values = ell_fitting.createVariable('ellipse_wr_values',np.float32,('cnt','wind_ranges'))
#ellipse_angles_wr = ell_fitting.createVariable('ellipse_angles_wr',np.float32,('cnt','wind_ranges'))
#ellipse_angle_shp = ell_fitting.createVariable('ellipse_angle_shp',np.float32,('cnt','val'))
#ellipse_angle_rmw = ell_fitting.createVariable('ellipse_angle_rmw',np.float32,('cnt','val'))
#ellipse_npts_wr = ell_fitting.createVariable('ellipse_npts_wr',np.float32,('cnt','wind_ranges'))
#ellipse_errors_wr = ell_fitting.createVariable('ellipse_errors_wr',np.float32,('cnt','wind_ranges'))
#ellipse_error_shp = ell_fitting.createVariable('ellipse_error_shp',np.float32,('cnt','val'))
#ellipse_error_rmw = ell_fitting.createVariable('ellipse_error_rmw',np.float32,('cnt','val'))

bessel_decomp = dataset.createGroup('Bessel_Decomposition')
lon_bess_pol = bessel_decomp.createVariable('lon_bessel',np.float32,('cnt','rad_bess','az'))
lat_bess_pol = bessel_decomp.createVariable('lat_bessel',np.float32,('cnt','rad_bess','az'))
#azim_pol = bessel_decomp.createVariable('azimuth_vector',np.float32,('cnt','az'))
power_bessel_comp = bessel_decomp.createVariable('power_bessel_comp',np.float32,('cnt','freq','rad_bess'))
#wn_distrib_polgrid = bessel_decomp.createVariable('wn_distrib_polgrid',np.float32,('cnt','freq','rad','az'))
diff_wn_1 = bessel_decomp.createVariable('diff_wn_1',np.float32,('cnt'))

pdt_ID[:] = np.array([ii.split('/')[-2] for ii in files_list_slct])
cyc_name[:] = cycnames_slct
date[:] = dates_slct
basin[:] = basins_slct
eye_lon_bt[:] = [ii['X_EYE'] for ii in infos_bt_slct]
eye_lat_bt[:] = [ii['Y_EYE'] for ii in infos_bt_slct]
max_spd_bt[:] = [ii['SPD'] for ii in infos_bt_slct]
cat_safsimp[:] = np.array([ii['CAT'] for ii in infos_bt_slct])
dir_trck_bt[:] = np.array([ii['STORM_DIR'] for ii in infos_bt_slct])
min_pres_bt[:] = [ii['PRES'] for ii in infos_bt_slct]
rmw_bt[:] = [ii['RMW'] for ii in infos_bt_slct]
r34_bt[:] = [ii['R34'] for ii in infos_bt_slct]
trspd[:] = [ii['TRSPD'] for ii in infos_bt_slct]
shear_dates[:] = np.array([[jj.strftime('%Y/%m/%d, %H:%M:%S') for jj in ii] for ii in shear_slct[:,0]])
shear_values[:] = shear_slct[:,1]
SST_R100km[:] = sst_cur_slct[:,0]
SST_R200km[:] = sst_cur_slct[:,1]
CW_R100km[:] = sst_CW_slct[:,0]
CW_R200km[:] = sst_CW_slct[:,1]

lon_eye_img[:] = [ii[0] for ii in np.concatenate((SAR_infos_s1_dict.EYE_POS.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.EYE_POS.values[np.where(inds_selected_rs2==1)[0]]))]
lat_eye_img[:] = [ii[1] for ii in np.concatenate((SAR_infos_s1_dict.EYE_POS.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.EYE_POS.values[np.where(inds_selected_rs2==1)[0]]))]
max_spd_img[:] = np.concatenate((SAR_infos_s1_dict.MAXWIND.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.MAXWIND.values[np.where(inds_selected_rs2==1)[0]]))
maxwind_distrib[:] = [ii for ii in np.concatenate((SAR_infos_s1_dict.WNDS.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.WNDS.values[np.where(inds_selected_rs2==1)[0]]))]
rimw[:] = np.concatenate((SAR_infos_s1_dict.RIMW.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.RIMW.values[np.where(inds_selected_rs2==1)[0]]))
rmw_distrib[:] = [ii for ii in np.concatenate((SAR_infos_s1_dict.RMAXWND_KM.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.RMAXWND_KM.values[np.where(inds_selected_rs2==1)[0]]))]
rmw_img[:] = np.concatenate((SAR_infos_s1_dict.RMW.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.RMW.values[np.where(inds_selected_rs2==1)[0]]))
mean_eyewall_slp_1[:] = np.concatenate((SAR_infos_s1_dict.EYE_SLP_1.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.EYE_SLP_1.values[np.where(inds_selected_rs2==1)[0]]))
mean_eyewall_slp_2[:] = np.concatenate((SAR_infos_s1_dict.EYE_SLP_2.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.EYE_SLP_2.values[np.where(inds_selected_rs2==1)[0]]))
eye_slps_1[:] = [ii for ii in np.concatenate((SAR_infos_s1_dict.EYE_SLPs_1.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.EYE_SLPs_1.values[np.where(inds_selected_rs2==1)[0]]))]
eye_slps_2[:] = [ii for ii in np.concatenate((SAR_infos_s1_dict.EYE_SLPs_2.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.EYE_SLPs_2.values[np.where(inds_selected_rs2==1)[0]]))]
hetero_ratio[:] = np.concatenate((SAR_infos_s1_dict.HETERO_RATIO.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.HETERO_RATIO.values[np.where(inds_selected_rs2==1)[0]]))
error_msg[:] = np.concatenate((SAR_infos_s1_dict.ERROR_MESSAGE.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.ERROR_MESSAGE.values[np.where(inds_selected_rs2==1)[0]])).astype('S12')
#scfl[:] = np.array(SAR_infos_slct[:,-1]).astype('S400')

center_wind[:] = np.concatenate((SAR_infos_s1_dict.EYE_CENTER_WIND.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.EYE_CENTER_WIND.values[np.where(inds_selected_rs2==1)[0]]))
avg_eye_wind[:] = np.concatenate((SAR_infos_s1_dict.AVG_EYE_WIND.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.AVG_EYE_WIND.values[np.where(inds_selected_rs2==1)[0]]))
var_eye_wind[:] = np.concatenate((SAR_infos_s1_dict.VAR_EYE_WIND.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.VAR_EYE_WIND.values[np.where(inds_selected_rs2==1)[0]]))

frequencies[:] = [ii[0][0] for ii in np.concatenate((SAR_infos_s1_dict.FFTS.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.FFTS.values[np.where(inds_selected_rs2==1)[0]]))]
power_levels_WN_sigs[:] = [ii[1] for ii in np.concatenate((SAR_infos_s1_dict.FFTS.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.FFTS.values[np.where(inds_selected_rs2==1)[0]]))]
integral_value_sigs[:] = [ii[0] for ii in np.concatenate((SAR_infos_s1_dict.INTEGRALS.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.INTEGRALS.values[np.where(inds_selected_rs2==1)[0]]))]
variance_value_sigs[:] = [ii[1] for ii in np.concatenate((SAR_infos_s1_dict.INTEGRALS.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.INTEGRALS.values[np.where(inds_selected_rs2==1)[0]]))]
#ellipse_wr_values[:] = [ii[:,7] for ii in np.concatenate((SAR_infos_s1_dict.EL_WR.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.EL_WR.values[np.where(inds_selected_rs2==1)[0]]))]
#ellipse_angles_wr[:] = [[jj[4] for jj in ii[:,5]] for ii in np.concatenate((SAR_infos_s1_dict.EL_WR.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.EL_WR.values[np.where(inds_selected_rs2==1)[0]]))]
#ellipse_angle_shp[:] = [ii[5][4] for ii in np.concatenate((SAR_infos_s1_dict.EL_SHP.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.EL_SHP.values[np.where(inds_selected_rs2==1)[0]]))]
#ellipse_angle_rmw[:] = [ii[5][4] for ii in np.concatenate((SAR_infos_s1_dict.EL_MAXWND.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.EL_MAXWND.values[np.where(inds_selected_rs2==1)[0]]))]
#ellipse_npts_wr[:] = [ii for ii in np.concatenate((SAR_infos_s1_dict.FRAC_PTS_WR.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.FRAC_PTS_WR.values[np.where(inds_selected_rs2==1)[0]]))]
#ellipse_errors_wr[:] = [ii[:,4] for ii in np.concatenate((SAR_infos_s1_dict.EL_WR.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.EL_WR.values[np.where(inds_selected_rs2==1)[0]]))]
#ellipse_error_shp[:] = [ii[4] for ii in np.concatenate((SAR_infos_s1_dict.EL_SHP.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.EL_SHP.values[np.where(inds_selected_rs2==1)[0]]))]
#ellipse_error_rmw[:] = [ii[4] for ii in np.concatenate((SAR_infos_s1_dict.EL_MAXWND.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.EL_MAXWND.values[np.where(inds_selected_rs2==1)[0]]))]


time_vecs = np.ma.array([])
intens_vecs = np.ma.array([])
for ii in range(0,len(infos_bt_slct)):
    time_vec_raw = [tt.strftime('%Y/%m/%d, %H:%M:%S') for tt in infos_bt_slct[ii]['TIME_VECT'].copy()]
    intens_vec_raw = np.ma.copy(infos_bt_slct[ii]['INTENS_VECT'])
    while len(time_vec_raw)<maxlen_t_bt:
        time_vec_raw = np.ma.concatenate((time_vec_raw,np.ma.array([time_vec_raw[-1]],mask=True)))
        intens_vec_raw = np.ma.concatenate((intens_vec_raw,np.ma.array([intens_vec_raw[-1]*0],mask=True)))
    if ii==0:
        time_vecs = time_vec_raw
        intens_vecs = intens_vec_raw
    else:
        time_vecs = np.ma.column_stack((time_vecs,time_vec_raw))
        intens_vecs = np.ma.column_stack((intens_vecs,intens_vec_raw))

time_vec[:] = np.transpose(time_vecs.data,(1,0))
int_vec[:] = np.transpose(intens_vecs,(1,0))

radius_var = []
radial_profile_var = []
bessel_comps = []
lons_pol_bess = []
lats_pol_bess = []
lons_pol = []
lats_pol = []
windspds_pol = []
#wn_distribs = []
#build 3D array with bessel components by filling missing radii values with mask
for ii in range(0,len(np.concatenate((SAR_infos_s1_dict.POWERS_WN_RADIAL_DISTRIB.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.POWERS_WN_RADIAL_DISTRIB.values[np.where(inds_selected_rs2==1)[0]])))):
    radius_raw = np.concatenate((SAR_infos_s1_dict.RADIUS.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.RADIUS.values[np.where(inds_selected_rs2==1)[0]]))[ii].copy()
    radius_raw_msk = radius_raw*0
    radial_profile_raw = np.concatenate((SAR_infos_s1_dict.AVG_RAD_PROFILE.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.AVG_RAD_PROFILE.values[np.where(inds_selected_rs2==1)[0]]))[ii].copy()
    radial_profile_raw_msk = radial_profile_raw*0
    lon_pol_raw = np.concatenate((SAR_infos_s1_dict.LON_POL.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.LON_POL.values[np.where(inds_selected_rs2==1)[0]]))[ii].copy()
    lon_pol_raw_msk = lon_pol_raw*0
    lat_pol_raw = np.concatenate((SAR_infos_s1_dict.LAT_POL.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.LAT_POL.values[np.where(inds_selected_rs2==1)[0]]))[ii].copy()
    lat_pol_raw_msk = lat_pol_raw*0
    windspd_pol_raw = np.concatenate((SAR_infos_s1_dict.WIND_SPEED_POL.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.WIND_SPEED_POL.values[np.where(inds_selected_rs2==1)[0]]))[ii].copy()
    windspd_pol_raw_msk = windspd_pol_raw*0
    lons_pol_bess_raw = np.concatenate((SAR_infos_s1_dict.LON_POL_BESS.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.LON_POL_BESS.values[np.where(inds_selected_rs2==1)[0]]))[ii].copy()
    lons_pol_bess_raw_msk = lons_pol_bess_raw*0
    lats_pol_bess_raw = np.concatenate((SAR_infos_s1_dict.LAT_POL_BESS.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.LAT_POL_BESS.values[np.where(inds_selected_rs2==1)[0]]))[ii].copy()
    lats_pol_bess_raw_msk = lats_pol_bess_raw*0
    bessel_comps_raw = np.ma.concatenate((SAR_infos_s1_dict.POWERS_WN_RADIAL_DISTRIB.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.POWERS_WN_RADIAL_DISTRIB.values[np.where(inds_selected_rs2==1)[0]]))[ii].copy()
    bessel_comps_raw_msk = bessel_comps_raw*0

#    wns_distrib_raw = np.ma.transpose(SAR_infos_slct[ii,28].copy(),(1,2,0))[:,:,0:len(bessel_comps_raw[0])]
#    wns_distrib_raw_msk = np.copy(wns_distrib_raw.mask)

    while len(radius_raw)<maxlen_radius:
        radius_raw = np.ma.concatenate((radius_raw,[radius_raw[-1]*0]))
        radius_raw_msk = np.ma.concatenate((radius_raw_msk,[radius_raw_msk[-1]*0+1]))
        radial_profile_raw = np.ma.concatenate((radial_profile_raw,[radial_profile_raw[-1]*0]))
        radial_profile_raw_msk = np.ma.concatenate((radial_profile_raw_msk,[radial_profile_raw_msk[-1]*0+1]))
        lon_pol_raw = np.ma.concatenate((lon_pol_raw,[lon_pol_raw[-1]*0]))
        lon_pol_raw_msk = np.ma.concatenate((lon_pol_raw_msk,[lon_pol_raw_msk[-1]*0+1]))
        lat_pol_raw = np.ma.concatenate((lat_pol_raw,[lat_pol_raw[-1]*0]))
        lat_pol_raw_msk = np.ma.concatenate((lat_pol_raw_msk,[lat_pol_raw_msk[-1]*0+1]))
        windspd_pol_raw = np.ma.concatenate((windspd_pol_raw,[windspd_pol_raw[-1]*0]))
        windspd_pol_raw_msk = np.ma.concatenate((windspd_pol_raw_msk,[windspd_pol_raw_msk[-1]*0+1]))        

    while len(bessel_comps_raw)<maxlen_rad_bess:
        lons_pol_bess_raw = np.ma.concatenate((lons_pol_bess_raw,[lons_pol_bess_raw[-1]*0]))
        lats_pol_bess_raw = np.ma.concatenate((lats_pol_bess_raw,[lats_pol_bess_raw[-1]*0]))
        lons_pol_bess_raw_msk = np.ma.concatenate((lons_pol_bess_raw_msk,[lons_pol_bess_raw_msk[-1]*0+1]))
        lats_pol_bess_raw_msk = np.ma.concatenate((lats_pol_bess_raw_msk,[lats_pol_bess_raw_msk[-1]*0+1]))
        bessel_comps_raw = np.ma.concatenate((bessel_comps_raw,[bessel_comps_raw[-1]*0]))
        bessel_comps_raw_msk = np.ma.concatenate((bessel_comps_raw_msk,[bessel_comps_raw_msk[-1]*0+1]))
#        wns_distrib_raw = np.ma.concatenate((wns_distrib_raw,[wns_distrib_raw[-1]*0]))
#        wns_distrib_raw_msk = np.ma.concatenate((wns_distrib_raw_msk,[wns_distrib_raw_msk[-1]*0+1]))

    radius_raw = np.ma.array(radius_raw,mask=radius_raw_msk)
    radial_profile_raw.mask = radial_profile_raw_msk
    lon_pol_raw = np.ma.array(lon_pol_raw,mask=lon_pol_raw_msk)
    lat_pol_raw = np.ma.array(lat_pol_raw,mask=lat_pol_raw_msk)
    windspd_pol_raw = np.ma.array(windspd_pol_raw,mask=windspd_pol_raw_msk)
    lons_pol_bess_raw.mask = lons_pol_bess_raw_msk
    lats_pol_bess_raw.mask = lats_pol_bess_raw_msk
    bessel_comps_raw.mask = bessel_comps_raw_msk
    radius_var.append(radius_raw)
    radial_profile_var.append(radial_profile_raw)
    lons_pol.append(lon_pol_raw)
    lats_pol.append(lat_pol_raw)
    windspds_pol.append(windspd_pol_raw)
    lons_pol_bess.append(lons_pol_bess_raw)
    lats_pol_bess.append(lats_pol_bess_raw)
    bessel_comps.append(bessel_comps_raw)



max_wn_0_loc = [np.argmax(ii[0,:,0]) for ii in np.concatenate((SAR_infos_s1_dict.WINDSPD_POL_CMPNTS.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.WINDSPD_POL_CMPNTS.values[np.where(inds_selected_rs2==1)[0]]))]
diff_wn1 = [np.max(np.concatenate((SAR_infos_s1_dict.WINDSPD_POL_CMPNTS.values[np.where(inds_selected_s1==1)[0]],\
                                SAR_infos_rs2_dict.WINDSPD_POL_CMPNTS.values[np.where(inds_selected_rs2==1)[0]]))[ii][1,max_wn_0_loc[ii],:]) - \
    np.min(np.concatenate((SAR_infos_s1_dict.WINDSPD_POL_CMPNTS.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.WINDSPD_POL_CMPNTS.values[np.where(inds_selected_rs2==1)[0]]))[ii][1,max_wn_0_loc[ii],:]) \
    for ii in range(0,len(np.concatenate((SAR_infos_s1_dict.WINDSPD_POL_CMPNTS.values[np.where(inds_selected_s1==1)[0]],SAR_infos_rs2_dict.WINDSPD_POL_CMPNTS.values[np.where(inds_selected_rs2==1)[0]]))))]


radius[:] = np.ma.array(radius_var)
radial_profile[:] = np.ma.array(radial_profile_var)
lon_pol[:] = np.ma.array(lons_pol)
lat_pol[:] = np.ma.array(lats_pol)
windspd_pol[:] = np.ma.array(windspds_pol)


lon_bess_pol[:] = np.ma.array(lons_pol_bess)
lat_bess_pol[:] = np.ma.array(lats_pol_bess)
power_bessel_comp[:] = np.ma.transpose(np.ma.array(bessel_comps),(0,2,1))
#wn_distrib_polgrid[:] = np.ma.transpose()
diff_wn_1[:] = np.ma.array(diff_wn1)

dataset.close()
