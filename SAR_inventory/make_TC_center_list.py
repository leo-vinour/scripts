#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Wed Feb 17 12:15:35 2021

@author: lvinour
"""

import subprocess
import numpy as np
import os

path_outputs_proc = '/home/datawork-cersat-public/project/shoc/SAR_processing_leo/mean_div_signal_for_fft_allfiles_3km/'
list_of_center_files = subprocess.check_output('ls '+path_outputs_proc+'*/data/*/lon_lat_eye_centered*.txt',shell=True).split('\n')[0:-1]
list_of_safes = [txt.split('/')[9] for txt in list_of_center_files]
file_source_listing = '/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/c39e79a/default/reports/shoc_dailyupdate_names/sarwingL2X/ConcatprocessOk.csv'

list_of_cycnames = np.zeros(len(list_of_safes),dtype='S30')
for ii in range(0,len(list_of_safes)):
    try:
        list_of_cycnames[ii] = subprocess.check_output('grep '+list_of_safes[ii].split('_CM_')[1]+' '+file_source_listing,shell=True).split('\n')[0].split(',')[1].split(' ')[0]
    except:
        list_of_cycnames[ii] = 'None'

output_file = path_outputs_proc+'listing_eye_positions_S1+RS2.txt'
#"bash -c 'comm -12 <(awk \"/"+cycname+ \
#                "/{print FILENAME;nextfile}\" "+path+"*.dat"+" |sort)'"
def make_TC_center_list(list_of_center_files,list_of_cycnames,list_of_safes,output_file):
    flout = open(output_file,'w')
    for ll in range(0,len(list_of_center_files)):
        if list_of_cycnames[ll]!='None':
            fl_center_pos = open(list_of_center_files[ll],'r')
            lns = fl_center_pos.readlines()
            fl_center_pos.close()
            lon_eye,lat_eye = lns[0].split(', ')[0],lns[0].split(', ')[1]
            flout.write(list_of_safes[ll]+' | '+list_of_cycnames[ll]+' | LON_EYE='+lon_eye+' | LAT_EYE='+lat_eye+'\n')
    flout.close()

make_TC_center_list(list_of_center_files,list_of_cycnames,list_of_safes,output_file)