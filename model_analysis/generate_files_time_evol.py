#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Thu Jul  2 16:10:32 2020

@author: lvinour
"""

import subprocess
import datetime
import os
import numpy as np

def generate_files_time_evol(path_files,path_out):
    if not os.path.isdir(path_out):
        os.system('mkdir -p '+path_out)
#    cartesian_files = subprocess.check_output('ls '+path_files+'WRF/data/*/cartesian*.nc',shell=True).split('\n')[0:-1]
    normalized_files = subprocess.check_output('ls '+path_files+'WRF/data/*/normalized*.nc',shell=True).split('\n')[0:-1]
    steps = np.array([ii.split('/')[-2] for ii in normalized_files])
    cycnames = np.array([ii.split('_')[0] for ii in steps])
    dates = np.array([datetime.datetime.strptime('_'.join(ii.split('_')[1::]),'%Y%m%d_%H%M%S') for ii in steps])
    for i in range(0,len(steps)):
        fls_concat = []
        times = [dates[i]+datetime.timedelta(hours=ii) for ii in range(-10,11)]
        for ii in range(0,len(times)):
            if (times[ii] in dates):
                fls_concat.append(steps[np.where((dates==times[ii])&(cycnames==cycnames[i]))[0][0]])
        #cmd1 = 'ncrcat '+' '.join([path_files+'WRF/data/'+fl_cnc+'/cartesian*.nc' for fl_cnc in fls_concat])+' '+path_out+'time_evol_cart_'+steps[i]+'.nc'
        cmd2 = 'ncrcat '+' '.join([path_files+'WRF/data/'+fl_cnc+'/normalized*.nc' for fl_cnc in fls_concat])+' '+path_out+'time_evol_norm_'+steps[i]+'.nc'
        #if not os.path.isfile(path_out+'time_evol_cart_'+steps[i]+'.nc'):
        #    os.system(cmd1)
        if not os.path.isfile(path_out+'time_evol_norm_'+steps[i]+'.nc'):
            os.system(cmd2)
            
            
processing_name = 'simus_moving_nest'
path_out_proc = '/home/datawork-cersat-public/project/shoc/model_processing_leo/'+processing_name+'/'
path_out_files_concat = '/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/WRF_traitements_leo/'
files_time_evol = generate_files_time_evol(path_out_proc,path_out_files_concat)
