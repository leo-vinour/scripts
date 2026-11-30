#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Aug 23 18:06:40 2022

@author: lvinour
"""


import os
import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/sar_procs/fcts/')
import subprocess
import numpy as np
from fcts_file_proc import generate_output_file_netcdf_flat,open_netcdf_to_dict

# path of L3 files #

path_sar = '/home/datawork-cersat-public/project/shoc/data/inflow_from_bessel/outputs/'
list_imgs = subprocess.check_output('ls '+path_sar+'*owi*.nc',shell=True).decode().split('\n')[0:-1]
path_figs = '/home/datawork-cersat-public/project/shoc/data/stats_from_bessel/'
path_store_output_files = '/home/datawork-cersat-public/project/shoc/data/stats_from_bessel/outputs/'

dates = [img.split('/')[-1].split('-')[-4] for img in list_imgs]

for date in dates:
    ind = np.where(np.array(dates)==date)[0][0]
    print(ind)

    img = list_imgs[ind]

    path_figs_img = path_figs+img.split('/')[-1].split('.nc')[0]+'/'

    if not os.path.isdir(path_figs_img):
        os.system('mkdir -p '+path_figs_img)
    if not os.path.isdir(path_store_output_files):
        os.system('mkdir -p '+path_store_output_files)

    dct = open_netcdf_to_dict(img)

    R = dct['RADIUS']
    Az = dct['AZIMUTH']
    theta_in = dct['INFLOW_ANGLE_POL']
    theta_in_sr = dct['INFLOW_ANGLE_POL_SR']
    windspd_pol = dct['WINDSPD']
    lon,lat = dct['LON_POL'],dct['LAT_POL']
    R_star = R/R[windspd_pol.mean(axis=1).argmax()]
    data_orig = dct['INFLOW_ANGLE_SPARSE'].mask
    
    R_star.ravel().shape


    dct_dbinflow = {}
    if R_star.max()>2.5:
        dct_dbinflow['r_star']=R_star.flatten()
        dct_dbinflow['az']=Az.flatten()
        dct_dbinflow['inflow']=theta_in.flatten()
        dct_dbinflow['inflow_sr']=theta_in_sr.flatten()
        dct_dbinflow['wind_loc']=windspd_pol.flatten()
        dct_dbinflow['lat']=lat.flatten()
        dct_dbinflow['rmax'] = R_star.flatten()*0.+dct['RMAX']
        dct_dbinflow['vmax'] = R_star.flatten()*0.+dct['VMAX']
        dct_dbinflow['vtrns'] = R_star.flatten()*0.+dct['V_T']
        dct_dbinflow['intrate'] = R_star.flatten()*0.+dct['INT_RATE']
        dct_dbinflow['r_sep'] = R_star.flatten()*0.+dct['RSEP']
        dct_dbinflow['isdata'] = data_orig.astype(np.float).flatten()

        generate_output_file_netcdf_flat(dct_dbinflow,path_store_output_files,img.split('/')[-1].split('.nc')[0],'db_flat')

