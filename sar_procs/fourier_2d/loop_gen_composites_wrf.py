#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Thu Aug  4 17:15:11 2022

@author: lvinour
"""

import os
import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/sar_procs/fcts/')
import subprocess
import numpy as np
from fcts_image_proc import interp_field_list
from fcts_file_proc import generate_output_file_netcdf,open_netcdf_to_dict

# path of L3 files #

path_wrf = '/home/datawork-cersat-public/project/shoc/data/inflow_from_bessel/wrf/outputs/'
list_imgs = subprocess.check_output('ls '+path_wrf+'*_18*.nc',shell=True).decode().split('\n')[0:-1]
path_figs = '/home/datawork-cersat-public/project/shoc/data/stats_from_bessel/wrf/'
path_store_output_files = '/home/datawork-cersat-public/project/shoc/data/composites/files/wrf/'

dates = [img.split('/')[-1].split('.nc')[0].split('_')[-1] for img in list_imgs]

r_new = np.arange(0,20,0.01)
az_new = np.arange(0,360)
Rn,AZn = np.meshgrid(r_new,az_new)
x_ct,y_ct = Rn*np.cos((AZn+90.)*np.pi/180.),Rn*np.sin((AZn+90.)*np.pi/180.)
labels_props = ['VMAX','RMAX','V_T','INT_RATE']
labels_fields = ['WNS_SELECTION','WN_0','INFLOW_ANGLE_POL','INFLOW_ANGLE_POL_from_streaks','INFLOW_ANGLE_POL_SR','WNS_EDGES',
                 'INFLOW_ANGLE_SPARSE','U_RADIAL','U_TANGENTIAL','U_RADIAL_from_streaks','U_TANGENTIAL_from_streaks','WINDSPD',
                 'PDF_RBS']

for k in range(0,len(dates)):
    print(str(float(k)/len(dates)*100)+'%...')
    date = dates[k]
    ind = np.where(np.array(dates)==date)[0][0]

    img = list_imgs[ind]
    print(img)

    path_figs_img = path_figs+img.split('/')[-1].split('.nc')[0]+'/'

    if not os.path.isdir(path_figs_img):
        os.system('mkdir -p '+path_figs_img)
    if not os.path.isdir(path_store_output_files):
        os.system('mkdir -p '+path_store_output_files)

    dct = open_netcdf_to_dict(img,print_b=False)

    R = dct['RADIUS']
    Az = dct['AZIMUTH']
    theta_in = dct['INFLOW_ANGLE_POL']
    windspd_pol = dct['WINDSPD']*1.944
    lon,lat = dct['LON_POL'],dct['LAT_POL']
    R_star = R/R[windspd_pol.mean(axis=1).argmax()]

    vars_int = interp_field_list(Az,R_star,[dct[lb] for lb in labels_fields],AZn,Rn)
    
    props = np.ma.array([dct[vlab] for vlab in labels_props])
    dct_cmp = {'RSTAR':Rn,'AZ':AZn,'XCT':x_ct,'YCT':y_ct,'WNS':vars_int[0],'WN0':vars_int[1],
               'ALPHA_IN':vars_int[2],'ALPHA_IN_str':vars_int[3],'ALPHA_IN_SR':vars_int[4],\
           'CNT_WNS':vars_int[5],'DIRS_SP':vars_int[6],'UR':vars_int[7],'UT':vars_int[8],'UR_st':vars_int[9],'UT_st':vars_int[10],
           'WINDSPD':vars_int[11],'PDF_RBS':vars_int[12],\
           'VMAX':props[0],'RMAX':props[1],'V_T':props[2],'INT_RATE':props[3],\
           'LAT':[np.mean(lat)]}    
    generate_output_file_netcdf(dct_cmp,path_store_output_files,date,'inflow_centered')


