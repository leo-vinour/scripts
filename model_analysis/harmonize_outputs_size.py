#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Thu Jun 25 16:06:31 2020

@author: lvinour
"""

import numpy as np
import os
import subprocess
import sys
import netCDF4 as nc4
import pandas as pd
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
from data_process_lib import generate_output_file_netcdf
path_extracted_params = '/home/datawork-cersat-public/project/shoc/model_processing_leo/simus_moving_nest/WRF/data/'

files_concat = np.array(subprocess.check_output('ls '+path_extracted_params+'*/extracted_fields*.nc',shell=True).split('\n')[0:-1])

files_concat_out = []

lens_rad = []
lens_t = []

for fl_concat in files_concat:
    nc = nc4.Dataset(fl_concat,'r')
    radius = np.squeeze(nc.variables['RADIUS'][:])
    lens_rad.append(len(radius))
    t_vect = np.squeeze(nc.variables['T_VECT'][:])
    lens_t.append(len(t_vect))
    nc.close()

lens_rad = np.array(lens_rad)
lens_t = np.array(lens_t)

maxlen = np.max(lens_rad)
maxt = np.max(lens_t)

for i in range(0,len(files_concat)):
    print str(i)+'/'+str(len(files_concat))
    fl_concat = files_concat[i]
    nc = nc4.Dataset(fl_concat,'r')
    if nc.variables['ERROR_MESSAGE'][:][0][0]=='none':
        radius = np.squeeze(nc.variables['RADIUS'][:])
        lon_pol = np.squeeze(nc.variables['LON_POL'][:])
        lat_pol = np.squeeze(nc.variables['LAT_POL'][:])
        windspd_pol = np.squeeze(nc.variables['WIND_SPEED_POL'][:])
        radial_profile = np.squeeze(nc.variables['AVG_RAD_PROFILE'][:])
        rad_bess = np.squeeze(nc.variables['RAD_BESS'][:])
        powers_rad = np.squeeze(nc.variables['POWERS_WN_RADIAL_DISTRIB'][:])
        angles_rad = np.squeeze(nc.variables['ANGLES_WN_RADIAL_DISTRIB'][:])
        windspd_pol_cmpnts = np.squeeze(nc.variables['WINDSPD_POL_CMPNTS'][:])
        t_vect = np.squeeze(nc.variables['T_VECT'][:])
        lon_vect = np.squeeze(nc.variables['LON_VECT'][:])
        lat_vect = np.squeeze(nc.variables['LAT_VECT'][:])
        spd_vect = np.squeeze(nc.variables['SPD_VECT'][:])
        nc.close()

        len_orig = len(radius)
        radius = np.ma.array(np.concatenate((radius,np.repeat(radius[-1],maxlen-len_orig))),
                             mask=np.concatenate((radius*0,np.repeat(1,maxlen-len_orig))))
        radial_profile = np.ma.array(np.concatenate((radial_profile,np.repeat(radial_profile[-1],maxlen-len_orig))),
                             mask=np.concatenate((radial_profile*0,np.repeat(1,maxlen-len_orig))))
        lon_pol = np.ma.array(np.concatenate((lon_pol,np.repeat([lon_pol[-1]],maxlen-len_orig,axis=0))),
                             mask=np.concatenate((lon_pol*0,np.repeat([lon_pol[-1]*0+1],maxlen-len_orig,axis=0))))
        lat_pol = np.ma.array(np.concatenate((lat_pol,np.repeat([lat_pol[-1]],maxlen-len_orig,axis=0))),
                             mask=np.concatenate((lat_pol*0,np.repeat([lat_pol[-1]*0+1],maxlen-len_orig,axis=0))))
        windspd_pol = np.ma.array(np.concatenate((windspd_pol,np.repeat([windspd_pol[-1]],maxlen-len_orig,axis=0))),
                             mask=np.concatenate((windspd_pol*0,np.repeat([windspd_pol[-1]*0+1],maxlen-len_orig,axis=0))))
        rad_bess = np.ma.array(np.concatenate((rad_bess,np.repeat(rad_bess[-1],maxlen-len_orig))),
                             mask=np.concatenate((rad_bess*0,np.repeat(1,maxlen-len_orig))))
        powers_rad = np.ma.array(np.concatenate((powers_rad,np.repeat([powers_rad[-1]],maxlen-len_orig,axis=0))),
                             mask=np.concatenate((powers_rad*0,np.repeat([powers_rad[-1]*0+1],maxlen-len_orig,axis=0))))
        angles_rad = np.ma.array(np.concatenate((angles_rad,np.repeat([angles_rad[-1]],maxlen-len_orig,axis=0))),
                             mask=np.concatenate((angles_rad*0,np.repeat([angles_rad[-1]*0+1],maxlen-len_orig,axis=0))))
        windspd_pol_cmpnts = np.ma.transpose(np.ma.array(np.concatenate((np.ma.transpose(windspd_pol_cmpnts,(1,0,2)),np.repeat([np.ma.transpose(windspd_pol_cmpnts,(1,0,2))[-1]],maxlen-len_orig,axis=0))),
                             mask=np.concatenate((np.ma.transpose(windspd_pol_cmpnts,(1,0,2))*0,np.repeat([np.ma.transpose(windspd_pol_cmpnts,(1,0,2))[-1]*0+1],maxlen-len_orig,axis=0)))),(1,0,2))

        t_orig = len(t_vect)
        t_vect = np.ma.array(np.concatenate((t_vect,np.repeat(t_vect[-1],maxt-t_orig))),
                             mask=np.concatenate((t_vect*0,np.repeat(1,maxt-t_orig))))
        lon_vect = np.ma.array(np.concatenate((lon_vect,np.repeat(lon_vect[-1],maxt-t_orig))),
                             mask=np.concatenate((lon_vect*0,np.repeat(1,maxt-t_orig))))
        lat_vect = np.ma.array(np.concatenate((lat_vect,np.repeat(lat_vect[-1],maxt-t_orig))),
                             mask=np.concatenate((lat_vect*0,np.repeat(1,maxt-t_orig))))
        spd_vect = np.ma.array(np.concatenate((spd_vect,np.repeat(spd_vect[-1],maxt-t_orig))),
                             mask=np.concatenate((spd_vect*0,np.repeat(1,maxt-t_orig))))

        dict_data_same_dim = {'RADIUS':radius,'AVG_RAD_PROFILE':radial_profile,'LON_POL':lon_pol,'LAT_POL':lat_pol,'WIND_SPEED_POL':windspd_pol,'RAD_BESS':rad_bess,\
                              'POWERS_WN_RADIAL_DISTRIB':powers_rad,'ANGLES_WN_RADIAL_DISTRIB':angles_rad,'WINDSPD_POL_CMPNTS':windspd_pol_cmpnts,\
                              'T_VECT':t_vect,'LON_VECT':lon_vect,'LAT_VECT':lat_vect,'SPD_VECT':spd_vect}
        dict_data_same_dim = pd.DataFrame(data=[dict_data_same_dim])
        generate_output_file_netcdf(dict_data_same_dim,path_extracted_params,fl_concat.split('/')[-1].split('extracted_fields_')[-1][0:-3],'redim_extracted_fields')


#
#command = 'ncrcat -v BASIN,CAT,CYC_NAME,DATE,DIFF_WINDMAX_SIDES,ERROR_MESSAGE,EYE_CENTER_WIND,EYE_SLP_1,EYE_SLP_2,EYE_SLPs_1,'+\
#'EYE_SLPs_2,ID,INT_RATE,MAXWIND,RIMW,RMW,STORM_DIR,TRSPD,VAR_EYE_WIND,EYE_POS,SPD_VECT,WNDS,FFTS,INTEGRALS,AVG_EYE_WIND,'+\
#'VAR_EYE_WIND,T_VECT,SPD_VECT,RADIUS '+' '.join(files_concat.tolist())+' params_0D_1D_concatenated.nc'
