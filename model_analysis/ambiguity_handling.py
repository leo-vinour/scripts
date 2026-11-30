#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Tue Nov  6 09:54:47 2018

@author: stage-legos
"""


import sys  
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
from data_process_lib import haversine, vort_div_s1
import subprocess
import numpy as np
from extract_track import extract_track
import datetime
import netCDF4 as nc4
import matplotlib.pyplot as plt
from palette import getColorMap
import manga_cm


palette = '/home/datawork-cersat-public/project/shoc/scripts/scripts_python/high_wind_speed.pal'
cwnd = getColorMap(rgbFile = palette)
mangacm = manga_cm.manga_cm()

path_cyc_stored = '/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/LESTER/leo/satellite_data/stored/'
path_bt = '/home/datawork-cersat-public/project/shoc/scripts/best_tracks/stored/'
rs2_list = subprocess.check_output('find '+path_cyc_stored+'RS2/ -name '+'rs2*.nc',shell='True').split('\n')[0:-1]
s1_list = subprocess.check_output('find '+path_cyc_stored+'S1/ -name '+'s1*.nc',shell='True').split('\n')[0:-1]

fl_s1 = s1_list[73]
nc = nc4.Dataset(fl_s1,'r')
lon = nc.variables['owiLon'][:]
lat = nc.variables['owiLat'][:]
prepro = nc.groups['owiPreProcessing']
ND = prepro.variables['ND_2'][:]
winddir = prepro.variables['estimWindDir_2'][:]
winddir[winddir<0] = winddir[winddir<0]+360
diffneighbors =prepro.variables['diffVoisins_2_cross'][:]
FB_1 = prepro.variables['FilterBinary_1'][:]
FB_2 = prepro.variables['FilterBinary_2'][:]
FB_3 = prepro.variables['FilterBinary_3'][:]
UV = nc.groups['owiInversionTables_UV']
windspd = UV.variables['owiWindSpeed_Tab_dualpol_2steps'][:]
winddir_ecmwf = nc.variables['owiEcmwfWindDirection'][:]
winddir.mask = windspd.mask
nc.close()



[windspd,winddir,ND]=mask_hetero(lon,lat,windspd,[winddir,ND],FB_1,lon_eye,lat_eye)



wind_udirs_s1 = np.cos(winddir*np.pi/180)
wind_vdirs_s1 = np.sin(winddir*np.pi/180)

U_s1 = windspd*wind_udirs_s1
V_s1 = windspd*wind_vdirs_s1

udir_gradient = np.sqrt(np.gradient(wind_udirs_s1)[0]**2+np.gradient(wind_udirs_s1)[1]**2)
vdir_gradient = np.sqrt(np.gradient(wind_vdirs_s1)[0]**2+np.gradient(wind_vdirs_s1)[1]**2)

winddir.mask[np.where((udir_gradient>=5*np.mean(udir_gradient)) | (vdir_gradient>=5*np.mean(vdir_gradient)))]=True

wind_udirs_s1 = np.cos(winddir*np.pi/180)
wind_vdirs_s1 = np.sin(winddir*np.pi/180)

U_s1 = windspd*wind_udirs_s1
V_s1 = windspd*wind_vdirs_s1

lon,lat,vort_s1,div_s1 = vort_div_s1(lon,lat,U_s1,V_s1,[])



#levels = np.linspace(np.nanmin(vort_s1.data),np.nanmax(vort_s1.data),20)
#plt.contourf(lon,lat,vort_s1.data,levels=levels,cmap=mangacm),plt.colorbar()
#plt.contour(lon,lat,vort_s1.mask,levels=[0,1],colors=['black'])
#plt.contour(lon,lat,FB_1,levels = [0,1],colors = ['black'])



#winddir = wind_dir_processing(windir)
