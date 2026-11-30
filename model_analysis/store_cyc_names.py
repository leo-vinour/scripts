#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Wed Oct 24 18:05:35 2018

@author: Leo VINOUR
"""

import sys  
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
from data_process_lib import define_polygon_s1
import subprocess
import numpy as np
from extract_track import extract_track
import datetime
import netCDF4 as nc4
import shapely.geometry as shp

#%%

path_list_concat = '/home/datawork-cersat-public/cache/public/ftp/project/sarwing/users/tcevaer/leoConcat/cb8b2ea/'
path_list_withnames = '/home/cercache/public/ftp/users/lvinour/cyclones/listing_eyes_S1_with_name.txt'
outdir = '/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/LESTER/leo/satellite_data/stored/'


fl = open(path_list_withnames,'r')
list_stored = fl.readlines()
fl.close()
safes_stored = np.array([i.split(' ')[0] for i in list_stored])
dates_beg_stored = np.array([i.split('_')[4] for i in safes_stored])
dates_end_stored = np.array([i.split('_')[5] for i in safes_stored])
cycnames_stored = np.array([i.split(' ')[1][0:-4] for i in list_stored])


list_allSAFEs = subprocess.check_output('find '+path_list_concat+' -name "*.nc"', shell=True).split('\n')[0:-1]

def cyclone_name_safe(safe):
    date = safe.split('/')[-1].split('-')[4]
    date_dtm = datetime.datetime.strptime(date,'%Y%m%dt%H%M%S')
    year = date[0:4]
    nc = nc4.Dataset(safe,'r')
    lon = nc.variables['owiLon'][:]
    lon[lon<0] = lon[lon<0]+360
    lon.mask[lon==np.inf]=True
    lat = nc.variables['owiLat'][:]
    lat.mask[lat==np.inf]=True
    nc.close()
    poly_sar = define_polygon_s1(lon,lat)
    path_bt = '/home/datawork-cersat-public/project/shoc/scripts/best_tracks/stored'
    list_cyc = [i.split('/')[-1].split('.dat')[0] for i in subprocess.check_output('find '+path_bt+' -name "*'+year+'.dat"', shell=True).split('\n')[0:-1]]
    cyclone_name = ''
    for cyc in list_cyc:
        track, spd, pres, time, basin, RMW = extract_track(cyc)
        lon_trck = np.array(track[0])
        lon_trck[lon_trck<0] = lon_trck[lon_trck<0]+360
        lat_trck = np.array(track[1])
        time_trck = np.array([datetime.datetime.strptime(tt,'%Y%m%d%H') for tt in time])
        for i in range(0,len(time_trck)):
            eye_trck = shp.Point(lon_trck[i],lat_trck[i])
            if ((np.abs(time_trck[i]-date_dtm)<=datetime.timedelta(hours=6)) & (poly_sar.contains(eye_trck))):
                #print str(i)+' : '+cyc
                cyclone_name = cyc
    return cyclone_name


cyclone_names = []

for SAFE in list_allSAFEs:
    SAFE_name = SAFE.split('/')[-2]
    date_beg = SAFE_name.split('_')[4]
    date_end = SAFE_name.split('_')[5]
    if any(i==date_beg for i in dates_beg_stored):
        cyclone_names.append(cycnames_stored[np.where(dates_beg_stored==date_beg)][0])
    elif any(i==date_beg for i in dates_end_stored):
        cyclone_names.append(cycnames_stored[np.where(dates_end_stored==date_beg)][0])
    elif any(i==date_end for i in dates_beg_stored):
        cyclone_names.append(cycnames_stored[np.where(dates_beg_stored==date_end)][0])
    elif any(i==date_end for i in dates_end_stored):
        cyclone_names.append(cycnames_stored[np.where(dates_end_stored==date_end)][0])
    else:
        cyclone_names.append(cyclone_name_safe(SAFE))
        

        