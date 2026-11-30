#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Wed Apr 25 15:13:15 2018

@author: lvinour
"""
import numpy as np
from extract_track import extract_track
import urllib2
import shapely.geometry as shp
import datetime
import urllib 
from progressbar import ProgressBar, Percentage, Bar
import sys
import os


cyclone_name = 'JIMENA_ep_2015'

switch_ephem_search = 1  # for track matching ephemerides search
switch_file_download = 1 # for downloading matching DPR-GMI 3D files (caution, size of files is ~300MB) 

download_directory = '/export/home_leo/leo_data/these/GPM_track_matching/downloads/'

def define_POLYGON(lat,lon):
    lon[lon<0] = lon[lon<0+360]
    latmin = np.min(lat)
    latmax = np.max(lat)
    if latmin==latmax:
        lonmin = np.min(lon)
        lonmax = np.max(lon)
        alpha = 0
        lon_ul = lonmax+4*np.cos(alpha)-4*np.sin(alpha)
        lat_ul = latmax+4*np.sin(alpha)+4*np.cos(alpha)
        lon_ur = lonmax+4*np.cos(alpha)+4*np.sin(alpha)
        lat_ur = latmax+4*np.sin(alpha)-4*np.cos(alpha)
        lon_ll = lonmin-4*np.cos(alpha)-4*np.sin(alpha)
        lat_ll = latmin-4*np.sin(alpha)+4*np.cos(alpha)
        lon_lr = lonmin-4*np.cos(alpha)+4*np.sin(alpha)
        lat_lr = latmin-4*np.sin(alpha)-4*np.cos(alpha)        
    else:
        lonmin = lon[np.where(lat==latmin)[0][0]]
        lonmax = lon[np.where(lat==latmax)[0][0]]
        if lonmin==lonmax:
            alpha = np.pi/2
        else:
            alpha = np.arctan(float(latmax-latmin)/float(lonmax-lonmin))
        lon_ul = lonmax+np.sign(alpha)*4*np.cos(alpha)-4*np.sin(alpha)
        lat_ul = latmax+np.sign(alpha)*4*np.sin(alpha)+4*np.cos(alpha)
        lon_ur = lonmax+np.sign(alpha)*4*np.cos(alpha)+4*np.sin(alpha)
        lat_ur = latmax+np.sign(alpha)*4*np.sin(alpha)-4*np.cos(alpha)
        lon_ll = lonmin-np.sign(alpha)*4*np.cos(alpha)-4*np.sin(alpha)
        lat_ll = latmin-np.sign(alpha)*4*np.sin(alpha)+4*np.cos(alpha)
        lon_lr = lonmin-np.sign(alpha)*4*np.cos(alpha)+4*np.sin(alpha)
        lat_lr = latmin-np.sign(alpha)*4*np.sin(alpha)-4*np.cos(alpha)
    lon = np.array([lon_ul, lon_ur, lon_lr, lon_ll])
    lat = np.array([lat_ul, lat_ur, lat_lr, lat_ll])
    lon[lon<0]=lon[lon<0]+360.
    lon[lon>=360]=lon[lon>=360]-360.
    lat[lat>90]=90.
    lat[lat<-90]=-90.
    POLYGON_l = shp.Polygon(((lon[0], lat[0]), (lon[1], lat[1]), (lon[2], lat[2]), (lon[3], lat[3])))
    return POLYGON_l

    
def dlProgress(count, blockSize, totalSize):
    percent = int(count*blockSize*100/totalSize)
    sys.stdout.write("\r%2d%%" % percent)
    sys.stdout.flush()


track, spd, pres, time, basin, RMW = extract_track(cyclone_name)

""" ------- STEP 1 : check ephemerides for track matching ------- """
if switch_ephem_search == 1:

    pps_dl_website = 'arthurhou.pps.eosdis.nasa.gov/gpmdata/'
    login = 'leo.vinour@ifremer.fr'
    list_ephems_match = []
    for i in range(1,len(time)):
        date = time[i]
        date_t = datetime.datetime(int(date[0:4]),int(date[4:6]),int(date[6:8]),int(date[8:10]))
        date_p = time[i-1]
        date_t_p = datetime.datetime(int(date_p[0:4]),int(date_p[4:6]),int(date_p[6:8]),int(date_p[8:10]))
        yy = date_p[0:4]
        mm = date_p[4:6]
        dd = date_p[6:8]
        HH = date_p[8:10]
        print 'Searching GPM 3D files between '+date_p+' and '+date
        lat_p = track[1][i-1]
        lon_p = track[0][i-1]
        lat = track[1][i]
        lon = track[0][i]
        POLYGON = define_POLYGON([lat_p,lat],[lon_p,lon])
        dir_ephem = urllib2.urlopen('ftp://'+login+':'+login+'@'+pps_dl_website+'geolocation/'+yy+'/'+mm+'/'+dd+'/').read()
        list_ephem = dir_ephem.split('\n')[1::4]
        list_ephems = []
        for line in list_ephem:
            ephem = line.split(yy+' ')[-1].split(' ->')[0]
            ephem = urllib2.urlopen('ftp://'+login+':'+login+'@'+pps_dl_website+'geolocation/'+yy+'/'+mm+'/'+dd+'/'+ephem).read()
            coords = ephem.split('Lat      Lon      Alt   EDG SP1 SP2        UTCA Time')[-1].split('\n')[2:-1]
            lons_gpm = []
            lats_gpm = []
            times_gpm = []
            for pos in coords:
                t_gpm = pos.split(' ')[-1]
                times_gpm.append(datetime.datetime(int(t_gpm[0:4]),int(t_gpm[5:7]),int(t_gpm[8:10]),int(t_gpm[11:13]),int(t_gpm[14:16])))
                lats_gpm.append(float(pos[68:76].split(' ')[-1]))
                lons_gpm.append(float(pos[77:85].split(' ')[-1]))
            lats_gpm = np.asarray(lats_gpm)
            lons_gpm = np.asarray(lons_gpm)
            lons_gpm[lons_gpm<0] = lons_gpm[lons_gpm<0]+360
            cond_contains = any((shp.point.Point(lons_gpm[i],lats_gpm[i]).within(POLYGON)) & (times_gpm[i]>=date_t_p) & (times_gpm[i]<=date_t) \
                                for i in range(0,len(lats_gpm)))
            if cond_contains == True:
                print 'Found matching file: '+ line.split(yy+' ')[-1].split(' ->')[0]
                list_ephems_match.append(line.split(yy+' ')[-1].split(' ->')[0])
        fl = open('list_ephems_match.txt','w')
        for item in list_ephems_match:
            fl.write("%s\n" %item)
        fl.close()

""" ------ STEP 2 : download corresponding GPM DPR-GMI 3D files ------ """

if switch_file_download == 1:
    
    pps_dl_website = 'arthurhou.pps.eosdis.nasa.gov/gpmdata/'
    login = 'leo.vinour@ifremer.fr'
    
    fl = open ('list_ephems_match.txt','r')
    records = fl.readlines()
    fl.close()
    recap_GPM3D = []
    for i in range(0,len(records)):
        line = records[i]
        yy = line.split('.')[1][0:4]
        mm = line.split('.')[1][4:6]
        dd = line.split('.')[1][6:8]
        time_beg = line.split('.')[2][0:6]
        date_t = datetime.datetime(int(yy),int(mm),int(dd),int(time_beg[0:2]),int(time_beg[2:4]),int(time_beg[4:6]))
        dir_file = urllib2.urlopen('ftp://'+login+':'+login+'@'+pps_dl_website+yy+'/'+mm+'/'+dd+'/radar/')
        dir_files = dir_file.read()
        dir_file.close()
        dprgmis = dir_files.split('2B.GPM.DPRGMI.CORRA')[1::]
        file_names = []
        dates_fl = []
        for dprgmi in dprgmis[::2]:
            file_name = '2B.GPM.DPRGMI.CORRA'+dprgmi.split('.HDF5')[0]+'.HDF5'
            file_names.append(file_name)
            yy_fl = file_name.split('.')[4][0:4]
            mm_fl = file_name.split('.')[4][4:6]
            dd_fl = file_name.split('.')[4][6:8]
            time_fl = file_name.split('.')[4][10:16]
            dates_fl.append(datetime.datetime(int(yy_fl),int(mm_fl),int(dd_fl),int(time_fl[0:2]),int(time_fl[2:4]),int(time_fl[4:6])))
        dates_fl = np.asarray(dates_fl)
        ii = np.where(np.abs(dates_fl-date_t) == np.min(np.abs(dates_fl-date_t)))
        file_name = file_names[ii[0][0]]
        pbar = ProgressBar(widgets=[Percentage(), Bar()])
        if not os.path.isfile(download_directory+file_name):
            print "Downloading "+file_name+": "
            urllib.urlretrieve('ftp://'+login+':'+login+'@'+pps_dl_website+yy+'/'+mm+'/'+dd+'/radar/'+file_name, download_directory+file_name, reporthook = dlProgress)
            urllib.urlcleanup()
        recap_GPM3D.append(download_directory+file_name+' '+cyclone_name)
        fl = open('recap_GPM_3D_'+cyclone_name+'.txt','w')
        for item in recap_GPM3D:
            fl.write("%s\n" %item)
        fl.close()
