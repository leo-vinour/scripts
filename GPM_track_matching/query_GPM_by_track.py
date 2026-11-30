#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Fri Jan 26 17:07:12 2018

@author: lvinour
"""

from mpl_toolkits.basemap import Basemap
import os
import glob
import numpy as np
#import commands
import datetime
import netCDF4 as nc4
#import pdb
import shapely.geometry as shp
import time
from quick_look_GPM import *
import fnmatch
import subprocess


def query_gpm_leovinour(begin_date,end_date,POLYGON_l,outfile,cyclone_name):
    print 'Searching for GPM data'
    path = '/home/cercache/users/fpaul/downloads/gpm/imerg/3B-30min/late/'
    year = begin_date[0:4]
    month = begin_date[4:6]
    day = begin_date[6:8]
    list_files=[]
#    begin_date_t = datetime.datetime(int(begin_date[0:4]), int(begin_date[4:6]), int(begin_date[6:8]), int(begin_date[8:10]))
#    end_date_t = datetime.datetime(int(end_date[0:4]), int(end_date[4:6]), int(end_date[6:8]), int(end_date[8:10]))
#    for root, directories,files in os.walk(path+year+month+'/'):
#        for name in (names for names in files if fnmatch.fnmatch(names, '*'+year+month+day+'*V03*')):
#            date_file = name.split('/')[-1].split('.')[4].split('-')[0]
#            t_file = name.split('/')[-1].split('.')[4].split('-')[2]
#            date_file_t = datetime.datetime(int(date_file[0:4]), int(date_file[4:6]), int(date_file[6:8]), int(t_file[1:3]), int(t_file[3:5]), int(t_file[5:7]))
#            if (date_file_t >= begin_date_t and date_file_t <= end_date_t) and (os.path.isfile(root+name)):
#                list_files.append(root+name)
    for i in range(int(begin_date),int(end_date)):
        if int(str(i)[-2::])<24:
            list_files.extend(subprocess.check_output('find '+path+year+month+'/'+'*'+year+month+day+'-S'+str(i)[-2::]+'*V03*',shell='True').split('\n')[0:-1])
        else:
            break
#    outlist = []
#    polygons_list = []
    c = len(list_files)
    #start_time = time.time()
#    for fl in (fl for fl in list_files if len(list_files)>0):
#        print fl
#        nc=nc4.Dataset(fl, 'r')
#        grid = nc.groups['Grid']
#        lat = grid.variables['lat'][:]
#        lon = grid.variables['lon'][:]
#        precip = grid.variables['precipitationCal'][:][:]
#        lon[lon<0]=lon[lon<0]+360
#        a = any(any((shp.point.Point(lon[i],lat[j]).within(POLYGON_l) and precip.mask[i][j] != True) for i in range(0,len(lat[::3]))) for j in range(0,len(lon[::3])))
#        if a == True:
#            print 'File matching: ' + fl
#            outlist.append(fl)
#            polygons_list.append(POLYGON_l)
#            c=c+1
#    print("--- %s seconds ---" % (time.time() - start_time))
#    if len(outlist)!=0:
#       file=open(outfile, 'w')
#       for item in outlist:
#           file.write("%s\n" % item)
#       file.close()
#    else:
#       print 'No data available'
    return list_files,c

def define_POLYGON(lat,lon):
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

def query_gpm(cyclones):
    path_cyc = '/home3/homedir7/perso/lvinour/Documents/these/best_tracks/stored/'
    track_fl = glob.glob(path_cyc+cyclones+'.dat')
    for track_file in track_fl:
            cyclone_name = track_file.split('/')[-1][0:-4]
            if_id = open(track_file,'r')
            records = if_id.readlines()
            if_id.close()
            records_u=[]
            for i in range(0,len(records)):
                if (records[i].split(',')[11]=='  34'):
                    records_u.append(records[i])
            records = records_u
            basin = ''
            number = ''
            lat = []
            lon = []
            count = 0
            list_files_tot=[]
            #list_polygons_tot=[]
            for i in range(1,len(records)):
                rcds_p = records[i-1]
                strs_p=rcds_p.split(',')
                time_str_p = strs_p[2].strip(' ')
                rcds = records[i]
                strs=rcds.split(',')
                basin = strs[0].strip()
                number = strs[1].strip()
                time_str = strs[2].strip(' ')
#		print (time_str)
                yy = time_str[0:4]
                mm = time_str[4:6]
                dd = time_str[6:8]
                HH = time_str[8:10]
                yy_p = time_str_p[0:4]
                mm_p = time_str_p[4:6]
                dd_p = time_str_p[6:8]
                HH_p = time_str_p[8:10]
                print(yy_p,mm_p,dd_p,HH_p,yy,mm,dd,HH)
                lat_str = strs[6].strip()
                if lat_str[-1] == 'N':
                    lat_t = float(lat_str[0:-1])*0.1
                else:
                    lat_t = float(lat_str[0:-1])*-0.1
                lon_str = strs[7].strip()
                if lon_str[-1] == 'E':
                    lon_t = float(lon_str[0:-1])*0.1
                else:
                    lon_t = float(lon_str[0:-1])*-0.1
                Basemap(llcrnrlon=lon_t-1, llcrnrlat=lat_t-1,urcrnrlon=lon_t+1,
                            urcrnrlat=lat_t+1, resolution='l')
#       if not m.is_land(lon_t,lat_t):
                lat.append(lat_t)
                lon.append(lon_t)
                lat_str_p = strs_p[6].strip()
                if lat_str_p[-1] == 'N':
                    lat_t_p = float(lat_str_p[0:-1])*0.1
                else:
                    lat_t_p = float(lat_str_p[0:-1])*-0.1
                lon_str_p = strs_p[7].strip()
                if lon_str_p[-1] == 'E':
                    lon_t_p = float(lon_str_p[0:-1])*0.1
                else:
                    lon_t_p = float(lon_str_p[0:-1])*-0.1
                Basemap(llcrnrlon=lon_t_p-1, llcrnrlat=lat_t_p-1,urcrnrlon=lon_t_p+1,
                            urcrnrlat=lat_t_p+1, resolution='l')
#       if not m.is_land(lon_t_p,lat_t_p):
                lat.append(lat_t_p)
                lon.append(lon_t_p)
                print(lat,lon)
                POLYGON_l = define_POLYGON(lat,lon)
                name = basin+'_'+number
                path='/export/home_leo/leo_data/these/GPM_track_matching/'+cyclone_name+'/'
                if (os.path.isdir(path)==False):
                    os.system('mkdir -p '+path)
                outfile = path+name+'_'+yy_p+mm_p+dd_p+HH_p+'_GPM_files.txt'
                end_date = yy+mm+dd+HH
                begin_date = yy_p+mm_p+dd_p+HH_p
                list_files,c = query_gpm_leovinour(begin_date,end_date,POLYGON_l,outfile,cyclone_name)
                list_files_tot.extend(list_files)
                #list_polygons_tot.extend(list_polygons)
                if c!=0:
                    print 'Found matching files between '+begin_date+' and '+end_date
                count = count+c
                lat = []
                lon = []
                if ((rcds == records[-1]) and (count != 0)):
                    print ('Writing GPM file paths to ' +outfile+ ' for '+cyclone_name)
                    #for i in list_files_tot:
                    #    quick_look_SST(i,list_polygons_tot[-1],cyclone_name)
                    #quick_look_GPM(list_files_tot,list_polygons_tot,cyclone_name)
                    file=open(path+'output_list_GPM.txt', 'w')
                    for i in range(0,len(list_files_tot)):
                        file.write("%s\n" %list_files_tot[i]+'\n')
                    file.close()
                elif ((rcds == records[-1]) and (count == 0)):
                    print ('No GPM data matching cyclone '+cyclone_name)
                    
query_gpm('LESTER_ep_2016')
