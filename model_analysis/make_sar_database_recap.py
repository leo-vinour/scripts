#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Thu May  9 10:18:48 2019

@author: lvinour
"""

import sys
import os
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
import numpy as np
from mpl_toolkits.basemap import Basemap
import matplotlib as mpl
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.collections import PolyCollection
#import cmocean
import matplotlib
import matplotlib.cm as cm
import matplotlib.ticker as ticker
import netCDF4 as nc4
import manga_cm
import datetime
import cmocean
mangacm = manga_cm.manga_cm()
from data_plot_lib import *
from data_process_lib import open_SAR_image


def plot_recap_sar_database(image_list,dates_list,basins_list,cycnames_list,file_bt_ibtracs):

    fig,ax = plt.subplots(figsize=(15,10))
    map = Basemap(projection='mill',lon_0=180,resolution='i')
    map.bluemarble(alpha=0.5)
    #map.drawcoastlines()
    map.drawparallels(np.arange(-90,90,30),labels=[1,0,0,0])
    map.drawmeridians(np.arange(map.lonmin,map.lonmax+30,60),labels=[0,0,0,1])
    nc_bt = nc4.Dataset(file_bt_ibtracs,'r','NETCDF4')        
    #names = np.array([''.join(line[line.mask==False].data) for line in nc_bt.variables['name'][:]])
    years = nc_bt.variables['season'][:].data
    ids_acq_period = np.where(years >= 2014)
    IDs = np.array([''.join(line[0][line[0].mask==False].data) for line in nc_bt.variables['usa_atcf_id'][:]])
    IDs = np.array(['b'+ID.lower() for ID in IDs])
    for i in ids_acq_period[0]:
        print i
        lon_bt = nc_bt.variables['lon'][i]
        lon_bt[lon_bt<0] = lon_bt[lon_bt<0]+360
        lat_bt = nc_bt.variables['lat'][i]
        spd_bt = nc_bt.variables['usa_wind'][i]
        xx,yy = map(lon_bt,lat_bt)
        map.plot(xx,yy,c='k',linewidth=0.3,zorder=1)
        map.scatter(xx,yy,c=spd_bt,s=0.1,cmap='jet',zorder=2)
    nc_bt.close()
    for j in range(0,len(image_list)):
        print j
        lon,lat,windspd,winddir,nrcs,nd,FB_2,F_3 = open_SAR_image(image_list[j])
        lon[lon<0] = lon[lon<0]+360.
        xx,yy = map(lon,lat)
        map.pcolormesh(xx,yy,windspd,vmin=0.0,vmax=80.,cmap='gray',alpha=0.4,antialiased=True,zorder='3')
    plt.savefig('recap_sar_database_map_low.png',dpi=500)
    
    fig,ax = plt.subplots(figsize=(6,3))
    #basins_list_int = basins_list.copy()
    basins = ['\n'.join(bas.split(' ')) for bas in basins_list]
    labels = list(set(basins_list))
#    for ii in range(0,len(labels)):
#        basins_list_int[basins_list_int==labels[ii]]=ii
#    basins_list_int = basins_list_int.astype(float)
    plt.hist(basins,bins=np.arange(len(labels))-0.5,ec="k")
    plt.annotate('NA/AL : Northern Atlantic\nEP: Eastern Pacific\nWP: Western Pacific\nCP:Central Pacific\nSP/SH: Southern Pacific\nSI: \
    Southern Indian',xy=(0.96, 0.96),xycoords='axes fraction',ha='right',va='top',bbox=dict(boxstyle="round",ec='g',fc='w'),fontsize=10)
    plt.ylabel('SAR images count')
    plt.xticks(fontsize=9)
    #plt.xticks(rotation=50)
    
    fig,ax = plt.subplots(figsize=(6,3))
    years_list = [datetime.datetime.strptime(date,'%Y/%m/%d, %H:%M:%S').year for date in dates_list]
    labels = np.sort(list(set(years_list)))
#    for ii in range(0,len(labels)):
#        basins_list_int[basins_list_int==labels[ii]]=ii
#    basins_list_int = basins_list_int.astype(float)
    plt.hist(years_list,bins=labels-0.5,ec="k")
    plt.ylabel('SAR images count')
    ax.set_xticks(labels)
    ax.set_xticklabels([str(int(lab)) for lab in labels])
    plt.xticks(fontsize=9)
    #plt.xticks(rotation=50)
    
    fig,ax = plt.subplots(figsize=(6,3))
    