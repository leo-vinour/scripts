#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Wed Mar 25 09:58:09 2020

@author: lvinour
"""

import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/')
from data_plot_lib import def_map,def_map_objects,plot_track
from data_process_lib import haversine,extract_infos_bt
import datetime
import netCDF4 as nc4
import numpy as np
import matplotlib.pyplot as plt

path_bt_atcf = '/home/datawork-cersat-public/archive/provider/noaa/mirrors/ftp.emc.ncep.noaa.gov/wd20vxt/hwrf-init/decks/'
file_bt_ibtracs = '/home/datawork-cersat-public/project/shoc/best_tracks/IBTrACS.ALL.v04r00.nc'
nc = nc4.Dataset(file_bt_ibtracs,'r','NETCDF4')
names = np.array([''.join(line[line.mask==False].data) for line in nc.variables['name'][:]])
years = nc.variables['season'][:].data
IDs = np.array([''.join(line[0][line[0].mask==False].data) for line in nc.variables['usa_atcf_id'][:]])
IDs = np.array(['b'+ID.lower() for ID in IDs])

cycname = 'LANE'
date = datetime.datetime.strptime('20180816','%Y%m%d')
if cycname[0]=='b':
    i_cyc = np.where(cycname==IDs)[0]
else:
    i_cyc = np.where((cycname==names) & (date.year==years))[0]
if len(i_cyc)>0:
    if cycname != 'no':
        basincd,infos_bt = extract_infos_bt(cycname,date,file_bt_ibtracs,nc,i_cyc,path_bt_atcf,type_bt='ibtracs')
lons_bt,lats_bt,U_bt = infos_bt['XEYE_VECT'],infos_bt['YEYE_VECT'],infos_bt['INTENS_VECT']

lons = [[-175,-110],[-163,-125],[-155,-135]]
lats = [[-5,40],[5,25],[12,15]]

resolutions_km = [27,9,3]

def fct_plot_domains_wrf(lons,lats,TC_name,lons_bt,lats_bt,U_bt,resolutions_km):
    
    lons = np.array(lons).astype(float)
    lats = np.array(lats).astype(float)
    colors = ['k','crimson','darkblue']
    central_lon = np.mean(lons[0])
    central_lat = np.mean(lats[0])
    text_anno = 'central_lon='+str(central_lon)+', central_lat='+str(central_lat)+'\n'
    fig,ax = plt.subplots(figsize=(10,(10*np.diff(lats[0])/np.diff(lons[0]))[0]))
    map = def_map(lons[0],lats[0],4,4)
    def_map_objects(map,5,5)
    xx,yy = map(lons,lats)
    xx_bt,yy_bt = map(lons_bt,lats_bt)
    npi_x,npi_y,npi_st_x,npi_st_y = [],[],[],[]
    for i in range(0,len(lons)):
        map.plot([xx[i][0],xx[i][0],xx[i][1],xx[i][1],xx[i][0]],\
                 [yy[i][0],yy[i][1],yy[i][1],yy[i][0],yy[i][0]],'--',c=colors[i],zorder=10)
        plot_track(xx_bt,yy_bt,U_bt,map)
        npixels_x,npixels_y = int(haversine(lons[i][0],np.mean(lats[i]),lons[i][1],np.mean(lats[i]))/resolutions_km[i]),\
                              int(haversine(np.mean(lons[i]),lats[i][0],np.mean(lons[i]),lats[i][1])/resolutions_km[i])
        npi_x.append(npixels_x)
        npi_y.append(npixels_y)
        text_anno+='x_dim_d0'+str(i+1)+'='+str(npixels_x)+', y_dim_d0'+str(i+1)+'='+str(npixels_y)+'\n'
        if i>0:
            npi_start_x = int(haversine(lons[i-1][0],lats[i][0],lons[i][0],lats[i][0])/resolutions_km[i-1])
            npi_start_y = int(haversine(lons[i][0],lats[i-1][0],lons[i][0],lats[i][0])/resolutions_km[i-1])
            npi_st_x.append(npi_start_x)
            npi_st_y.append(npi_start_y)
            text_anno+='i_str_d0'+str(i+1)+'='+str(npi_start_x)+', j_str_d0'+str(i+1)+'='+str(npi_start_y)+'\n'
        
    plt.text(0.01,0.01,text_anno,{'color': 'black', 'fontsize': 12, 'ha': 'left', 'va': 'bottom',
          'bbox': dict(boxstyle="round", fc="white", ec="black", pad=0.2)},transform=ax.transAxes)
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/def_domains_WRF_'+'_'+TC_name+'_'.join([str(ii) for ii in resolutions_km])+'.png')
    
fct_plot_domains_wrf(lons,lats,cycname,lons_bt,lats_bt,U_bt,resolutions_km)
    
        