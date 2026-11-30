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


def fct_plot_domains_wrf(lons,lats,TC_name,t_0,time_bt,lons_bt,lats_bt,U_bt,resolutions_km):
    
    lons = np.array(lons).astype(float)
    lats = np.array(lats).astype(float)
    colors = ['k','crimson','darkblue']
    central_lon = np.mean(lons[0])
    central_lat = np.mean(lats[0])
    text_anno = 'central_lon='+str(central_lon)+', central_lat='+str(central_lat)+'\n'
    text_anno += 'lons : ('+','.join(['%.4f' %(i) for i in lons[0]])+')\n'
    text_anno += 'lats : ('+','.join(['%.4f' %(i) for i in lats[0]])+')\n'
    fig,ax = plt.subplots(figsize=(12,(10*np.diff(lats[0])/np.diff(lons[0]))[0]+6))
    map = def_map(lons[0],lats[0],4,4)
    def_map_objects(map,10,10)
    xx,yy = map(lons,lats)
    xx_bt,yy_bt = map(lons_bt,lats_bt)
    npi_x,npi_y,npi_st_x,npi_st_y = [],[],[],[]
    for i in range(0,len(lons)):
        map.plot([xx[i][0],xx[i][0],xx[i][1],xx[i][1],xx[i][0]],\
                 [yy[i][0],yy[i][1],yy[i][1],yy[i][0],yy[i][0]],'--',c=colors[i],zorder=10)
        map.plot(xx_bt[np.abs(time_bt-t_0).argmin()],yy_bt[np.abs(time_bt-t_0).argmin()],'o',c='y',mec='k',ms=10,zorder=11)
        plot_track(xx_bt,yy_bt,U_bt,map)
        npixels_x,npixels_y = int(haversine(lons[i][0],np.mean(lats[i]),lons[i][1],np.mean(lats[i]))/resolutions_km[i]),\
                              int(haversine(np.mean(lons[i]),lats[i][0],np.mean(lons[i]),lats[i][1])/resolutions_km[i])
        if i>0:
            f_refine = resolutions_km[i-1]/resolutions_km[i]
            npixels_x = npixels_x-npixels_x%f_refine+1
            npixels_y = npixels_y-npixels_y%f_refine+1
        npi_x.append(npixels_x)
        npi_y.append(npixels_y)
        text_anno+='x_dim_d0'+str(i+1)+'='+str(npixels_x)+', y_dim_d0'+str(i+1)+'='+str(npixels_y)+'\n'
        if i>0:
            npi_start_x = int(haversine(lons[i-1][0],lats[i][0],lons[i][0],lats[i][0])/resolutions_km[i-1])
            npi_start_y = int(haversine(lons[i][0],lats[i-1][0],lons[i][0],lats[i][0])/resolutions_km[i-1])
            npi_st_x.append(npi_start_x)
            npi_st_y.append(npi_start_y)
            text_anno+='i_str_d0'+str(i+1)+'='+str(npi_start_x)+', j_str_d0'+str(i+1)+'='+str(npi_start_y)+'\n'
            text_anno+='t_beg : '+str(t_0)+'; t_end : '+str(time_bt[-1])
        
    plt.title(text_anno,fontsize=10)
    #plt.tight_layout()
#    plt.text(0.01,0.01,text_anno,{'color': 'black', 'fontsize': 12, 'ha': 'left', 'va': 'bottom',
#          'bbox': dict(boxstyle="round", fc="None", ec="black", pad=0.2)},transform=ax.transAxes)
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/def_domains_WRF_'+'_'+TC_name+'_'+'_'.join([str(ii) for ii in resolutions_km])+'.png')
    


path_bt_atcf = '/home/datawork-cersat-public/archive/provider/noaa/mirrors/ftp.emc.ncep.noaa.gov/wd20vxt/hwrf-init/decks/'
file_bt_ibtracs = '/home/datawork-cersat-public/project/shoc/best_tracks/IBTrACS.ALL.v04r00.nc'
nc = nc4.Dataset(file_bt_ibtracs,'r','NETCDF4')
names = np.array([''.join(line[line.mask==False].data) for line in nc.variables['name'][:]])
years = nc.variables['season'][:].data
IDs = np.array([''.join(line[0][line[0].mask==False].data) for line in nc.variables['usa_atcf_id'][:]])
IDs = np.array(['b'+ID.lower() for ID in IDs])

cycnames = ['MANGKHUT','HAGIBIS','IRMA','LANE','KYARR','FANI','DORIAN','LORENZO','JOANINHA','TRAMI','CEBILE',\
            'COOK','LESTER','DARBY','JIMENA']
dates = [datetime.datetime.strptime('20180906','%Y%m%d'),datetime.datetime.strptime('20191005','%Y%m%d'),
        datetime.datetime.strptime('20170830','%Y%m%d'),datetime.datetime.strptime('20180815','%Y%m%d'),
        datetime.datetime.strptime('20191024','%Y%m%d'),datetime.datetime.strptime('20190427','%Y%m%d'),
        datetime.datetime.strptime('20190824','%Y%m%d'),datetime.datetime.strptime('20190923','%Y%m%d'),
        datetime.datetime.strptime('20190322','%Y%m%d'),datetime.datetime.strptime('20180920','%Y%m%d'),
        datetime.datetime.strptime('20180127','%Y%m%d'),datetime.datetime.strptime('20170408','%Y%m%d'),
        datetime.datetime.strptime('20160827','%Y%m%d'),datetime.datetime.strptime('20160712','%Y%m%d'),
        datetime.datetime.strptime('20150827','%Y%m%d')]

mode = [True,True,True,True,True,True,True,True,True,True,True,True,True,True,True]

pos_moving_nest = [[],[],[],[],[],[],[],[],[],[],[],[],[],[],[]]

for i in range(0,len(cycnames)):
    cycname = cycnames[i]
    date = dates[i]
    
    if cycname[0]=='b':
        i_cyc = np.where(cycname==IDs)[0]
    else:
        i_cyc = np.where((cycname==names) & (date.year==years))[0]
    if len(i_cyc)>0:
        if cycname != 'no':
            basincd,infos_bt = extract_infos_bt(cycname,date,file_bt_ibtracs,nc,i_cyc,path_bt_atcf,type_bt='ibtracs')
    time_bt,lons_bt,lats_bt,U_bt = infos_bt['TIME_VECT'],infos_bt['XEYE_VECT'],infos_bt['YEYE_VECT'],infos_bt['INTENS_VECT']

    ind_0 = np.min(np.where(U_bt>30.)[0])
    ind_end = np.max(np.where(U_bt>30.)[0])
    t_0 = time_bt[ind_0]
    time_bt = time_bt[ind_0:ind_end]
    lons_bt = lons_bt[ind_0:ind_end]
    lats_bt = lats_bt[ind_0:ind_end]
    U_bt = U_bt[ind_0:ind_end]
    moving_nest = True
    default_best_track = mode[i]
    if (default_best_track & moving_nest):
        [lon_n,lat_n] = [lons_bt[np.min(np.where(U_bt>30.)[0])],lats_bt[np.min(np.where(U_bt>30.)[0])]]
        lons = [[lons_bt.min()-8.,lons_bt.max()+8.],[lon_n-4.,lon_n+4.],[lon_n-2.,lon_n+2.]]
        lats = [[lats_bt.min()-8.,lats_bt.max()+8.],[lat_n-4.,lat_n+4.],[lat_n-2.,lat_n+2.]]
        
        
    elif moving_nest:
        [lon_n,lat_n] = [lons_bt[np.min(np.where(U_bt>30.)[0])],lats_bt[np.min(np.where(U_bt>30.)[0])]]
        lons = [[default_best_track[0][0],default_best_track[0][1]],[lon_n-4.,lon_n+4.],[lon_n-2.,lon_n+2.]]
        lats = [[default_best_track[1][0],default_best_track[1][1]],[lat_n-4.,lat_n+4.],[lat_n-2.,lat_n+2.]]
        [lon_n,lat_n] = [lons_bt[np.min(np.where(U_bt>30.)[0])],lats_bt[np.min(np.where(U_bt>30.)[0])]]
        t_0 = time_bt[np.min(np.where(U_bt>30.)[0])]
        t_0 = datetime.datetime(2018,8,16,18,0,0)
        t_end = time_bt[np.max(np.where(U_bt>30.)[0])]
    #    [lon_n,lat_n] = [-128.253,10.7527]
    else:
        lons = [[-165.,-120.],[lon_n-4.,lon_n+4.],[lon_n-2.,lon_n+2.]]
        lats = [[0.,30.],[lat_n-4.,lat_n+4.],[lat_n-2.,lat_n+2.]]
    
    
    resolutions_km = [9,3,1]
    
    fct_plot_domains_wrf(lons,lats,cycname,t_0,time_bt,lons_bt,lats_bt,U_bt,resolutions_km)
        
        