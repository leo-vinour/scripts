#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Sun Jul 11 20:39:37 2021

@author: lvinour
"""
import sys
import os
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/')
from data_plot_lib import def_map,def_map_objects,make_cmap,plot_colourline,make_colorbar
from scipy.spatial import ConvexHull
import shapely.geometry as shp
import netCDF4 as nc4
import numpy as np
import datetime
import matplotlib.pyplot as plt


file_d01='/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/LESTER/outputs_frc_wrf/wrfout_d01_U.nc'
file_d02='/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/LESTER/outputs_frc_wrf/wrfout_d02_U.nc'
file_d03='/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/LESTER/outputs_frc_wrf/wrfout_d03_U.nc'


files = [file_d01,file_d02,file_d03]
fl = files[0]
nc = nc4.Dataset(fl,'r')
t_vect = np.array([datetime.datetime.strptime(''.join(ii),'%Y-%m-%d_%H:%M:%S') for ii in nc.variables['Times'][:]])
for tt in range(0,len(t_vect)):
    fig,ax = plt.subplots(figsize=(20,8))
    cm_cyc = make_cmap(['k','darkslategrey','teal','darkturquoise',
                        'turquoise','paleturquoise','lightcyan','azure','ivory','gold','darkorange','orangered','firebrick','m','magenta'])
        
    for k in range(0,len(files)):
        fl = files[k]
        date = t_vect[tt]
        nc = nc4.Dataset(fl,'r')
        lon = nc.variables['XLONG'][tt].squeeze()
        lat = nc.variables['XLAT'][tt].squeeze()
        U = nc.variables['UV'][tt].squeeze()

        hull = ConvexHull(np.transpose([lon.ravel(),lat.ravel()]))
        poly = shp.Polygon(hull.points[hull.vertices])
        lons_poly,lats_poly = poly.exterior.xy

        if fl==files[0]:
            map = def_map(lon,lat,0.5,0.5)
            def_map_objects(map,5,5)            
        xx,yy = map(lon,lat)
        xx_poly,yy_poly = map(lons_poly,lats_poly)
        cnt = map.contourf(xx,yy,U,zorder=k+1,cmap=cm_cyc,levels=np.linspace(0,50,40))
        map.plot(xx_poly,yy_poly,'--w',zorder=k+1)
        if k>1:
            lons_eye = np.mean(np.mean(lon,axis=1),axis=0)
            lats_eye = np.mean(np.mean(lat,axis=1),axis=0)
            xx_eye,yy_eye = map(lons_eye,lats_eye)
            map.plot(xx_eye,yy_eye,'*r',alpha=0.5,zorder=k+1)
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    cbar = make_colorbar(cnt,ax,label='Wind Speed (m/s)')
    fig.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_snapshots/wind_field_wrf_3dom_'+'%003d' %(tt)+'.png',dpi=100)
    plt.close(fig)

            
        

fig,ax = plt.subplots(figsize=(10,10))
files = [file_d01,file_d02,file_d03]
for k in range(0,len(files)):
    fl = files[k]
    nc = nc4.Dataset(fl,'r')
    t_vect = np.array([datetime.datetime.strptime(''.join(ii),'%Y-%m-%d_%H:%M:%S') for ii in nc.variables['Times'][:]])
    date = t_vect[55]
    if date==[]:
        i_date = np.arange(0,len(t_vect))
    elif type(date)==np.int:
        i_date = date
    else:
        i_date = np.where(t_vect==date)[0]
    lon = nc.variables['XLONG'][i_date].squeeze()
    lat = nc.variables['XLAT'][i_date].squeeze()
    U10 = nc.variables['U10'][i_date].squeeze()
    V10 = nc.variables['V10'][i_date].squeeze()
    psfc = nc.variables['PSFC'][i_date].squeeze()
    msk = nc.variables['LANDMASK'][i_date].squeeze()
    if k>1:
        lons = nc.variables['XLONG'][:]
        lats = nc.variables['XLAT'][:]
        lons_eye = np.mean(np.mean(lons,axis=1),axis=1)
        lats_eye = np.mean(np.mean(lats,axis=1),axis=1)
    nc.close()
    hull = ConvexHull(np.transpose([lon.ravel(),lat.ravel()]))
    poly = shp.Polygon(hull.points[hull.vertices])
    lons_poly,lats_poly = poly.exterior.xy
    
    cm_cyc = make_cmap(['k','darkslategrey','teal','darkturquoise',
                                'turquoise','paleturquoise','lightcyan','azure','ivory','gold','darkorange','orangered','firebrick','m','magenta'])
    if k==0:
        map = def_map(lon,lat,0.5,0.5)
        def_map_objects(map,5,5)
    xx,yy = map(lon,lat)
    xx_poly,yy_poly = map(lons_poly,lats_poly)
    cnt = map.contourf(xx,yy,np.sqrt(U10**2+V10**2),zorder=k+1,cmap=cm_cyc,levels=np.linspace(0,50,40))
    map.plot(xx_poly,yy_poly,'--w',zorder=k+1)
    if k>1:
        xx_eye,yy_eye = map(lons_eye,lats_eye)
        map.plot(xx_eye,yy_eye,'-r',alpha=0.5,zorder=k+1)
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    cbar = make_colorbar(cnt,ax,label='Wind Speed (m/s)')
    
    if k==2:
        nc = nc4.Dataset(fl,'r')
        t_vect = np.array([datetime.datetime.strptime(''.join(ii),'%Y-%m-%d_%H:%M:%S') for ii in nc.variables['Times'][:]])
        i_dates = np.arange(0,80)
        for i_date in i_dates:
            lon = nc.variables['XLONG'][i_date].squeeze()
            lat = nc.variables['XLAT'][i_date].squeeze()
            U10 = nc.variables['U10'][i_date].squeeze()
            V10 = nc.variables['V10'][i_date].squeeze()
            psfc = nc.variables['PSFC'][i_date].squeeze()
            msk = nc.variables['LANDMASK'][i_date].squeeze()
            if k>1:
                lons = nc.variables['XLONG'][:]
                lats = nc.variables['XLAT'][:]
                lons_eye = np.mean(np.mean(lons,axis=1),axis=1)
                lats_eye = np.mean(np.mean(lats,axis=1),axis=1)
            windspd = np.sqrt(U10**2+V10**2)
            fig1,ax = plt.subplots(figsize=(6,5))
            map = def_map(lon,lat,0.5,0.5)
            def_map_objects(map,5,5)
            xx,yy = map(lon,lat)
        
            
            ax.set_xlabel('Longitude ($^{\circ}$)',fontsize=16,labelpad=30)
            ax.set_ylabel('Latitude ($^{\circ}$)',fontsize=16,labelpad=45)
            wind_plt=ax.contourf(xx,yy,windspd,cmap=cm_cyc,levels=np.linspace(0,50,50))
            ax.contour(xx,yy,windspd,colors='k',linewidths=0.1,levels=np.linspace(0,50,20))
            #center=ax.scatter(xx_eye,yy_eye,s=60,alpha=0.6,marker='X',c='darkred',edgecolors='k')
            #track=plot_track(xx_bt,yy_bt,winds_bt,map)
            #ax.legend((center,track[0]),('extracted center','best-track'))
            cbar = make_colorbar(wind_plt,ax)
            cbar.ax.set_ylabel('Wind Speed (m/s)',fontsize=14)
            fig1.tight_layout()
            
            plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_snapshots/wind_field_wrf_'+str(i_date)+'.png',dpi=400)
            plt.close(fig1)

    
    
fig.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_3domains.png',dpi=500)



