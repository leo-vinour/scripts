#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Fri Jan 26 17:47:26 2018

@author: lvinour
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.basemap import Basemap
import netCDF4 as nc4
import matplotlib as mpl
from extract_track import *
import datetime
from mpl_toolkits.axes_grid1 import make_axes_locatable
from make_colormap import make_colormap
import matplotlib.colors as mcolors

def quick_look_GPM(list_files_tot,list_polygons_tot,cyclone_name):
    traj,spd,time,basin = extract_track(cyclone_name)
    date=[datetime.datetime.strptime(i,'%Y%m%d%H') for i in time]
    lon = np.array(traj[0])
    lat = np.array(traj[1])
    lon[lon<0]=lon[lon<0]+360
    U = np.array(spd)
    lats_tot=[]
    lons_tot=[]
    precip_tot=[]
    c=0
    for i in range(0,len(list_files_tot)):
        if i == c:
            print i           
            ncfile = list_files_tot[i]
            POLYGON = list_polygons_tot[i].exterior.xy
            nc = nc4.Dataset(ncfile, 'r')
            grd = nc.groups['Grid']
            latitude = grd.variables['lat'][:]
            longitude = grd.variables['lon'][:]
            precip = grd.variables['precipitationCal'][:,:]
            nc.close()
            lons,lats=np.meshgrid(longitude,latitude)
            lons[lons<0] = lons[lons<0]+360
            lon_pol = POLYGON[0][0:-1]
            lat_pol = POLYGON[1][0:-1]
            rows,cols = np.where((np.sqrt((lons-lon_pol[0])**2+(lats-lat_pol[0])**2)+np.sqrt((lons-lon_pol[1])**2+(lats-lat_pol[1])**2) + \
                                  np.sqrt((lons-lon_pol[2])**2+(lats-lat_pol[2])**2)+np.sqrt((lons-lon_pol[3])**2+(lats-lat_pol[3])**2)) <= \
                                (np.sqrt((lon_pol[0]-lon_pol[1])**2+(lat_pol[0]-lat_pol[1])**2) + np.sqrt((lon_pol[0]-lon_pol[2])**2 + \
                                 (lat_pol[0]-lat_pol[2])**2)+np.sqrt((lon_pol[0]-lon_pol[3])**2+(lat_pol[0]-lat_pol[3])**2)))
            lats = lats[min(rows):max(rows),min(cols):max(cols)]
            lons = lons[min(rows):max(rows),min(cols):max(cols)]
            precip.mask[:,:]=True
            for ii in range(0,len(rows)):
                precip.mask[rows[ii],cols[ii]]=False
            precip = precip[min(rows):max(rows),min(cols):max(cols)]
            if all(all(precip.data[ii,jj] <= 0 for jj in range(0,len(precip[0]))) for ii in range(0,len(precip))):
                c=c+1
            else:
                precip[precip<=0]=np.nan
                lats_tot.append(lats)
                lons_tot.append(lons)
                precip_tot.append(precip)
        elif list_polygons_tot[i].intersects(list_polygons_tot[c]) == False:
            ncfile = list_files_tot[i]
            POLYGON = list_polygons_tot[i].exterior.xy
            nc = nc4.Dataset(ncfile, 'r')
            grd = nc.groups['Grid']
            latitude = grd.variables['lat'][:]
            longitude = grd.variables['lon'][:]
            precip = grd.variables['precipitationCal'][:,:]
            lons,lats=np.meshgrid(longitude,latitude)
            lons[lons<0] = lons[lons<0]+360
            lon_pol = POLYGON[0][0:-1]
            lat_pol = POLYGON[1][0:-1]
            rows,cols = np.where((np.sqrt((lons-lon_pol[0])**2+(lats-lat_pol[0])**2)+np.sqrt((lons-lon_pol[1])**2+(lats-lat_pol[1])**2) + \
                                  np.sqrt((lons-lon_pol[2])**2+(lats-lat_pol[2])**2)+np.sqrt((lons-lon_pol[3])**2+(lats-lat_pol[3])**2)) <= \
                                (np.sqrt((lon_pol[0]-lon_pol[1])**2+(lat_pol[0]-lat_pol[1])**2) + np.sqrt((lon_pol[0]-lon_pol[2])**2 + \
                                 (lat_pol[0]-lat_pol[2])**2)+np.sqrt((lon_pol[0]-lon_pol[3])**2+(lat_pol[0]-lat_pol[3])**2)))
            lats = lats[min(rows):max(rows),min(cols):max(cols)]
            lons = lons[min(rows):max(rows),min(cols):max(cols)]
            precip.mask[:,:]=True
            for ii in range(0,len(rows)):
                precip.mask[rows[ii],cols[ii]]=False
            precip = precip[min(rows):max(rows),min(cols):max(cols)]
            if all(all(precip.data[ii,jj] <= 0 for jj in range(0,len(precip[0]))) for ii in range(0,len(precip))):
                continue
            else:
                precip[precip<=0]=np.nan
                lats_tot.append(lats)
                lons_tot.append(lons)
                precip_tot.append(precip)
                nc.close()
                c=i-1

    fig = plt.figure(figsize = (10,10))
    map = Basemap(projection = 'merc',llcrnrlon = np.min(lon)-6,llcrnrlat = np.min(lat)-6,urcrnrlon = np.max(lon)+6,urcrnrlat = np.max(lat)+6,resolution='i')
    map.drawcoastlines()
    map.drawcountries()
    map.drawmapboundary(fill_color='darkturquoise')
    map.fillcontinents(color='#ddaa66',lake_color='darkturquoise')
    map.drawcountries()
    parallels = np.arange(np.floor(map.llcrnrlat+1),np.floor(map.urcrnrlat+1),(np.floor(map.urcrnrlat+1)-np.floor(map.llcrnrlat+1))/4)
    meridians = np.arange(np.floor(map.llcrnrlon+1),np.floor(map.urcrnrlon+1),(np.floor(map.urcrnrlon+1)-np.floor(map.llcrnrlon+1))/4)
    map.drawparallels(parallels,labels = [1,0,0,0],fontsize = 10)
    map.drawmeridians(meridians,labels = [0,0,0,1],fontsize = 10)
    xx_trck,yy_trck = map(lon,lat)
    cmap_trck = mpl.colors.ListedColormap(['deepskyblue','aqua','lightyellow','gold','darkorange','orangered','firebrick'])
    norm = mpl.colors.BoundaryNorm([0,34,64,83,96,114,135,200], cmap_trck.N)
    track = map.scatter(xx_trck[::2],yy_trck[::2],c=U[::2],cmap=cmap_trck,norm=norm,s=15,zorder=3)
    map.plot(xx_trck,yy_trck,zorder=3)       
    for i in range(0,len(lats_tot)):   
        xx,yy = map(lons_tot[i],lats_tot[i])
        if np.nanmin(precip_tot[i]) != np.nanmax(precip_tot[i]):
            c = mcolors.ColorConverter().to_rgb
            rvb = make_colormap([c('cyan'), c('yellow'), 0.01, c('yellow'), c('red'), 0.03, c('red'),c('blue'),0.1,c('blue'),c('black'),0.5,c('black'), \
                                 c('white'),0.7,c('white'),c('brown'),0.9,c('brown')])
            levels=np.linspace(np.nanmin(precip_tot[i]),np.nanmax(precip_tot[i]),1000)
            if np.nanmax(precip_tot[i]) >= 0.8:
                precip_plt = map.contourf(xx, yy, precip_tot[i], levels, cmap = rvb,zorder=2)
            else:
                precip_plt = map.contourf(xx, yy, precip_tot[i], levels, cmap = rvb,zorder=1)
    
    path='/home3/homedir7/perso/lvinour/Documents/these/GPM_track_matching/'+cyclone_name+'/'
    plt.title('GPM precipitation data for cyclone '+cyclone_name+', '+date[0].strftime('%Y/%m/%d')+'-'+date[-1].strftime('%Y/%m/%d'))
    ax = plt.gca()
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("bottom", size = "2%", pad=0.5)
    cmap_trk = plt.colorbar(track,cax=cax,orientation='horizontal')
    cmap_trk.ax.set_xticklabels(['TD','TS','Cat 1', 'Cat 2', 'Cat 3', 'Cat 4', 'Cat 5'])
    cmap_trk.ax.set_xlabel('cyclone intensity (Saffir-Simpson scale)')
    cax = divider.append_axes("right", size = "2%", pad=0.02)
    cmap_alt = plt.colorbar(precip_plt,cax=cax)
    cmap_alt.ax.set_ylabel('analysed precipitation (mm/hr)')
    plt.savefig(path+cyclone_name+'_GPM_recap.png', dpi = 1000)
    print 'Quicklook saved to '+path+cyclone_name+'_GPM_recap.png'
    plt.close(fig)