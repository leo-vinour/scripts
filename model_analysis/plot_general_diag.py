#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 15 08:57:50 2018

@author: Leo VINOUR
"""

import sys  
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
from data_process_lib import haversine, theta_s1, tonan_outliers
from data_plot_lib import def_map,def_map_objects,plot_track,plot_colourline,cmap_trck
import numpy as np
from extract_track import extract_track
import datetime
import netCDF4 as nc4
from opendapL4 import query_MUR_SST
import matplotlib as mpl
import matplotlib.pyplot as plt
from mpl_toolkits.basemap import Basemap
import shapely.geometry as shp


file_inventory = '/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/recap_SAR_database.txt'

fl = open(file_inventory,'r')
lines = fl.readlines()
fl.close()

imgIDs = []
cycnames = []
dates = []
years = []
basins = []
eye_locs = []
windmaxs = []
categories = []
pmins = []
rmws = []
r34s = []
trspds = []
windmaxslps = []
pminslps = []
trspdslps = []
windmaxs_sar = []
sst_100s = []
sst_200s = []
cw_100s = []
cw_200s = []

for line in lines:
    if ((line[0:2]=='S1')|(line[0:2]=='RS')):
        if (line.split('|')[1] != 'no_name'):
            imgIDs.append(line.split('|')[0])
            cycnames.append(line.split('|')[1])
            date = datetime.datetime.strptime(line.split('|')[2],'%Y/%m/%d, %H:%M:%S')
            dates.append(date)
            years.append(date.year)
            basins.append(line.split('|')[3])
            eye_locs.append(np.fromstring(line.split('|')[4][1:-1],sep=','))
            windmaxs.append(float(line.split('|')[5]))
            categories.append(line.split('|')[6])
            pmins.append(float(line.split('|')[7]))
            rmws.append(float(line.split('|')[8]))
            r34s.append(float(line.split('|')[9]))
            trspds.append(float(line.split('|')[10]))
            windmaxslps.append(float(line.split('|')[11]))
            pminslps.append(float(line.split('|')[12]))
            trspdslps.append(float(line.split('|')[13]))
#            windmaxs_sar.append(float(line.split('|')[13]))
#            sst_100s.append(float(line.split('|')[13]))
#            sst_200s.append(float(line.split('|')[14]))
#            cw_100s.append(float(line.split('|')[15]))
#            cw_200s.append(float(line.split('|')[16]))

#%% Repérage des overlappings
types = np.array([ID[0:2] for ID in imgIDs])
dates_s1 = np.array(dates)[types=='S1']
dates_rs2 = np.array(dates)[types=='RS']
eye_locs_s1 = np.array(eye_locs)[types=='S1']
eye_locs_rs2 = np.array(eye_locs)[types=='RS']
imgIDs_s1 = np.array(imgIDs)[types=='S1']
imgIDs_rs2 = np.array(imgIDs)[types=='RS']


s1_rs2_coloc = []
pos_coloc = []

for i in range(0,len(dates_s1)):
    date = dates_s1[i]
    ii = np.where(np.abs(date-dates_rs2)==np.min(np.abs(date-dates_rs2)))[0][0]
    if (np.abs(date-dates_rs2)[ii]<=datetime.timedelta(minutes=30)) & (haversine(eye_locs_s1[i,0],eye_locs_s1[i,1],eye_locs_rs2[ii,0],eye_locs_rs2[ii,1])<=5.):
        s1_rs2_coloc.append([imgIDs_s1[i],imgIDs_rs2[ii]])
        pos_coloc.append([eye_locs_s1[i],eye_locs_rs2[ii]])





fig = plt.figure(figsize=(20,15))
map = Basemap(projection='cyl',llcrnrlat=-80,urcrnrlat=80,llcrnrlon=-180,urcrnrlon=180)
map.drawcoastlines()
map.drawparallels(np.arange(-90,90,30),labels=[1,0,0,0])
map.drawmeridians(np.arange(map.lonmin,map.lonmax+30,60),labels=[0,0,0,1])
map.drawcoastlines()
map.drawcountries()
map.drawmapboundary(fill_color='azure')
map.fillcontinents(color='#ddaa66',lake_color='azure')
map.drawcountries()
cyc_plotted = []

wp = 0
sh = 0
na = 0
ep = 0
cp = 0
wp_ev = 0
sh_ev = 0
na_ev = 0
ep_ev = 0
cp_ev = 0
wp_cat = []
sh_cat = []
na_cat = []
ep_cat = []
wp_type = []
sh_type = []
na_type = []
ep_type = []

s1 = 0
rs2 = 0
year_ev = []

for i in range(0,len(cycnames)):
    cyc = cycnames[i]
    bas = basins[i]
    typ = imgIDs[i][0:2]
    category = categories[i]
    if typ == 'S1':
        s1 += 1
    elif typ == 'RS':
        rs2 += 1
    if cyc != 'no_name':
        if bas == 'Western Pacific':
            wp_cat.append(category)
            wp_type.append(imgIDs[i][0:3])
            wp += 1
        elif bas == 'Southern Hemisphere':
            sh_cat.append(category)
            sh_type.append(imgIDs[i][0:3])
            sh += 1
        elif bas == 'Northern Atlantic':
            na_cat.append(category)
            na_type.append(imgIDs[i][0:3])
            na += 1
        elif bas == 'Eastern Pacific':
            ep_cat.append(category)
            ep_type.append(imgIDs[i][0:3])
            ep += 1
        elif bas == 'Central Pacific':
            ep_cat.append(category)
            ep_type.append(imgIDs[i][0:3])
            cp += 1
        track, spd, pres, time, basin, RMW, R34 = extract_track(cycnames[i])
        cmap = mpl.colors.ListedColormap(['deepskyblue','aqua','lightyellow','gold','darkorange','orangered','firebrick'])
        norm = mpl.colors.BoundaryNorm(np.array([0,34,64,83,96,114,135,200])/1.944, cmap.N)
        color = [str(item/255.) for item in spd[::2]]    #str(item)/255.
        if not cyc in cyc_plotted:
            year_ev.append(years[i])
            if bas == 'Western Pacific':
                wp_ev += 1
            elif bas == 'Southern Hemisphere':
                sh_ev += 1
            elif bas == 'Northern Atlantic':
                na_ev += 1
            elif bas == 'Eastern Pacific':
                ep_ev += 1
            elif bas == 'Central Pacific':
                cp_ev += 1
            cyc_plotted.append(cyc)
            lon_trck,lat_trck = track[0],track[1]
            xx_trck,yy_trck = map(lon_trck,lat_trck)
            plot_colourline(xx_trck,yy_trck,spd,map,cmap=cmap,zorder=2)
        xx_eye,yy_eye = map(eye_locs[i][0],eye_locs[i][1])
        if imgIDs[i][0:2]=='S1':
            if s1 == 1:
                pos = map.plot(xx_eye,yy_eye,'+k',zorder=5,label='Sentinel-1 images')
            else:
                pos = map.plot(xx_eye,yy_eye,'+k',zorder=5)
        elif imgIDs[i][0:2]=='RS':
            if rs2 == 1:
                pos = map.plot(xx_eye,yy_eye,'xk',zorder=5,label='RADARSAT-2 images')
            else:
                pos = map.plot(xx_eye,yy_eye,'xk',zorder=5)
        #print cyc+', '+bas
        if i==len(cycnames)-1:
            plt.legend()
#            track_plt = map.scatter(xx_trck,yy_trck,c=color,cmap=cmap,norm=norm,s=0.1,zorder=0)
#            ax = plt.gca()
#            cmap_trck(ax,track_plt)
            bbox = dict(boxstyle="round", fc="0.8")
            xx_wp,yy_wp = map(130,60)
            xx_sh,yy_sh = map(60,60)
            xx_na,yy_na = map(-60,60)
            xx_ep,yy_ep = map(-140,60)
            plt.annotate('Western Pacific :\n'+str(wp)+' images, '+str(wp_ev)+' events',(xx_wp,yy_wp),bbox=bbox,va='center',ha='center')
            plt.annotate('Southern Hemisphere :\n'+str(sh)+' images, '+str(sh_ev)+' events',(xx_sh,yy_sh),bbox=bbox,va='center',ha='center')
            plt.annotate('Northern Atlantic :\n'+str(na)+' images, '+str(na_ev)+' events',(xx_na,yy_na),bbox=bbox,va='center',ha='center')
            plt.annotate('Eastern Pacific :\n'+str(ep+cp)+' images, '+str(ep_ev+cp_ev)+' events',(xx_ep,yy_ep),bbox=bbox,va='center',ha='center')
plt.title('Overview of SAR images acquired during SHOC campaign on Tropical Cyclone events')
plt.savefig('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/overview_SAR.png')



#%%  Separation by Basin


fig1 = plt.figure(figsize=(15,10))
map = Basemap(projection='cyl',llcrnrlat=0,urcrnrlat=60,llcrnrlon=80,urcrnrlon=180)
map.drawcoastlines()
map.drawparallels(np.arange(-90,90,10),labels=[1,0,0,0])
map.drawmeridians(np.arange(map.lonmin,map.lonmax,10),labels=[0,0,0,1])
map.drawcoastlines()
map.drawcountries()
map.drawmapboundary(fill_color='azure')
map.fillcontinents(color='#ddaa66',lake_color='azure')
map.drawcountries()
cyc_plotted = []

s1_wp=0
rs2_wp=0

for i in range(0,len(cycnames)):
    cyc = cycnames[i]
    basin = basins[i]
    typ = imgIDs[i][0:2]
    xx_eye,yy_eye = map(eye_locs[i][0],eye_locs[i][1])
    if (cyc != 'no_name') & (basin == 'Western Pacific') :
        if typ == 'S1':
            s1_wp += 1
            if s1_wp == 1:
                pos1 = map.plot(xx_eye,yy_eye,'+k',markersize=10,markeredgewidth=2,zorder=5,label='Sentinel-1 images')
            else:
                pos1 = map.plot(xx_eye,yy_eye,'+k',markersize=10,markeredgewidth=2,zorder=5)
        elif typ == 'RS':
            rs2_wp += 1
            if rs2_wp == 1:
                pos2 = map.plot(xx_eye,yy_eye,'xk',markersize=10,markeredgewidth=2,zorder=5,label='RADARSAT-2 images')
            else:
                pos2 = map.plot(xx_eye,yy_eye,'xk',markersize=10,markeredgewidth=2,zorder=5)
        track, spd, pres, time, basin, RMW, R34 = extract_track(cycnames[i])
        cmap = mpl.colors.ListedColormap(['deepskyblue','aqua','lightyellow','gold','darkorange','orangered','firebrick'])
        norm = mpl.colors.BoundaryNorm(np.array([0,34,64,83,96,114,135,200])/1.944, cmap.N)
        color = [str(item/255.) for item in spd[::2]]    #str(item)/255.
        if not cyc in cyc_plotted:
            cyc_plotted.append(cyc)
            lon_trck,lat_trck = track[0],track[1]
            xx_trck,yy_trck = map(lon_trck,lat_trck)
            plot_colourline(xx_trck,yy_trck,spd,map,cmap=cmap,zorder=2,linewidth=4)
        #print cyc+', '+bas
    if i==len(cycnames)-1:
        plt.legend(loc='lower left',prop={'size': 14})
#            track_plt = map.scatter(xx_trck,yy_trck,c=color,cmap=cmap,norm=norm,s=0.1,zorder=0)
#            ax = plt.gca()
#            cmap_trck(ax,track_plt)
        bbox = dict(boxstyle="round", fc="0.8")
        xx_wp, yy_wp = map((map.lonmin+map.lonmax)/2,map.latmax-5)
        plt.annotate('Western Pacific :\n'+str(wp)+' images, '+str(wp_ev)+' events',(xx_wp,yy_wp),bbox=bbox,va='center',ha='center',size=14)
plt.title('Overview of SAR images acquired during SHOC campaign on Tropical Cyclone events',size=16)
plt.savefig('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/overview_SAR_wp.png')


fig2 = plt.figure(figsize=(15,10))
map = Basemap(projection='cyl',llcrnrlat=0,urcrnrlat=60,llcrnrlon=-180,urcrnrlon=-90)
map.drawcoastlines()
map.drawparallels(np.arange(-90,90,10),labels=[1,0,0,0])
map.drawmeridians(np.arange(map.lonmin,map.lonmax,10),labels=[0,0,0,1])
map.drawcoastlines()
map.drawcountries()
map.drawmapboundary(fill_color='azure')
map.fillcontinents(color='#ddaa66',lake_color='azure')
map.drawcountries()
cyc_plotted = []

s1_ep=0
rs2_ep=0

for i in range(0,len(cycnames)):
    cyc = cycnames[i]
    basin = basins[i]
    typ = imgIDs[i][0:2]
    xx_eye,yy_eye = map(eye_locs[i][0],eye_locs[i][1])
    if (cyc != 'no_name') & ((basin == 'Eastern Pacific') | (basin == 'Central Pacific')):
        if typ == 'S1':
            s1_ep += 1
            if s1_ep == 1:
                pos1 = map.plot(xx_eye,yy_eye,'+k',markersize=10,markeredgewidth=2,zorder=5,label='Sentinel-1 images')
            else:
                pos1 = map.plot(xx_eye,yy_eye,'+k',markersize=10,markeredgewidth=2,zorder=5)
        elif typ == 'RS':
            rs2_ep += 1
            if rs2_ep == 1:
                pos2 = map.plot(xx_eye,yy_eye,'xk',markersize=10,markeredgewidth=2,zorder=5,label='RADARSAT-2 images')
            else:
                pos2 = map.plot(xx_eye,yy_eye,'xk',markersize=10,markeredgewidth=2,zorder=5)
        track, spd, pres, time, basin, RMW, R34 = extract_track(cycnames[i])
        cmap = mpl.colors.ListedColormap(['deepskyblue','aqua','lightyellow','gold','darkorange','orangered','firebrick'])
        norm = mpl.colors.BoundaryNorm(np.array([0,34,64,83,96,114,135,200])/1.944, cmap.N)
        color = [str(item/255.) for item in spd[::2]]    #str(item)/255.
        if not cyc in cyc_plotted:
            cyc_plotted.append(cyc)
            lon_trck,lat_trck = track[0],track[1]
            xx_trck,yy_trck = map(lon_trck,lat_trck)
            plot_colourline(xx_trck,yy_trck,spd,map,cmap=cmap,zorder=2,linewidth=4)
        #print cyc+', '+bas
    if i==len(cycnames)-1:
        plt.legend(loc='lower left',prop={'size': 14})
#            track_plt = map.scatter(xx_trck,yy_trck,c=color,cmap=cmap,norm=norm,s=0.1,zorder=0)
#            ax = plt.gca()
#            cmap_trck(ax,track_plt)
        bbox = dict(boxstyle="round", fc="0.8")
        xx_ep,yy_ep = map((map.lonmin+map.lonmax)/2,map.latmax-5)
        plt.annotate('Eastern and Central Pacific :\n'+str(ep)+' images, '+str(ep_ev)+' events',(xx_ep,yy_ep),bbox=bbox,va='center',ha='center',size=14)
plt.title('Overview of SAR images acquired during SHOC campaign on Tropical Cyclone events',size=16)
plt.savefig('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/overview_SAR_ep.png')

fig2 = plt.figure(figsize=(15,10))
map = Basemap(projection='cyl',llcrnrlat=0,urcrnrlat=60,llcrnrlon=-110,urcrnrlon=-20)
map.drawcoastlines()
map.drawparallels(np.arange(-90,90,10),labels=[1,0,0,0])
map.drawmeridians(np.arange(map.lonmin,map.lonmax,10),labels=[0,0,0,1])
map.drawcoastlines()
map.drawcountries()
map.drawmapboundary(fill_color='azure')
map.fillcontinents(color='#ddaa66',lake_color='azure')
map.drawcountries()
cyc_plotted = []

s1_al=0
rs2_al=0

for i in range(0,len(cycnames)):
    cyc = cycnames[i]
    basin = basins[i]
    typ = imgIDs[i][0:2]
    xx_eye,yy_eye = map(eye_locs[i][0],eye_locs[i][1])
    if (cyc != 'no_name') & (basin == 'Northern Atlantic'):
        if typ == 'S1':
            s1_al += 1
            if s1_al == 1:
                pos1 = map.plot(xx_eye,yy_eye,'+k',markersize=10,markeredgewidth=2,zorder=5,label='Sentinel-1 images')
            else:
                pos1 = map.plot(xx_eye,yy_eye,'+k',markersize=10,markeredgewidth=2,zorder=5)
        elif typ == 'RS':
            rs2_al += 1
            if rs2_al == 1:
                pos2 = map.plot(xx_eye,yy_eye,'xk',markersize=10,markeredgewidth=2,zorder=5,label='RADARSAT-2 images')
            else:
                pos2 = map.plot(xx_eye,yy_eye,'xk',markersize=10,markeredgewidth=2,zorder=5)
        track, spd, pres, time, basin, RMW, R34 = extract_track(cycnames[i])
        cmap = mpl.colors.ListedColormap(['deepskyblue','aqua','lightyellow','gold','darkorange','orangered','firebrick'])
        norm = mpl.colors.BoundaryNorm(np.array([0,34,64,83,96,114,135,200])/1.944, cmap.N)
        color = [str(item/255.) for item in spd[::2]]    #str(item)/255.
        if not cyc in cyc_plotted:
            cyc_plotted.append(cyc)
            lon_trck,lat_trck = track[0],track[1]
            xx_trck,yy_trck = map(lon_trck,lat_trck)
            plot_colourline(xx_trck,yy_trck,spd,map,cmap=cmap,zorder=2,linewidth=4)
        #print cyc+', '+bas
    if i==len(cycnames)-1:
        plt.legend(loc='lower left',prop={'size': 14})
#            track_plt = map.scatter(xx_trck,yy_trck,c=color,cmap=cmap,norm=norm,s=0.1,zorder=0)
#            ax = plt.gca()
#            cmap_trck(ax,track_plt)
        bbox = dict(boxstyle="round", fc="0.8")
        xx_al,yy_al = map((map.lonmin+map.lonmax)/2,map.latmax-5)
        plt.annotate('Northern Atlantic :\n'+str(na)+' images, '+str(na_ev)+' events',(xx_al,yy_al),bbox=bbox,va='center',ha='center',size=14)
plt.title('Overview of SAR images acquired during SHOC campaign on Tropical Cyclone events',size=16)
plt.savefig('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/overview_SAR_al.png')

fig2 = plt.figure(figsize=(15,10))
map = Basemap(projection='cyl',llcrnrlat=-50,urcrnrlat=30,llcrnrlon=0,urcrnrlon=180)
map.drawcoastlines()
map.drawparallels(np.arange(-90,90,10),labels=[1,0,0,0])
map.drawmeridians(np.arange(map.lonmin,map.lonmax,10),labels=[0,0,0,1])
map.drawcoastlines()
map.drawcountries()
map.drawmapboundary(fill_color='azure')
map.fillcontinents(color='#ddaa66',lake_color='azure')
map.drawcountries()
cyc_plotted = []

s1_sh=0
rs2_sh=0

for i in range(0,len(cycnames)):
    cyc = cycnames[i]
    basin = basins[i]
    typ = imgIDs[i][0:2]
    xx_eye,yy_eye = map(eye_locs[i][0],eye_locs[i][1])
    if (cyc != 'no_name') & (basin == 'Southern Hemisphere'):
        if typ == 'S1':
            s1_sh += 1
            if s1_sh == 1:
                pos1 = map.plot(xx_eye,yy_eye,'+k',markersize=10,markeredgewidth=2,zorder=5,label='Sentinel-1 images')
            else:
                pos1 = map.plot(xx_eye,yy_eye,'+k',markersize=10,markeredgewidth=2,zorder=5)
        elif typ == 'RS':
            rs2_sh += 1
            if rs2_sh == 1:
                pos2 = map.plot(xx_eye,yy_eye,'xk',markersize=10,markeredgewidth=2,zorder=5,label='RADARSAT-2 images')
            else:
                pos2 = map.plot(xx_eye,yy_eye,'xk',markersize=10,markeredgewidth=2,zorder=5)
        track, spd, pres, time, basin, RMW, R34 = extract_track(cycnames[i])
        cmap = mpl.colors.ListedColormap(['deepskyblue','aqua','lightyellow','gold','darkorange','orangered','firebrick'])
        norm = mpl.colors.BoundaryNorm(np.array([0,34,64,83,96,114,135,200])/1.944, cmap.N)
        color = [str(item/255.) for item in spd[::2]]    #str(item)/255.
        if not cyc in cyc_plotted:
            cyc_plotted.append(cyc)
            lon_trck,lat_trck = track[0],track[1]
            xx_trck,yy_trck = map(lon_trck,lat_trck)
            plot_colourline(xx_trck,yy_trck,spd,map,cmap=cmap,zorder=2,linewidth=4)
        #print cyc+', '+bas
    if i==len(cycnames)-1:
        plt.legend(loc='lower left',prop={'size': 14})
#            track_plt = map.scatter(xx_trck,yy_trck,c=color,cmap=cmap,norm=norm,s=0.1,zorder=0)
#            ax = plt.gca()
#            cmap_trck(ax,track_plt)
        bbox = dict(boxstyle="round", fc="0.8")
        xx_sh,yy_sh = map((map.lonmin+map.lonmax)/2,map.latmax-5)
        plt.annotate('Southern Hemisphere & Indian Ocean :\n'+str(sh)+' images, '+str(sh_ev)+' events',(xx_sh,yy_sh),bbox=bbox,va='center',ha='center',size=14)
plt.title('Overview of SAR images acquired during SHOC campaign on Tropical Cyclone events',size=16)
plt.savefig('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/overview_SAR_sh.png')


#%%

fig1 = plt.figure(figsize=(15,10))
map = Basemap(projection='cyl',llcrnrlat=0,urcrnrlat=60,llcrnrlon=100,urcrnrlon=180)
map.drawcoastlines()
map.drawparallels(np.arange(-90,90,10),labels=[1,0,0,0])
map.drawmeridians(np.arange(map.lonmin,map.lonmax,10),labels=[0,0,0,1])
map.drawcoastlines()
map.drawcountries()
map.drawmapboundary(fill_color='azure')
map.fillcontinents(color='#ddaa66',lake_color='azure')
map.drawcountries()
cyc_plotted = []

s1_tokyo=0
rs2_tokyo=0

tokyo = 0
tokyo_ev = 0


poly = shp.Polygon([(map.lonmin,map.latmin),(map.lonmin,map.latmax),(map.lonmax,map.latmax),(map.lonmax,map.latmin),(map.lonmin,map.latmin)])

for i in range(0,len(cycnames)):
    cyc = cycnames[i]
    basin = basins[i]
    typ = imgIDs[i][0:2]
    xx_eye,yy_eye = map(eye_locs[i][0],eye_locs[i][1])
    if (cyc != 'no_name') & (poly.contains(shp.Point((eye_locs[i][0],eye_locs[i][1])))) :
        tokyo += 1
        if typ == 'S1':
            s1_tokyo += 1
            if s1_tokyo == 1:
                pos1 = map.plot(xx_eye,yy_eye,'+k',markersize=10,markeredgewidth=2,zorder=5,label='Sentinel-1 images')
            else:
                pos1 = map.plot(xx_eye,yy_eye,'+k',markersize=10,markeredgewidth=2,zorder=5)
        elif typ == 'RS':
            rs2_tokyo += 1
            if rs2_tokyo == 1:
                pos2 = map.plot(xx_eye,yy_eye,'xk',markersize=10,markeredgewidth=2,zorder=5,label='RADARSAT-2 images')
            else:
                pos2 = map.plot(xx_eye,yy_eye,'xk',markersize=10,markeredgewidth=2,zorder=5)
        track, spd, pres, time, basin, RMW, R34 = extract_track(cycnames[i])
        cmap = mpl.colors.ListedColormap(['deepskyblue','aqua','lightyellow','gold','darkorange','orangered','firebrick'])
        norm = mpl.colors.BoundaryNorm(np.array([0,34,64,83,96,114,135,200])/1.944, cmap.N)
        color = [str(item/255.) for item in spd[::2]]    #str(item)/255.
        if not cyc in cyc_plotted:
            tokyo_ev += 1
            cyc_plotted.append(cyc)
            lon_trck,lat_trck = track[0],track[1]
            xx_trck,yy_trck = map(lon_trck,lat_trck)
            plot_colourline(xx_trck,yy_trck,spd,map,cmap=cmap,zorder=2,linewidth=4)
        #print cyc+', '+bas
    if i==len(cycnames)-1:
        plt.legend(loc='lower left',prop={'size': 14})
#            track_plt = map.scatter(xx_trck,yy_trck,c=color,cmap=cmap,norm=norm,s=0.1,zorder=0)
#            ax = plt.gca()
#            cmap_trck(ax,track_plt)
        bbox = dict(boxstyle="round", fc="0.8")
        xx_tokyo,yy_tokyo = map((map.lonmin+map.lonmax)/2,map.latmax-5)
        plt.annotate('RSMC Tokyo :\n'+str(tokyo)+' images, '+str(tokyo_ev)+' events',(xx_tokyo,yy_tokyo),bbox=bbox,va='center',ha='center',size=14)
plt.title('Overview of SAR images acquired during SHOC campaign on Tropical Cyclone events',size=16)
plt.savefig('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/overview_SAR_tokyo.png')

fig1 = plt.figure(figsize=(15,10))
map = Basemap(projection='cyl',llcrnrlat=0,urcrnrlat=40,llcrnrlon=40,urcrnrlon=100)
map.drawcoastlines()
map.drawparallels(np.arange(-90,90,10),labels=[1,0,0,0])
map.drawmeridians(np.arange(map.lonmin,map.lonmax,10),labels=[0,0,0,1])
map.drawcoastlines()
map.drawcountries()
map.drawmapboundary(fill_color='azure')
map.fillcontinents(color='#ddaa66',lake_color='azure')
map.drawcountries()
cyc_plotted = []

s1_ndlh=0
rs2_ndlh=0

ndlh = 0
ndlh_ev = 0


poly = shp.Polygon([(map.lonmin,map.latmin),(map.lonmin,map.latmax),(map.lonmax,map.latmax),(map.lonmax,map.latmin),(map.lonmin,map.latmin)])

for i in range(0,len(cycnames)):
    cyc = cycnames[i]
    basin = basins[i]
    typ = imgIDs[i][0:2]
    xx_eye,yy_eye = map(eye_locs[i][0],eye_locs[i][1])
    if (cyc != 'no_name') & (poly.contains(shp.Point((eye_locs[i][0],eye_locs[i][1])))) :
        ndlh += 1
        if typ == 'S1':
            s1_ndlh += 1
            if s1_ndlh == 1:
                pos1 = map.plot(xx_eye,yy_eye,'+k',markersize=10,markeredgewidth=2,zorder=5,label='Sentinel-1 images')
            else:
                pos1 = map.plot(xx_eye,yy_eye,'+k',markersize=10,markeredgewidth=2,zorder=5)
        elif typ == 'RS':
            rs2_ndlh += 1
            if rs2_ndlh == 1:
                pos2 = map.plot(xx_eye,yy_eye,'xk',markersize=10,markeredgewidth=2,zorder=5,label='RADARSAT-2 images')
            else:
                pos2 = map.plot(xx_eye,yy_eye,'xk',markersize=10,markeredgewidth=2,zorder=5)
        track, spd, pres, time, basin, RMW, R34 = extract_track(cycnames[i])
        cmap = mpl.colors.ListedColormap(['deepskyblue','aqua','lightyellow','gold','darkorange','orangered','firebrick'])
        norm = mpl.colors.BoundaryNorm(np.array([0,34,64,83,96,114,135,200])/1.944, cmap.N)
        color = [str(item/255.) for item in spd[::2]]    #str(item)/255.
        if not cyc in cyc_plotted:
            ndlh_ev += 1
            cyc_plotted.append(cyc)
            lon_trck,lat_trck = track[0],track[1]
            xx_trck,yy_trck = map(lon_trck,lat_trck)
            plot_colourline(xx_trck,yy_trck,spd,map,cmap=cmap,zorder=2,linewidth=4)
        #print cyc+', '+bas
    if i==len(cycnames)-1:
        plt.legend(loc='lower left',prop={'size': 14})
#            track_plt = map.scatter(xx_trck,yy_trck,c=color,cmap=cmap,norm=norm,s=0.1,zorder=0)
#            ax = plt.gca()
#            cmap_trck(ax,track_plt)
        bbox = dict(boxstyle="round", fc="0.8")
        xx_ndlh,yy_ndlh = map((map.lonmin+map.lonmax)/2,map.latmax-5)
        plt.annotate('RSMC New Delhi :\n'+str(ndlh)+' images, '+str(ndlh_ev)+' events',(xx_ndlh,yy_ndlh),bbox=bbox,va='center',ha='center',size=14)
plt.title('Overview of SAR images acquired during SHOC campaign on Tropical Cyclone events',size=16)
plt.savefig('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/overview_SAR_ndlh.png')


fig1 = plt.figure(figsize=(15,10))
map = Basemap(projection='cyl',llcrnrlat=-40,urcrnrlat=0,llcrnrlon=20,urcrnrlon=90)
map.drawcoastlines()
map.drawparallels(np.arange(-90,90,10),labels=[1,0,0,0])
map.drawmeridians(np.arange(map.lonmin,map.lonmax,10),labels=[0,0,0,1])
map.drawcoastlines()
map.drawcountries()
map.drawmapboundary(fill_color='azure')
map.fillcontinents(color='#ddaa66',lake_color='azure')
map.drawcountries()
cyc_plotted = []

s1_reunion=0
rs2_reunion=0

reunion = 0
reunion_ev = 0


poly = shp.Polygon([(map.lonmin,map.latmin),(map.lonmin,map.latmax),(map.lonmax,map.latmax),(map.lonmax,map.latmin),(map.lonmin,map.latmin)])

for i in range(0,len(cycnames)):
    cyc = cycnames[i]
    basin = basins[i]
    typ = imgIDs[i][0:2]
    xx_eye,yy_eye = map(eye_locs[i][0],eye_locs[i][1])
    if (cyc != 'no_name') & (poly.contains(shp.Point((eye_locs[i][0],eye_locs[i][1])))) :
        reunion += 1
        if typ == 'S1':
            s1_reunion += 1
            if s1_reunion == 1:
                pos1 = map.plot(xx_eye,yy_eye,'+k',markersize=10,markeredgewidth=2,zorder=5,label='Sentinel-1 images')
            else:
                pos1 = map.plot(xx_eye,yy_eye,'+k',markersize=10,markeredgewidth=2,zorder=5)
        elif typ == 'RS':
            rs2_reunion += 1
            if rs2_reunion == 1:
                pos2 = map.plot(xx_eye,yy_eye,'xk',markersize=10,markeredgewidth=2,zorder=5,label='RADARSAT-2 images')
            else:
                pos2 = map.plot(xx_eye,yy_eye,'xk',markersize=10,markeredgewidth=2,zorder=5)
        track, spd, pres, time, basin, RMW, R34 = extract_track(cycnames[i])
        cmap = mpl.colors.ListedColormap(['deepskyblue','aqua','lightyellow','gold','darkorange','orangered','firebrick'])
        norm = mpl.colors.BoundaryNorm(np.array([0,34,64,83,96,114,135,200])/1.944, cmap.N)
        color = [str(item/255.) for item in spd[::2]]    #str(item)/255.
        if not cyc in cyc_plotted:
            reunion_ev += 1
            cyc_plotted.append(cyc)
            lon_trck,lat_trck = track[0],track[1]
            xx_trck,yy_trck = map(lon_trck,lat_trck)
            plot_colourline(xx_trck,yy_trck,spd,map,cmap=cmap,zorder=2,linewidth=4)
        #print cyc+', '+bas
    if i==len(cycnames)-1:
        plt.legend(loc='lower left',prop={'size': 14})
#            track_plt = map.scatter(xx_trck,yy_trck,c=color,cmap=cmap,norm=norm,s=0.1,zorder=0)
#            ax = plt.gca()
#            cmap_trck(ax,track_plt)
        bbox = dict(boxstyle="round", fc="0.8")
        xx_reunion,yy_reunion = map((map.lonmin+map.lonmax)/2,map.latmax-5)
        plt.annotate('RSMC La Reunion :\n'+str(reunion)+' images, '+str(reunion_ev)+' events',(xx_reunion,yy_reunion),bbox=bbox,va='center',ha='center',size=14)
plt.title('Overview of SAR images acquired during SHOC campaign on Tropical Cyclone events',size=16)
plt.savefig('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/overview_SAR_reunion.png')


fig1 = plt.figure(figsize=(15,10))
map = Basemap(projection='cyl',llcrnrlat=0,urcrnrlat=80,llcrnrlon=-180,urcrnrlon=-20)
map.drawcoastlines()
map.drawparallels(np.arange(-90,90,10),labels=[1,0,0,0])
map.drawmeridians(np.arange(map.lonmin,map.lonmax,10),labels=[0,0,0,1])
map.drawcoastlines()
map.drawcountries()
map.drawmapboundary(fill_color='azure')
map.fillcontinents(color='#ddaa66',lake_color='azure')
map.drawcountries()
cyc_plotted = []

s1_miami_hono=0
rs2_miami_hono=0

miami_hono = 0
miami_hono_ev = 0


poly = shp.Polygon([(map.lonmin,map.latmin),(map.lonmin,map.latmax),(map.lonmax,map.latmax),(map.lonmax,map.latmin),(map.lonmin,map.latmin)])

for i in range(0,len(cycnames)):
    cyc = cycnames[i]
    basin = basins[i]
    typ = imgIDs[i][0:2]
    xx_eye,yy_eye = map(eye_locs[i][0],eye_locs[i][1])
    if (cyc != 'no_name') & (poly.contains(shp.Point((eye_locs[i][0],eye_locs[i][1])))) :
        miami_hono += 1
        if typ == 'S1':
            s1_miami_hono += 1
            if s1_miami_hono == 1:
                pos1 = map.plot(xx_eye,yy_eye,'+k',markersize=10,markeredgewidth=2,zorder=5,label='Sentinel-1 images')
            else:
                pos1 = map.plot(xx_eye,yy_eye,'+k',markersize=10,markeredgewidth=2,zorder=5)
        elif typ == 'RS':
            rs2_miami_hono += 1
            if rs2_miami_hono == 1:
                pos2 = map.plot(xx_eye,yy_eye,'xk',markersize=10,markeredgewidth=2,zorder=5,label='RADARSAT-2 images')
            else:
                pos2 = map.plot(xx_eye,yy_eye,'xk',markersize=10,markeredgewidth=2,zorder=5)
        track, spd, pres, time, basin, RMW, R34 = extract_track(cycnames[i])
        cmap = mpl.colors.ListedColormap(['deepskyblue','aqua','lightyellow','gold','darkorange','orangered','firebrick'])
        norm = mpl.colors.BoundaryNorm(np.array([0,34,64,83,96,114,135,200])/1.944, cmap.N)
        color = [str(item/255.) for item in spd[::2]]    #str(item)/255.
        if not cyc in cyc_plotted:
            miami_hono_ev += 1
            cyc_plotted.append(cyc)
            lon_trck,lat_trck = track[0],track[1]
            xx_trck,yy_trck = map(lon_trck,lat_trck)
            plot_colourline(xx_trck,yy_trck,spd,map,cmap=cmap,zorder=2,linewidth=4)
        #print cyc+', '+bas
    if i==len(cycnames)-1:
        plt.legend(loc='lower left',prop={'size': 14})
#            track_plt = map.scatter(xx_trck,yy_trck,c=color,cmap=cmap,norm=norm,s=0.1,zorder=0)
#            ax = plt.gca()
#            cmap_trck(ax,track_plt)
        bbox = dict(boxstyle="round", fc="0.8")
        xx_miami_hono,yy_miami_hono = map((map.lonmin+map.lonmax)/2,map.latmax-5)
        plt.annotate('RSMC Miami and Honolulu :\n'+str(miami_hono)+' images, '+str(miami_hono_ev)+' events',(xx_miami_hono,yy_miami_hono),bbox=bbox,va='center',ha='center',size=14)
plt.title('Overview of SAR images acquired during SHOC campaign on Tropical Cyclone events',size=16)
plt.savefig('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/overview_SAR_miami_hono.png')


fig1 = plt.figure(figsize=(15,10))
map = Basemap(projection='cyl',llcrnrlat=-40,urcrnrlat=0,llcrnrlon=90,urcrnrlon=240)
map.drawcoastlines()
map.drawparallels(np.arange(-90,90,10),labels=[1,0,0,0])
map.drawmeridians(np.arange(map.lonmin,map.lonmax,10),labels=[0,0,0,1])
map.drawcoastlines()
map.drawcountries()
map.drawmapboundary(fill_color='azure')
map.fillcontinents(color='#ddaa66',lake_color='azure')
map.drawcountries()
cyc_plotted = []

s1_nadi=0
rs2_nadi=0

nadi = 0
nadi_ev = 0


poly = shp.Polygon([(map.lonmin,map.latmin),(map.lonmin,map.latmax),(map.lonmax,map.latmax),(map.lonmax,map.latmin),(map.lonmin,map.latmin)])

for i in range(0,len(cycnames)):
    cyc = cycnames[i]
    basin = basins[i]
    typ = imgIDs[i][0:2]
    xx_eye,yy_eye = map(eye_locs[i][0],eye_locs[i][1])
    if (cyc != 'no_name') & (poly.contains(shp.Point((eye_locs[i][0],eye_locs[i][1])))) :
        nadi += 1
        if typ == 'S1':
            s1_nadi += 1
            if s1_nadi == 1:
                pos1 = map.plot(xx_eye,yy_eye,'+k',markersize=10,markeredgewidth=2,zorder=5,label='Sentinel-1 images')
            else:
                pos1 = map.plot(xx_eye,yy_eye,'+k',markersize=10,markeredgewidth=2,zorder=5)
        elif typ == 'RS':
            rs2_nadi += 1
            if rs2_nadi == 1:
                pos2 = map.plot(xx_eye,yy_eye,'xk',markersize=10,markeredgewidth=2,zorder=5,label='RADARSAT-2 images')
            else:
                pos2 = map.plot(xx_eye,yy_eye,'xk',markersize=10,markeredgewidth=2,zorder=5)
        track, spd, pres, time, basin, RMW, R34 = extract_track(cycnames[i])
        cmap = mpl.colors.ListedColormap(['deepskyblue','aqua','lightyellow','gold','darkorange','orangered','firebrick'])
        norm = mpl.colors.BoundaryNorm(np.array([0,34,64,83,96,114,135,200])/1.944, cmap.N)
        color = [str(item/255.) for item in spd[::2]]    #str(item)/255.
        if not cyc in cyc_plotted:
            nadi_ev += 1
            cyc_plotted.append(cyc)
            lon_trck,lat_trck = track[0],track[1]
            xx_trck,yy_trck = map(lon_trck,lat_trck)
            plot_colourline(xx_trck,yy_trck,spd,map,cmap=cmap,zorder=2,linewidth=4)
        #print cyc+', '+bas
    if i==len(cycnames)-1:
        plt.legend(loc='lower left',prop={'size': 14})
#            track_plt = map.scatter(xx_trck,yy_trck,c=color,cmap=cmap,norm=norm,s=0.1,zorder=0)
#            ax = plt.gca()
#            cmap_trck(ax,track_plt)
        bbox = dict(boxstyle="round", fc="0.8")
        xx_nadi,yy_nadi = map((map.lonmin+map.lonmax)/2,map.latmax-5)
        plt.annotate('RSMC Nadi :\n'+str(nadi)+' images, '+str(nadi_ev)+' events',(xx_nadi,yy_nadi),bbox=bbox,va='center',ha='center',size=14)
plt.title('Overview of SAR images acquired during SHOC campaign on Tropical Cyclone events',size=16)
plt.savefig('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/overview_SAR_nadi.png')

#%% Pie Charts

basin_names = ['Western Pacific','Southern Hemisphere','Northern Atlantic','Eastern & Central Pacific']
basin_ids = ['WP','SH','NA','EP']
cats = [np.array(wp_cat),np.array(sh_cat),np.array(na_cat),np.array(ep_cat)]
types = [np.array(wp_type),np.array(sh_type),np.array(na_type),np.array(ep_type)]


for i in range(0,len(cats)):
    typ = types[i]
    cat=cats[i]
    td = len(np.where(cat=='TD')[0])
    ts = len(np.where(cat=='TS')[0])
    cat1 = len(np.where(cat=='1')[0])
    cat2 = len(np.where(cat=='2')[0])
    cat3 = len(np.where(cat=='3')[0])
    cat4 = len(np.where(cat=='4')[0])
    cat5 = len(np.where(cat=='5')[0])
    s1a = len(np.where(typ=='S1A')[0])
    s1b = len(np.where(typ=='S1B')[0])
    rs2 = len(np.where(typ=='RS2')[0])
    labels = np.array(['cat. TD', 'cat. TS', 'cat. 1', 'cat. 2', 'cat. 3', 'cat. 4', 'cat. 5'])
    colors = np.array(['deepskyblue','aqua','lightyellow','gold','darkorange','orangered','firebrick'])
    sizes = np.array([td,ts,cat1,cat2,cat3,cat4,cat5])
    total = sum(sizes)
    plt.figure()
    plt.pie(sizes[sizes!=0], labels=labels[sizes!=0], colors = colors[sizes!=0], autopct=lambda(p): '{:.0f}'.format(p * total / 100), \
            textprops={'fontsize': 8}, shadow=True)
    plt.axis('equal')
    plt.title('Distribution of SAR-recorded cyclone categories in the '+basin_names[i]+' basin',size=10)
    plt.savefig('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/pie_chart_category_'+basin_ids[i]+'.png')
    
    labels = np.array(['Sentinel-1A', 'Sentinel-1B', 'RADARSAT-2'])
    colors = np.array(['yellowgreen', 'gold', 'c'])
    sizes = np.array([s1a,s1b,rs2])
    total = sum(sizes)
    plt.figure()
    plt.pie(sizes[sizes!=0], labels=labels[sizes!=0], colors = colors[sizes!=0], autopct=lambda(p): '{:.0f}'.format(p * total / 100), \
            textprops={'fontsize': 8}, shadow=True,startangle=90)
    plt.axis('equal')
    plt.title('Distribution of Sentinel-1 and RADARSAT-2 images in the '+basin_names[i]+' basin',size=10)
    plt.savefig('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/pie_chart_type_'+basin_ids[i]+'.png')




#%% Histograms



fig = plt.figure()
ax1 = fig.add_subplot(111)
ax2 = ax1.twiny()
fig.subplots_adjust(bottom=0.5)
ax1.set_xticks(range(0, 100, 10))
ax1.set_xlim(0, 100)
ax1.set_xticklabels([str(i) for i in range(0,100, 10)])
ax1.grid(True,color='gray',linestyle='--')
ax1.hist(windmaxs,bins=len(np.arange(np.min(windmaxs),np.max(windmaxs),2)),facecolor='green',edgecolor='k')
cats = np.array([0,34,65,83,96,113,137])/1.944
ax2.spines["bottom"].set_position(("axes", -0.27))
ax2.xaxis.set_ticks_position("bottom")
ax2.spines["bottom"].set_visible(True)
ax2.set_xticks(cats)
ax2.set_xticklabels(['                            TS','                           TD','                Cat 1', '           Cat 2', \
                     '              Cat 3','                   Cat 4','                              Cat 5'],size=7)
ax2.set_xlim(0, 100)
ax1.axvline(x=cats[1],linestyle = '--',c='k')
ax1.axvline(x=cats[2],linestyle = '--',c='k')
ax1.axvline(x=cats[3],linestyle = '--',c='k')
ax1.axvline(x=cats[4],linestyle = '--',c='k')
ax1.axvline(x=cats[5],linestyle = '--',c='k')
ax1.axvline(x=cats[6],linestyle = '--',c='k')
ax1.set_xlabel('Wind Speed (m/s)')
ax1.set_ylabel('Number of SAR images')
plt.savefig('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/histo_maxwind.png')

plt.figure()
plt.hist(trspds,bins=len(np.arange(np.min(trspds),np.max(trspds),0.5)),facecolor='yellow',edgecolor='k')
plt.grid(True,color='gray',linestyle='--')
plt.xlabel('Translation Speed (m/s)')
plt.ylabel('Number of SAR images')
plt.savefig('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/histo_trspd.png')

plt.figure()
plt.hist(windmaxslps,bins=len(np.arange(np.min(windmaxslps),np.max(windmaxslps),5)),facecolor='darkred',edgecolor='k')
plt.grid(True,color='gray',linestyle='--')
plt.xlabel('Intensification Rate (m/s/day)')
plt.ylabel('Number of SAR images')
plt.savefig('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/histo_intens_rate.png')

#windmaxs = np.array(windmaxs)
#windmaxs_sar = np.array(windmaxs_sar)
#windmaxs_sar[windmaxs_sar<0] = np.nan
#diff_maxwinds = windmaxs_sar-windmaxs
#diff_maxwinds[np.where(diff_maxwinds>=20)]=np.nan
#diff_maxwinds = diff_maxwinds[~np.isnan(diff_maxwinds)]
#
#plt.figure()
#plt.hist(diff_maxwinds,bins=len(np.arange(np.min(diff_maxwinds),np.max(diff_maxwinds),2)),facecolor='darkred',edgecolor='k')
#plt.grid(True,color='gray',linestyle='--')
#plt.xlabel('Difference in Wind Maximum between SAR and Best-track')
#plt.ylabel('Number of SAR images')
#plt.savefig('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/histo_diff_sar_bt.png')
