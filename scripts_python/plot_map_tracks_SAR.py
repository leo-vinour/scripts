#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 23 10:26:58 2018

@author: Leo VINOUR
"""

import sys  
sys.path.append('/home/stage-legos/lvinour/scripts/scripts_python/')
from data_process_lib import haversine
from data_plot_lib import plot_colourline
import numpy as np
from extract_track import extract_track
import datetime
import matplotlib as mpl
import matplotlib.pyplot as plt
from mpl_toolkits.basemap import Basemap


file_inventory = '/home/stage-legos/lvinour/scripts/SAR_inventory/recap_SAR_database.txt'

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
plt.savefig('/home/stage-legos/lvinour/scripts/SAR_inventory/overview_SAR.png')