#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Fri Apr  8 11:01:17 2022

@author: lvinour
"""


from scipy.spatial import ConvexHull
import shapely.geometry as shp
import netCDF4 as nc4
import numpy as np
import datetime
import matplotlib.pyplot as plt
import matplotlib as mpl
from mpl_toolkits.basemap import Basemap
import colormap
from mpl_toolkits.axes_grid1 import make_axes_locatable



def make_cmap(color_names):
    R = []
    G = []
    B = []
    for col in color_names:
        R.append(mpl.colors.to_rgba(col)[0])
        G.append(mpl.colors.to_rgba(col)[1])
        B.append(mpl.colors.to_rgba(col)[2])
    dict_colors = {'red':R,'green':G,'blue':B}
    c = colormap.Colormap()
    cmap = c.cmap(dict_colors)
    return cmap

def make_colorbar(mappable,ax,label='',kwargs_for_cax={'side':'right','size':"2%",'pad':0.05},kwargs_for_cbar={'orientation':'vertical'}):
    last_axes = plt.gca()
    fig = ax.figure
    divider = make_axes_locatable(ax)
    cax = divider.append_axes(kwargs_for_cax['side'],size=kwargs_for_cax['size'],pad=kwargs_for_cax['pad'])
    cbar = fig.colorbar(mappable, cax=cax,**kwargs_for_cbar)
    if label!='':
        cbar.set_label(label)
    plt.sca(last_axes)
    return cbar

def def_map(lon,lat,lon_spc,lat_spc,ax=None):
    map = Basemap(projection = 'merc',llcrnrlon = np.nanmin(lon)-lon_spc,llcrnrlat = np.nanmin(lat)-lat_spc,urcrnrlon = np.nanmax(lon)+lon_spc,urcrnrlat \
                  = np.nanmax(lat)+lat_spc,resolution='l',ax=ax)
    return map

def def_map_objects(map, nb_par, nb_mer, par_spacing=None, mer_spacing=None, tickfontsize=10, bmbl=False, etopo=False, rotate_labels=0.):
    map.drawcoastlines()
    map.drawcountries()
    if (bmbl==False) & (etopo==False):
        map.drawmapboundary(fill_color='azure')
        map.fillcontinents(color='#ddaa66',lake_color='azure')
    elif bmbl != False:
        map.bluemarble()
    elif etopo!=False:
        map.etopo()
    map.drawcountries()
    if par_spacing==None:
        parallels = np.arange(np.floor(map.llcrnrlat*10+1)/10.,np.floor(map.urcrnrlat*10+1)/10.,(np.floor(map.urcrnrlat*10+1)/10.-np.floor(map.llcrnrlat*10+1)/10.)/nb_par)
    else:
        parallels = np.arange(np.floor(map.llcrnrlat)+1,np.floor(map.urcrnrlat)+1,par_spacing)
    if mer_spacing==None:
        meridians = np.arange(np.floor(map.llcrnrlon*10+1)/10.,np.floor(map.urcrnrlon*10+1)/10.,(np.floor(map.urcrnrlon*10+1)/10.-np.floor(map.llcrnrlon*10+1)/10.)/nb_mer)
    else:
        meridians = np.arange(np.floor(map.llcrnrlon)+1,np.floor(map.urcrnrlon)+1,mer_spacing)

    par_objects = map.drawparallels(parallels,labels = [1,0,0,0],fontsize = tickfontsize)
    mer_objects = map.drawmeridians(meridians,labels = [0,0,0,1],fontsize = tickfontsize)
    if rotate_labels!=0:
        for m in mer_objects:
            try:
                mer_objects[m][1][0].set_rotation(rotate_labels)
            except:
                pass
        for p in par_objects:
            try:
                par_objects[p][1][0].set_rotation(rotate_labels)
            except:
                pass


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
        U10 = nc.variables['U10'][tt].squeeze()
        V10 = nc.variables['V10'][tt].squeeze()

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