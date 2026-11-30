#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Mon Jun 11 10:51:57 2018

@author: lvinour
"""
import sys
import os
import numpy as np
from mpl_toolkits.basemap import Basemap
import matplotlib as mpl
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib.colorbar as colorbar
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.collections import PolyCollection
import matplotlib.cm as cm
import matplotlib.ticker as ticker
import netCDF4 as nc4
import manga_cm
import datetime
import colormap
import shapely.geometry as shp
from scipy.spatial import ConvexHull
from basic_functions import dist_deg,smth_sig_expvar_pct
from map_lib import def_map

mangacm = manga_cm.manga_cm()


def get_img_hull(lon,lat):

    hull = ConvexHull(np.transpose([lon.ravel(),lat.ravel()]))
    poly = shp.Polygon(hull.points[hull.vertices])

    return poly.exterior.xy[0],poly.exterior.xy[1]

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

def def_map_3D(fig,lons,lats,lon_spc,lat_spc):
    ax = Axes3D(fig)
    map = Basemap(projection = 'merc',llcrnrlon = np.min(lons)-lon_spc,llcrnrlat = np.min(lats)-lat_spc,urcrnrlon = np.max(lons)+lon_spc,urcrnrlat = np.max(lats)+lat_spc,resolution='i')
    #map = Basemap(projection = 'merc',llcrnrlon = -180,llcrnrlat = -80,urcrnrlon = 180,urcrnrlat = 80,resolution='i')
    ax.add_collection3d(map.drawcoastlines())
    ax.add_collection3d(map.drawcountries())
    bounds = []
    for ii in range(0,len(map.boundarylons)):
        xx,yy = map(map.boundarylons[ii],map.boundarylats[ii])
        bounds.append([max(0.,xx),max(0.,yy)])
    xx0,yy0 = map(map.boundarylons[0],map.boundarylats[0])
    bounds.append([xx0,yy0])
    bd = PolyCollection([bounds], edgecolor='black',
        facecolor='lightseagreen', closed=False)
    ax.add_collection3d(bd)
    polys = []
    for polygon in map.landpolygons:
        polys.append(polygon.get_coords())
    lc = PolyCollection(polys, edgecolor='black',
        facecolor='#ddaa66', closed=False)
    ax.add_collection3d(lc)
    return ax,map,bounds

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

def plot_track(xx, yy, U, map,sc_inds=[],subset=1,kwargs_for_scatter={'s':15,'zorder':3},kwargs_for_plot={'zorder':2}):
    cmap_trck = mpl.colors.ListedColormap(['deepskyblue','aqua','lightyellow','gold','darkorange','orangered','firebrick'])
    norm = mpl.colors.BoundaryNorm(np.array([0,34,64,83,96,114,135,200])/1.944, cmap_trck.N)
    # color = [str(item) for item in U[::2]]    #str(item)/255.
    line=map.plot(xx,yy,**kwargs_for_plot)
    if len(sc_inds)>0:
        track=map.scatter(xx[sc_inds][::subset],yy[sc_inds][::subset],c=U[sc_inds][::subset],cmap=cmap_trck,norm=norm,**kwargs_for_scatter)
    else:
        track=map.scatter(xx[::subset],yy[::subset],c=U[::subset],cmap=cmap_trck,norm=norm,**kwargs_for_scatter)
    return track,line

def plot_colourline(x,y,c,ismap,vmin=0.,vmax=0.,cmap='gray',zorder=0,linewidth=1,linestyle='-',label=''):
    
    cmap = cm.get_cmap(cmap,len(c))
    if vmin==vmax:
        c = cmap((c-np.min(c))/(np.max(c)-np.min(c)))
    else:
        c = cmap((c-vmin)/(vmax-vmin))
    for i in np.arange(len(x)-2):
        if ismap != []:
            map = ismap
            track = map.plot([x[i],x[i+1]], [y[i],y[i+1]], c=c[i], linewidth=linewidth, linestyle=linestyle, zorder=zorder)
        else:
            track = plt.plot([x[i],x[i+1]], [y[i],y[i+1]], c=c[i], linewidth=linewidth, linestyle=linestyle, zorder=zorder)
    i = len(x)-2
    if label!='':
        track = plt.plot([x[i],x[i+1]], [y[i],y[i+1]], c=c[i], linewidth=linewidth, linestyle=linestyle, zorder=zorder, label=label)
    else:
        track = plt.plot([x[i],x[i+1]], [y[i],y[i+1]], c=c[i], linewidth=linewidth, linestyle=linestyle, zorder=zorder)
    return track

def set_limaxes(var_x,var_y,ax=[],dbound = 0.1):
    
    lims_x = [np.min(var_x)-dbound*(np.max(var_x)-np.min(var_x)),np.max(var_x)+dbound*(np.max(var_x)-np.min(var_x))]
    lims_y = [np.min(var_y)-dbound*(np.max(var_y)-np.min(var_y)),np.max(var_y)+dbound*(np.max(var_y)-np.min(var_y))]
    if ax != []:
        ax.set_xlim(lims_x)
        ax.set_ylim(lims_y)
    return lims_x,lims_y

def cmap_plot(divider,plot,ticks,label):
    cax = divider.append_axes("right", size = "2%", pad=0.02)
    cmap_pcol = plt.colorbar(plot,cax=cax,extend='both')
    if len(ticks)>0:
        if ticks[-1]=='lin':
            cmap_pcol.set_ticks(np.linspace(ticks[0],ticks[1],ticks[2]))
            cmap_pcol.set_ticklabels(np.linspace(ticks[0],ticks[1],ticks[2]))
        elif ticks[-1]=='log':
            if ((ticks[0]<0) & (ticks[1]>0)):
                space = np.hstack(((np.geomspace(ticks[0],0.01*ticks[0],np.floor(ticks[2]/2))),np.geomspace(0.01*ticks[1],ticks[1],np.floor(ticks[2]/2))))
            else:
                space = np.geomspace(ticks[0],ticks[1],ticks[2])
            cmap_pcol.set_ticks(space)
            cmap_pcol.set_ticklabels([str(round(float(spac),4)) for spac in space])
    cmap_pcol.ax.set_ylabel(label)

def cmap_trck(ax,track,pcolor=[],ticks_pcolor='',ylabel=''):
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("bottom", size = "2%", pad=0.5)
    cmap_trk = plt.colorbar(track,cax=cax,orientation='horizontal')
    cmap_trk.ax.set_xticklabels(['           TD','           TS','           Cat 1', '           Cat 2', '           Cat 3', '           Cat 4', '           Cat 5'],fontsize=12)
    cmap_trk.ax.set_xlabel('cyclone intensity (Saffir-Simpson scale)')
    if pcolor != []:
        cmap_plot(divider,pcolor,ticks_pcolor,ylabel)
    
def plot_comp_SST(SST,lon_eye,lat_eye,U,date,title,radius,ID,cyclone_name):
    fig = plt.figure(figsize = (10,10))
    ax = plt.subplot(211)
    map = def_map(lon_eye,lat_eye,4,4)
    def_map_objects(map, 4, 4)
    xx,yy = map(lon_eye,lat_eye)
    sst_plot = plt.scatter(xx[0:-1],yy[0:-1],c=SST[0][0],cmap = cmocean.cm.thermal,s=100)
    plt.title(title)
    ax = plt.gca()
    divider = make_axes_locatable(ax)
    cmap_plot(divider,sst_plot,[],SST[0][1]+' SST (Celsius degrees)')
    ax1 = plt.subplot(212)
    str_save = ''
    for sst_i in SST:
        ax1.plot(date[0:-1],sst_i[0],'-o',color=sst_i[2],label = sst_i[1],zorder=100)
        str_save = str_save+'_'+sst_i[1].split(' ')[0]
    ax1.set_ylabel('SST (Celsius degrees)')
    ax1.set_xlabel('Date')
    ax1.legend()
    ax1.grid(True)
    ax2 = ax1.twinx()
    ax1.set_zorder(10)
    ax1.patch.set_visible(False)
    for sst_i in SST:
        ax2.plot(date[0:-1],U[0:-1],'-',color='lightgrey',zorder=0)
    ax2.set_ylabel('Wind Speed (m/s)')
    ax2.tick_params(axis='y',labelcolor='lightgrey')
    plt.savefig(cyclone_name+'_SST_comp_'+str_save+'_'+ID+'.png')
    plt.close(fig)

    
def plot_crossview(var_rflb,var_lfrb,R_rflb,R_lfrb,Z_rflb,Z_lfrb,plt_type,levels,cmap_plt,vlims,ylabel,title,file_name):
    fig = plt.figure(figsize = (10,10))
    plt.subplot(211)
    plt.title(title)
    if plt_type == 'pcolormesh':
        pcolor = plt.pcolormesh(R_rflb,Z_rflb,var_rflb,cmap = cmap_plt,vmin = vlims[0], vmax = vlims[1])
        plt.ylabel('Altitude (m)')
        plt.xticks([-2,-1,0,1,2],["-2","-1\nLeft Rear","0","1\nRight Front","2"])
        ax = plt.gca()
        divider = make_axes_locatable(ax)
        cmap_plot(divider,pcolor,[vlims[0],vlims[1],vlims[2]],ylabel)
        plt.subplot(212)
        pcolor = plt.pcolormesh(R_lfrb,Z_lfrb,var_lfrb,cmap = cmap_plt,vmin = vlims[0], vmax = vlims[1])
        plt.ylabel('Altitude (m)')
        plt.xlabel('Radius from storm center (degrees)')
        plt.xticks([-2,-1,0,1,2],["-2","-1\nRight Rear","0","1\nLeft Front","2"])
        ax = plt.gca()
        divider = make_axes_locatable(ax)
    elif plt_type == 'contourf':
        pcolor = plt.contourf(R_rflb,Z_rflb,var_rflb,levels,cmap = cmap_plt,vmin = vlims[0], vmax = vlims[1],extend='both')
        plt.contour(R_rflb,Z_rflb,var_rflb,levels[::2],colors='black',vmin = vlims[0], vmax = vlims[1])
        plt.ylabel('Altitude (m)')
        plt.xticks([-2,-1,0,1,2],["-2","-1\nLeft Rear","0","1\nRight Front","2"])
        ax = plt.gca()
        divider = make_axes_locatable(ax)
        cmap_plot(divider,pcolor,[vlims[0],vlims[1],vlims[2]],ylabel)
        plt.subplot(212)
        pcolor = plt.contourf(R_lfrb,Z_lfrb,var_lfrb,levels,cmap = cmap_plt,vmin = vlims[0], vmax = vlims[1],extend='both')
        plt.contour(R_lfrb,Z_lfrb,var_lfrb,levels[::2],colors='black',vmin = vlims[0], vmax = vlims[1])
        plt.ylabel('Altitude (m)')
        plt.xlabel('Radius from storm center (degrees)')
        plt.xticks([-2,-1,0,1,2],["-2","-1\nRight Rear","0","1\nLeft Front","2"])
        ax = plt.gca()
        divider = make_axes_locatable(ax)
        cmap_plot(divider,pcolor,[vlims[0],vlims[1],vlims[2]],ylabel)
    plt.savefig('../plots/'+file_name+'.png', dpi = 500)
    plt.close(fig)



def plot_recap_life_cycle(date_acq,lon_eye,lat_eye,lon,lat,windspd,vorticity,locs,locs_smth,vmax_az,spd_vect,rmw_vect,trspd_vect,\
                          time_vect,lons_vect,lats_vect,cycname,int_rates,outpath_gen,outname,sst=None,cw=None,shear=None,redo=0):
    if (os.path.isfile(outpath_gen+'plots/'+outname+'/recap_life_cycle_'+outname+'.png')==False) | (redo==1):
        
        if np.isnan(int_rates[0]) | np.isnan(int_rates[2]):
            var_life_cycle='unknown'
        elif (int_rates[0]>=0) & (int_rates[2]>=0):
            var_life_cycle = 'intensification'
        elif (int_rates[0]<0) & (int_rates[2]>=0):
            var_life_cycle = 'trough'
        elif (int_rates[0]>=0) & (int_rates[2]<0):
            var_life_cycle = 'peak'
        elif (int_rates[0]<0) & (int_rates[2]<0):
            var_life_cycle = 'decline'
        
#        cm_cyc = make_cmap(['k','darkslategrey','teal','darkturquoise',
#        'turquoise','paleturquoise','lightcyan','azure','ivory','gold','darkorange','orangered','firebrick','m','magenta'])
        cm_cyc = make_cmap(['k','darkslategrey','teal','darkturquoise',
        'turquoise','darkgreen','olive','gold','darkorange','orangered','firebrick','m','magenta','pink','white'])

        mpl.rc('xtick', labelsize=10) 
        mpl.rc('ytick', labelsize=10)

        fig = plt.figure(figsize=(24,9))
        gs = mpl.gridspec.GridSpec(nrows=6, ncols=16)
        ax1 = fig.add_subplot(gs[0:6,0:6])
        ax1.set_title(cycname+', '+date_acq.strftime('%Y/%m/%d, %H:%M:%S')+'\n'+var_life_cycle,fontsize=28)
        map = def_map(lon,lat,0,0)
        def_map_objects(map,4,4,tickfontsize=20)
        xx,yy = map(lon,lat)
        levels = np.linspace(np.min(windspd),np.max(windspd),np.floor(np.max(windspd)-np.min(windspd)))
        map.contourf(xx,yy,windspd,levels=levels,cmap=cm_cyc,vmin=0,vmax=70,extend='both',zorder=1)
        map.contour(xx,yy,windspd,10,colors='dimgrey',linewidths=0.2,zorder=2)
        cnt_value = 0.4*min(np.abs(np.max(vorticity)),np.abs(np.min(vorticity)))
        map.contour(xx,yy,vorticity,levels=[-cnt_value,cnt_value],colors=['navy','yellow'],linewidths=1,zorder=3)
        xx_eye,yy_eye = map(lon_eye,lat_eye)
        xx_shp,yy_shp = map(locs[0][0],locs[0][1])
        xx_shp_smth,yy_shp_smth = map(locs_smth[0][0],locs_smth[0][1])
        xx_rmw,yy_rmw = map(locs[1][0],locs[1][1])
        xx_rmw_smth,yy_rmw_smth = map(locs_smth[1][0],locs_smth[1][1])
#        map.plot(xx_eye,yy_eye,'o',mec='k',mfc='gold',ms=20,zorder=10)
#        map.plot(xx_shp,yy_shp,lw=1.,color='k',zorder=5)
#        map.plot(xx_shp_smth,yy_shp_smth,linewidth=2.,color='w',label='Eye Shape Estimation',zorder=4)
#        map.plot(xx_rmw,yy_rmw,color='firebrick',zorder=4)
#        plot_colourline(xx_rmw_smth,yy_rmw_smth,vmax_az,map,cmap='RdPu_r',zorder=5,linewidth=2.,label='RMW (colour = wind value)')
        plt.tick_params(axis='both', which='major', labelsize=6)
#        divider = make_axes_locatable(ax1)
#        cax = divider.append_axes("right", size = "2%", pad=0.1)
#        cbar = mpl.colorbar.ColorbarBase(cax, cmap=cm_cyc, ticks = (np.arange(0,90,10)/float(80)),extend='both')
#        cbar.set_ticklabels(['%2d' %(ii) for ii in np.arange(0,90,10)])
#        cbar.ax.set_ylabel('Wind Speed (m/s)',fontsize=18)

        ax2 = fig.add_subplot(gs[0:6,7:12])
        map = def_map(lon_eye,lat_eye,np.nanmax(dist_deg(lon_eye,lat_eye,locs[1][0],locs[1][1]))+0.01,np.nanmax(dist_deg(lon_eye,lat_eye,locs[1][0],locs[1][1]))+0.01)
        def_map_objects(map,4,4,tickfontsize=20)
        xx,yy = map(lon,lat)
        levels = np.linspace(np.min(windspd),np.max(windspd),np.floor(np.max(windspd)-np.min(windspd)))
        map.contourf(xx,yy,windspd,levels=levels,cmap=cm_cyc,vmin=0,vmax=70,extend='both',zorder=1)
        map.contour(xx,yy,windspd,10,colors='dimgrey',linewidths=0.2,zorder=2)
        cnt_value = 0.4*min(np.abs(np.max(vorticity)),np.abs(np.min(vorticity)))
        map.contour(xx,yy,vorticity,levels=[-cnt_value,cnt_value],colors=['navy','yellow'],linewidths=5,zorder=3)
        xx_eye,yy_eye = map(lon_eye,lat_eye)
        xx_shp,yy_shp = map(locs[0][0],locs[0][1])
        xx_shp_smth,yy_shp_smth = map(locs_smth[0][0],locs_smth[0][1])
        xx_rmw,yy_rmw = map(locs[1][0],locs[1][1])
        xx_rmw_smth,yy_rmw_smth = map(locs_smth[1][0],locs_smth[1][1])
        map.plot(xx_eye,yy_eye,'o',mec='k',mfc='gold',ms=20,zorder=10)
        map.plot(xx_shp,yy_shp,lw=2.,color='k',zorder=5)
        map.plot(xx_shp_smth,yy_shp_smth,linewidth=6.,color='w',label='Eye Shape Estimation',zorder=4)
        map.plot(xx_rmw,yy_rmw,color='firebrick',zorder=4)
        plot_colourline(xx_rmw_smth,yy_rmw_smth,vmax_az,map,cmap='RdPu_r',zorder=5,linewidth=3.,label='RMW (colour = wind value)')
#        ax2.legend(loc='lower right',prop={'size': 12})
        plt.tick_params(axis='both', which='major', labelsize=6)
        divider = make_axes_locatable(ax2)
        cax = divider.append_axes("right", size = "2%", pad=0.1)
        cbar = mpl.colorbar.ColorbarBase(cax, cmap=cm_cyc, ticks = (np.arange(0,90,10)/float(80)),extend='both')
        cbar.set_ticklabels(['%2d' %(ii) for ii in np.arange(0,90,10)])
        cbar.ax.set_ylabel('Wind Speed (m/s)',fontsize=18)

        lon_hull,lat_hull = get_img_hull(lon,lat)

        ax2 = fig.add_subplot(gs[0:4,13:16])
        ax2.set_title('TC track',fontsize=14)
        map = def_map(lons_vect,lats_vect,2,2)
        def_map_objects(map,5,5,tickfontsize=10)
        xx_trck,yy_trck = map(lons_vect,lats_vect)
        plot_track(xx_trck,yy_trck,spd_vect,map)
        xx_eye,yy_eye = map(lon_eye,lat_eye)
        xx_hull,yy_hull = map(lon_hull,lat_hull)
        map.plot(xx_eye,yy_eye,'8',markersize=10.,c='g',zorder=5)
        map.plot(xx_hull,yy_hull,'--',c='brown',zorder=4)
        ax3 = fig.add_subplot(gs[4:6,13:16])
        ax3.plot(time_vect,spd_vect,c='darkgreen',ls='-.')
        ax3.set_ylabel('Maximum Wind Speed (m/s)')
        ax3.axvline(x=date_acq,c='k',linestyle='-.',linewidth=2.,label='Acquisition date')
        ax3.set_title('Intensity',fontsize=14)
        ax3.grid(True)
        ax3.legend()
        ax3.tick_params(axis='y',labelcolor='darkgreen')
        for tick in ax3.get_xticklabels():
            tick.set_rotation(45)
        plt.savefig(outpath_gen+'plots/'+outname+'/recap_life_cycle_'+outname+'.png')
        plt.clf()
        plt.close(fig)

def plot_recap_image_infos(date_acq,lon_eye,lat_eye,lon,lat,windspd,rmaxwnd,rshp,r34,maxwnd,maxwnd_smth,rmw,locs,locs_smth,ffts,integrals,spd_bt,rmw_bt, \
                           trspd_bt,time_bt,lons_bt,lats_bt,cycname,outpath_gen,outname,sst=None,cw=None,shear=None,redo=0):

    if (os.path.isfile(outpath_gen+'plots/'+outname+'/recap_extractions_'+outname+'.png')==False) | (redo==1):


        cm_cyc = make_cmap(['k','darkslategrey','teal','darkturquoise',
        'turquoise','paleturquoise','lightcyan','azure','ivory','gold','darkorange','orangered','firebrick','m','magenta'])

        mpl.rc('xtick', labelsize=20) 
        mpl.rc('ytick', labelsize=20)

        fig = plt.figure(figsize=(40,30))
        gs = mpl.gridspec.GridSpec(nrows=7, ncols=8)
        ax1 = fig.add_subplot(gs[0:4,0:4])
        ax1.set_title('Image extraction and azimuthal analysis',fontsize=28)
        map = def_map(locs_smth[1][0],locs_smth[1][1],3,3)
        def_map_objects(map,4,4,tickfontsize=20)
        xx,yy = map(lon,lat)
        levels = np.linspace(np.min(windspd),np.max(windspd),np.floor(np.max(windspd)-np.min(windspd)))
        map.contourf(xx,yy,windspd,levels=levels,cmap=cm_cyc,vmin=0,vmax=70,extend='both',zorder=1)
        map.contour(xx,yy,windspd,10,colors='dimgrey',linewidths=0.2,zorder=2)
        xx_eye,yy_eye = map(lon_eye,lat_eye)
        xx_shp,yy_shp = map(locs[0][0],locs[0][1])
        xx_shp_smth,yy_shp_smth = map(locs_smth[0][0],locs_smth[0][1])
        xx_rmw,yy_rmw = map(locs[1][0],locs[1][1])
        xx_rmw_smth,yy_rmw_smth = map(locs_smth[1][0],locs_smth[1][1])
        xx_r34,yy_r34 = map(locs[2][0],locs[2][1])
        xx_r34_smth,yy_r34_smth = map(locs_smth[2][0],locs_smth[2][1])
        map.plot(xx_eye,yy_eye,'+',color='m',markeredgewidth=2.)
        map.plot(xx_shp,yy_shp,color='darkgrey')
        map.plot(xx_shp_smth,yy_shp_smth,linewidth=2.,color='k',label='Eye Shape Estimation')
        map.plot(xx_rmw,yy_rmw,color='firebrick')
        plot_colourline(xx_rmw_smth,yy_rmw_smth,maxwnd_smth,map,cmap='RdPu_r',zorder=0,linewidth=3.,label='RMW (colour = wind value)')
        map.plot(xx_r34,yy_r34,color='navy',label='34 knots wind radii')
        map.plot(xx_r34_smth,yy_r34_smth,linewidth=3.,color='skyblue')
        ax1.legend(loc='lower right',prop={'size': 22})
        ax1.annotate('RMW: '+'%.3f' %(rmw)+' km'+'\n'+'Max. Wind Speed: '+'%.3f' %(np.max(windspd))+' m/s'+'\n'+'eye shape integral: '+'%.3f' %(integrals[0][0]), xy=(0.02, 0.96), \
                     xycoords='axes fraction',ha='left',va='top',bbox=dict(boxstyle="round",ec='g',fc='w'),size=22)
        plt.tick_params(axis='both', which='major', labelsize=22)
        divider = make_axes_locatable(ax1)
        cax = divider.append_axes("right", size = "2%", pad=0.1)
        cbar = mpl.colorbar.ColorbarBase(cax, cmap=cm_cyc, ticks = (np.arange(0,80,10)/float(70)),extend='both')
        cbar.set_ticklabels(['%2d' %(ii) for ii in np.arange(0,80,10)])
        cbar.ax.set_ylabel('Wind Speed (m/s)',fontsize=22)

#        ax2 = fig.add_subplot(gs[0:4,4:8])
#        ax2.set_title('Low resolution image (10km)',fontsize=28)
#        map = def_map(locs_smth[1][0],locs_smth[1][1],3,3)
#        def_map_objects(map,4,4,tickfontsize=20)
#        xx,yy = map(lon_l2m,lat_l2m)
#        xx_eye,yy_eye = map(lon_eye,lat_eye)
#        xx_shp,yy_shp = map(el_shp[0],el_shp[1])
#        xx_el_shp,yy_el_shp = map(el_shp[2],el_shp[3])
#        xx_maxwnd,yy_maxwnd = map(el_maxwnd[0],el_maxwnd[1])
#        xx_el_maxwnd,yy_el_maxwnd = map(el_maxwnd[2],el_maxwnd[3])
#        levels = np.linspace(np.min(windspd),np.max(windspd),20)
#        map.contourf(xx,yy,windspd_l2m,levels=levels,cmap=cm_cyc)
#        map.plot(xx_shp,yy_shp,'--m',label='eye shape (error: '+'%.2f' %(el_shp[4])+')')
#        map.plot(xx_el_shp,yy_el_shp,'m')
#        map.plot(xx_maxwnd,yy_maxwnd,'--r',label='max. wind by azimuth (error: '+'%.2f' %(el_maxwnd[4])+')')
#        map.plot(xx_el_maxwnd,yy_el_maxwnd,'r')
#        map.plot(xx_eye,yy_eye,'+w')
#        wind_range = np.array(el_wr)[:,-1]
#        wind_labels = [str(np.floor(i)) for i in wind_range]
#        cmap = mpl.cm.get_cmap('YlGnBu_r')
#        
#        colors = np.array([mpl.colors.rgb2hex(c) for c in cmap(np.arange(0,len(wind_range)+1)/float(len(wind_range)))])
#        for ii in range(0,len(wind_range),2):
#            xx_wr,yy_wr = map(el_wr[ii][0],el_wr[ii][1])
#            xx_el_wr,yy_el_wr = map(el_wr[ii][2],el_wr[ii][3])
#            map.plot(xx_wr,yy_wr,'--',c=colors[ii],label='wind speed = '+wind_labels[ii]+'(error: '+'%.2f' %(el_wr[ii][4])+')')
#            map.plot(xx_el_wr,yy_el_wr,c=colors[ii])
#        ax2.legend(loc='lower right',prop={'size': 22})
#        ax2.grid(True)
#        divider = make_axes_locatable(ax2)
#        cax = divider.append_axes("right", size = "2%", pad=0.1)
#        cbar = mpl.colorbar.ColorbarBase(cax, cmap=cm_cyc, ticks = (np.arange(0,80,10)/float(70)),extend='both')
#        cbar.set_ticklabels(['%2d' %(ii) for ii in np.arange(0,80,10)])
#        cbar.ax.set_ylabel('Wind Speed (m/s)',fontsize=22)

        labels = ['Eye Shape','Radius of Maximum Wind','Maximum Wind Speed','min. 34 knots radius']
        labels_short = ['Eye Shape','RMW','MWS','R34']
        subplot_coords = [gs[4:5,0:2],gs[4:5,2:4],gs[5:6,0:2],gs[5:6,2:4]]
        for ii in range(0,len(labels)):
            freq = ffts[0][ii]
            fft = ffts[1][ii]
            integral = integrals[0][ii]
            int_main = integrals[1][ii]
            if len(np.where(np.isnan(fft)==False)[0])>0:
                ax = fig.add_subplot(subplot_coords[ii])
                ax.plot(freq,fft,'k')
                ax.annotate(labels_short[ii]+' : int.='+'%.1f' %(integral)+', \n main pk='+'%.1f' %(int_main),xy=(0.98,0.06),xycoords='axes fraction',ha='right',va='bottom',fontsize=8, \
                            bbox=dict(boxstyle="round",ec='c',fc='w'),size=22),
                ax.set_xlim(-0.1,20),
                ax.axhline(y=0.1,color='darkgrey'),
                ax.stem(freq,fft,'k')
                ax.legend(prop={'size': 22})

        ax3 = fig.add_subplot(gs[4:7,4:8])
        ax3.set_title('Best-Track characteristics',fontsize=28)
        map = def_map(lons_bt,lats_bt,20,20)
        def_map_objects(map,5,5,tickfontsize=20)
        xx_trck,yy_trck = map(lons_bt,lats_bt)
        plot_track(xx_trck,yy_trck,spd_bt,map)
        xx_eye,yy_eye = map(lon_eye,lat_eye)
        map.plot(xx_eye,yy_eye,'8',markersize=10.,c='g',zorder=5)
        ax3.annotate('Cyclone: '+cycname+'\n'+'BT RMW: '+'%.3f' %(rmw_bt)+' km'+'\n'+'BT Max. Wind Speed: '+'%.3f' %(np.max(spd_bt))+' m/s'+'\n'+'translation speed (m/s): '+'%.3f' %(trspd_bt), xy=(0.98, 0.96),
                     xycoords='axes fraction',ha='right',va='top',bbox=dict(boxstyle="round",ec='g',fc='w'),size=22)
        if shear != None:
            ax4 = fig.add_subplot(gs[6:7,0:4])
            ax4.plot(shear[0],shear[1],c='darkred')
            ax4.axvline(x=date_acq,c='k',linestyle='-.',linewidth=2.,label='Acquisition date')
            if sst[0].mask[0]!=True:
                ax4.annotate('MUR SST ('+u"\u2103"+', 100 km radius): '+'%.3f' %(sst[0][0])+'\n'+'MUR SST ('+u"\u2103"+', 200 km radius): '+'%.3f' %(sst[1][0])+'\n'+ \
                             'SST Gradient (-10-->+2 days): '+ '%.3f' %(cw[0][0])+'\n'+'SST Gradient (-10-->+2 days): '+'%.3f' %(cw[1][0]),xy=(0.98,0.04), \
                             xycoords='axes fraction',ha='right',va='bottom', bbox=dict(boxstyle="round",ec='m',fc='w'),size=22)
            ax4.set_ylabel('Shear, m/s (850-200 hPa)',fontsize=22)
            ax4.set_title('Vertical Wind Shear and SST',fontsize=28)
            ax4.grid(True)
            ax4.legend(prop={'size': 22})
        plt.tight_layout()
        #plt.subplots_adjust(hspace = 1.2, wspace = 1.2)
        plt.savefig(outpath_gen+'plots/'+outname+'/recap_extractions_'+outname+'.png')
        plt.clf()
        plt.close(fig)
        
def plot_recap_internal_params(lon_pol,lat_pol,windspd_pol,radius,uu_pol,vv_pol,winds_bt,date_beg,time_bt,lons_bt,lats_bt,\
                               lon_eye,lat_eye,cycname,rmw,rmw_bt,maxwind,spd_bt,trspd_bt,\
                               lons_maxgrd,lats_maxgrd,lons_rimw,lats_rimw,mean_inflow_angle,mean_inflow_from_streaks,\
                               windspd_pol_cmpnts,dir_trck_bt,diff_windmax_sides,asym_cmp_vt,azim_maxwn1,powers_WN_radial_distrib,outpath_gen,outname,redo=1):

    if (os.path.isfile(outpath_gen+'plots/'+outname+'/recap_extractions_'+outname+'.png')==False) | (redo==1):
        cm_cyc = make_cmap(['k','darkslategrey','teal','darkturquoise',
                            'turquoise','darkgreen','olive','gold','darkorange','orangered','firebrick','m','magenta','pink','white'])

        t_vect_sec = np.array([(dt-datetime.datetime(1,1,1)).total_seconds() for dt in time_bt])
        windmaxs_smth = smth_sig_expvar_pct(winds_bt,t_vect=t_vect_sec,cutoff_period=6)
        int_rate_smth = np.interp((date_beg-datetime.datetime(1,1,1)).total_seconds(),t_vect_sec,np.gradient(windmaxs_smth)/(np.gradient(t_vect_sec)/(3600.*24.)))
    
        fig,ax = plt.subplots(figsize=(10,10))
        plt.suptitle(outname)
        ax.axis('off')
        gs = mpl.gridspec.GridSpec(nrows=2, ncols=2)
        ax1 = fig.add_subplot(gs[0:1,0:1])
        map = def_map(lon_pol,lat_pol,0,0,ax=ax1)
        def_map_objects(map,5,5)
        xx,yy = map(lon_pol,lat_pol)
        levels = np.linspace(np.min(windspd_pol),np.max(windspd_pol),np.floor(np.max(windspd_pol)-np.min(windspd_pol)))
        map.contourf(xx,yy,windspd_pol,levels=levels,cmap=cm_cyc,vmin=0,vmax=70,extend='both',zorder=1)
        map.contour(xx,yy,windspd_pol,10,colors='dimgrey',linewidths=0.2,zorder=2)
        xx_trck,yy_trck = map(lons_bt,lats_bt)
        plot_track(xx_trck,yy_trck,winds_bt,map)
        xx_eye,yy_eye = map(lon_eye,lat_eye)
        map.plot(xx_eye,yy_eye,'8',markersize=10.,c='g',zorder=5)
        ax1.annotate('Cyclone: '+cycname+'\n'+'RMW: '+'%.3f' %(rmw)+'/'+'%.3f' %(rmw_bt)+'\n'+'$V_{MAX}$: '+'%.3f' %(maxwind)+'/'+'%.3f' %(spd_bt)+'\n'+\
                     '$V_{T}$ (m/s): '+'%.3f' %(trspd_bt)+'\n'+'IR: '+'%.3f' %(int_rate_smth), xy=(0.98, 0.96),
                     xycoords='axes fraction',ha='right',va='top',bbox=dict(boxstyle="round",ec='g',fc='w',alpha=0.8),size=12)
        ax2 = fig.add_subplot(gs[0:1,1:2])
        map = def_map(lon_pol,lat_pol,0,0,ax=ax2)
        def_map_objects(map,5,5)
        xx,yy = map(lon_pol,lat_pol)
        xx_maxgrd,yy_maxgrd = map(lons_maxgrd,lats_maxgrd)
        xx_rimw,yy_rimw = map(lons_rimw,lats_rimw)
        levels = np.linspace(np.min(windspd_pol),np.max(windspd_pol),np.floor(np.max(windspd_pol)-np.min(windspd_pol)))
        stp=10
        map.contourf(xx,yy,windspd_pol,levels=levels,cmap='Greys',vmin=0,vmax=70,extend='both',zorder=1)
        map.quiver(xx[::stp*2,::stp],yy[::stp*2,::stp],uu_pol[::stp*2,::stp],vv_pol[::stp*2,::stp],color='red',zorder=1)
        map.plot(xx_maxgrd,yy_maxgrd,marker='o',ls='',c='darkgreen')
        map.plot(xx_rimw,yy_rimw,marker='',c='purple')
        ax2.annotate('Inflow angle (RMW-3RMW): \n'+'%.1f' %(mean_inflow_angle)+' (from rain bands)\n'+'%.1f' \
                     %(mean_inflow_from_streaks)+' (from streaks)', xy=(0.98, 0.96),
                     xycoords='axes fraction',ha='right',va='top',bbox=dict(boxstyle="round",ec='g',fc='w',alpha=0.8),size=12)
    
        ax3 = fig.add_subplot(gs[1:2,0:1])
        rmw_deg = radius[np.where(windspd_pol_cmpnts[1]==np.max(windspd_pol_cmpnts[1]))[0][0]]*3.
        map = def_map(lon_eye,lat_eye,rmw_deg,rmw_deg,ax=ax3)
        def_map_objects(map,5,5)
        xx,yy = map(lon_pol,lat_pol)
        xx_eye,yy_eye = map(lon_eye,lat_eye)
        xx_ar2,yy_ar2 = map(lon_eye+2*np.cos(dir_trck_bt),lat_eye+2*np.sin(dir_trck_bt))
        xx_rimw,yy_rimw = map(lons_rimw,lats_rimw)
        levels = np.linspace(np.min(windspd_pol),np.max(windspd_pol),np.floor(np.max(windspd_pol)-np.min(windspd_pol)))
        map.contourf(xx,yy,windspd_pol,levels=levels,cmap='Greys',vmin=0,vmax=70,extend='both',zorder=1)
        map.contour(xx,yy,windspd_pol_cmpnts[1],levels=[0.],colors='k',label='WN1',zorder=4)
        map.contour(xx,yy,windspd_pol_cmpnts[2],levels=[0.],colors='red',label='WN2',zorder=3)
        map.contour(xx,yy,windspd_pol_cmpnts[3],levels=[0.],colors='grey',label='WN3',zorder=2)
        map.plot(xx_rimw,yy_rimw,marker='',c='purple')
        ax3.arrow(xx_eye,yy_eye,xx_ar2-xx_eye,yy_ar2-yy_eye,head_width=0.4,linewidth=4.,head_length=1.,color='green')
        ax3.annotate('Asymmetry : '+'%.1f' %(diff_windmax_sides)+'\nAsymmetry-$V_{T}$='+'%.1f' %(asym_cmp_vt)+'\n'+'Max. asym. azimuth : '\
                     +'%.1f' %(azim_maxwn1), xy=(0.98, 0.96),
                     xycoords='axes fraction',ha='right',va='top',bbox=dict(boxstyle="round",ec='g',fc='w',alpha=0.8),size=12)
    
        ax4 = fig.add_subplot(gs[1:2,1:2])
        rmw_deg = radius[np.where(windspd_pol_cmpnts[1]==np.max(windspd_pol_cmpnts[1]))[0][0]]
        r_inner = np.where((radius>rmw_deg)&(radius<rmw_deg*3.))[0]
        r_inds = np.array(np.linspace(r_inner.min(),r_inner.max(),10),dtype=np.int)
        cm = mpl.cm.get_cmap('Reds_r')
        xmax=20
        for rr in r_inds:
            ax4.plot(np.arange(1,xmax+1),np.mean(powers_WN_radial_distrib[rr:rr+10],axis=0)[1:xmax+1],lw=6.,c=cm(float(rr+1)/r_inds[-1]),alpha=0.8,label='%.2f' %(radius[rr]/rmw_deg))
        ax4.set_yscale('log')
        ax4.set_xlim((1,xmax))
        ax4.legend(ncol=3)
        ax4.grid(True)
        plt.tight_layout()
        #plt.subplots_adjust(hspace = 1.2, wspace = 1.2)
        plt.savefig(outpath_gen+'plots/'+outname+'/recap_internal_struct_'+outname+'.png',dpi=200)
        plt.close(fig)


def plots_all(lon,lat,windspd,lon_pol,lat_pol,windspd_pol,nrcs,lon_eye,lat_eye,locs,locs_smth,wnds_smth,lon_eye_bt,lat_eye_bt,lons_bt,lats_bt,winds_bt,rmw_bt,spd_bt,trspd_bt,spd_slp_bt,cycname,date_beg,outpath_save):
    fig,ax = plt.subplots(figsize=(10,10))
    map = def_map(lon,lat,1,1)
    def_map_objects(map,5,2,tickfontsize=20)
    xx_img,yy_img = map(lon,lat)
    xx_trck,yy_trck = map(lons_bt,lats_bt)
    pcol=map.pcolormesh(xx_img,yy_img,nd,cmap='gray')
    trck = plot_track(xx_trck,yy_trck,winds_bt,map)
    ax.annotate('Cyclone event: '+cycname+', '+'%02d' %(date_beg.month)+'/'+str(date_beg.year)+'\n'+'BT RMW: '+'%.3f' %(rmw_bt)+' km'+'\n'+'BT Max. Wind Speed: '+'%.3f' %(spd_bt)+' m/s'+'\n'+'translation speed (m/s): '+'%.3f' %(trspd_bt)+'\n'+ \
                     'intens. rate (m/s/day): '+'%.3f' %(spd_slp_bt), xy=(0.98, 0.96),
                     xycoords='axes fraction',ha='right',va='top',bbox=dict(boxstyle="round",ec='k',fc='w'),size=16)
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="2%", pad=0.02)
    cbar=plt.colorbar(pcol,cax=cax)
    cbar.set_label('Nice Display',fontsize=30)
    plt.savefig(outpath_save+'raw_image.png')
    fig,ax = plt.subplots(figsize=(10,10))
    map=def_map(lon_eye,lat_eye,1,1)
    def_map_objects(map,3,3,tickfontsize=20)
    xx_pol,yy_pol = map(lon_pol,lat_pol)
    xx_trck,yy_trck = map(lons_bt,lats_bt)
    xx_eye,yy_eye = map(lon_eye,lat_eye)
    xx_eye_bt,yy_eye_bt = map(lon_eye_bt,lat_eye_bt)
    pcol = map.pcolormesh(xx_pol,yy_pol,windspd_pol,cmap=cmocean.cm.speed)
    map.plot(xx_eye,yy_eye,'8',markeredgecolor='k',markerfacecolor='r',markersize=30.,label='Retrieved eye position')
    map.plot(xx_eye_bt,yy_eye_bt,'8',markeredgecolor='k',markerfacecolor='gray',markersize=30.,label='Best-track eye position')
    trck = plot_track(xx_trck,yy_trck,winds_bt,map)
    plt.legend(fontsize=30)
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="2%", pad=0.02)
    cbar=plt.colorbar(pcol,cax=cax)
    cbar.set_label('Wind Speed (m/s)',fontsize=25)
    #cmap_trck(ax,trck)
    plt.savefig(outpath_save+'polar_proj.png')
    fig,ax = plt.subplots(figsize=(10,10))
    map = def_map(locs_smth[1][0],locs_smth[1][1],1.5,1.5)
    def_map_objects(map,4,4,tickfontsize=20)
    xx,yy = map(lon,lat)
    levels = np.linspace(np.min(windspd),np.max(windspd),20)
    pcol = map.contourf(xx,yy,windspd,levels=levels,cmap=cmocean.cm.speed)
    xx_eye,yy_eye = map(lon_eye,lat_eye)
    xx_shp_smth,yy_shp_smth = map(locs_smth[0][0],locs_smth[0][1])
    xx_rmw_smth,yy_rmw_smth = map(locs_smth[1][0],locs_smth[1][1])
    xx_r34_smth,yy_r34_smth = map(locs_smth[2][0],locs_smth[2][1])
    map.plot(xx_eye,yy_eye,'+',color='m',markeredgewidth=2.)
    map.plot(xx_shp_smth,yy_shp_smth,linewidth=7.,color='k',label='Eye Shape Estimation')
    plot_colourline(xx_rmw_smth,yy_rmw_smth,wnds_smth,map,cmap='autumn_r',zorder=0,linewidth=7.,label='RMW (color for wind value)')
    map.plot(xx_r34_smth,yy_r34_smth,linewidth=7.,color='blueviolet',label='34 knots wind radii')
    plt.legend(fontsize=25,loc=1)
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="2%", pad=0.02)
    cbar=plt.colorbar(pcol,cax=cax)
    cbar.set_label('Wind Speed (m/s)',fontsize=30)
    plt.savefig(outpath_save+'signal_extraction.png')
    fig = plt.figure(figsize=(8,2)) #constrained_layout=True,
    gs = mpl.gridspec.GridSpec(nrows=1, ncols=2)
    ax2 = fig.add_subplot(gs[0:1,0:1])
    ax2.plot(azim,rshp,color = 'darkgrey',label='azimuthal distribution')
    ax2.plot(azim,rshp_flt,color='k',label='smoothed signal')
    ax2.tick_params(axis='both',labelsize=10)
    ax2.legend(fontsize=16)
    ax2.set_xlim(left=0,right=360)
    ax2.set_title('Max. Wind Speed Radial Gradient\n(i.e. eye shape)')
    ax6 = fig.add_subplot(gs[0:1,1:2])
    ax6.plot(freq,fft_shp,'k')
    ax6.stem(freq,fft_shp,'k')
    ax6.annotate('Value of spectrum integral: '+'%.3f' %(integral_shp),(0.98,0.96),xycoords='axes fraction',ha='right',va='top',fontsize=16,bbox=dict(boxstyle="round",ec='k',fc='w')),
    ax6.tick_params(axis='both',labelsize=10)
    ax6.set_xlim(-0.1,20),
    ax6.set_title('Signal Spectrum after FFT\n(first 20 components)')
    plt.subplots_adjust(hspace = 0.8)
    plt.savefig(outpath_save+'/spectral_analysis_shape.png')
    fig = plt.figure(figsize=(8,2))
    gs = mpl.gridspec.GridSpec(nrows=1, ncols=2)
    ax4 = fig.add_subplot(gs[0:1,0:1])
    ax4.plot(azim,r34,color='navy',label='azimuthal distribution')
    ax4.plot(azim,r34_flt,color='skyblue',label='smoothed signal')
    ax4.tick_params(axis='both',labelsize=10)
    ax4.legend(fontsize=16)
    ax4.set_xlim(left=0,right=360)
    ax4.set_title('34-knots Minimum Radius')
    ax10 = fig.add_subplot(gs[0:1,1:2])
    ax10.plot(freq,fft_r34,'k')
    ax10.stem(freq,fft_r34,'k')
    ax10.annotate('Value of spectrum integral: '+'%.3f' %(integral_r34),(0.98,0.96),xycoords='axes fraction',ha='right',va='top',fontsize=16,bbox=dict(boxstyle="round",ec='k',fc='w')),
    ax10.tick_params(axis='both',labelsize=10)
    ax10.set_xlim(-0.1,20),
    ax10.set_title('Signal Spectrum after FFT\n(first 20 components)')
    plt.subplots_adjust(hspace = 0.8)
    plt.savefig(outpath_save+'/spectral_analysis_R34.png')