#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 15 17:47:29 2018

@author: stage-legos
"""
import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
from data_plot_lib import def_map,def_map_objects
import numpy as np
from mpl_toolkits.basemap import Basemap
import matplotlib as mpl
import matplotlib.pyplot as plt
#import cmocean
import matplotlib.cm as cm
import matplotlib.ticker as ticker
import netCDF4 as nc4
import manga_cm
mangacm = manga_cm.manga_cm()
from data_import_lib import read_netcdf_wrf_2D
from data_process_lib import haversine
from palette import getColorMap
palette = '/home/datawork-cersat-public/project/shoc/scripts/scripts_python/high_wind_speed.pal'
cwnd = getColorMap(rgbFile = palette)


def plot_eye_SAR_carac(fl,best_track_info,SAR_info,outfile):
    nc = nc4.Dataset(fl,'r')
    lon = nc.variables['owiLon'][:]
    lat = nc.variables['owiLat'][:]
    nrcs = nc.variables['owiNrcs'][:]
    prepro = nc.groups['owiPreProcessing']
    nd = prepro.variables['ND_2'][:]
    winddir = prepro.variables['estimWindDir_2'][:]
    winddir[winddir<0] = winddir[winddir<0]+360
#    uu = np.cos(winddir*np.pi/180)
#    vv = np.sin(winddir*np.pi/180)
#    FB_1 = prepro.variables['FilterBinary_1'][:]
#    FB_3 = prepro.variables['FilterBinary_3'][:]
    UV = nc.groups['owiInversionTables_UV']
    windspd = UV.variables['owiWindSpeed_Tab_dualpol_2steps'][:]
    nc.close()
    [x_eye_bt,y_eye_bt,spd_bt,category_bt,pres_bt,RMW_bt,R34_bt,trspd_bt,spd_slp_bt,pres_slp_bt,trspd_slp_bt,dir_trck_bt] = best_track_info
    [eye_pos,maxwind,rimw,rmw,qdt_r34_m,qdt_maxwind,mask_h,hetero_ratio,asym_coefs,qdt_hwinds, \
     qdt_num_maxwind,azim_pks,integrals,r34,rmaxwnd_deg,qdt_r34_deg,wnds,radius,azim,lon_pol,lat_pol \
     ,locs,locs_smth,msg_error] = SAR_info
    [lon_eye,lat_eye]=eye_pos

    windspd.mask = mask_h
    nrcs.mask = windspd.mask
    nd.mask = windspd.mask
    theta = dir_trck_bt

#    [lon_r34,lat_r34] = [lon_eye+r34*np.cos(azim*np.pi/180),lat_eye+r34*np.sin(azim*np.pi/180)]
#    [lon_rmax,lat_rmax] = [lon_eye+rmaxwnd_deg*np.cos(azim*np.pi/180),lat_eye+rmaxwnd_deg*np.sin(azim*np.pi/180)]

    azim_lf = azim[(((azim - ((theta*180/np.pi) % 360)) % 360) < 90) & (((azim - ((theta*180/np.pi) % 360)) % 360) >= 0)]
    azim_lb = azim[(((azim - ((theta*180/np.pi) % 360)) % 360) < 180) & (((azim - ((theta*180/np.pi) % 360)) % 360) >= 90)]
    azim_rb = azim[(((azim - ((theta*180/np.pi) % 360)) % 360) < 270) & (((azim - ((theta*180/np.pi) % 360)) % 360) >= 180)]
    azim_rf = azim[(((azim - ((theta*180/np.pi) % 360)) % 360) < 360) & (((azim - ((theta*180/np.pi) % 360)) % 360) >= 270)]

    azim_qdt = np.hstack((azim_lf,azim_lb,azim_rb,azim_rf))
    qdt_r34_deg = np.hstack((qdt_r34_deg[0],qdt_r34_deg[1],qdt_r34_deg[2],qdt_r34_deg[3]))
#    qdt_sorted = np.sort(np.array([azim_qdt,qdt_r34]),0)

    lon_qdt_34 = np.hstack((lon_eye+qdt_r34_deg[0]*np.cos(azim_lf*np.pi/180),lon_eye+qdt_r34_deg[1]*np.cos(azim_lb*np.pi/180), \
                            lon_eye+qdt_r34_deg[2]*np.cos(azim_rb*np.pi/180),lon_eye+qdt_r34_deg[3]*np.cos(azim_rf*np.pi/180)))
    lat_qdt_34 = np.hstack((lat_eye+qdt_r34_deg[0]*np.sin(azim_lf*np.pi/180),lat_eye+qdt_r34_deg[1]*np.sin(azim_lb*np.pi/180), \
                            lat_eye+qdt_r34_deg[2]*np.sin(azim_rb*np.pi/180),lat_eye+qdt_r34_deg[3]*np.sin(azim_rf*np.pi/180)))
    qdt_r34 = np.transpose(np.array([azim_qdt,lon_qdt_34,lat_qdt_34]))
    qdt_sorted_r34 = qdt_r34[qdt_r34[:,0].argsort()]
    lon_qdt_r34 = qdt_sorted_r34[:,1]
    lat_qdt_r34 = qdt_sorted_r34[:,2]
    [lon_dir,lat_dir] = [lon_eye+radius*np.cos(theta),lat_eye+radius*np.sin(theta)]

    fig = plt.figure(figsize=(10,10))
    if (np.min(lat)==0) | (np.max(lat)==0):
        lon_corr=lon[(lon!=0) & (lat!=0)]
        lat_corr=lat[(lon!=0) & (lat!=0)]
        map = def_map(lon_corr,lat_corr,1,1)
    else:
        map = def_map(lon,lat,1,1)
    def_map_objects(map,4,4)

    xx,yy = map(lon,lat)
    xx_eye_bt,yy_eye_bt = map(x_eye_bt,y_eye_bt)
    xx_eye,yy_eye = map(lon_eye,lat_eye)
    #xx_rmw,yy_rmw = [xx_eye+rmw*1000*np.cos(azim*np.pi/180),yy_eye+rmw*1000*np.sin(azim*np.pi/180)]
    xx_qdt_34,yy_qdt_34 = map(lon_qdt_r34,lat_qdt_r34)
    xx_dir,yy_dir = map(lon_dir,lat_dir)
    xx_shp,yy_shp = map(locs[0][0],locs[0][1])
    xx_ellipse,yy_ellipse = map(locs_smth[0][0],locs_smth[0][1])
    xx_rmaxwnd,yy_rmaxwnd = map(locs[1][0],locs[1][1])
    xx_rmaxwndsmth,yy_rmaxwndsmth = map(locs_smth[1][0],locs_smth[1][1])
    xx_r34,yy_r34 = map(locs[2][0],locs[2][1])
    #xx_rmw,yy_rmw = map(locs[1][0][np.where(rmaxwnd_m==rmw)],locs[1][1][np.where(rmaxwnd_m==rmw)])
    map.pcolormesh(xx,yy,windspd,cmap=cwnd,vmin=0,zorder=1) #cmap = 'gist_stern_r'
    cbar = plt.colorbar(extend = 'max')
    cbar.set_label('Wind Speed (m/s)')
#    map.quiver(xx[::20,::20],yy[::20,::20],uu[::20,::20],vv[::20,::20],color='y')
    map.plot(xx_eye_bt,yy_eye_bt,'+',markeredgewidth=2,color='lime',label = 'Eye position estimated from Best-track',zorder=10)
    map.plot(xx_eye,yy_eye,'+k', markeredgewidth=2,label='Eye position estimated from SAR image',zorder=10)
    map.plot(xx_r34,yy_r34,'--',color='royalblue',zorder=5,label='34 knots minimum radius from storm center')
    map.plot(xx_rmaxwnd,yy_rmaxwnd,color='silver',label = 'Azimuthal Radius of Maximum Winds from storm center',zorder=4)
    #map.plot(xx_rmw,yy_rmw,'o',color='m',markeredgecolor='k',markeredgewidth=1.5,label='Max. Wind location',zorder=4)
    #map.plot(xx_rmaxwndsmth,yy_rmaxwndsmth,'-',color='grey',linewidth=4.,label = 'Smoothed azimuthal RMW',zorder=3) # +'%.3f' %(rmw),zorder=3)
    map.plot(xx_qdt_34,yy_qdt_34,'-',color='navy',label='34 knots radii by quadrant')
    map.plot(xx_dir,yy_dir,'-m')
    #map.plot(xx_maxgrad,yy_maxgrad,'--',color='darkgrey',label='Maximal NRCS gradient estimation')
    map.plot(xx_ellipse,yy_ellipse,'-',color='k',label='Eye shape estimation',linewidth=3.)
    plt.legend(loc='lower left')
#    map.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=10,
#        verticalalignment='top', bbox=props)
    plt.title(title)
    plt.savefig(outfile)
    plt.close(fig)
    
    
    
def plot_eye_SAR_carac_wrf(fl,best_track_info,SAR_info,outfile):
    
    time,lon,lat,mask,u10,v10,psfc,rain = read_netcdf_wrf_2D(fl,['Times','XLONG','XLAT','LANDMASK','U10','V10','PSFC','RAINNC'])
    windspd = np.sqrt(u10[-1]**2+v10[-1]**2)
    
    time = time[-1]
    rain = (rain[-1]-rain[0])*24
    [x_eye_bt,y_eye_bt,spd_bt,category_bt,pres_bt,RMW_bt,R34_bt,trspd_bt,spd_slp_bt,pres_slp_bt,trspd_slp_bt,dir_trck_bt] = best_track_info
    [eye_pos,maxwind,rmw_rad,rmw_azim,qdt_r34_m,qdt_maxwind,mask_h,hetero_ratio,asym_coefs,qdt_hwinds,qdt_maxwind,azim_pks,r34,rmaxwnd_deg, \
     qdt_r34_deg,wnds,radius,azim,lon_pol,lat_pol,locs_maxgrd,locs_maxgrd_smth,msg_error] = SAR_info
    [lon_eye,lat_eye]=eye_pos
    
    rain.mask = mask
    theta = dir_trck_bt
    rain.mask[np.where(haversine(lon,lat,lon_eye,lat_eye)<=2*rmw_azim)]=True

    [lon_r34,lat_r34] = [lon_eye+r34*np.cos(azim*np.pi/180),lat_eye+r34*np.sin(azim*np.pi/180)]
    [lon_rmax,lat_rmax] = [lon_eye+rmaxwnd_deg*np.cos(azim*np.pi/180),lat_eye+rmaxwnd_deg*np.sin(azim*np.pi/180)]

    azim_lf = azim[(((azim - ((theta*180/np.pi) % 360)) % 360) < 90) & (((azim - ((theta*180/np.pi) % 360)) % 360) >= 0)]
    azim_lb = azim[(((azim - ((theta*180/np.pi) % 360)) % 360) < 180) & (((azim - ((theta*180/np.pi) % 360)) % 360) >= 90)]
    azim_rb = azim[(((azim - ((theta*180/np.pi) % 360)) % 360) < 270) & (((azim - ((theta*180/np.pi) % 360)) % 360) >= 180)]
    azim_rf = azim[(((azim - ((theta*180/np.pi) % 360)) % 360) < 360) & (((azim - ((theta*180/np.pi) % 360)) % 360) >= 270)]

    azim_qdt = np.hstack((azim_lf,azim_lb,azim_rb,azim_rf))
    qdt_r34_deg = np.hstack((qdt_r34_deg[0],qdt_r34_deg[1],qdt_r34_deg[2],qdt_r34_deg[3]))
#    qdt_sorted = np.sort(np.array([azim_qdt,qdt_r34]),0)

    lon_qdt_34 = np.hstack((lon_eye+qdt_r34_deg[0]*np.cos(azim_lf*np.pi/180),lon_eye+qdt_r34_deg[1]*np.cos(azim_lb*np.pi/180), \
                            lon_eye+qdt_r34_deg[2]*np.cos(azim_rb*np.pi/180),lon_eye+qdt_r34_deg[3]*np.cos(azim_rf*np.pi/180)))
    lat_qdt_34 = np.hstack((lat_eye+qdt_r34_deg[0]*np.sin(azim_lf*np.pi/180),lat_eye+qdt_r34_deg[1]*np.sin(azim_lb*np.pi/180), \
                            lat_eye+qdt_r34_deg[2]*np.sin(azim_rb*np.pi/180),lat_eye+qdt_r34_deg[3]*np.sin(azim_rf*np.pi/180)))
    qdt_r34 = np.transpose(np.array([azim_qdt,lon_qdt_34,lat_qdt_34]))
    qdt_sorted_r34 = qdt_r34[qdt_r34[:,0].argsort()]
    lon_qdt_r34 = qdt_sorted_r34[:,1]
    lat_qdt_r34 = qdt_sorted_r34[:,2]
    [lon_dir,lat_dir] = [lon_eye+radius*np.cos(theta),lat_eye+radius*np.sin(theta)]

    fig = plt.figure(figsize=(10,10))

    map = def_map([lonmin+360,lonmax+360],[latmin,latmax],1,1)
    def_map_objects(map,4,4)

    xx,yy = map(lon,lat)
    xx_r34,yy_r34 = map(lon_r34,lat_r34)
    xx_eye_bt,yy_eye_bt = map(x_eye_bt,y_eye_bt)
    xx_eye,yy_eye = map(lon_eye,lat_eye)
    xx_rmw,yy_rmw = [xx_eye+rmw_azim*1000*np.cos(azim*np.pi/180),yy_eye+rmw_azim*1000*np.sin(azim*np.pi/180)]
    xx_qdt_34,yy_qdt_34 = map(lon_qdt_r34,lat_qdt_r34)
    xx_dir,yy_dir = map(lon_dir,lat_dir)
    xx_maxgrad,yy_maxgrad = map(locs_maxgrd[0],locs_maxgrd[1])
    xx_ellipse,yy_ellipse = map(locs_maxgrd_smth[0],locs_maxgrd_smth[1])
    xx_rmaxwnd,yy_rmaxwnd = map(lon_rmax,lat_rmax)
    
    map.pcolormesh(xx,yy,windspd,cmap='gist_stern_r',vmin=0, vmax=40,zorder=1)
    cbar = plt.colorbar(extend='max')
    cbar.set_label('Wind Speed (m/s)')
#    map.quiver(xx[::20,::20],yy[::20,::20],uu[::20,::20],vv[::20,::20],color='y')
    map.contour(xx,yy,rain,levels=10,colors='w',label='Precipitation = 10 mm/day')
    map.plot(xx_eye_bt,yy_eye_bt,'+',markeredgewidth=2,color='lime',label = 'Eye position estimated from Best-track')
    map.plot(xx_eye,yy_eye,'+k', markeredgewidth=2,label='Eye position estimated from SAR image')
    #map.plot(xx_r34,yy_r34,'--',color='orange',zorder=5,label='34 knots minimum radius from storm center')
    #map.plot(xx_rmaxwnd,yy_rmaxwnd,'--',color='yellow',label = 'Azimuthal Radius of Maximum Winds from storm center')
    map.plot(xx_rmw,yy_rmw,'-y',linewidth=2,label = 'Mean Radius of Maximum Wind = '+'%.3f' %(rmw_azim))
    map.plot(xx_qdt_34,yy_qdt_34,'-r',label='34 knots radii by quadrant')
    #map.plot(xx_dir,yy_dir,'-m')
    #map.plot(xx_maxgrad,yy_maxgrad,'--',color='pink',label='Maximal NRCS gradient estimation')
    #map.plot(xx_ellipse,yy_ellipse,'-',color='purple',label='Eye shape estimation')

    plt.legend(loc='lower left')
#    map.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=10,
#        verticalalignment='top', bbox=props)
    plt.title('WRF ')
    plt.savefig(outfile)
    plt.close(fig)