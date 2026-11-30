#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Tue Jun 29 18:38:02 2021

@author: lvinour
"""


import sys
import os
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/model_analysis/')
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
#import cmocean
import matplotlib
import netCDF4 as nc4
import manga_cm
import datetime
import cmocean
mangacm = manga_cm.manga_cm()

from fcts_cross_section import open_WRF_file,open_WRF_file_3D,harmonize_orientation,comp_dir_storm,haversine
from data_plot_lib import make_cmap

matplotlib.use('Agg')
cm_cyc = make_cmap(['k','darkslategrey','teal','darkturquoise',
                        'turquoise','paleturquoise','lightcyan','azure','ivory','gold','darkorange','orangered','firebrick','m','magenta'])

print('IMPORT OK')
path_bt_atcf = '/home/datawork-cersat-public/archive/provider/noaa/mirrors/ftp.emc.ncep.noaa.gov/wd20vxt/hwrf-init/decks/'

update_ibtracs = False
if update_ibtracs:
    """ update IBTRACS file """
    os.system('rm /home/datawork-cersat-public/project/shoc/best_tracks/IBTrACS.ALL.v04r00.nc*')
    os.system('wget -q -P /home/datawork-cersat-public/project/shoc/best_tracks/ https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r00/access/netcdf/IBTrACS.ALL.v04r00.nc')

file_bt_ibtracs = '/home/datawork-cersat-public/project/shoc/best_tracks/IBTrACS.ALL.v04r00.nc'

files_output = '/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/'
files_model_outputs = '/home/datawork-cersat-public/project/shoc/outputs_model/'
proc_name_all = 'simus_moving_nest'
fl_model_2D = files_output+'LANE/outputs_frc_wrf/wrfout_d03_concat_LANE_all.nc'
fl_model_3D = files_output+'LANE/outputs_frc_wrf/wrfout_d03_concat_LANE_W.nc'
fl_model_3D_UV = files_output+'LANE/outputs_frc_wrf/wrfout_d03_concat_LANE_UV.nc'
fl_model_3D_Z = files_output+'LANE/outputs_frc_wrf/wrfout_d03_concat_LANE_PH.nc'

""" fl_model_2D,fl_model_3D,fl_model_3D_UV,fl_model_3D_2 : separate files with 2D (lon/lat+surface) and 3D variables. """

time_limits = [[],[],[],[],[],[],[],[],[],[],[]] #[datetime.datetime(2018,8,17,20,0,0),datetime.datetime(2018,8,24,0,0,0)],[],[]]

""" retrieve time vector """

nc = nc4.Dataset(fl_model_2D,'r')
t_vect = np.array([datetime.datetime.strptime(''.join(ii),'%Y-%m-%d_%H:%M:%S') for ii in nc.variables['Times'][:].astype('U1')])

""" Open 2D file (used to retrieve center position) """

dict_vars = open_WRF_file(fl_model_2D,[])
lon,lat,windspd,winddir,psfc = dict_vars['LON'],dict_vars['LAT'],dict_vars['U'],dict_vars['U_dir'],dict_vars['PSFC']

""" Center : simple way =  min. pressure """

centers = np.array([np.where(psfc[k]==np.min(psfc[k])) for k in range(0,len(psfc))]).squeeze()
lons,lats,mws = np.array([lon[k,centers[k][0],centers[k][1]] for k in range(0,len(lon))]),\
                np.array([lat[k,centers[k][0],centers[k][1]] for k in range(0,len(lat))]),\
                windspd.max(axis=1).max(axis=1)

""" manage directions of the track in case of 180° ambiguity """

dirs = harmonize_orientation(np.array([comp_dir_storm(time_t,t_vect,lons,lats) for time_t in t_vect])*180./np.pi)
#%%

for tt in range(101,102): # select model time steps
    
    print(str(tt)+'/'+str(len(t_vect)))
    
    time_t = t_vect[tt]
    dir_storm = dirs[tt]
    
    """ retrieve vorticity, metadata, vertical velocity (W3), and altitude Z """
    dict_vars_tt = open_WRF_file(fl_model_2D,tt,addvars=['VORTICITY'],get_uv=True)
    lon_tt,lat_tt,windspd_tt,psfc_tt,u_tt,v_tt,vort_tt = dict_vars_tt['LON'],dict_vars_tt['LAT'],dict_vars_tt['U'],dict_vars_tt['PSFC'],dict_vars_tt['u'],dict_vars_tt['v'],dict_vars_tt['VORTICITY']
    lon_w,lat_w,[W3] = open_WRF_file_3D(fl_model_3D,tt,['W'])
    lon_w,lat_w,[PH,PHB] = open_WRF_file_3D(fl_model_3D_Z,tt,['PH','PHB'])
    Z = (PH+PHB)/9.81
    
    """ define cross section coordinates (along and cross track) """
    radius = np.linspace(-2,2,300) # set radial extent (degrees) and number of points
    lons_cross,lats_cross = lons[tt]+radius*np.cos((dir_storm+90.)*np.pi/180),lats[tt]+radius*np.sin((dir_storm+90.)*np.pi/180)
    inds_cross=np.ma.zeros((len(lons_cross),2),dtype=np.int)
    inds_cross.mask=inds_cross*0
    for j in range(0,len(lons_cross)):
        dists = haversine(lon_tt,lat_tt,lons_cross[j],lats_cross[j])
        if np.min(dists)<2:
            inds_cross[j]=[np.where(dists==np.min(dists))[0][0],np.where(dists==np.min(dists))[1][0]]  
        else:
            inds_cross.mask[j]=[1,1]
    inds_cross=np.transpose(inds_cross,(1,0))  
    
    """ retrieve 3D variables U,V at the coordinates of the cross sections """
    lon_w,lat_w,[U,V] = open_WRF_file_3D(fl_model_3D_UV,tt,['U','V'],inds_xy=inds_cross)
    
    """ compute radial velocity projection u_proj """
    
    u_proj = np.sqrt(U**2+V**2)*np.cos(np.arctan(V/U)-dir_storm*np.pi/180)
    u_proj = np.concatenate((u_proj,[u_proj[-1]]))*np.sign(radius)
    
    """ PLOT """
    
    fig,ax = plt.subplots(figsize=(8,14))
    plt.axis('off')
    gs = mpl.gridspec.GridSpec(nrows=5, ncols=1)
    ax1 = fig.add_subplot(gs[0:1])
    ax2 = fig.add_subplot(gs[1:3])
    ax3 = fig.add_subplot(gs[3:5])
    
    """ time series of Vmax """
    
    ax1.grid(True)
    ax1.plot(t_vect,mws,'r')
    ax1.plot(time_t,mws[tt],'*g',ms=14)
    ax1.set_ylabel('$V_{MAX}$')
    plt.setp(ax1.get_xticklabels(), rotation=20, ha="right",
             rotation_mode="anchor")
    
    """ horizontal view of the vorticity field """
    
    vmax=np.max(np.abs(vort_tt))
    vt = ax2.contourf(lon_tt,lat_tt,vort_tt,levels=np.linspace(vort_tt.min(),vort_tt.max(),40),\
                      vmin=-vmax,vmax=vmax,
                      norm=mpl.colors.SymLogNorm(linthresh=vmax/10.,linscale=1.,vmin=None,vmax=None),
                      cmap=cmocean.cm.curl,zorder=0)
    stp=2
    dr = ax2.quiver(lon_tt[::stp,::stp],lat_tt[::stp,::stp],u_tt[::stp,::stp],v_tt[::stp,::stp],alpha=0.5,zorder=10,scale=500.,width=0.001)
    cbar=fig.colorbar(vt,ax=ax2,ticks=[-0.01*np.floor(vmax*100.),0.,0.01*np.floor(vmax*100.)])
    cbar.set_label('Vorticity')
    ax2.plot(lons_cross,lats_cross,'-k')
    ax2.set_xlim((lons[tt]-0.5,lons[tt]+0.5))
    ax2.set_ylim((lats[tt]-0.5,lats[tt]+0.5))
    
    """ vertical cross section of radial velocity + quiver plot of velocities """
    
    x,z=np.meshgrid(radius,Z[:,int(np.shape(lon_tt)[0]/2),int(np.shape(lon_tt)[1]/2)])
    w=W3[:,inds_cross[0],inds_cross[1]]
    vmax=40.
    wf=ax3.contourf(x,z,np.abs(u_proj),levels=np.linspace(u_proj.min(),u_proj.max(),40),cmap=cmocean.cm.dense)#,vmin=-10.,vmax=10.,
                    #norm=mpl.colors.SymLogNorm(linthresh=vmax/10.,linscale=1.,vmin=None,vmax=None),
                    #cmap=cmocean.cm.delta)
    ax3.contour(x,z,w,levels=np.linspace(w.min(),w.max(),40),colors='k',alpha=0.5,linewidths=0.5)
    stp=2
    ax3.quiver(x[:,::stp],z[:,::stp],u_proj[:,::stp],w[:,::stp]*50.,zorder=10,color='w',scale=2400.,width=0.002)
    cbar=fig.colorbar(wf,ax=ax3,ticks=[-vmax,0.,vmax])
    cbar.set_label('W (m/s)')
    ax3.set_xlim((-0.5,0.5))
    ax3.set_ylim((0,4000))
    
    plt.tight_layout()
    plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/wrf_snapshots/crossviews/'+'%003d'%(tt)+'.png',dpi=200)
    #plt.close(fig)

