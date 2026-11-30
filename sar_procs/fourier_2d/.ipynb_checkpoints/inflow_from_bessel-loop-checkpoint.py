#!/usr/bin/env python
# coding: utf-8

# In[3]:


# -*- coding: utf-8 -*-
"""
Created on Thu May 26 14:58:17 2022

@author: Yuan Zhao & Léo Vinour
"""

import os
import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/sar_procs/fcts/')
import subprocess
import cv2
from matplotlib import pyplot as plt
import numpy as np
import scipy.interpolate as interp
from fcts_sar_proc import open_SAR_image_l3,shape_eye
from fcts_image_proc import extract_waveN_fields,interp_field_list,comp_dist_pnt_border,interp_borders
from fcts_sig_proc import haversine,smth_sig_expvar_pct
from fcts_file_proc import generate_output_file_netcdf,open_netcdf_to_dict
from fcts_plot import make_cmap
import shapely.geometry as shp
import scipy as scp
import scipy.signal
import scipy.fftpack
import datetime
import matplotlib as mpl
from mpl_toolkits.axes_grid1 import make_axes_locatable

# path of L3 files #

path_sar = '/home/datawork-cersat-public/project/shoc/dls_sar_images/cyclobs_l3/'
list_imgs = subprocess.check_output('ls '+path_sar+'*polar.nc',shell=True).decode().split('\n')[0:-1]
list_imgs_crt = subprocess.check_output('ls '+path_sar+'*geogr_gd.nc',shell=True).decode().split('\n')[0:-1]
path_figs = '/home/datawork-cersat-public/project/shoc/data/inflow_from_bessel/'
path_store_output_files = '/home/datawork-cersat-public/project/shoc/data/inflow_from_bessel/outputs/'

dates = [img.split('/')[-1].split('-')[-4] for img in list_imgs]
dates_crt = [img.split('/')[-1].split('-')[-4] for img in list_imgs_crt]

list_imgs = np.array(list_imgs)[np.where(np.array([dt in dates_crt for dt in dates])==True)[0]]
dates = dates_crt

redo_analysis = True

for k in range(0,len(list_imgs)):
    date = dates[k]
    img = list_imgs[k]
    img_crt = list_imgs_crt[k]
    path_figs_img = path_figs+img.split('/')[-1]+'/'
    if not os.path.isdir(path_figs_img):
        os.system('mkdir -p '+path_figs_img)
    if redo_analysis:
        if os.path.isfile(path_figs_img+'wind_streaks_comp.png'):
            os.system('rm '+path_figs_img+'wind_streaks_comp.png')
    if not os.path.isfile(path_figs_img+'wind_streaks_comp.png'):
        print('calculating inflow from WNs for file '+img+'...')
        path_bt_sar_match = '/home/datawork-cersat-public/project/shoc/data/bt_sar_match/'
        try:
            fl_bt = subprocess.check_output('ls '+path_bt_sar_match+'*'+date.upper()+'*/*.nc',shell=True).decode().split('\n')[0:-1][0]
            infos_bt = open_netcdf_to_dict(fl_bt)
            t_s = np.array([(datetime.datetime.strptime(tt,'%Y-%m-%d %H:%M:%S')-datetime.datetime(1,1,1)).total_seconds() for tt in infos_bt['TIME_VECT']])
            t_d = np.array([datetime.datetime.strptime(tt,'%Y-%m-%d %H:%M:%S') for tt in infos_bt['TIME_VECT']])
            spd_t_s = smth_sig_expvar_pct(infos_bt['INTENS_VECT'],t_vect=t_s,cutoff_period=12.)
            int_rate = (np.gradient(spd_t_s)/np.gradient(t_s)*3600*24)[np.abs(t_d-datetime.datetime.strptime(date,'%Y%m%dt%H%M%S')).argmin()]
        except :
            int_rate = np.nan
        sar_dict = open_SAR_image_l3(img)
        sar_dict_crt = open_SAR_image_l3(img_crt,crt=True)
        radius = np.arange(0,np.shape(sar_dict['WIND'])[0])
        azim = np.arange(0,np.shape(sar_dict['WIND'])[1])
        lon_pol = sar_dict['LON']
        lat_pol = sar_dict['LAT']
        windspd_pol = sar_dict['WIND']
        u_al = sar_dict['U']
        u_ac = sar_dict['V']
        u_r = sar_dict['U_R']
        u_t = sar_dict['U_T']
        windspd_pol.mask = np.isnan(windspd_pol)
        lon_eye = sar_dict['LON_EYE']
        lat_eye = sar_dict['LAT_EYE']
        rimw = windspd_pol.mean(axis=1).argmax()
        dir_trck = 0
        lon_crt,lat_crt = sar_dict_crt['LON'],sar_dict_crt['LAT']
        uu,vv = sar_dict_crt['U'],sar_dict_crt['V']
        outpath = '/home/datawork-cersat-public/project/shoc/data/bessel_decomp/'
        outname = img.split('/')[-1].split('.nc')[0]
        nb_comps_rq,redo,plot=181,False,True
        img.split('/')[-1].split('.nc')[0]
        dist_eye_border = comp_dist_pnt_border(lon_pol,lat_pol,windspd_pol,lon_eye,lat_eye)
        if ((sar_dict['QFLAG']>=0)&(sar_dict['QFLAG']<=1.)&(sar_dict['VMAX']>64.)&(sar_dict['RMW']!=0.)):
            rlim_fg = dist_eye_border/sar_dict['RMW']
            if rlim_fg>2.:
                uu_i = interp.griddata((lon_crt.data[~np.isnan(uu)],lat_crt.data[~np.isnan(uu)]),uu.data[~np.isnan(uu)],(lon_pol,lat_pol),'nearest')
                vv_i = interp.griddata((lon_crt.data[~np.isnan(vv)],lat_crt.data[~np.isnan(vv)]),vv.data[~np.isnan(vv)],(lon_pol,lat_pol),'nearest')
                radiusnorm,powers_rad,angles_rad,windspd_pol_cmpnts,diff_windmax_rl = extract_waveN_fields(radius,azim,lon_pol,lat_pol,windspd_pol,lon_eye,lat_eye,rimw,dir_trck,outpath,outname,nb_comps_rq=nb_comps_rq,redo=redo,plot=plot)
                WN_a = 5
                WN_b = 20
                cm_cyc = make_cmap(['k','darkslategrey','teal','darkturquoise', 'turquoise','paleturquoise','lightcyan','azure','ivory','gold','darkorange','orangered','firebrick','m','magenta'])
                wns = np.arange(WN_a,WN_b)
                RAD = haversine(lon_eye,lat_eye,lon_pol,lat_pol)
                rlim = int(np.max(RAD[windspd_pol_cmpnts[0].mask==False]))
                if (rlim/windspd_pol.mean(axis=1).argmax()>2.):
                    RAD = RAD[0:rlim]
                    AZ = np.tile(azim,(len(radius),1))
                    AZ = AZ[0:rlim]
                    LON,LAT = lon_pol[0:rlim],lat_pol[0:rlim]
                    windspd_pol = windspd_pol[0:rlim]
                    u_al_str = u_al[0:rlim]
                    u_ac_str = u_ac[0:rlim]
                    uu = uu_i[0:rlim]
                    vv = vv_i[0:rlim]
                    powers_rad = powers_rad[0:rlim]
                    var_wn = np.sum(powers_rad[:,wns],axis=1)
                    var_exp_wn = (np.sum(powers_rad[:,wns],axis=1)/np.sum(powers_rad,axis=1))*100.
                    windspd_pol_cmpnts = windspd_pol_cmpnts[:,0:rlim]
                    rimw = RAD[int(np.mean(np.argmax(windspd_pol_cmpnts[0],axis=0)))]
                    RAD_star = RAD/rimw
                    x_ct = RAD/rimw*np.cos(AZ*np.pi/180.)
                    y_ct = RAD/rimw*np.sin(AZ*np.pi/180.)
                    dist_deg = np.sqrt((LON-lon_eye)**2+(LAT-lat_eye)**2)
                    lon_ct = dist_deg*np.cos(AZ*np.pi/180.)
                    lat_ct = dist_deg*np.sin(AZ*np.pi/180.)
                    rads_shp = shape_eye(radius[0:rlim],azim,windspd_pol)
                    rads_shp = smth_sig_expvar_pct(rads_shp,expvar_frac=0.9,per_bool=True)
                    RAD_SHP = RAD-rads_shp
                    var_plt = np.ma.mean(windspd_pol_cmpnts[wns],axis=0)
                    lim_rad = int(x_ct[var_plt.mask==False].max())
                    fig,ax = plt.subplots()
                    ax.set_title('Wave Numbers '+'%1d'%(WN_a)+'-'+'%1d'%(WN_b)+' ('+date+')')
                    pcol = ax.pcolormesh(x_ct,y_ct,var_plt,                             vmin = var_plt.min(),                            vmax = var_plt.max(),cmap=cm_cyc,zorder=0)
                    ax.contour(x_ct,y_ct,var_plt,10,colors='k',linewidths=0.2,zorder=2)
                    ax.annotate('Mean percentage of \nexplained variance : '+'%.2f'                     %(np.ma.mean([powers_rad[jj,wns].sum()/np.ma.sum(powers_rad[jj])*100 for jj in range(0,len(powers_rad))])),xy=(0.96, 0.96),                     xycoords='axes fraction',ha='right',va='top',bbox=dict(fc='white',alpha=0.8))
                    circle = mpl.patches.Circle((0,0),1,ls='--',lw=1,color='k',fill=False)
                    ax.add_patch(circle)
                    for i in range(1,lim_rad):
                        circle = mpl.patches.Circle((0,0),i+1,ls='--',lw=0.5,color='k',fill=False)
                        ax.add_patch(circle)
                    ax.set_xlabel('Radius/RMW')
                    ax.set_ylabel('Radius/RMW')
                    plt.axis('equal')
                    divider = make_axes_locatable(ax)
                    cax = divider.append_axes("right", size = "2%", pad=0.1)
                    ticks_cbar = np.linspace(np.min(var_plt),np.max(var_plt),5)
                    cbar = mpl.colorbar.Colorbar(cax, pcol, ticks = ticks_cbar)
                    cbar.ax.set_ylabel('Amplitude (m/s)')
                    ax.set_xlim(left=-lim_rad,right=lim_rad)
                    ax.set_ylim(bottom=-lim_rad,top=lim_rad)
                    fig.savefig(path_figs_img+'WNs_polar.png',dpi=300)
                    plt.close(fig)
                    var_plt = windspd_pol
                    fig,ax = plt.subplots()
                    ax.set_title('Wind Field'+' ('+date+')')
                    pcol = ax.pcolormesh(x_ct,y_ct,var_plt,vmin = var_plt.min(),vmax = var_plt.max(),cmap=cm_cyc,zorder=0)
                    ax.contour(x_ct,y_ct,var_plt,10,colors='k',linewidths=0.2,zorder=2)
                    circle = mpl.patches.Circle((0,0),1,ls='--',lw=1,color='k',fill=False)
                    ax.add_patch(circle)
                    for i in range(1,lim_rad):
                        circle = mpl.patches.Circle((0,0),i+1,ls='--',lw=0.5,color='k',fill=False)
                        ax.add_patch(circle)
                    ax.set_xlabel('Radius/RMW')
                    ax.set_ylabel('Radius/RMW')
                    plt.axis('equal')
                    divider = make_axes_locatable(ax)
                    cax = divider.append_axes("right", size = "2%", pad=0.1)
                    ticks_cbar = np.linspace(np.min(var_plt),np.max(var_plt),5)
                    cbar = mpl.colorbar.Colorbar(cax, pcol, ticks = ticks_cbar)
                    cbar.ax.set_ylabel('Wind Speed (m/s)')
                    ax.set_xlim(left=-lim_rad,right=lim_rad)
                    ax.set_ylim(bottom=-lim_rad,top=lim_rad)
                    fig.savefig(path_figs_img+'wind_polar.png',dpi=300)
                    plt.close(fig)
                    var_plt = np.ma.mean(windspd_pol_cmpnts[wns],axis=0)
                    fig,ax = plt.subplots()
                    ax.set_title('Wave Numbers '+'%1d'%(WN_a)+'-'+'%1d'%(WN_b)+' ('+date+')')
                    pcol = ax.pcolormesh(AZ,RAD,var_plt,                             vmin = var_plt.min(),                            vmax = var_plt.max(),cmap=cm_cyc,zorder=0)
                    ax.contour(AZ,RAD,var_plt,levels=[0.],colors='k',linewidths=0.2,zorder=3)
                    ax.annotate('Percentage of \nexplained variance : '+'%.2f'                     %(np.ma.mean([powers_rad[jj,wns].sum()/np.ma.sum(powers_rad[jj])*100 for jj in range(0,len(powers_rad))])),xy=(0.96, 0.96),                     xycoords='axes fraction',ha='right',va='top',bbox=dict(fc='white',alpha=0.8))
                    ax.set_xlabel('Azimuth')
                    ax.set_ylabel('Radius')
                    plt.axis('equal')
                    xlims = ax.get_xlim()
                    divider = make_axes_locatable(ax)
                    cax = divider.append_axes("right", size = "2%", pad=0.1)
                    ticks_cbar = np.linspace(np.min(var_plt),np.max(var_plt),5)
                    cbar = mpl.colorbar.Colorbar(cax, pcol, ticks = ticks_cbar)
                    cbar.ax.set_ylabel('Amplitude (m/s)')
                    ax.hlines(y=windspd_pol_cmpnts[0,:,0].argmax(),xmin=xlims[0],xmax = xlims[1],ls='-.',colors='darkred',label='RMW')
                    ax.legend(loc='upper left')
                    ax.set_xlim(xlims)
                    ax.set_ylim((0,np.max(RAD[windspd_pol_cmpnts[0].mask==False])))
                    fig.savefig(path_figs_img+'WNs_rad_az.png',dpi=300)
                    plt.close(fig)
                    var_plt = windspd_pol
                    fig,ax = plt.subplots()
                    ax.set_title('Wind Field'+' ('+date+')')
                    pcol = ax.pcolormesh(AZ,RAD,var_plt,                             vmin = var_plt.min(),                            vmax = var_plt.max(),cmap=cm_cyc,zorder=0)
                    ax.contour(AZ,RAD,var_plt,10,colors='k',linewidths=0.2,zorder=2)
                    ax.contour(AZ,RAD,var_plt,levels=[0.],colors='k',linewidths=0.2,zorder=3)
                    ax.set_xlabel('Azimuth')
                    ax.set_ylabel('Radius')
                    plt.axis('equal')
                    xlims = ax.get_xlim()
                    divider = make_axes_locatable(ax)
                    cax = divider.append_axes("right", size = "2%", pad=0.1)
                    ticks_cbar = np.linspace(np.min(var_plt),np.max(var_plt),5)
                    cbar = mpl.colorbar.Colorbar(cax, pcol, ticks = ticks_cbar)
                    cbar.ax.set_ylabel('Amplitude (m/s)')
                    ax.hlines(y=windspd_pol_cmpnts[0,:,0].argmax(),xmin=xlims[0],xmax = xlims[1],ls='-.',colors='darkred',label='RMW')
                    ax.legend(loc='upper left')
                    ax.set_xlim(xlims)
                    ax.set_ylim((0,np.max(RAD[windspd_pol_cmpnts[0].mask==False])))
                    fig.savefig(path_figs_img+'wind_rad_az.png',dpi=300)
                    plt.close(fig)
                    var_plt = np.ma.mean(windspd_pol_cmpnts[wns],axis=0)
                    var_binary = var_plt.copy()
                    var_binary[var_binary>0] = 1
                    var_binary[var_binary<=0] = 0
                    var_binary[RAD<2*rads_shp]=0
                    var_binary[RAD<=rads_shp] = 1
                    var_binary[RAD<rads_shp-1] = 0
                    img_binary = np.array([var_binary,var_binary,var_binary])*255
                    img_binary = np.transpose(img_binary,(1,2,0))
                    img_binary = cv2.cvtColor(img_binary.astype(np.uint8),cv2.COLOR_BGR2GRAY)
                    th,im_gray = cv2.threshold(img_binary,100,256,cv2.THRESH_OTSU)
                    cnts,hierarchy = cv2.findContours(im_gray,mode=cv2.RETR_LIST,method=cv2.CHAIN_APPROX_NONE)
                    cnts = [cnt.squeeze() for cnt in cnts]
                    cnts = [cnt for cnt in cnts if len(cnt)>30]
                    polygons = map(shp.Polygon, cnts)
                    multipolygon = shp.MultiPolygon(polygons)
                    rs_clmp,azs_clmp = [],[]
                    len_cnt_min = 10
                    for popol in multipolygon:
                        [az_pol,r_pol] = np.array(popol.exterior.xy)
                        r_pol_var = np.gradient(r_pol)
                        r_pol_pos = np.copy(r_pol)
                        az_pol_pos = np.copy(az_pol)
                        r_pol_neg = np.copy(r_pol)
                        az_pol_neg = np.copy(az_pol)
                        dist_rshp = np.array([np.nanmin((np.abs(r_pol_pos[k]-rads_shp)+np.abs(az_pol_pos[k]-np.indices(rads_shp.shape)))) for k in range(0,len(r_pol_pos))])
                        r_pol_pos[(r_pol_var<0)|(dist_rshp==0.)] = np.nan
                        az_pol_pos[(r_pol_var<0)|(dist_rshp==0.)] = np.nan
                        r_pol_neg[(r_pol_var>0)|(dist_rshp==0.)] = np.nan
                        az_pol_neg[(r_pol_var>0)|(dist_rshp==0.)] = np.nan
                        clmps_pos = np.ma.clump_unmasked(np.ma.masked_invalid(r_pol_pos))
                        clmps_neg = np.ma.clump_unmasked(np.ma.masked_invalid(r_pol_neg))
                        rs_clmp.extend([r_pol[clmp] for clmp in clmps_pos if len(r_pol[clmp])>len_cnt_min])
                        azs_clmp.extend([az_pol[clmp] for clmp in clmps_pos if len(r_pol[clmp])>len_cnt_min])
                        rs_clmp.extend([r_pol[clmp] for clmp in clmps_neg if len(r_pol[clmp])>len_cnt_min])
                        azs_clmp.extend([az_pol[clmp] for clmp in clmps_neg if len(r_pol[clmp])>len_cnt_min])
                    frac_smth = 0.5
                    fig,ax = plt.subplots()
                    ax.set_title('Mask from WNs '+'%1d'%(WN_a)+'-'+'%1d'%(WN_b)+' ('+date+')')
                    ax.pcolormesh(AZ,RAD,var_binary,cmap='Greys')
                    for cl in range(0,len(rs_clmp)):
                        ax.plot(smth_sig_expvar_pct(azs_clmp[cl],per_bool=False),smth_sig_expvar_pct(rs_clmp[cl],per_bool=False,expvar_frac=frac_smth),lw=2.)
                    ax.set_xlabel('Azimuth')
                    ax.set_ylabel('Radius')
                    xlims = [AZ.min(),AZ.max()]
                    ax.hlines(y=windspd_pol_cmpnts[0,:,0].argmax(),xmin=xlims[0],xmax = xlims[1],ls='-.',colors='red',label='RMW')
                    ax.legend(loc='upper left')
                    ax.set_xlim(xlims)
                    ax.set_ylim([RAD.min(),RAD.max()])
                    fig.savefig(path_figs_img+'mask_contours.png',dpi=300)
                    plt.close(fig)
                    dirs_sparse = np.empty(np.shape(windspd_pol))*np.nan
                    dirs_theta_sign = np.empty(np.shape(windspd_pol))*np.nan
                    clmps_sparse = np.empty(np.shape(windspd_pol))*np.nan
                    rs_clmp_flt,azs_clmp_flt = [],[]
                    for cl in range(0,len(rs_clmp)):
                        rs,azs = rs_clmp[cl].astype(np.int),azs_clmp[cl].astype(np.int)
                        dist_rshp = np.array([np.nanmin((np.abs(rs[k]-rads_shp)+np.abs(azs[k]-np.indices(rads_shp.shape)))) for k in range(0,len(rs))])
                        rs_d,azs_d = rs[(dist_rshp<=1)|(np.gradient(rs)!=0)],azs[(dist_rshp<=1)|(np.gradient(rs)!=0)]
                        if len(rs_d)>10:
                            dirs = np.arctan(np.gradient(smth_sig_expvar_pct(rs_d,per_bool=False,expvar_frac=frac_smth))\
                                             /np.gradient(smth_sig_expvar_pct(azs_d,per_bool=False,expvar_frac=frac_smth)))
                            signs = -np.sign(np.gradient(smth_sig_expvar_pct(azs_d,per_bool=False,expvar_frac=frac_smth)))*\
                            np.sign(np.gradient(smth_sig_expvar_pct(rs_d,per_bool=False,expvar_frac=frac_smth)))
                            rs_clmp_flt.append(rs_d)
                            azs_clmp_flt.append(azs_d)
                            for k in range(0,len(rs_d)):
                                dirs_sparse[rs_d[k],azs_d[k]] = dirs[k]
                                dirs_theta_sign[rs_d[k],azs_d[k]] = signs[k]
                                clmps_sparse[rs_d[k],azs_d[k]] = cl
                    R1 = np.abs(haversine(LON,LAT,np.roll(LON,1,axis=1),np.roll(LAT,1,axis=1))[:,0]-1.).argmin()
                    dirs_corr_sp = np.arctan(float(R1)/RAD*np.tan(dirs_sparse))
                    clmps_sparse[((np.abs(dirs_corr_sp)*180./np.pi>50.)|(-np.sign(np.mean(LAT))*dirs_corr_sp<0.))&(RAD>np.abs(RAD_SHP).argmin(axis=0))] = np.nan
                    dirs_corr_sp[((np.abs(dirs_corr_sp)*180./np.pi>50.)|(-np.sign(np.mean(LAT))*dirs_corr_sp<0.))&(RAD>np.abs(RAD_SHP).argmin(axis=0))] = np.nan
                    dirs_sparse = np.copy(dirs_corr_sp)
                    dirs_sparse*=-np.sign(np.mean(LAT))

                    dirs = interp.griddata((AZ[~np.isnan(dirs_sparse)],RAD[~np.isnan(dirs_sparse)]),dirs_sparse[~np.isnan(dirs_sparse)],(AZ,RAD),method='linear')
                    
                    dirs = interp_borders(AZ,RAD,dirs,axis=1)
                    
                    dirs_for_uv = dirs_sparse.copy()
                    dirs_for_uv[dirs_for_uv<0]+=np.pi
                    
                    u_theta_sp,u_r_sp = dirs_theta_sign*np.cos(np.abs(dirs_for_uv)),-np.sign(LAT.mean())*dirs_theta_sign*np.sin(np.abs(dirs_for_uv))
                    
                    u_theta = interp.griddata((AZ[~np.isnan(u_theta_sp)],RAD[~np.isnan(u_theta_sp)]),u_theta_sp[~np.isnan(u_theta_sp)],(AZ,RAD),method='linear')
                    u_r = interp.griddata((AZ[~np.isnan(u_r_sp)],RAD[~np.isnan(u_r_sp)]),u_r_sp[~np.isnan(u_r_sp)],(AZ,RAD),method='linear')
                    
                    u_theta = interp_borders(AZ,RAD,u_theta,axis=1)
                    u_r = interp_borders(AZ,RAD,u_r,axis=1)
                    
                    u_theta[(AZ<2)|(AZ>358)|(np.abs(dirs*180./np.pi)>50.)] = np.nan
                    u_r[(AZ<2)|(AZ>358)|(np.abs(dirs*180./np.pi)>50.)] = np.nan
                    dirs[(AZ<2)|(AZ>358)|(np.abs(dirs*180./np.pi)>50.)] = np.nan
                    signs = dirs*0+np.sign(LAT.mean())
                    
                    dirs = np.ma.array(dirs,mask=np.isnan(dirs))          
                    
                    fig,ax = plt.subplots(figsize=(10,6))
                    ax.set_title('Interpolated WNs directions'+' ('+date+')')
                    ax.contourf(AZ,RAD,var_plt,100,cmap=cm_cyc)
                    for cl in range(0,len(rs_clmp)):
                        ax.plot(smth_sig_expvar_pct(azs_clmp[cl],per_bool=False),smth_sig_expvar_pct(rs_clmp[cl],per_bool=False),lw=2.)
                    stp=5
                    ax.quiver(AZ[::stp,::stp],RAD[::stp,::stp],u_theta[::stp,::stp],u_r[::stp,::stp],headwidth=1.,zorder=10)
                    ax.set_xlabel('Azimuth')
                    ax.set_ylabel('Radius')
                    xlims = [AZ.min(),AZ.max()]
                    ax.hlines(y=windspd_pol_cmpnts[0,:,0].argmax(),xmin=xlims[0],xmax = xlims[1],ls='-.',colors='red',label='RMW')
                    ax.legend(loc='upper left')
                    ax.set_xlim(xlims)
                    ax.set_ylim([RAD.min(),RAD.max()])
                    fig.savefig(path_figs_img+'wns_streaks_rad_az.png',dpi=300)
                    plt.close(fig)
                    
                    alpha = 360.-lon_pol.argmax(axis=1).max()
                    U,V = -signs*np.sin((AZ+alpha)*np.pi/180.+signs*dirs),signs*np.cos((AZ+alpha)*np.pi/180.+signs*dirs)
                    
                    x = np.linspace(LON.min(),LON.max(),int(haversine(LON.min(),LAT.ravel()[LON.argmin()],LON.max(),LAT.ravel()[LON.argmax()])))
                    y = np.linspace(LAT.min(),LAT.max(),int(haversine(LON.ravel()[LAT.argmin()],LAT.min(),LON.ravel()[LAT.argmax()],LAT.max())))
                    X,Y = np.meshgrid(x,y)
                    
                    dirs_str = np.arctan((uu*np.cos((AZ+alpha)*np.pi/180.)+vv*np.sin((AZ+alpha)*np.pi/180.))/
                                         (vv*np.cos((AZ+alpha)*np.pi/180.)-uu*np.sin((AZ+alpha)*np.pi/180.)))*180./np.pi
                    
                    # correct streaks directions #
                    
                    sign = np.sign(LAT.mean())
                    ur_str = -uu*np.cos((AZ+alpha)*np.pi/180.)-vv*np.sin((AZ+alpha)*np.pi/180.)
                    ut_str = vv*np.cos((AZ+alpha)*np.pi/180.)-uu*np.sin((AZ+alpha)*np.pi/180.)
                    ut_str = np.abs(ut_str)*sign
                    dirs_str = np.arctan(ur_str/ut_str)*180./np.pi
                    dirs_str = np.ma.array(dirs_str,mask=((dirs_str>70.)|(dirs_str<-70.)))
                    Ustr,Vstr = -sign*np.sin((AZ+alpha+sign*dirs_str)*np.pi/180.),sign*np.cos((AZ+alpha+sign*dirs_str)*np.pi/180.)
                    
                    # interpolate on cartesian grid #
                    
                    [windspd_crt,var_plt_crt,U_crt,V_crt,U_str_crt,V_str_crt,dirs_crt,dirs_str_crt] = interp_field_list(LON,LAT,[windspd_pol,var_plt,U,V,Ustr,Vstr,dirs,dirs_str],X,Y)

                    U_trs,V_trs = infos_bt['TRSPD']*np.cos(infos_bt['STORM_DIR']),infos_bt['TRSPD']*np.sin(infos_bt['STORM_DIR'])
                    U_sr,V_sr = windspd_pol*U-U_trs,windspd_pol*V-V_trs
                    U_crt_sr,V_crt_sr = windspd_crt*U_crt-U_trs,windspd_crt*V_crt-V_trs
                    theta = (AZ+alpha)*np.pi/180.
                    U_r_sr,U_t_sr = U_sr*np.cos(theta)+V_sr*np.sin(theta),-U_sr*np.sin(theta)+V_sr*np.cos(theta)
                    dirs_sr = -np.arctan(U_r_sr/U_t_sr)

                    ### compute radius of separation between inner and outer inflow ###
                    
                    rads = RAD_star.mean(axis=1)
                    meandirs = np.nanmean(dirs,axis=1)
                    meandirs = np.ma.array(meandirs,mask=np.isnan(meandirs))
                    infgrad = np.gradient(smth_sig_expvar_pct(meandirs,expvar_frac=0.8))
                    meandirs.mask[len(infgrad)-10::] = True
                    meandirs.mask[rads<1.] = True
                    if len(np.where(meandirs.mask==False)[0])>10:
                        infgrad = np.gradient(smth_sig_expvar_pct(meandirs,expvar_frac=0.8))
                        infgrad = np.ma.array(infgrad,mask=meandirs.mask)
                        mean,std = np.mean(infgrad[rads>rads[infgrad.argmax()]]),np.std(infgrad[rads>rads[infgrad.argmax()]])
                        inds_mean = np.where(np.abs(infgrad-mean)<std/4)[0]
                        rc = inds_mean[(inds_mean>infgrad.argmax())][0]
                        rc_s = RAD_star.mean(axis=1)[rc]
                    else:
                        rc=0
                        rc_s = np.nan  
                    
                    vort = np.abs(np.gradient(V_crt*windspd_crt,axis=1)-np.gradient(U_crt*windspd_crt,axis=0))
                    vortpol = interp.griddata((X[~vort.mask].ravel(),Y[~vort.mask].ravel()),vort[~vort.mask].ravel(),(LON,LAT))
                    vort_str = np.abs(np.gradient(V_str_crt*windspd_crt,axis=1)-np.gradient(U_str_crt*windspd_crt,axis=0))
                    vortpol_str = interp.griddata((X[~vort_str.mask].ravel(),Y[~vort_str.mask].ravel()),vort_str[~vort_str.mask].ravel(),(LON,LAT))
                    
                    rmax=RAD[windspd_pol.mean(axis=1).argmax()][0]
                    
                    xlims=[0.5,8]
                    rstar = RAD[:,0]/rmax
                    inds = np.where((rstar>xlims[0])&(rstar<xlims[1]))
                    fig,ax = plt.subplots(figsize=(8,5))
                    ax.plot(rstar[inds],np.nanmedian(dirs,axis=1)[inds]*180./np.pi,'darkviolet',label='$\\alpha_{INFLOW}$')
                    ax.plot(rstar[inds],np.nanmedian(dirs_sparse,axis=1)[inds]*180./np.pi,'--.k',label='$\\alpha_{INFLOW}$ (sparse)')
                    ylims=ax.get_ylim()
                    ax.vlines(rstar[rc],ymin=ylims[0],ymax=ylims[1],color='g',label='$R_{crit}$')
                    ax.legend(loc='lower left')
                    ax.grid(True)
                    ax1 = ax.twinx()
                    ax1.plot(rstar[inds],vortpol.mean(axis=1)[inds],c='gold',label='$\\bar{\\zeta}$ (from rainbands)')
                    ax1.plot(rstar[inds],vortpol_str.mean(axis=1)[inds],c='r',label='$\\bar{\\zeta}$ (from streaks)')
                    ax1.legend(loc='lower right')
                    ax.set_xlim(xlims)
                    ax.set_ylim(ylims)
                    ax.set_xlabel('R*')
                    ax.set_ylabel('Inflow angle (°)')
                    ax1.set_ylabel('Vorticity')
                    fig.savefig(path_figs_img+'inflow_vort_radial.png',dpi=300)
                    
                    ##### compute radially fitted spiral based on radial distrib. of inflow angle #####

                    dirs_av = np.column_stack([np.nanmean(dirs,axis=1) for k in range(0,len(azim))])
                    U_av,V_av = -signs*np.sin((AZ+alpha)*np.pi/180.+signs*dirs_av),signs*np.cos((AZ+alpha)*np.pi/180.+signs*dirs_av)
                    [U_avc,V_avc,dirs_avc] = interp_field_list(LON,LAT,[U_av,V_av,dirs_av],X,Y)
                    
                    rmax_deg = np.sqrt((LON[0,0]-LON[np.abs(rstar-1.).argmin(),0])**2+(LAT[0,0]-LAT[np.abs(rstar-1.).argmin(),0])**2)
                    
                    fig,ax = plt.subplots(figsize=(8,8))
                    ax.set_title('Interpolated WNs directions'+' ('+date+')')
                    Xct,Yct = X-lon_eye,Y-lat_eye
                    Xstar,Ystar = Xct/rmax_deg,Yct/rmax_deg
                    ax.contourf(Xstar,Ystar,windspd_crt,100,cmap='Greys_r')
                    stp=10
                    dirs_crt_norm = dirs_crt.copy()
                    dirs_crt_norm = dirs_crt_norm/50.
                    dirs_crt_norm[dirs_crt_norm<0.] = 0.
                    
                    st_sp = ax.streamplot(Xstar,Ystar,U_crt,V_crt,color=[0,1,0,0.4],zorder=10)
                    st_str = ax.streamplot(Xstar,Ystar,U_str_crt,V_str_crt,color=[1,0,0,0.4],zorder=10)
                    
                    start_points = np.array([[Xstar[np.abs(Ystar)[0].argmin()].min()+0.5,0],
                                                    [Xstar[np.abs(Ystar)[0].argmin()].max()-0.5,0],
                                                    [0,Ystar[:,np.abs(Xstar)[0].argmin()].min()+0.5],
                                                    [0,Ystar[:,np.abs(Xstar)[0].argmin()].max()-0.5]])
                    r_max = int(Xstar[windspd_crt.mask==False].max())
                    dirs_avc_norm = dirs_avc.copy()*180./np.pi
                    dirs_avc_norm[dirs_avc_norm<20] = 20
                    dirs_avc_norm[dirs_avc_norm>40] = 40
                    spm = ax.streamplot(Xstar,Ystar,U_avc,V_avc,color=dirs_avc_norm,start_points=start_points,
                                  cmap='jet',linewidth=4.,zorder=11)
                    ax.set_xlabel('R*')
                    ax.set_ylabel('R*')
                    ax.grid(True)
                    plt.axis('equal')
                    ax.legend([st_sp.lines,st_str.lines,spm.lines],['SB streamlines','Streaks streamlines','Vortex-averaged SB streamlines'],loc='upper left')
                    xlims = ax.get_xlim()
                    lim_rad = 6.
                    for rad in range(1,int(lim_rad)):
                        circle=plt.Circle((0,0),rad,edgecolor='k',fill=False,linestyle='--',linewidth=1.)
                        ax.add_patch(circle)
                    ax.set_xlim(left=-lim_rad,right=lim_rad)
                    ax.set_ylim((-lim_rad,lim_rad))
                    fig.savefig(path_figs_img+'spiral_fit.png',dpi=300)
                    plt.close(fig)
                    
                    dates_plt = np.array([datetime.datetime.strptime(dd,'%Y-%m-%d %H:%M:%S') for dd in infos_bt['TIME_VECT']])
                    date_plt = datetime.datetime.strptime(date,'%Y%m%dt%H%M%S')
                    fig,ax = plt.subplots(figsize=(6,2))
                    ax.plot(dates_plt,infos_bt['INTENS_VECT'],c='k',label='ATCF intensity')
                    ax.plot(date_plt,sar_dict['VMAX']/1.944,'sr',label='SAR')
                    ylims=ax.get_ylim()
                    ax.vlines(x=date_plt,ymin=ylims[0],ymax=ylims[1],linestyle='--',color='k')
                    ax.set_ylim(ylims)
                    ax.legend(loc='upper left')
                    ax.set_ylabel('$V_{MAX}$')
                    plt.setp(ax.get_xticklabels(),rotation=20)
                    ax.grid(True)
                    plt.tight_layout()
                    fig.savefig(path_figs_img+'bt_vmax.png',dpi=300)


                    ### make pdf of rainband/radius ###
                    
                    pks_vbin = var_binary.copy()*0
                    for az in azim:
                        pks_vbin[:,az] = np.gradient(var_binary[:,az])
                    pks_vbin[pks_vbin<0]=0
                    pdf_edges = pks_vbin*0.
                    for az in range(0,len(azim)):
                        drs = 0.5
                        dr = int(drs/np.mean(np.gradient(RAD_star,axis=0)))
                        pdf_edges[:,az] = [np.sum(pks_vbin[max(r-dr,0):min(r+dr,len(pdf_edges)),az]) for r in range(0,len(pdf_edges))]
                    
                    ID = img.split('/')[-1].split('_cyclone')[0]
                    
                    dict_data = {
                        'ID':ID,
                        'VMAX':sar_dict['VMAX'],'RMAX':sar_dict['RMW'],
                        'V_T':sar_dict['V_T'],'DIR_T':sar_dict['DIR_T'],'INT_RATE':int_rate,
                        'LON_CRT':X,'LAT_CRT':Y,'U_CRT':U_crt,'V_CRT':V_crt,'U_CRT_SR':U_crt_sr,'V_CRT_SR':V_crt_sr,
                        'U_CRT_from_streaks':U_str_crt,'V_CRT_from_streaks':V_str_crt,
                        'INFLOW_ANGLE_CRT':dirs_crt*180./np.pi,
                        'INFLOW_ANGLE_CRT_from_streaks':dirs_str_crt,
                        'RADIUS':RAD,'AZIMUTH':AZ,
                        'U_RADIAL':u_r,'U_TANGENTIAL':u_theta,
                        'U_RADIAL_from_streaks':ur_str,'U_TANGENTIAL_from_streaks':ut_str,
                        'LON_POL':LON,'LAT_POL':LAT,'U_POL':U,'V_POL':V,'U_POL_SR':U_sr,'V_POL_SR':V_sr,
                        'U_POL_from_streaks':Ustr,'V_POL_from_streaks':Vstr,
                        'WNS_SELECTION':var_plt,
                        'INFLOW_ANGLE_POL':dirs*180./np.pi,
                        'INFLOW_ANGLE_POL_from_streaks':dirs_str,
                        'INFLOW_ANGLE_POL_SR':dirs_sr*180./np.pi,
                        'WN_0':windspd_pol_cmpnts[0],'WINDSPD':windspd_pol,
                        'WNS_EDGES':clmps_sparse,'INFLOW_ANGLE_SPARSE':dirs_sparse*180./np.pi,
                        'VAR_WN':var_wn,'VAR_EXP_WNS':var_exp_wn,
                        'PDF_RBS':pdf_edges,'RSEP':rc_s}
                    
                    generate_output_file_netcdf(dict_data,path_store_output_files,img.split('/')[-1].split('.nc')[0],'directions_from_wns')
                    
                    fig,ax = plt.subplots(figsize=(10,10))
                    ax.set_title('Interpolated WNs directions'+' ('+date+')')
                    ax.contourf(X,Y,var_plt_crt,100,cmap=cm_cyc)
                    for cl in range(0,len(rs_clmp)):
                        ax.plot(smth_sig_expvar_pct(LON[rs_clmp[cl].astype(int),azs_clmp[cl].astype(int)],per_bool=False),\
                                smth_sig_expvar_pct(LAT[rs_clmp[cl].astype(int),azs_clmp[cl].astype(int)],per_bool=False),lw=1.)
                    stp=10
                    ax.quiver(X[::stp,::stp],Y[::stp,::stp],U_crt[::stp,::stp],V_crt[::stp,::stp],headwidth=1.,alpha=0.7,zorder=10)
                    ax.set_xlabel('Azimuth')
                    ax.set_ylabel('Radius')
                    ax.grid(True)
                    plt.axis('equal')
                    xlims = ax.get_xlim()
                    ax.set_xlim(xlims)
                    fig.savefig(path_figs_img+'wns_streaks_cart.png',dpi=300)
                    plt.close(fig)
                    fig,ax = plt.subplots(figsize=(10,10))
                    ax.set_title('Interpolated WNs directions'+' ('+date+')')
                    ax.contourf(X,Y,windspd_crt,100,cmap=cm_cyc)
                    for cl in range(0,len(rs_clmp)):
                        ax.plot(smth_sig_expvar_pct(LON[rs_clmp[cl].astype(int),azs_clmp[cl].astype(int)],per_bool=False),                    smth_sig_expvar_pct(LAT[rs_clmp[cl].astype(int),azs_clmp[cl].astype(int)],per_bool=False),lw=1.)
                    stp=10
                    ax.quiver(X[::stp,::stp],Y[::stp,::stp],U_crt[::stp,::stp],V_crt[::stp,::stp],headwidth=1.,alpha=0.7,zorder=10)
                    ax.set_xlabel('Azimuth')
                    ax.set_ylabel('Radius')
                    ax.grid(True)
                    plt.axis('equal')
                    xlims = ax.get_xlim()
                    ax.set_xlim(xlims)
                    fig.savefig(path_figs_img+'wind_streaks_cart.png',dpi=300)
                    plt.close(fig)
                    fig,ax = plt.subplots(figsize=(10,10))
                    ax.set_title('Interpolated WNs directions'+' ('+date+')')
                    ax.contourf(X,Y,windspd_crt,100,cmap=cm_cyc,alpha=0.8)
                    nb_clmps = list(set(clmps_sparse[~np.isnan(clmps_sparse)]))
                    [plt.plot(LON[clmps_sparse==k],LAT[clmps_sparse==k],'.',alpha=0.5) for k in nb_clmps]
                    stp=10
                    ax.quiver(X[::stp,::stp],Y[::stp,::stp],U_str_crt[::stp,::stp],V_str_crt[::stp,::stp],headwidth=1.,zorder=10,label='streaks')
                    ax.quiver(X[::stp,::stp],Y[::stp,::stp],U_crt[::stp,::stp],V_crt[::stp,::stp],color='r',headwidth=1.,zorder=10,label='WNs')
                    ax.set_xlabel('Azimuth')
                    ax.set_ylabel('Radius')
                    ax.grid(True)
                    ax.legend(loc='upper right')
                    plt.axis('equal')
                    xlims = ax.get_xlim()
                    ax.set_xlim(xlims)
                    fig.savefig(path_figs_img+'wind_streaks_comp.png',dpi=300)
                    plt.close(fig)
                    print ('OK, check fig : '+path_figs_img+'wind_streaks_comp.png')
                else:
                    print ('radius limit too small')
            else:
                print('radius limit too small')
        else:
            print('metadata not met')