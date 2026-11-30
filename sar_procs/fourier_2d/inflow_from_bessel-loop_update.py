#!/usr/bin/env python
# coding: utf-8

# In[ ]:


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
from fcts_sar_proc import open_SAR_image_l3
from fcts_image_proc import extract_waveN_fields,interp_field_list,comp_dist_pnt_border
from fcts_sig_proc import haversine,smth_sig_expvar_pct
from fcts_file_proc import generate_output_file_netcdf,open_netcdf_to_dict
import datetime
import shapely.geometry as shp
import matplotlib as mpl
from fcts_plot import make_cmap
from mpl_toolkits.axes_grid1 import make_axes_locatable


# path of L3 files #

path_sar = '/home/datawork-cersat-public/project/shoc/dls_sar_images/cyclobs_l3/'
list_imgs = subprocess.check_output('ls '+path_sar+'*_polar.nc',shell=True).decode().split('\n')[0:-1]
list_imgs_crt = subprocess.check_output('ls '+path_sar+'*geogr_gd.nc',shell=True).decode().split('\n')[0:-1]
path_figs = '/home/datawork-cersat-public/project/shoc/data/inflow_from_bessel/'
path_store_output_files = '/home/datawork-cersat-public/project/shoc/data/inflow_from_bessel/outputs/'

dates = [img.split('/')[-1].split('-')[-4] for img in list_imgs]
dates_crt = [img.split('/')[-1].split('-')[-4] for img in list_imgs_crt]

for k in range(0,len(dates)):

    date = dates[k]

    img = list_imgs[k]
    img_crt = list_imgs_crt[k]

    path_figs_img = path_figs+img.split('/')[-1]+'/'
    if not os.path.isdir(path_figs_img):
        os.system('mkdir -p '+path_figs_img)
    if not os.path.isfile(path_figs_img+'wind_streaks_comp.png'):
        
        print('calculating inflow from WNs for file '+img+'...')
        print('check fig : '+path_figs_img+'wind_streaks_comp.png')
    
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
                
                if (rlim/sar_dict['RMW']>2.):
                    RAD = RAD[0:rlim]
                    AZ = np.tile(azim,(len(radius),1))#-np.where(lon_pol==np.max(lon_pol))[1][0]
                    AZ = AZ[0:rlim]
                    LON,LAT = lon_pol[0:rlim],lat_pol[0:rlim]
                    windspd_pol = windspd_pol[0:rlim]
                    u_al_str = u_al[0:rlim]
                    u_ac_str = u_ac[0:rlim]
                    uu = uu_i[0:rlim]
                    vv = vv_i[0:rlim]
                    windspd_pol_cmpnts = windspd_pol_cmpnts[:,0:rlim]
                    rimw = RAD[int(np.mean(np.argmax(windspd_pol_cmpnts[0],axis=0)))]
                    RAD_star = RAD/rimw
                    x_ct = RAD/rimw*np.cos(AZ*np.pi/180.)
                    y_ct = RAD/rimw*np.sin(AZ*np.pi/180.)
                    dist_deg = np.sqrt((LON-lon_eye)**2+(LAT-lat_eye)**2)
                    lon_ct = dist_deg*np.cos(AZ*np.pi/180.)
                    lat_ct = dist_deg*np.sin(AZ*np.pi/180.)
                    
                    r_shape = [haversine(LON[:,az],LAT[:,az],sar_dict['EYE_SHAPE'][0][az],sar_dict['EYE_SHAPE'][1][az]) for az in range(0,360)]
                    
                    pos_shp = np.array([np.array(np.where(haversine(LON,LAT,sar_dict['EYE_SHAPE'][0][az],\
                                        sar_dict['EYE_SHAPE'][1][az])==haversine(LON,LAT,sar_dict['EYE_SHAPE'][0][az],\
                                        sar_dict['EYE_SHAPE'][1][az]).min()))[:,0] for az in range(0,360)])
                    rads_shp = np.roll(pos_shp,-(pos_shp[:,1]-0).argmin(),axis=0)[:,0]
                    RAD_SHP = RAD-rads_shp
                    
                    var_plt = np.ma.mean(windspd_pol_cmpnts[wns],axis=0)
                    
                    lim_rad = int(x_ct[var_plt.mask==False].max())
                    
                    fig,ax = plt.subplots()
                    ax.set_title('Wave Numbers '+'%1d'%(WN_a)+'-'+'%1d'%(WN_b)+' ('+date+')')
                    pcol = ax.pcolormesh(x_ct,y_ct,var_plt,vmin = var_plt.min(),vmax = var_plt.max(),cmap=cm_cyc,zorder=0)
                    ax.contour(x_ct,y_ct,var_plt,10,colors='k',linewidths=0.2,zorder=2)
                    #if ii>0:
                    #    ax.contour(x_ct,y_ct,var_plt,levels=[0.],colors='k',linewidths=0.2,zorder=3)
                    ax.annotate('Mean percentage of \nexplained variance : '+'%.2f'             %(np.ma.mean([powers_rad[jj,wns].sum()/np.ma.sum(powers_rad[jj])*100 for jj in range(0,len(powers_rad))])),xy=(0.96, 0.96),             xycoords='axes fraction',ha='right',va='top',bbox=dict(fc='white',alpha=0.8))
                    #ax.arrow(0,0,2*np.cos(dir_trck),2*np.sin(dir_trck),head_width=0.4,head_length=1.,facecolor='k')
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
                    #cbar.set_ticklabels(['%.2f' %(ii) for ii in windvals])
                    cbar.ax.set_ylabel('Amplitude (m/s)')
                    ax.set_xlim(left=-lim_rad,right=lim_rad)
                    ax.set_ylim(bottom=-lim_rad,top=lim_rad)
                    fig.savefig(path_figs_img+'WNs_polar.png',dpi=300)
                    plt.show(fig)
                    
                    var_plt_2 = windspd_pol
                    fig,ax = plt.subplots()
                    ax.set_title('Wind Field'+' ('+date+')')
                    pcol = ax.pcolormesh(x_ct,y_ct,var_plt_2,                     vmin = var_plt_2.min(),                    vmax = var_plt_2.max(),cmap=cm_cyc,zorder=0)
                    ax.contour(x_ct,y_ct,var_plt_2,10,colors='k',alpha=0.5,linewidths=0.2,linestyles='--',zorder=2)
                    #ax.contour(x_ct,y_ct,var_plt,10,colors='k',linewidths=0.2,zorder=2)
                    #if ii>0:
                    #    ax.contour(x_ct,y_ct,var_plt,levels=[0.],colors='k',linewidths=0.2,zorder=3)
                    #ax.annotate('Mean percentage of \nexplained variance \nfor r>RMW : '+'%.2f' \
                    #            %(np.ma.mean([powers_rad[jj].sum()/np.ma.sum(powers_rad[jj])*100 for jj in range(0,len(powers_rad))])),xy=(0.96, 0.96), \
                    #            xycoords='axes fraction',ha='right',va='top',bbox=dict(fc='white',alpha=0.8))
                    #ax.arrow(0,0,2*np.cos(dir_trck),2*np.sin(dir_trck),head_width=0.4,head_length=1.,facecolor='k')
                    #circle = mpl.patches.Circle((0,0),1,ls='--',lw=1,color='k',fill=False)
                    #ax.add_patch(circle)
                    #for i in range(1,lim_rad):
                    #    circle = mpl.patches.Circle((0,0),i+1,ls='--',lw=0.5,color='k',fill=False)
                    #    ax.add_patch(circle)
                    ax.set_xlabel('Radius/RMW')
                    ax.set_ylabel('Radius/RMW')
                    plt.axis('equal')
                    divider = make_axes_locatable(ax)
                    cax = divider.append_axes("right", size = "2%", pad=0.1)
                    ticks_cbar = np.linspace(np.min(var_plt_2),np.max(var_plt_2),5)
                    cbar = mpl.colorbar.Colorbar(cax, pcol, ticks = ticks_cbar)
                    #cbar.set_ticklabels(['%.2f' %(ii) for ii in windvals])
                    cbar.ax.set_ylabel('Wind Speed (m/s)')
                    ax.set_xlim(left=-lim_rad,right=lim_rad)
                    ax.set_ylim(bottom=-lim_rad,top=lim_rad)
                    fig.savefig(path_figs_img+'wind_polar.png',dpi=300)
                    plt.show(fig)
                    
                    cm_cyc = make_cmap(['k','darkslategrey','teal','darkturquoise', 'turquoise','paleturquoise','lightcyan','azure','ivory','gold','darkorange','orangered','firebrick','m','magenta'])
                    
                    limrad = 10#np.max(RAD_star[windspd_pol_cmpnts[0].mask==False])
                    #limrad = RAD[windspd_pol_cmpnts[0,:,0].argmax(),0]*3
                    var_plt = np.ma.mean(windspd_pol_cmpnts[wns],axis=0)
                    fig,ax = plt.subplots(figsize=(10,5))
                    ax.set_title('Wave Numbers '+'%1d'%(WN_a)+'-'+'%1d'%(WN_b)+' ('+date+')')
                    pcol = ax.pcolormesh(AZ,RAD_star,var_plt,                     vmin = var_plt.min(),                    vmax = var_plt.max(),cmap=cm_cyc,zorder=0)
                    #ax.contour(AZ,RAD,var_plt,10,colors='k',linewidths=0.2,zorder=2)
                    #if ii>0:
                    ax.contour(AZ,RAD_star,var_plt,levels=[0.],colors='k',linewidths=0.2,zorder=3)
                    ax.annotate('Percentage of \nexplained variance : '+'%.2f'             %(np.ma.mean([powers_rad[jj,wns].sum()/np.ma.sum(powers_rad[jj])*100 for jj in range(0,len(powers_rad))])),xy=(0.96, 0.96),             xycoords='axes fraction',ha='right',va='top',bbox=dict(fc='white',alpha=0.8))
                    #ax.arrow(0,0,2*np.cos(dir_trck),2*np.sin(dir_trck),head_width=0.4,head_length=1.,facecolor='k')
                    ax.set_xlabel('Azimuth')
                    ax.set_ylabel('Radius')
                    #plt.axis('equal')
                    xlims = ax.get_xlim()
                    divider = make_axes_locatable(ax)
                    cax = divider.append_axes("right", size = "2%", pad=0.1)
                    ticks_cbar = np.linspace(np.min(var_plt),np.max(var_plt),5)
                    cbar = mpl.colorbar.Colorbar(cax, pcol, ticks = ticks_cbar)
                    #cbar.set_ticklabels(['%.2f' %(ii) for ii in windvals])
                    cbar.ax.set_ylabel('Amplitude (m/s)')
                    #ax.set_xlim(left=-lim_rad,right=lim_rad)
                    ax.hlines(y=windspd_pol_cmpnts[0,:,0].argmax(),xmin=xlims[0],xmax = xlims[1],ls='-.',colors='darkred',label='RMW')
                    ax.legend(loc='upper left')
                    ax.grid(True)
                    ax.set_xlim(xlims)
                    ax.set_ylim((0,limrad))
                    fig.savefig(path_figs_img+'WNs_rad_az.png',dpi=300)
                    plt.show(fig)
                    
                    var_plt_2 = windspd_pol
                    fig,ax = plt.subplots(figsize=(10,5))
                    ax.set_title('Wind Field'+' ('+date+')')
                    pcol = ax.pcolormesh(AZ,RAD_star,var_plt_2,                     vmin = var_plt_2.min(),                    vmax = var_plt_2.max(),cmap=cm_cyc,zorder=0)
                    ax.contour(AZ,RAD_star,var_plt_2,10,colors='k',linewidths=0.2,zorder=2)
                    #if ii>0:
                    ax.contour(AZ,RAD_star,var_plt,levels=[0.],colors='g',linewidths=0.5,zorder=3)
                    ax.plot(AZ[0],rads_shp,'w')
                    #ax.annotate('Mean percentage of \nexplained variance \nfor r>RMW : '+'%.2f' \
                    #            %(np.ma.mean([powers_rad[jj].sum()/np.ma.sum(powers_rad[jj])*100 for jj in range(0,len(powers_rad))])),xy=(0.96, 0.96), \
                    #            xycoords='axes fraction',ha='right',va='top',bbox=dict(fc='white',alpha=0.8))
                    #ax.arrow(0,0,2*np.cos(dir_trck),2*np.sin(dir_trck),head_width=0.4,head_length=1.,facecolor='k')
                    ax.set_xlabel('Azimuth')
                    ax.set_ylabel('Radius')
                    #plt.axis('equal')
                    xlims = ax.get_xlim()
                    divider = make_axes_locatable(ax)
                    cax = divider.append_axes("right", size = "2%", pad=0.1)
                    ticks_cbar = np.linspace(np.min(var_plt_2),np.max(var_plt_2),5)
                    cbar = mpl.colorbar.Colorbar(cax, pcol, ticks = ticks_cbar)
                    #cbar.set_ticklabels(['%.2f' %(ii) for ii in windvals])
                    cbar.ax.set_ylabel('Amplitude (m/s)')
                    ax.hlines(y=windspd_pol_cmpnts[0,:,0].argmax(),xmin=xlims[0],xmax = xlims[1],ls='-.',colors='darkred',label='RMW')
                    ax.legend(loc='upper left')
                    ax.grid(True)
                    ax.set_xlim(xlims)
                    ax.set_ylim((0,limrad))
                    #ax.set_ylim(bottom=-lim_rad,top=lim_rad)
                    fig.savefig(path_figs_img+'wind_rad_az.png',dpi=300)
                    plt.show(fig)
                    
                    var_plt = np.ma.mean(windspd_pol_cmpnts[wns],axis=0)
                    var_binary = var_plt.copy()
                    var_binary[var_binary>0] = 1
                    var_binary[var_binary<=0] = 0
                    var_binary[RAD<1.5*windspd_pol.argmax(axis=0)]=0
                    var_binary[RAD<=rads_shp] = 1
                    var_binary[RAD<rads_shp-1] = 0
                    
                    img_binary = np.array([var_binary,var_binary,var_binary])*255
                    img_binary = np.transpose(img_binary,(1,2,0))
                    
                    img_binary = cv2.cvtColor(img_binary.astype(np.uint8),cv2.COLOR_BGR2GRAY)
                    
                    th,im_gray = cv2.threshold(img_binary,100,256,cv2.THRESH_OTSU)
                    
                    cnts,hierarchy = cv2.findContours(im_gray,mode=cv2.RETR_LIST,method=cv2.CHAIN_APPROX_NONE)
                    
                    cnts = [cnt.squeeze() for cnt in cnts]
                    
                    cnts = [cnt for cnt in cnts if len(cnt)>30]
                    
                    polygons = map(shp.Polygon, cnts)  # converting to Polygons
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
                    #ax.pcolormesh(AZ,RAD,var_binary)#,linewidths=0.2,zorder=3)
                    
                    ax.pcolormesh(AZ,RAD,var_binary,cmap='Greys')
                    for cl in range(0,len(rs_clmp)):
                        ax.plot(smth_sig_expvar_pct(azs_clmp[cl],per_bool=False),smth_sig_expvar_pct(rs_clmp[cl],per_bool=False,expvar_frac=frac_smth),lw=2.)
                    ax.set_xlabel('Azimuth')
                    ax.set_ylabel('Radius')
                    #plt.axis('equal')
                    xlims = [AZ.min(),AZ.max()]
                    #ax.set_xlim(left=-lim_rad,right=lim_rad)
                    ax.hlines(y=windspd_pol_cmpnts[0,:,0].argmax(),xmin=xlims[0],xmax = xlims[1],ls='-.',colors='red',label='RMW')
                    ax.legend(loc='upper left')
                    ax.set_xlim(xlims)
                    ax.set_ylim([RAD.min(),RAD.max()])
                    #ax.set_ylim((0,limrad))
                    fig.savefig(path_figs_img+'mask_contours.png',dpi=300)
                    plt.show(fig)
                    
                    dirs_sparse = np.empty(np.shape(windspd_pol))*np.nan
                    dirs_theta_sign = np.empty(np.shape(windspd_pol))*np.nan
                    clmps_sparse = np.empty(np.shape(windspd_pol))*np.nan
                    rs_clmp_flt,azs_clmp_flt = [],[]
                    for cl in range(0,len(rs_clmp)):
                        rs,azs = rs_clmp[cl].astype(np.int),azs_clmp[cl].astype(np.int)
                        dist_rshp = np.array([np.nanmin((np.abs(rs[k]-rads_shp)+np.abs(azs[k]-np.indices(rads_shp.shape)))) for k in range(0,len(rs))])
                        rs_d,azs_d = rs[(dist_rshp==1)|(np.gradient(rs)!=0)],azs[(dist_rshp==1)|(np.gradient(rs)!=0)]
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
                    
                    dirs_for_uv = dirs_sparse.copy()
                    dirs_for_uv[dirs_for_uv<0]+=np.pi
                    u_theta_sp,u_r_sp = dirs_theta_sign*np.cos(np.abs(dirs_for_uv)),-dirs_theta_sign*np.sin(np.abs(dirs_for_uv))
                    
                    #dirs_interp_slcs = interp_by_slices(RAD,AZ,dirs_sparse,slice_size=2)
                    #dirs = interp.griddata((AZ[~np.isnan(dirs_interp_slcs)],RAD[~np.isnan(dirs_interp_slcs)]),dirs_interp_slcs[~np.isnan(dirs_interp_slcs)],(AZ,RAD),method='linear')
                    dirs = interp.griddata((AZ[~np.isnan(dirs_sparse)],RAD[~np.isnan(dirs_sparse)]),dirs_sparse[~np.isnan(dirs_sparse)],(AZ,RAD),method='linear')
                    u_theta = interp.griddata((AZ[~np.isnan(u_theta_sp)],RAD[~np.isnan(u_theta_sp)]),u_theta_sp[~np.isnan(u_theta_sp)],(AZ,RAD),method='linear')
                    u_r = interp.griddata((AZ[~np.isnan(u_r_sp)],RAD[~np.isnan(u_r_sp)]),u_r_sp[~np.isnan(u_r_sp)],(AZ,RAD),method='linear')
                    u_theta[(AZ<2)|(AZ>358)|(np.abs(dirs*180./np.pi)>50.)] = np.nan
                    u_r[(AZ<2)|(AZ>358)|(np.abs(dirs*180./np.pi)>50.)] = np.nan
                    dirs[(AZ<2)|(AZ>358)|(np.abs(dirs*180./np.pi)>50.)] = np.nan
                    signs = dirs*0+np.sign(LAT.mean())
                    
                    fig,ax = plt.subplots(figsize=(15,15))
                    
                    ax.set_title('Interpolated WNs directions'+' ('+date+')')
                    #ax.pcolormesh(AZ,RAD,var_binary)#,linewidths=0.2,zorder=3)
                    
                    alpha = 360.-lon_pol.argmax(axis=1).max()
                    U,V = -signs*np.sin((AZ+alpha)*np.pi/180.+signs*dirs),signs*np.cos((AZ+alpha)*np.pi/180.+signs*dirs)
                    
                    x = np.linspace(LON.min(),LON.max(),int(haversine(LON.min(),LAT.ravel()[LON.argmin()],LON.max(),LAT.ravel()[LON.argmax()])))
                    y = np.linspace(LAT.min(),LAT.max(),int(haversine(LON.ravel()[LAT.argmin()],LAT.min(),LON.ravel()[LAT.argmax()],LAT.max())))
                    X,Y = np.meshgrid(x,y)
                    [windspd_crt,var_plt_crt,U_crt,V_crt,U_str_crt,V_str_crt,dirs_crt] = interp_field_list(LON,LAT,[windspd_pol,var_plt,U,V,uu,vv,dirs],X,Y)
                    
                    U_trs,V_trs = infos_bt['TRSPD']*np.cos(infos_bt['STORM_DIR']),infos_bt['TRSPD']*np.sin(infos_bt['STORM_DIR'])
                    U_sr,V_sr = windspd_pol*U-U_trs,windspd_pol*V-V_trs
                    U_crt_sr,V_crt_sr = windspd_crt*U_crt-U_trs,windspd_crt*V_crt-V_trs
                    
                    theta = (AZ+alpha)*np.pi/180.
                    U_r_sr,U_t_sr = U_sr*np.cos(theta)+V_sr*np.sin(theta),-U_sr*np.sin(theta)+V_sr*np.cos(theta)
                    dirs_sr = -np.arctan(U_r_sr/U_t_sr)*180./np.pi

                    var_grds = var_binary*0.
                    var_grds[np.gradient(var_binary,axis=1)>0]=1.
                    
                    pks_vbin = var_binary.copy()*0
                    for az in azim:
                        pks_vbin[:,az] = np.gradient(var_binary[:,az])
                    pks_vbin[pks_vbin<0]=0
                    
                    pdf_edges = pks_vbin*0.
                    for az in range(0,len(azim)):
                        drs = 0.5
                        dr = int(drs/np.mean(np.gradient(RAD_star,axis=0)))
                        pdf_edges[:,az] = [np.sum(pks_vbin[max(r-dr,0):min(r+dr,len(pdf_edges)),az]) for r in range(0,len(pdf_edges))]
                    
                    dict_data = {'LON_CRT':X,'LAT_CRT':Y,'U_CRT':U_crt,'V_CRT':V_crt,             'U_CRT_from_streaks':U_str_crt,'V_CRT_from_streaks':V_str_crt,             'INFLOW_ANGLE_CRT':dirs_crt*180./np.pi,             'RADIUS':RAD,'AZIMUTH':AZ,             'U_RADIAL':u_r,'U_TANGENTIAL':u_theta,
                                 'LON_POL':LON,'LAT_POL':LAT,'U_POL':U,'V_POL':V,\
                                 'U_POL_from_streaks':uu,'V_POL_from_streaks':vv,\
                                 'INFLOW_ANGLE_POL':dirs*180./np.pi,\
                                 'WNS_EDGES':clmps_sparse,'INFLOW_ANGLE_SPARSE':dirs_sparse*180./np.pi}
                    
                    #dict_data = pd.DataFrame(data=[dict_data])
                    
                    generate_output_file_netcdf(dict_data,path_store_output_files,img.split('/')[-1].split('.nc')[0],'directions_from_wns')
                    
                    fig,ax = plt.subplots(figsize=(10,10))
                    ax.set_title('Interpolated WNs directions'+' ('+date+')')
                    #ax.set_title('Wave Numbers '+'%1d'%(WN_a)+'-'+'%1d'%(WN_b))
                    #ax.pcolormesh(AZ,RAD,var_binary)#,linewidths=0.2,zorder=3)
                    popol = multipolygon[11]
                    ax.contourf(X,Y,var_plt_crt,100,cmap=cm_cyc)
                    stp=10
                    ax.quiver(X[::stp,::stp],Y[::stp,::stp],U_str_crt[::stp,::stp],V_str_crt[::stp,::stp],headwidth=1.,zorder=10,label='streaks')
                    ax.quiver(X[::stp,::stp],Y[::stp,::stp],U_crt[::stp,::stp],V_crt[::stp,::stp],color='r',headwidth=1.,zorder=10,label='WNs')
                    ax.set_xlabel('Azimuth')
                    ax.set_ylabel('Radius')
                    ax.grid(True)
                    plt.axis('equal')
                    xlims = ax.get_xlim()
                    #ax.set_xlim(left=-lim_rad,right=lim_rad)
                    #ax.hlines(y=windspd_pol_cmpnts[0,:,0].argmax(),xmin=xlims[0],xmax = xlims[1],ls='-.',colors='red',label='RMW')
                    ax.set_xlim(xlims)
                    ax.legend()
                    fig.savefig(path_figs_img+'wns_streaks_cart.png',dpi=300)
                    plt.show(fig)
                    
                    fig,ax = plt.subplots(figsize=(10,10))
                    ax.set_title('Interpolated WNs directions'+' ('+date+')')
                    #ax.set_title('Wave Numbers '+'%1d'%(WN_a)+'-'+'%1d'%(WN_b))
                    #ax.pcolormesh(AZ,RAD,var_binary)#,linewidths=0.2,zorder=3)
                    popol = multipolygon[11]
                    ax.contourf(X,Y,var_plt_crt,100,cmap=cm_cyc)
                    for cl in range(0,len(rs_clmp_flt)):
                        ax.plot(LON[rs_clmp_flt[cl].astype(int),azs_clmp_flt[cl].astype(int)],            LAT[rs_clmp_flt[cl].astype(int),azs_clmp_flt[cl].astype(int)],'.',lw=2.)
                    stp=10
                    ax.quiver(X[::stp,::stp],Y[::stp,::stp],U_crt[::stp,::stp],V_crt[::stp,::stp],headwidth=1.,zorder=10)
                    #ax.quiver(LON[::stp,::stp],LAT[::stp,::stp],uu[::stp,::stp],vv[::stp,::stp],color='r',headwidth=1.,zorder=10)
                    ax.set_xlabel('Azimuth')
                    ax.set_ylabel('Radius')
                    ax.grid(True)
                    plt.axis('equal')
                    xlims = ax.get_xlim()
                    #ax.set_xlim(left=-lim_rad,right=lim_rad)
                    #ax.hlines(y=windspd_pol_cmpnts[0,:,0].argmax(),xmin=xlims[0],xmax = xlims[1],ls='-.',colors='red',label='RMW')
                    ax.set_xlim(xlims)
                    fig.savefig(path_figs_img+'wns_streaks_cart.png',dpi=300)
                    plt.show(fig)
                    
                    fig,ax = plt.subplots(figsize=(10,10))
                    ax.set_title('Interpolated WNs directions'+' ('+date+')')
                    #ax.set_title('Wave Numbers '+'%1d'%(WN_a)+'-'+'%1d'%(WN_b))
                    #ax.pcolormesh(AZ,RAD,var_binary)#,linewidths=0.2,zorder=3)
                    popol = multipolygon[11]
                    ax.contourf(X,Y,windspd_crt,100,cmap=cm_cyc,alpha=0.8)
                    nb_clmps = list(set(clmps_sparse[~np.isnan(clmps_sparse)]))
                    [plt.plot(LON[clmps_sparse==k],LAT[clmps_sparse==k],'.',alpha=0.5) for k in nb_clmps]
                    #for cl in range(0,len(rs_clmp_flt)):
                    #    ax.plot(LON[rs_clmp_flt[cl].astype(int),azs_clmp_flt[cl].astype(int)],\
                    #            LAT[rs_clmp_flt[cl].astype(int),azs_clmp_flt[cl].astype(int)],\
                    #            lw=1.)
                    stp=10
                    ax.quiver(X[::stp,::stp],Y[::stp,::stp],U_str_crt[::stp,::stp],V_str_crt[::stp,::stp],headwidth=1.,zorder=10,label='streaks')
                    ax.quiver(X[::stp,::stp],Y[::stp,::stp],U_crt[::stp,::stp],V_crt[::stp,::stp],color='r',headwidth=1.,zorder=10,label='WNs')
                    ax.set_xlabel('Azimuth')
                    ax.set_ylabel('Radius')
                    ax.grid(True)
                    ax.legend(loc='upper right')
                    plt.axis('equal')
                    xlims = ax.get_xlim()
                    #ax.set_xlim(left=-lim_rad,right=lim_rad)
                    #ax.hlines(y=windspd_pol_cmpnts[0,:,0].argmax(),xmin=xlims[0],xmax = xlims[1],ls='-.',colors='red',label='RMW')
                    ax.set_xlim(xlims)
                    fig.savefig(path_figs_img+'wind_streaks_comp.png',dpi=300)
                    plt.show(fig)
                    
                    fig,ax = plt.subplots(figsize=(10,10))
                    ax.set_title('Interpolated WNs directions'+' ('+date+')')
                    #ax.set_title('Wave Numbers '+'%1d'%(WN_a)+'-'+'%1d'%(WN_b))
                    #ax.pcolormesh(AZ,RAD,var_binary)#,linewidths=0.2,zorder=3)
                    popol = multipolygon[11]
                    ax.contourf(X,Y,windspd_crt,100,cmap=cm_cyc)
                    for cl in range(0,len(rs_clmp_flt)):
                        ax.plot(LON[rs_clmp_flt[cl].astype(int),azs_clmp_flt[cl].astype(int)],            LAT[rs_clmp_flt[cl].astype(int),azs_clmp_flt[cl].astype(int)],            lw=1.)
                    stp=10
                    ax.quiver(X[::stp,::stp],Y[::stp,::stp],U_crt[::stp,::stp],V_crt[::stp,::stp],headwidth=1.,alpha=0.5,zorder=10)
                    ax.set_xlabel('Azimuth')
                    ax.set_ylabel('Radius')
                    ax.grid(True)
                    plt.axis('equal')
                    xlims = ax.get_xlim()
                    #ax.set_xlim(left=-lim_rad,right=lim_rad)
                    #ax.hlines(y=windspd_pol_cmpnts[0,:,0].argmax(),xmin=xlims[0],xmax = xlims[1],ls='-.',colors='red',label='RMW')
                    ax.set_xlim(xlims)
                    fig.savefig(path_figs_img+'wind_streaks_cart.png',dpi=300)
                    plt.show(fig)


# In[ ]:




