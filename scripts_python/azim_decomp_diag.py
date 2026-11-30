#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Sun Apr 26 13:18:51 2020

@author: lvinour
"""


import sys
import subprocess
import cv2
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
import numpy as np
import datetime
import netCDF4 as nc4
from basic_functions import haversine,str_sign,smth_butter
from data_process_lib import cmp_chavas_profile, cat_saff_simp, harmonize_orientation
import pandas as pds
import os
import matplotlib.pyplot as plt
import matplotlib as mpl
import scipy.interpolate as interp
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from data_plot_lib import make_cmap
cm_cyc = make_cmap(['k','darkslategrey','teal','darkturquoise',
                    'turquoise','paleturquoise','lightcyan','azure','ivory','gold','darkorange','orangered','firebrick','m','magenta'])



""" This is the main script for statistical processing of SAR image extracted data. \n \

1st section : definition of functions, reading the input file with image data and defining additional variables, \
making control plots of comparison with best-track data

"""



processing_name = 'simus_moving_nest'
file_list_SAR = '/home/datawork-cersat-public/project/shoc/model_stat_analysis/'+processing_name+'/recap_2D_azim_decomp_model.nc'
outpath = '/home/datawork-cersat-public/project/shoc/model_stat_analysis/'+processing_name+'/'
path_out_proc = '/home/datawork-cersat-public/project/shoc/model_processing_leo/'+processing_name+'/'



def azim_decomp_diag(file_list_SAR,path_out_proc):

    nc = nc4.Dataset(file_list_SAR,'r')

    imgIDs = np.squeeze(nc.variables['ID'][:])
    cycnames = np.squeeze(nc.variables['cycname'][:])
#        dates = np.array([datetime.datetime.strptime(str(dt[0]),'%Y%m%d_%H%M%S') for dt in nc.variables['date'][:]])
    dates = np.array([datetime.datetime.strptime(str(dt[0]),'%Y/%m/%d_%H:%M:%S') for dt in nc.variables['date'][:]])
    years = np.array([date.year for date in dates])
    basins = np.squeeze(nc.variables['basin'][:])
    categories_bt = np.squeeze(nc.variables['cat_safsimp'][:])
    lons_eye = np.squeeze(nc.variables['lon_eye_img'][:])
    lats_eye = np.squeeze(nc.variables['lat_eye_img'][:])
    windmaxs_sar = np.squeeze(nc.variables['max_spd_img'][:])
    dir_trck = np.squeeze(nc.variables['dir_trck_bt'][:])
    
    bess_lons = nc.variables['lon_bessel'][:]
    bess_lats = nc.variables['lat_bessel'][:]
    bess_radius = nc.variables['radius_vect_bessel'][:]
    bess_powers = nc.variables['power_bessel_comp'][:]
    bess_phases = nc.variables['phase_bessel_comp'][:]
    diff_wn1 = nc.variables['diff_wn_1'][:]
    bess_wn_distrib = nc.variables['wn_distrib_polgrid'][:]
    nc.close()


    for cyc in list(set(cycnames)):

        inds_cyc = np.where(np.array(cycnames)==cyc)[0]
        vmin = np.min(np.ma.array([np.ma.sum(bess_wn_distrib[ii],axis=0) for ii in inds_cyc]))
        vmax = np.max(np.ma.array([np.ma.sum(bess_wn_distrib[ii],axis=0) for ii in inds_cyc]))
        lim_rad = 5
        phases = [[np.ma.array(harmonize_orientation(bess_phases[ii][jj]),mask=bess_phases[ii][jj].mask) for ii in inds_cyc] for jj in range(0,5)]
        powers = [[np.ma.array(bess_powers[ii][jj],mask = bess_powers[ii][jj].mask) for ii in inds_cyc] for jj in range(0,5)]
        for ii in inds_cyc:
            print ii
            rad_extent = np.max(np.where(bess_radius[ii].mask==False)[0])
            fig,ax = plt.subplots(figsize=(15,5))
            RAD = haversine(lons_eye[ii],lats_eye[ii],bess_lons[ii],bess_lats[ii])
            AZ = np.tile(np.arange(0,361),(len(bess_radius[ii]),1))
            rimw = RAD[np.argmax(bess_wn_distrib[ii][0,:,0])]
            x_ct = RAD/rimw*np.cos(AZ*np.pi/180)
            y_ct = RAD/rimw*np.sin(AZ*np.pi/180)

            plt.axis('off')
            gs = mpl.gridspec.GridSpec(nrows=2, ncols=6)
            ax = fig.add_subplot(gs[0:2,0:2])
            plt.axis('off')
            ax.contourf(x_ct[0:rad_extent],y_ct[0:rad_extent],\
                        np.sum(bess_wn_distrib[ii],axis=0)[0:rad_extent],levels = np.linspace(vmin,vmax,60),\
                        cmap=cm_cyc,vmin=vmin,vmax=vmax)
            ax.contour(x_ct[0:rad_extent],y_ct[0:rad_extent],\
                        np.sum(bess_wn_distrib[ii],axis=0)[0:rad_extent],levels=np.linspace(vmin,vmax,20),\
                        vmin=vmin,vmax=vmax,linewidths=0.5,colors='grey')
            ax.arrow(0,0,2*np.cos(dir_trck[ii]),2*np.sin(dir_trck[ii]),head_width=0.4,head_length=1.,facecolor='k')
            circle = mpl.patches.Circle((0,0),1,ls='--',lw=2,color='k',fill=False)
            ax.add_patch(circle)
            for i in range(1,lim_rad):
                circle = mpl.patches.Circle((0,0),i+1,ls='--',lw=1,color='k',fill=False)
                ax.add_patch(circle)
            plt.axis('equal')
            ax.set_xlim(left=-lim_rad,right=lim_rad)
            ax.set_ylim(bottom=-lim_rad,top=lim_rad)

#            ax.contour(bess_lons[ii][0:rad_extent],bess_lats[ii][0:rad_extent],bess_wn_distrib[ii][1,0:rad_extent],levels=[0],linestyles='-')
#            ax.contour(bess_lons[ii][0:rad_extent],bess_lats[ii][0:rad_extent],bess_wn_distrib[ii][2,0:rad_extent],levels=[0],linestyles='--')
#            ax.contour(bess_lons[ii][0:rad_extent],bess_lats[ii][0:rad_extent],bess_wn_distrib[ii][3,0:rad_extent],levels=[0],linestyles='-.')
#            ax.contour(bess_lons[ii][0:rad_extent],bess_lats[ii][0:rad_extent],bess_wn_distrib[ii][4,0:rad_extent],levels=[0],linestyles=':')            
            ax = fig.add_subplot(gs[0:1,2:4])
            ax.axvline(dates[ii],c='k')
            ax.plot(dates[inds_cyc],windmaxs_sar[inds_cyc],c='r',lw=2)
            ax.plot(dates[ii],windmaxs_sar[ii],'8',ms=15,mec='k',mfc='w')
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right",
                     rotation_mode="anchor")
            ax.set_xlim((dates[ii]-datetime.timedelta(hours=12),dates[ii]+datetime.timedelta(hours=12)))
            ax.set_ylabel('$V_{MAX} (m.s^{-1})$')
            plt.grid(True,which='major')
            colors=['darkblue','darkred','darkgreen','purple','gold']
            ax = fig.add_subplot(gs[1:2,2:4])
            grid_plots = [gs[0:1,4:5],gs[0:1,5:6],gs[1:2,4:5],gs[1:2,5:6]]
            ax.axvline(1.,c='k')
            ax.set_xlim((0,lim_rad))
            ax.set_xlabel('R/RMW')
            ax.set_ylabel('spectral power')
            ax.set_ylim((0,np.max([np.ma.max(powers[jj]) for jj in range(1,5)])))
            for jj in range(1,5):
                ax.plot(bess_radius[ii][0:rad_extent],bess_powers[ii][jj,0:rad_extent],lw=2,c=colors[jj],label='WN '+str(jj))
                ax_ph = fig.add_subplot(grid_plots[jj-1])
                ax_ph.plot(bess_radius[ii][0:rad_extent],phases[jj][ii][0:rad_extent],lw=2,c=colors[jj])
                ax_ph.axvline(1.,c='k')
                ax_ph.set_xlabel('R/RMW')
                ax_ph.set_ylabel('spectral phase, WN '+str(jj))
                ax_ph.set_xlim((0,lim_rad))
                ax_ph.set_ylim((np.ma.min(phases[jj]),np.ma.max(phases[jj])))
            ax.legend(loc='upper right')                
            plt.tight_layout()
            plt.savefig(path_out_proc+'WRF/plots/imgs_azim_2D_'+cyc+'/'+'%04d' %(ii)+'.png')
            plt.close(fig)
#
#    for cyc in list(set(cycnames)):
#                
#        filenames = subprocess.check_output('ls '+path_out_proc+'WRF/plots/*/recap_azim_2D_decomp_'+cyc+'*.png',shell=True).split('\n')[0:-1]
#
#        file_output = path_out_proc+'WRF/recap_decomp_azim_2D.mp4'
#
#        img0 = cv2.imread(filenames[0])
#        height, width, layers = img0.shape
#        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
#    	#fourcc = cv2.cv.CV_FOURCC(*'XVID')
#    	videowriter = cv2.VideoWriter(file_output,fourcc, 15, (width,height))
#    	for f in filenames:
#    		print("saving..." + f)
#    		img = cv2.imread(f)
#    		videowriter.write(img)
#    	videowriter.release()
#    	cv2.destroyAllWindows()
            
azim_decomp_diag(file_list_SAR,path_out_proc)
    