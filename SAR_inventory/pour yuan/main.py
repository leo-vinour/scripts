#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Wed Aug  5 15:12:06 2020

@author: lvinour
"""
import sys
import numpy as np
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
from functions_yuan import open_SAR_image, mask_outlier_points, mask_hetero, track_eye_sar, center_eye
import shapely.geometry as shp
import matplotlib.pyplot as plt

ncfile = '/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/6bc9df9/default/sentinel-1a/L2M/EW/S1A_EW_OWIM_1S/2016/240/S1A_EW_OWIM_CM_20160827T205158_20160827T205454_012791_014285/s1a-ew-owi-cm-20160827t205158-20160827t205454-000003-014285.nc'
ncfile_lowres = '/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/6bc9df9/default/sentinel-1a/L2M/EW/S1A_EW_OWIM_1S/2016/240/S1A_EW_OWIM_CM_20160827T205158_20160827T205454_012791_014285/s1a-ew-owi-cm-20160827t205158-20160827t205454-000025-014285.nc'

## 1. open the image and extract wind field ##

lon,lat,windspd,winddir,nrcs,nd,FB_2,FB_3 = open_SAR_image(ncfile)
lon_lr,lat_lr,windspd_lr,winddir_lr,nrcs_lr,nd_lr,FB_2_lr,FB_3_lr = open_SAR_image(ncfile_lowres)

lon_eye_fg,lat_eye_fg = np.mean(lon_lr[windspd_lr==np.max(windspd_lr)]),np.mean(lat_lr[windspd_lr==np.max(windspd_lr)])

## 2. mask outliers (subswaths, and isolated outliers) ##

radmax = 100.
[windspd,nd,nrcs],mask_flt = mask_outlier_points(lon,lat,windspd,[nd,nrcs])
windspd_lr.mask = mask_flt

## 3. Apply heterogeneity and remove it near the eye ##

[windspd_hetero_msk,nd_hetero_msk],mask_h = mask_hetero(lon,lat,windspd,[nd],FB_2,lon_eye_fg,lat_eye_fg,radmax)

## 4. Track the eye position ##

lon_eye_old,lat_eye_old = track_eye_sar(lon,lat,lon_eye_fg,lat_eye_fg,windspd_hetero_msk,2*radmax)

## 5. Reapply heterogeneity mask outside the eye ##

[windspd,nd,nrcs],mask_h = mask_hetero(lon,lat,windspd,[nd,nrcs],FB_2,lon_eye_old,lat_eye_old,2*radmax)

## 5. re-center the eye position and retrieve eye shape estimation ##

lon_eye,lat_eye,rad,azim,rads_shp = center_eye(lon,lat,lon_eye_old,lat_eye_old,windspd,method_shape_eye=1)

# fact_eye_shp can be parametered in order to extend the eye shape #

fact_eye_shp = 1.

rads_shp_expanded=rads_shp*fact_eye_shp

lons_eye_shape = [lon_eye_old+rads_shp_expanded[i]*np.cos(azim[i]*np.pi/180) for i in range(0,len(azim))]
lats_eye_shape = [lat_eye_old+rads_shp_expanded[i]*np.sin(azim[i]*np.pi/180) for i in range(0,len(azim))]

windspd_eye_masked = windspd.copy()

## 6. mask inside the eye ##

poly_shp = shp.Polygon(np.column_stack([lons_eye_shape,lats_eye_shape]))
for i in range(0,np.shape(lon)[0]):
    for j in range(0,np.shape(lat)[1]):
        if poly_shp.contains(shp.Point(lon[i,j],lat[i,j]))==True:
            windspd_eye_masked.mask[i,j]=True
      
fig,ax = plt.subplots()
ax.pcolormesh(lon,lat,windspd_eye_masked)
ax.plot(lons_eye_shape,lats_eye_shape,'w',label='eye shape')
ax.plot(lon_eye,lat_eye,'og',label='center')
ax.set_xlim((lon_eye-0.5,lon_eye+0.5))
ax.set_ylim((lat_eye-0.5,lat_eye+0.5))





