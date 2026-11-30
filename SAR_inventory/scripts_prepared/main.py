#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Wed Aug  5 15:12:06 2020

@author: lvinour
"""
import sys
import numpy as np
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
sys.path.append('/home/datawork-cersat-public/project/shoc/SAR_inventory_scripts_prepared/')
from functions import open_SAR_image, mask_outlier_points, mask_hetero, track_eye_sar, center_eye, make_cmap
import shapely.geometry as shp
import matplotlib.pyplot as plt

cm_cyc = make_cmap(['k','darkslategrey','teal','darkturquoise',
                    'turquoise','paleturquoise','lightcyan','azure','ivory','gold','darkorange','orangered','firebrick','m','magenta'])

ncfile = '/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/c39e79a/default/RS2/L2C/VV_VH/2020/238/RS2_OK123649_PK1086795_DK1033083_SCWA_20200825_113334_VV_VH_SGF/RS2__OWI_CC_20200825T113334_20200825T113556_66283_1C85F/post_processing/nclight/rs2--owi-cc-20200825t113334-20200825t113556-66283-1C85F_sw.nc'
ncfile_lowres = '/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/c39e79a/default/RS2/L2C/VV_VH/2020/238/RS2_OK123649_PK1086795_DK1033083_SCWA_20200825_113334_VV_VH_SGF/RS2__OWI_CC_20200825T113334_20200825T113556_66283_1C85F/post_processing/nclight_L2M/rs2--owi-cm-20200825t113334-20200825t113556-00025-1C85F_sw.nc'

#ncfile = '/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/c39e79a/default/sentinel-1a/L2C/IW/S1A_IW_OWIH_1S/2020/240/S1A_IW_OWIH_CC_20200827T000908_20200827T001138_034085_03F518/post_processing/nclight/s1a-iw-owi-cc-20200827t000908-20200827t001138-034085-03F518_sw.nc'
#ncfile_lowres = '/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/c39e79a/default/sentinel-1a/L2C/IW/S1A_IW_OWIH_1S/2020/240/S1A_IW_OWIH_CC_20200827T000908_20200827T001138_034085_03F518/post_processing/nclight_L2M/s1a-iw-owi-cm-20200827t000908-20200827t001138-000025-03F518_sw.nc'

#ncfile = '/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/c39e79a/default/sentinel-1a/L2C/EW/S1A_EW_OWIM_1S/2016/240/S1A_EW_OWIM_CC_20160827T205158_20160827T205454_012791_014285/post_processing/nclight/s1a-ew-owi-cc-20160827t205158-20160827t205454-012791-014285_sw.nc'
#ncfile_lowres = '/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/c39e79a/default/sentinel-1a/L2C/EW/S1A_EW_OWIM_1S/2016/240/S1A_EW_OWIM_CC_20160827T205158_20160827T205454_012791_014285/post_processing/nclight_L2M/s1a-ew-owi-cm-20160827t205158-20160827t205454-000025-014285_sw.nc'
## 1. open the image and extract wind field ##

lon,lat,windspd,winddir,nrcs,nd,FB = open_SAR_image(ncfile)
lon_lr,lat_lr,windspd_lr,winddir_lr,nrcs_lr,nd_lr,FB_lr = open_SAR_image(ncfile_lowres)

## 2. mask outliers (subswaths, and isolated outliers) ##

[windspd,nd,nrcs],mask_flt = mask_outlier_points(lon,lat,windspd,[nd,nrcs])
windspd_lr.mask = mask_flt


# first guess of TC center is computed on the low-resolved wind field (25km resolution), as the location of the value of maximum wind
lon_eye_fg,lat_eye_fg = np.median(lon_lr[windspd_lr>np.quantile(windspd_lr,0.99)]),np.median(lat_lr[windspd_lr>np.quantile(windspd_lr,0.99)])

## 3. Apply heterogeneity and remove it near the eye ##

radmax = 100.
[windspd_hetero_msk,nd_hetero_msk],mask_h = mask_hetero(lon,lat,windspd,[nd],FB,lon_eye_fg,lat_eye_fg,radmax)

## 4. Track the eye position ##

lon_eye_old,lat_eye_old = track_eye_sar(lon,lat,lon_eye_fg,lat_eye_fg,windspd_hetero_msk,rad=4*radmax)

## 5. Reapply heterogeneity mask outside the eye ##

[windspd,nd,nrcs],mask_h = mask_hetero(lon,lat,windspd,[nd,nrcs],FB,lon_eye_old,lat_eye_old,2*radmax)

## 5. re-center the eye position and retrieve eye shape estimation ##

lon_eye,lat_eye,rad,azim,rads_shp = center_eye(lon,lat,lon_eye_old,lat_eye_old,windspd,method_shape_eye=1)

# fact_eye_shp can be parametered in order to extend the eye shape #

fact_eye_shp = 1.

rads_shp_expanded=rads_shp*fact_eye_shp

lons_eye_shape = [lon_eye_old+rads_shp_expanded[i]*np.cos(azim[i]*np.pi/180) for i in range(0,len(azim))]
lats_eye_shape = [lat_eye_old+rads_shp_expanded[i]*np.sin(azim[i]*np.pi/180) for i in range(0,len(azim))]

windspd_eye_masked = windspd.copy()

## 6. mask inside the eye ##

#poly_shp = shp.Polygon(np.column_stack([lons_eye_shape,lats_eye_shape]))
#for i in range(0,np.shape(lon)[0]):
#    for j in range(0,np.shape(lat)[1]):
#        if poly_shp.contains(shp.Point(lon[i,j],lat[i,j]))==True:
#            windspd_eye_masked.mask[i,j]=True
      
fig,ax = plt.subplots()
ax.pcolormesh(lon,lat,windspd_eye_masked,cmap=cm_cyc)
ax.plot(lons_eye_shape,lats_eye_shape,'k',label='eye shape')
ax.plot(lon_eye,lat_eye,'og',label='center')
ax.plot(lon_eye_old,lat_eye_old,'or',label='center')
ax.plot(lon_eye_fg,lat_eye_fg,'ob',label='center')
ax.set_xlim((lon_eye-2.,lon_eye+2.))
ax.set_ylim((lat_eye-2.,lat_eye+2.))





