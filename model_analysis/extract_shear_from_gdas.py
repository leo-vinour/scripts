#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Thu Feb  7 16:26:04 2019

@author: lvinour
"""

import datetime
import os
import numpy as np
import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/')
from query_GDAS import query_GDAS
from data_process_lib import haversine,cart2pol
from basic_functions import dist_km2deg
import pygrib
import netCDF4 as nc4

def cmp_shear_gdas(gdas_file,lon_eye,lat_eye):

    
    """ Computation of shear : based on Hanley et al., 2002 (following Molinari (1993)). Based on computation of area-weighted 
    azimuthal mean Cartesian wind components to ignore vortex effects """
    
    grbs = pygrib.open(gdas_file)
    u_levels = grbs.select(name='U component of wind',typeOfLevel='isobaricInhPa')
    v_levels = grbs.select(name='V component of wind',typeOfLevel='isobaricInhPa')
    lats,lons = u_levels[0].latlons()
    levels = np.array([ii['level'] for ii in u_levels])
    radius = np.linspace(0,dist_km2deg(lon_eye,lat_eye,500),6)
    azim = np.arange(0,360,5)
    lons[lons>180] -= 360
    u_levels = [cart2pol(radius,azim,lon_eye,lat_eye,lons,lats,u_levels[i].values)[2] for i in range(0,len(u_levels))]
    v_levels = [cart2pol(radius,azim,lon_eye,lat_eye,lons,lats,v_levels[i].values)[2] for i in range(0,len(v_levels))]
    
    u_no_vortex = np.array([1/(np.pi*500**2)*np.sum([(np.mean(u_i[ii-1])+np.mean(u_i[ii]))/2*np.pi*((100*ii)**2-(100*(ii-1))**2) for \
                      ii in range(1,6)]) for u_i in u_levels])
    v_no_vortex =  np.array([1/(np.pi*500**2)*np.sum([(np.mean(v_i[ii-1])+np.mean(v_i[ii]))/2*np.pi*((100*ii)**2-(100*(ii-1))**2) for \
                      ii in range(1,6)]) for v_i in v_levels])
    
    U_mean_500km = np.sqrt(u_no_vortex**2+v_no_vortex**2)
    shear = U_mean_500km[levels==850]-U_mean_500km[levels==200]
    grbs.close()

    return shear

def extract_shear_from_GDAS(imlist,infos_bt,outpath_dl,outpath_out,redo=0):
    ######## -------------------------- DOWNLOAD (may take a while) --------------------------- ##########
    list_files_ims = []
    for i in range(0,len(imlist)):
        nc = imlist[i]
        date_beg = datetime.datetime.strptime(nc.split('/')[-2].split('_')[4],'%Y%m%dT%H%M%S') \
        - datetime.timedelta(days = 2)
        date_end = datetime.datetime.strptime(nc.split('/')[-2].split('_')[5],'%Y%m%dT%H%M%S')
        if not os.path.isdir(outpath_dl+str(date_beg.year)):
            os.system('mkdir -p '+outpath_dl+str(date_beg.year))
        if not os.path.isdir(outpath_dl+str(date_end.year)):
            os.system('mkdir -p '+outpath_dl+str(date_end.year))            
        list_files_gdas = query_GDAS(date_beg,date_end,outpath_dl)
        list_files_ims.append(list_files_gdas)
    
    shears = []
    
    for i in range(0,len(imlist)):
        safe = imlist[i].split('/')[-2]
        if not os.path.isdir(outpath_out+safe):
            os.system('mkdir '+outpath_out+safe)
        if (not os.path.isfile(outpath_out+safe+'/'+'shear_GDAS_'+safe+'.nc')) | (redo==1):
            list_fls = list_files_ims[i]
            lon_eye = float(infos_bt[i]['X_EYE'])
            lat_eye = float(infos_bt[i]['Y_EYE'])
            shear_list = []
            dates_list = []
            for gdas_file in list_fls:
                print('Computing shear for file '+gdas_file+'\n')
                date = gdas_file.split('/')[-1].split('.')[-2]+gdas_file.split('/')[-1].split('.')[-1]
                date = datetime.datetime.strptime(date,'%y%m%d%Hz')
                shear = cmp_shear_gdas(gdas_file,lon_eye,lat_eye)
                shear_list.append(shear)
                dates_list.append(date)
            dataset = nc4.Dataset(outpath_out+safe+'/'+'shear_GDAS_'+safe+'.nc','w',format='NETCDF4')
            dataset.createDimension('time',len(list_fls))
            shear_var = dataset.createVariable('shear',np.float32,('time',))
            shear_var[:] = shear_list
            dates_var = dataset.createVariable('dates','S20',('time',))
            dates_var[:] = np.array([datetime.datetime.strftime(ii,'%Y-%m-%d_%H-%M-%S') for ii in dates_list])
            dataset.close()
        else:
            nc = nc4.Dataset(outpath_out+safe+'/'+'shear_GDAS_'+safe+'.nc','r',format='NETCDF4')
            shear_list = nc.variables['shear'][:]
            dates_list = [datetime.datetime.strptime(ii,'%Y-%m-%d_%H-%M-%S') for ii in nc.variables['dates'][:]]
            nc.close()

        shears.append([dates_list,shear_list])
    
    return shears
