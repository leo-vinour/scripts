#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Thu Feb  7 10:06:40 2019

@author: lvinour
"""

import datetime
import os
import numpy as np
import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/')
from data_process_lib import mean_MURSST
from opendapL4 import query_MUR_SST
import netCDF4 as nc4

def extract_sst_cw(sat,imlist,infos_bt,outpath_dl,outpath_out,redo=0):
##  -------------------------------------------------------------------------------------------  ##
##  ------------------------  SST data download and information  ------------------------------  ##
##  -------------------------------------------------------------------------------------------  ##

######## -------------------------- DOWNLOAD (may a while) --------------------------- ##########

    list_files_ims = []
    for i in range(0,len(imlist)):
        nc = imlist[i]
        safe = nc.split('/')[-2]
        date_beg = datetime.datetime.strptime(nc.split('/')[-2].split('_')[4],'%Y%m%dT%H%M%S') \
        - datetime.timedelta(days = 10)
        date_end = datetime.datetime.strptime(nc.split('/')[-2].split('_')[5],'%Y%m%dT%H%M%S') \
        + datetime.timedelta(days = 2)
        lon_eye = float(infos_bt[i]['X_EYE'])
        lat_eye = float(infos_bt[i]['Y_EYE'])
        if not os.path.isdir(outpath_dl+str(date_beg.year)):
            os.system('mkdir -p '+outpath_dl+str(date_beg.year))
        if not os.path.isdir(outpath_dl+str(date_end.year)):
            os.system('mkdir -p '+outpath_dl+str(date_end.year))            
        list_files_im = query_MUR_SST(safe,date_beg,date_end,lon_eye-4,lon_eye+4,lat_eye-4,lat_eye+4,outpath_dl)
        list_files_ims.append(list_files_im)

####### --------------------- Extraction of SST and Cold Wake values ----------------- ########

    sst_cur = []
    sst_CW = []

    for i in range(0,len(imlist)):
        print(str(i)+'/'+str(len(imlist)))
        nc = imlist[i]
        safe = imlist[i].split('/')[-2]
        if not os.path.isdir(outpath_out+safe):
            os.system('mkdir '+outpath_out+safe)
        if (not os.path.isfile(outpath_out+safe+'/'+'sst_cw_MUR_'+safe+'.nc')) | (redo==1):
            date_sar = datetime.datetime.strptime(nc.split('/')[-2].split('_')[4],'%Y%m%dT%H%M%S')
            files_sst = list_files_ims[i]
            files_be = []
            file_2daf = []
            file_date = []
            for sst_fl in files_sst:
                date = datetime.datetime.strptime(sst_fl.split('/')[-1].split('-')[0],'%Y%m%d%H%M%S')
                if datetime.datetime(date.year,date.month,date.day) == datetime.datetime(date_sar.year,date_sar.month,date_sar.day):
                    file_date.append(sst_fl)
                elif datetime.datetime(date.year,date.month,date.day) == datetime.datetime(date_sar.year,date_sar.month,date_sar.day) \
                +datetime.timedelta(days=2):
                    file_2daf.append(sst_fl)
                elif (datetime.datetime(date.year,date.month,date.day) <= datetime.datetime(date_sar.year,date_sar.month,date_sar.day) \
                      - datetime.timedelta(days=2)) & (datetime.datetime(date.year,date.month,date.day) >= \
                    datetime.datetime(date_sar.year,date_sar.month,date_sar.day) - datetime.timedelta(days=10)):
                    files_be.append(sst_fl)
            lon_eye = infos_bt[i]['X_EYE']
            lat_eye = infos_bt[i]['Y_EYE']    
            mean_SST_be_100 = mean_MURSST(files_be,lon_eye,lat_eye,100)
            mean_SST_be_200 = mean_MURSST(files_be,lon_eye,lat_eye,200)
            mean_SST_af_100 = mean_MURSST(file_2daf,lon_eye,lat_eye,100)
            mean_SST_af_200 = mean_MURSST(file_2daf,lon_eye,lat_eye,200)   
            mean_SST_date_100 = mean_MURSST(file_date,lon_eye,lat_eye,100)
            mean_SST_date_200 = mean_MURSST(file_date,lon_eye,lat_eye,200)
            mean_SST_CW_100 = mean_SST_af_100-mean_SST_be_100
            mean_SST_CW_200 = mean_SST_af_200-mean_SST_be_200

            dataset = nc4.Dataset(outpath_out+safe+'/'+'sst_cw_MUR_'+safe+'.nc','w',format='NETCDF4')
            dataset.createDimension('index',1)
            mean_SST_date_100_var = dataset.createVariable('mean_SST_date_100',np.float32,('index'))
            mean_SST_date_100_var[:] = mean_SST_date_100
            mean_SST_date_200_var = dataset.createVariable('mean_SST_date_200',np.float32,('index'))
            mean_SST_date_200_var[:] = mean_SST_date_200
            mean_SST_CW_100_var = dataset.createVariable('mean_CW_date_100',np.float32,('index'))
            mean_SST_CW_100_var[:] = mean_SST_CW_100
            mean_SST_CW_200_var = dataset.createVariable('mean_CW_date_200',np.float32,('index'))
            mean_SST_CW_200_var[:] = mean_SST_CW_200
            dataset.close()

        else:
            nc = nc4.Dataset(outpath_out+safe+'/'+'sst_cw_MUR_'+safe+'.nc','r',format='NETCDF4')
            mean_SST_date_100 = nc.variables['mean_SST_date_100'][:]
            mean_SST_date_200 = nc.variables['mean_SST_date_200'][:]
            mean_SST_CW_100 = nc.variables['mean_CW_date_100'][:]
            mean_SST_CW_200 = nc.variables['mean_CW_date_200'][:]
            nc.close()

        sst_cur.append([mean_SST_date_100,mean_SST_date_200])
        sst_CW.append([mean_SST_CW_100,mean_SST_CW_200])
        
    return sst_cur,sst_CW
