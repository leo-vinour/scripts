#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Tue Jul  7 11:15:01 2020

@author: lvinour
"""

import numpy as np
import matplotlib.pyplot as plt
import netCDF4 as nc4
import scipy.interpolate as interp
from mpl_toolkits.basemap import Basemap
import csv
import subprocess


def get_lists(files_nc,file_bt_ibtracs,path_bt_atcf):
    s1_list = []
    cycnames_s1 = []
    years_s1 = []
    rs2_list = []
    cycnames_rs2 = []
    years_rs2 = []
    
    with open(files_nc[0]) as csvfile:
        spamreader = csv.reader(csvfile)
        line_count = 0
        for row in spamreader:
            if line_count==0:
                line_count = line_count+1
            else:
                line_count = line_count+1
                file_nc = row[0]
                year = int(file_nc.split('/')[-2].split('_')[4][0:4])
                cycname = row[1].split(' ')[0]
                if cycname[2] in np.array(['0','1','2','3','4','5','6','7','8','9']):
                    if len(cycname) < 8:
                        cycname = 'b'+cycname[0:2]+'0'+cycname[2::]
                    else :
                        cycname = 'b'+cycname
                if file_nc.split('/')[14][0:2]=='S1':
                    s1_list.append(file_nc)
                    cycnames_s1.append(cycname)
                    years_s1.append(year)
                elif file_nc.split('/')[11]=='RS2':
                    rs2_list.append(file_nc)
                    cycnames_rs2.append(cycname)
                    years_rs2.append(year)
             
    
    s1_l2m_list = []
    
    for fi in s1_list:
        try:
            cmd="""echo """ + fi + """ | sed 's/L2C/L2M/' | sed 's/CC/CM/' | xargs dirname | xargs -IPATH bash -c 'ls PATH/*-000003-*.nc'"""
            fl = subprocess.check_output(cmd,shell=True).split('\n')[0]
            s1_l2m_list.append(fl)
        except :
            s1_l2m_list.append(fi)
        
    rs2_l2m_list = []
    
    for fi in rs2_list:
        try:
            cmd="""echo """ + fi + """ | sed 's/L2C/L2M/' | sed 's/CC/CM/' | xargs dirname | xargs -IPATH bash -c 'ls PATH/*-00003-*.nc'"""
            fl = subprocess.check_output(cmd,shell=True).split('\n')[0]
            rs2_l2m_list.append(fl)
        except :
            s1_l2m_list.append(fi)

    return [s1_list,rs2_list],[s1_l2m_list,rs2_l2m_list]


    


def sliding_window(x,**kwargs):
    window_size = kwargs.get('window_size',10)
    inds = []
    for i in range(0,len(x)):
        inds.append((np.arange(max(0,i-np.floor(window_size/2)),min(len(x),i+np.floor(window_size/2)))).astype(int))
    return inds

def tonan_outliers(data,**kwargs):
    m = kwargs.get('m',2)
    sliding = kwargs.get('sliding_bool',False)
    if not isinstance(data,np.ma.MaskedArray) :
        data = np.ma.array(data,mask=data*0)
        data.mask = data*0
    if (data.mask.dtype==np.bool):
        data = np.ma.array(data,mask=data*0)
        data.mask = data*0        
    data.mask[np.isnan(data)] = True
    if sliding==False:
        data = data.copy()
        difference = np.abs(data - np.ma.median(data))
        median_difference = np.ma.median(difference)
        if median_difference == 0:
            s = difference / float(np.ma.mean(difference))
            mask = s > 1
        else:
            median_difference = np.ma.median(difference)
            s = difference / float(median_difference)
            mask = s > m
        data[mask] = np.nan
    else:
        data = data.copy()
        for inds in sliding_window(data,**kwargs):
            data_inds = data[inds].copy()
            difference = np.abs(data_inds - np.ma.median(data_inds))
            median_difference = np.ma.median(difference)
            if median_difference == 0:
                s = 0
            else:
                s = difference / float(median_difference)
            mask = s > m
            data[inds[mask]] = np.nan
    return data

def open_SAR_image(slice_SAR):
    print 'extracting SAR image info for file '+slice_SAR.split('/')[-2]+'...'
    nc = nc4.Dataset(slice_SAR,'r')
    lon = nc.variables['owiLon'][:]
    lat = nc.variables['owiLat'][:]
    nrcs = nc.variables['owiNrcs'][:]
    prepro = nc.groups['owiPreProcessing']
    FB_3 = prepro.variables['FilterBinary_3'][:]
    FB_2 = prepro.variables['FilterBinary_2'][:]
    nd = prepro.variables['ND_2'][:]
    winddir = prepro.variables['estimWindDir_2'][:]
    winddir[winddir<0] = winddir[winddir<0]+360
    
    try:
        UV = nc.groups['owiInversionTables_UV']
        if 'owiWindSpeed_Tab_dualpol_2steps' in [i for i in UV.variables]:
            windspd = UV.variables['owiWindSpeed_Tab_dualpol_2steps'][:]
        else:
            windspd = lon*0
    except:
        UV = nc.groups['owiInversionTables']
        if 'owiWindSpeed_Tab_dualpol_2steps' in [i for i in UV.variables]:
            windspd = UV.variables['owiWindSpeed_Tab_dualpol_2steps'][:]
        else:
            windspd = lon*0
    if len(np.shape(windspd.mask))==0:
        windspd.mask = np.zeros(np.shape(windspd))
    nrcs.mask = windspd.mask
    nd.mask = windspd.mask
    if len(np.where(np.isnan(lon))[0])>0:
        windspd.mask[np.where(np.isnan(lon))]=True
        lon[np.where(np.isnan(lon))] = np.nanmin(lon)
        lat[np.where(np.isnan(lat))] = np.nanmin(lat)
    nc.close()
    nanlon = tonan_outliers(np.gradient(lon,axis=0)**2+np.gradient(lon,axis=1)**2,m=10)
    if len(np.where(np.isnan(nanlon)==1)[0])>0:
        lon = interp.griddata((np.indices(np.shape(lon))[0][~np.isnan(nanlon)].ravel(),np.indices(np.shape(lon))[1][~np.isnan(nanlon)].ravel()),lon[~np.isnan(nanlon)].ravel(), \
                                          (np.indices(np.shape(lon))[0],np.indices(np.shape(lon))[1]),'nearest')
        lat = interp.griddata((np.indices(np.shape(lat))[0][~np.isnan(nanlon)].ravel(),np.indices(np.shape(lat))[1][~np.isnan(nanlon)].ravel()),lat[~np.isnan(nanlon)].ravel(), \
                                          (np.indices(np.shape(lat))[0],np.indices(np.shape(lat))[1]),'nearest')
    return lon,lat,windspd,winddir,nrcs,nd,FB_2,FB_3

def plot_recap_sar_database(image_list,file_bt_ibtracs,path_save_figs):

    fig,ax = plt.subplots(figsize=(15,10))
    map = Basemap(projection='mill',lon_0=180)
    map.bluemarble(alpha=0.5)
    #map.drawcoastlines()
    map.drawparallels(np.arange(-90,90,30),labels=[1,0,0,0])
    map.drawmeridians(np.arange(map.lonmin,map.lonmax+30,60),labels=[0,0,0,1])
    nc_bt = nc4.Dataset(file_bt_ibtracs,'r','NETCDF4')        
    #names = np.array([''.join(line[line.mask==False].data) for line in nc_bt.variables['name'][:]])
    years = nc_bt.variables['season'][:].data
    ids_acq_period = np.where(years >= 2014)
    IDs = np.array([''.join(line[0][line[0].mask==False].data) for line in nc_bt.variables['usa_atcf_id'][:]])
    IDs = np.array(['b'+ID.lower() for ID in IDs])
    for i in ids_acq_period[0]:
        lon_bt = nc_bt.variables['lon'][i]
        lon_bt[lon_bt<0] = lon_bt[lon_bt<0]+360
        lat_bt = nc_bt.variables['lat'][i]
        spd_bt = nc_bt.variables['usa_wind'][i]
        xx,yy = map(lon_bt,lat_bt)
        map.plot(xx,yy,c='k',linewidth=0.3,zorder=1)
        map.scatter(xx,yy,c=spd_bt,s=0.1,cmap='jet',zorder=2)
    nc_bt.close()
    for j in range(0,len(image_list)):
        lon,lat,windspd,winddir,nrcs,nd,FB_2,F_3 = open_SAR_image(image_list[j])
        lon[lon<0] = lon[lon<0]+360.
        xx,yy = map(lon,lat)
        map.pcolormesh(xx,yy,windspd,vmin=0.0,vmax=80.,cmap='gray',alpha=0.4,antialiased=True,zorder='3')
    plt.show()
    plt.savefig(path_save_figs+'recap_sar_database_map_low.png',dpi=500)
    
