#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Thu Jun  7 14:43:23 2018

@author: lvinour
"""

"""        functions for data import         """
import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
from data_process_lib import winddir_sense
import datetime
import netCDF4 as nc4
import numpy as np
import subprocess
import os


def read_netcdf_wrf_2D(file_nc,variables):
    
    nc = nc4.Dataset(file_nc,'r')
    variables_nc = []
    for variable in variables:
        if variable == 'Times':
            variable_nc = nc4.chartostring(nc.variables[variable][:], encoding = 'utf-8')
            variable_nc = np.asarray([datetime.datetime.strptime(i,'%Y-%m-%d_%H:%M:%S') for i in variable_nc])
        else:
            variable_nc = nc.variables[variable][:]
        if variable in ['XLONG','XLAT','LANDMASK']:
            variable_nc = variable_nc[0,:,:]
        if variable == 'XLONG':
            variable_nc[variable_nc<0] = variable_nc[variable_nc<0]+360
        variables_nc.append(variable_nc)
    nc.close()
    
    return variables_nc

def read_netcdf_wrf_3D_inst(file_nc,variables,time_steps):

    nc = nc4.Dataset(file_nc,'r')
    variables_nc = []
    for variable in variables:
        variable_nc = np.squeeze(nc.variables[variable][time_steps])
        variables_nc.append(variable_nc)
    nc.close()
        
    return variables_nc

def regrid_3D_stagvars(varnames, variables, shape):
    variables_new = []
    for i in range(0,len(variables)):
        variable = variables[i]
        if varnames[i] in ['U','V','W','PH','PB','PHB']:
            shape_var = np.shape(variable)
            if shape_var[0]>shape[0]:
                variable_new = (variable[0:-1,:,:]+variable[1::,:,:])/2
            elif shape_var[1]>shape[1]:
                variable_new = (variable[:,0:-1,:]+variable[:,1::,:])/2
            elif shape_var[2]>shape[2]:
                variable_new = (variable[:,:,0:-1]+variable[:,:,1::])/2
            variables_new.append(variable_new)
        else:
            variables_new.append(variable)
    return variables_new

def extend_mask(mask_model,psfc,k):
    indx = np.asarray(range(0,np.shape(mask_model)[0]))
    indy = np.asarray(range(0,np.shape(mask_model)[1]))
    indx,indy=np.meshgrid(indx,indy)
    mask = mask_model*0
    if len(np.shape(psfc))>=3:
        psfc = psfc[10,:,:]
    for ii in range(k,np.shape(mask)[0]-k+1):
        for jj in range(k,np.shape(mask)[1]-k+1):
            if mask_model[ii,jj]==1:
                ind_j,ind_i = np.where((np.abs(ii-indx)<=k) & (np.abs(jj-indy)<=k))
                ind_pminj,ind_pmini = np.where(psfc<80000)
                mask[ind_i,ind_j]=1
                mask[ind_pminj,ind_pmini]=1
    return mask

def nc3D_get_var(nc,var,indi,indj,shape):
    ncvar = nc.variables[var]
    variable_nc = np.zeros([np.shape(indi)[0],shape[0],np.shape(indi)[1]])
    for tt in range(0,len(indi)):
        ncvartt = regrid_3D_stagvars([var],[ncvar[tt]],shape)[0]
        for i in range(0,len(indi[tt])):
            if not np.isnan(indi[tt][i]):
                variable_nc[tt,:,i] = np.squeeze(ncvartt[:,indi[tt][i],indj[tt][i]])
            else:
                variable_nc[tt,:,i] = np.nan*np.zeros([shape[0]])
    variable_nc = np.array(variable_nc)
    return variable_nc

def read_netcdf_wrf_3D_crossview(file_nc,variables,indi,indj):

    nc = nc4.Dataset(file_nc,'r')
    shape = [len(nc.dimensions[('bottom_top')]),len(nc.dimensions[('west_east')]),len(nc.dimensions[('south_north')])]
    variables_nc = []
    for variable in variables:
        print variable
        var_nc = nc3D_get_var(nc,variable,indi,indj,shape)
        variables_nc.append(var_nc)
    nc.close()
    return variables_nc

def mask_data_2D(variables, mask):
    xmskd,ymskd = np.where(mask==1)
    variables_masked=[]
    for variable in variables:
        variable=np.ma.masked_array(variable)
        variable[xmskd,ymskd]=np.ma.masked
        variables_masked.append(variable)
    return variables_masked

def mask_data_3D(variables, mask):
    xmskd,ymskd = np.where(mask==1)
    variables_masked=[]
    for variable in variables:
        variable=np.ma.masked_array(variable)
        variable[:,xmskd,ymskd]=np.ma.masked
        variables_masked.append(variable)
    return variables_masked

def read_metgrid_intensity(met_file):
    nc = nc4.Dataset(met_file,'r')
    lon = nc.variables['XLONG_M'][0]
    lat = nc.variables['XLAT_M'][0]
    usfc = nc.variables['UU'][0,0,:,:]
    usfc = (usfc[:,0:-1]+usfc[:,1::])/2
    vsfc = nc.variables['VV'][0,0,:,:]
    vsfc = (vsfc[0:-1,:]+vsfc[1::,:])/2
    Usfc = np.sqrt(usfc**2+vsfc**2)
    psfc = nc.variables['PSFC'][0,:,:]
    landmask = nc.variables['LANDMASK'][0,:,:]
    nc.close()
    landmask = extend_mask(landmask,psfc,2)
    [Usfc,psfc] = mask_data_2D([Usfc,psfc],landmask)
    return lon,lat,Usfc,psfc

#%%

def list_sentinel_safes(list_files_sentinel,path_S1_wind):
    list_source_ncfiles = []
    for fl in list_files_sentinel:
        nc_fl = fl.split('eye/')[0]+fl.split('eye/')[-1][0:-4]+'.nc'
        nc = nc4.Dataset(nc_fl,'r')
        source_SAFEs_fl = str(nc.sourceProduct).split(', ')[1::]
        source_ncfiles_comp = []
        for SAFE in source_SAFEs_fl:
            satellite = SAFE.split('_')[0]
            prefix = SAFE.split('DV')[0]
            pol = SAFE.split('_')[1]
            year = SAFE.split('_')[4][0:4]
            if satellite == 'S1A':
                dir_1 = 'sentinel-1a'
            else:
                dir_1 = 'sentinel-1b'
            source_ncfiles_comp.extend(subprocess.check_output('find ' + path_S1_wind + dir_1 + '/L1/' + pol + '/' + prefix + '/' + year +'/*/' \
                                                             + SAFE + '/' + '*owi*', shell='True').split('\n')[0:-1])
        list_source_ncfiles.append(source_ncfiles_comp)
    return list_source_ncfiles

def list_sentinel_ncfiles(list_files_sentinel,path_S1_wind):
    list_source_ncfiles = []
    for fl in list_files_sentinel:
        satellite = fl.split('-')[0]
        pol = fl.split('-')[1]
        year = fl.split('-')[4][0:4]
        if satellite == 's1a':
            dir_1 = 'sentinel-1a'
        else:
            dir_1 = 'sentinel-1b'
        list_source_ncfiles.append(subprocess.check_output('find ' + path_S1_wind + dir_1 + '/L1/' + pol.upper() + '/' + '*GRDM*' + '/' + year +'/*/*/' \
                + fl, shell='True').split('\n')[0:-1])
    return list_source_ncfiles

def mask_boundary_s1(mask,len_appended):
    mask[-(len_appended+1),:] = 0
    mask[-len_appended,:] = 0
    return mask


def read_sentinel_slice(nc_slice):
    slice_ID = nc_slice[0].split('/')[16][0:33]+nc_slice[-1].split('/')[16][34:48]
    slice_time = slice_ID.split('_')[4]
    slice_time = datetime.datetime(int(slice_time[0:4]),int(slice_time[4:6]),int(slice_time[6:8]),int(slice_time[9:11]),int(slice_time[11:13]),int(slice_time[13:15]))
    lons_s1 = []
    lats_s1 = []
    wind_spds_s1 = []
    wind_udirs_s1 = []
    wind_vdirs_s1 = []
    for ncfile in nc_slice:        
        if ncfile == nc_slice[0]:
            nc = nc4.Dataset(ncfile,'r')
            lons_s1 = nc.variables['owiLon'][:]
            lons_s1[lons_s1<0] = lons_s1[lons_s1<0] + 360
            lats_s1 = nc.variables['owiLat'][:]
            group_inv = nc.groups['owiInversionTablesUV']
            wind_spds_s1 = group_inv.variables['owiWindSpeed_Tab_dualpol_2steps'][0,:,:]
            wind_dirs_s1 = group_inv.variables['owiWindDirection_Tab_dualpol_2steps'][0,:,:]
            wind_udirs_s1 = -np.sin(wind_dirs_s1*np.pi/180)
            wind_vdirs_s1 = -np.cos(wind_dirs_s1*np.pi/180)
            nc.close()
        else: 
            nc = nc4.Dataset(ncfile,'r')
            lon_s1 = nc.variables['owiLon'][:]
            lon_s1[lon_s1<0] = lon_s1[lon_s1<0] + 360
            lat_s1 = nc.variables['owiLat'][:]
            group_inv = nc.groups['owiInversionTablesUV']
            wind_spd_s1 = group_inv.variables['owiWindSpeed_Tab_dualpol_2steps'][0,:,:]
            wind_dir_s1 = group_inv.variables['owiWindDirection_Tab_dualpol_2steps'][0,:,:]
            u_cpt = -np.sin(wind_dir_s1*np.pi/180)
            v_cpt = -np.cos(wind_dir_s1*np.pi/180)
            nc.close()
            if np.shape(lon_s1)[1] == np.shape(lons_s1)[1]:
                lons_s1 = np.ma.concatenate((lons_s1,lon_s1),axis=0)
                lats_s1 = np.ma.concatenate((lats_s1,lat_s1),axis=0)
                wind_spds_s1 = np.ma.concatenate((wind_spds_s1,wind_spd_s1),axis=0)
                wind_udirs_s1 = np.ma.concatenate((wind_udirs_s1,u_cpt),axis=0)
                wind_vdirs_s1 = np.ma.concatenate((wind_vdirs_s1,v_cpt),axis=0)
            elif np.shape(lon_s1)[1] < np.shape(lons_s1)[1]:
                lons_s1 = np.ma.concatenate((lons_s1[:,0:np.shape(lon_s1)[1]],lon_s1),axis=0)
                lats_s1 = np.ma.concatenate((lats_s1[:,0:np.shape(lon_s1)[1]],lat_s1),axis=0)
                wind_spds_s1 = np.ma.concatenate((wind_spds_s1[:,0:np.shape(lon_s1)[1]],wind_spd_s1),axis=0)
                wind_udirs_s1 = np.ma.concatenate((wind_udirs_s1[:,0:np.shape(lon_s1)[1]],u_cpt),axis=0)
                wind_vdirs_s1 = np.ma.concatenate((wind_vdirs_s1[:,0:np.shape(lon_s1)[1]],v_cpt),axis=0)
            elif np.shape(lons_s1)[1] < np.shape(lon_s1)[1]:
                lons_s1 = np.ma.concatenate((lons_s1,lon_s1[:,0:np.shape(lons_s1)[1]]),axis=0)
                lats_s1 = np.ma.concatenate((lats_s1,lat_s1[:,0:np.shape(lons_s1)[1]]),axis=0)
                wind_spds_s1 = np.ma.concatenate((wind_spds_s1,wind_spd_s1[:,0:np.shape(lons_s1)[1]]),axis=0)
                wind_udirs_s1 = np.ma.concatenate((wind_udirs_s1,u_cpt[:,0:np.shape(lons_s1)[1]]),axis=0)
                wind_vdirs_s1 = np.ma.concatenate((wind_vdirs_s1,v_cpt[:,0:np.shape(lons_s1)[1]]),axis=0)
    
    return slice_time,slice_ID,lons_s1,lats_s1,wind_spds_s1,wind_udirs_s1,wind_vdirs_s1

def read_sentinel_slice_owi(nc_slice):
    slice_ID = nc_slice[0].split('/')[16][0:33]+nc_slice[-1].split('/')[16][34:48]
    slice_time = slice_ID.split('_')[4]
    slice_time = datetime.datetime(int(slice_time[0:4]),int(slice_time[4:6]),int(slice_time[6:8]),int(slice_time[9:11]),int(slice_time[11:13]),int(slice_time[13:15]))
    lons_s1 = []
    lats_s1 = []
    wind_spds_s1 = []
    wind_udirs_s1 = []
    wind_vdirs_s1 = []
    for ncfile in nc_slice:        
        if ncfile == nc_slice[0]:
            nc = nc4.Dataset(ncfile,'r')
            lons_s1 = nc.variables['owiLon'][:]
            lons_s1[lons_s1<0] = lons_s1[lons_s1<0] + 360
            lats_s1 = nc.variables['owiLat'][:]
            group_spd = nc.groups['owiInversionTables_UV']
            wind_spds_s1 = group_spd.variables['owiWindSpeed_Tab_dualpol_2steps'][0,:,:]
            group_prepro = nc.groups['owiPreProcessing']
            wind_dirs_s1 = group_prepro.variables['estimWindDir_2_cross'][:,:]
            masks_htrgn_s1 = group_prepro.variables['FilterBinary_2_cross'][:,:]
            nc.close()
        else: 
            nc = nc4.Dataset(ncfile,'r')
            lon_s1 = nc.variables['owiLon'][:]
            lon_s1[lon_s1<0] = lon_s1[lon_s1<0] + 360
            lat_s1 = nc.variables['owiLat'][:]
            group_spd = nc.groups['owiInversionTables_UV']
            wind_spd_s1 = group_spd.variables['owiWindSpeed_Tab_dualpol_2steps'][0,:,:]
            group_prepro = nc.groups['owiPreProcessing']
            wind_dir_s1 = group_prepro.variables['estimWindDir_2_cross'][:,:]
            mask_htrgn_s1 = group_prepro.variables['FilterBinary_2_cross'][:,:]
            nc.close()
            if np.shape(lon_s1)[1] == np.shape(lons_s1)[1]:
                lons_s1 = np.ma.concatenate((lons_s1,lon_s1),axis=0)
                lats_s1 = np.ma.concatenate((lats_s1,lat_s1),axis=0)
                wind_spds_s1 = np.ma.concatenate((wind_spds_s1,wind_spd_s1),axis=0)
                wind_dirs_s1 = np.ma.concatenate((wind_dirs_s1,wind_dir_s1),axis=0)
                masks_htrgn_s1 = np.ma.concatenate((masks_htrgn_s1,mask_htrgn_s1),axis=0)
                masks_htrgn_s1 = mask_boundary_s1(masks_htrgn_s1,np.shape(lon_s1)[0])
            elif np.shape(lon_s1)[1] < np.shape(lons_s1)[1]:
                lons_s1 = np.ma.concatenate((lons_s1[:,0:np.shape(lon_s1)[1]],lon_s1),axis=0)
                lats_s1 = np.ma.concatenate((lats_s1[:,0:np.shape(lon_s1)[1]],lat_s1),axis=0)
                wind_spds_s1 = np.ma.concatenate((wind_spds_s1[:,0:np.shape(lon_s1)[1]],wind_spd_s1),axis=0)
                wind_dirs_s1 = np.ma.concatenate((wind_dirs_s1[:,0:np.shape(lon_s1)[1]],wind_dir_s1),axis=0)
                masks_htrgn_s1 = np.ma.concatenate((masks_htrgn_s1[:,0:np.shape(lon_s1)[1]],mask_htrgn_s1),axis=0)
                masks_htrgn_s1 = mask_boundary_s1(masks_htrgn_s1,np.shape(lon_s1)[0])
            elif np.shape(lons_s1)[1] < np.shape(lon_s1)[1]:
                lons_s1 = np.ma.concatenate((lons_s1,lon_s1[:,0:np.shape(lons_s1)[1]]),axis=0)
                lats_s1 = np.ma.concatenate((lats_s1,lat_s1[:,0:np.shape(lons_s1)[1]]),axis=0)
                wind_spds_s1 = np.ma.concatenate((wind_spds_s1,wind_spd_s1[:,0:np.shape(lons_s1)[1]]),axis=0)
                wind_dirs_s1 = np.ma.concatenate((wind_dirs_s1,wind_dir_s1[:,0:np.shape(lons_s1)[1]]),axis=0)
                masks_htrgn_s1 = np.ma.concatenate((masks_htrgn_s1,mask_htrgn_s1[:,0:np.shape(lons_s1)[1]]),axis=0)
                masks_htrgn_s1 = mask_boundary_s1(masks_htrgn_s1,np.shape(lon_s1)[0])
    wind_udirs_s1,wind_vdirs_s1 = winddir_sense(lons_s1,lats_s1,wind_spds_s1,wind_dirs_s1)

    return slice_time,slice_ID,lons_s1,lats_s1,wind_spds_s1,wind_udirs_s1,wind_vdirs_s1,1-masks_htrgn_s1


def read_sentinel_uv_processed(ncfile):
    nc = nc4.Dataset(ncfile,'r')
    lon = nc.variables['lon'][:]
    lon[lon<0] = lon[lon<0]+360
    lat = nc.variables['lat'][:]
    U = nc.variables['U'][:]
    V = nc.variables['V'][:]
    nc.close()
    return lon,lat,U,V

def read_netcdf_radiometer(ncfile,data_type):
    if data_type == 'AMSR-2 (JAXA)':
        nc = nc4.Dataset(ncfile.split('\n')[0], 'r')
        date = ncfile.split('/')[-1].split('-')[0]
        date = datetime.datetime.strptime(date,'%Y%m%d%H%M%S')
        lats=nc.variables['lat'][:]
        lons=nc.variables['lon'][:]
        lons[lons<0]=lons[lons<0]+360
        wind = nc.variables['wind_speed'][0]
    elif data_type == 'AMSR-2 (SOLAB)':
        nc = nc4.Dataset(ncfile.split('\n')[0], 'r')
        date = ncfile.split('/')[-1][18:33]
        date = datetime.datetime.strptime(date,'%Y%m%d_%H%M%S')
        lats = nc.variables['latitude'][:]
        lons = nc.variables['longitude'][:]
        lons[lons<0] = lons[lons<0]+360
        wind = nc.variables['wind_speed_hf'][:]
    elif data_type == 'ASCAT':
        nc = nc4.Dataset(ncfile.split('\n')[0], 'r')
        date = ncfile.split('/')[-1][6:21]
        date = datetime.datetime.strptime(date,'%Y%m%d_%H%M%S')
        lats = nc.variables['lat'][:][:]
        lons = nc.variables['lon'][:][:]
        lons[lons<0] = lons[lons<0]+360
        wind = nc.variables['wind_speed'][:][:]
    elif data_type == 'SMAP':
        nc=nc4.Dataset(ncfile.split('\n')[0], 'r')
        date = ncfile.split('/')[-1][20:30]
        date = datetime.datetime.strptime(date,'%Y_%m_%d')
        lats=nc.variables['lat'][:]
        lons=nc.variables['lon'][:]
        wind_asc=nc.variables['wind'][:,:,0]
        wind_desc=nc.variables['wind'][:,:,1]
        wind_asc = wind_asc*100
        wind_desc = wind_desc*100
        #wind_asc = wind_asc.data
        #wind_asc[wind_asc==-9999] = np.nan
        #wind_asc = wind_asc*0.01
        #wind_desc = wind_desc.data
        #wind_desc[wind_desc==-9999] = np.nan
        #wind_desc = wind_desc*0.01
        lons,lats=np.meshgrid(lons,lats)
#        mask = np.zeros(np.shape(wind_asc))
#        mask[np.where(wind_asc==np.nan)]=1
#        [wind_asc] = mask_data_2D([wind_asc],mask)
#        mask = np.zeros(np.shape(wind_desc))
#        mask[np.where(wind_desc==np.nan)]=1
#        [wind_desc] = mask_data_2D([wind_desc],mask)
        wind = [wind_asc,wind_desc]
    return lons,lats,wind,date

def read_netcdf_imerg(imerg_file):
    date = imerg_file.split('/')[-1].split('.')[4][0:16]
    date = datetime.datetime.strptime(date,'%Y%m%d-S%H%M%S')
    nc = nc4.Dataset(imerg_file, 'r')
    grd = nc.groups['Grid']
    latitude = grd.variables['lat'][:]
    longitude = grd.variables['lon'][:]
    lon,lat = np.meshgrid(longitude,latitude)
    lon[lon<=0]=lon[lon<=0]+360
    precip = grd.variables['precipitationCal'][:]
    precip = np.transpose(precip)*24
    nc.close()
    return date,lon,lat,precip

def read_netcdf_GPM(file_GPM):
    yy = file_GPM.split('/')[-1].split('.')[4][0:4]
    mm = file_GPM.split('/')[-1].split('.')[4][4:6]
    dd = file_GPM.split('/')[-1].split('.')[4][6:8]
    time_gpm = file_GPM.split('/')[-1].split('.')[4][10:16]
    date_t = datetime.datetime(int(yy),int(mm),int(dd),int(time_gpm[0:2]),int(time_gpm[2:4]),int(time_gpm[4:6]))
    print datetime.datetime.strftime(date_t,'%d/%m/%y, %H:%M:%S')
    nc = nc4.Dataset(file_GPM,'r')
    NS = nc.groups['NS']
    lats = NS.variables['Latitude'][:]
    lons = NS.variables['Longitude'][:]
    lons[lons<0] = lons[lons<0]+360
    precipTotRate = NS.variables['precipTotRate'][:]
    precipTotRate.mask[np.where(precipTotRate<0)]=True
    sfcrngbin = NS.groups['Input'].variables['surfaceRangeBin'][:]
    loczenangle = NS.groups['Input'].variables['localZenithAngle'][:]*np.pi/180
    bins = np.arange(0,np.shape(precipTotRate)[2])
    alti = np.ma.zeros(np.shape(precipTotRate))
    for i in range(0,len(bins)):
        alti[:,:,i] = (sfcrngbin[:]-bins[i])*250*np.cos(loczenangle[:])
    nc.close()
    return date_t, lats, lons, precipTotRate, alti

def collect_odyssea(date_beg,date_end,poly):
    path = '/home/cerdata/provider/ghrsst/satellite/l4/glob/odyssea-nrt/data/'
    list_files=[]
    nb_days_beg = (date_beg-datetime.datetime(date_beg.year,1,1)).days+1
    nb_days_end = (date_end-datetime.datetime(date_end.year,1,1)).days+1
    for i in range(nb_days_beg, nb_days_end+1):
        if os.path.isdir(path+str(date_beg.year)+'/'+'{:03}'.format(i)):
            list_files_tot=subprocess.check_output('find '+path+str(date_beg.year)+'/'+'{:03}'.format(i)+'/*.nc',shell = 'True').split('\n')[0:-1]
            for name in list_files_tot:
                list_files.append(name)
        else:
            list_files.append([])
    return list_files