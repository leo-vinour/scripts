#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Tue Jul  7 11:25:59 2020

@author: lvinour
"""
import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
import numpy as np
import datetime
import os
import netCDF4 as nc4
import xarray as xr
import parse
import fcts_image_proc as imgproc

def get_dspol_hwrf(img):
    dsx = xr.Dataset()
    date = '_'.join(os.path.split(img)[-1].split('_')[0:2])
    wrf_dict = xr.open_dataset(img)
    dsx['r'] = ('r',wrf_dict.isel(t=0).r.data,{'units':'km','long_name':'Radius'})
    dsx['az'] = ('az',wrf_dict.isel(t=0).az.data,{'units':'degrees','long_name':'Azimuth'})
    dsx['lon'] = (('r','az'),wrf_dict.isel(t=0).LON.data,{'units':'degrees east','long_name':'Longitude'})
    dsx['lat'] = (('r','az'),wrf_dict.isel(t=0).LAT.data,{'units':'degrees north','long_name':'Latitude'})
    dsx['dir_trck'] = ('info',[wrf_dict.isel(t=0).dir_trck.data],{'units':'degrees north from east','long_name':'TC heading direction'})
    dsx['wind'] = (('r','az'),np.sqrt(wrf_dict.U**2+wrf_dict.V**2).isel(t=0).data,{'units':'m/s','long_name':'Wind Speed'})
    dsx['lon_eye'] = ('info',[float(wrf_dict.isel(t=0).lonc.data)],{'long_name':'TC center longitude'})
    dsx['lat_eye'] = ('info',[float(wrf_dict.isel(t=0).latc.data)],{'long_name':'TC center latitude'})
    dsx['rimw'] = dsx.r.isel(r=dsx.wind.mean(dim='az').argmax())

    dsx['uu'] = (('r','az'),(wrf_dict.U/dsx.wind).data.squeeze(),{'long_name':'Zonal wind streak component'})
    dsx['vv'] = (('r','az'),(wrf_dict.V/dsx.wind).data.squeeze(),{'long_name':'Meridional wind streak component'})
    dsx['dist_eye_border'] = ('info',[imgproc.comp_dist_pnt_border(dsx.lon.data,dsx.lat.data,dsx.wind.to_masked_array(),dsx.lon_eye.data,dsx.lat_eye.data)],{'unit':'km','long_name':'distance between TC center and image border'})
    dsx = dsx.dropna(dim='r',subset=["lon"])
    outname = os.path.split(img)[-1].split('.nc')[0]
    
    cndqual = ((dsx.wind.max()>33.)&(dsx.wind.mean(dim='az').argmax()!=0.))
    return date,dsx,outname,cndqual

def get_dspol_wrf(img):
    dsx = xr.Dataset()
    date = '_'.join(os.path.split(img)[-1].split('_')[1:3])
    wrf_dict = xr.open_dataset(img)
    wrf_dict = wrf_dict.expand_dims('t')
    wrf_dict['t'] = wrf_dict.dates
    dsx['r'] = ('r',wrf_dict.isel(t=0).r.data,{'units':'km','long_name':'Radius'})
    dsx['az'] = ('az',wrf_dict.isel(t=0).az.data,{'units':'degrees','long_name':'Azimuth'})
    dsx['lon'] = (('r','az'),wrf_dict.isel(t=0).LON_pol.data,{'units':'degrees east','long_name':'Longitude'})
    dsx['lat'] = (('r','az'),wrf_dict.isel(t=0).LAT_pol.data,{'units':'degrees north','long_name':'Latitude'})
    dsx['dir_trck'] = ('info',[wrf_dict.isel(t=0).dir_trck.data],{'units':'degrees north from east','long_name':'TC heading direction'})
    dsx['wind'] = (('r','az'),np.sqrt(wrf_dict.U_pol**2+wrf_dict.V_pol**2).isel(t=0).data,{'units':'m/s','long_name':'Wind Speed'})
    dsx['lon_eye'] = ('info',[float(wrf_dict.isel(t=0).lonc.data)],{'long_name':'TC center longitude'})
    dsx['lat_eye'] = ('info',[float(wrf_dict.isel(t=0).latc.data)],{'long_name':'TC center latitude'})
    dsx['rimw'] = dsx.r.isel(r=dsx.wind.mean(dim='az').argmax())

    dsx['uu'] = (('r','az'),(wrf_dict.U_pol/dsx.wind).data.squeeze(),{'long_name':'Zonal wind streak component'})
    dsx['vv'] = (('r','az'),(wrf_dict.V_pol/dsx.wind).data.squeeze(),{'long_name':'Meridional wind streak component'})
    dsx['dist_eye_border'] = ('info',[imgproc.comp_dist_pnt_border(dsx.lon.data,dsx.lat.data,dsx.wind.to_masked_array(),dsx.lon_eye.data,dsx.lat_eye.data)],{'unit':'km','long_name':'distance between TC center and image border'})
    dsx = dsx.dropna(dim='r',subset=["lon"])
    outname = os.path.split(img)[-1].split('.nc')[0]

    cndqual = ((dsx.wind.max()>33.)&(dsx.wind.mean(dim='az').argmax()!=0.))
    return date,dsx,outname,cndqual

def get_dspol_sar(img):
    
    date = os.path.split(img)[-1].split('-')[4]
    sar_dict = xr.open_dataset(img)
    dsx = xr.Dataset()
    dsx['r'] = ('r',sar_dict.isel(time=0).rad.data/1000.,{'units':'km','long_name':'Radius'})
    dsx['az'] = ('az',sar_dict.isel(time=0).theta.data,{'units':'degrees','long_name':'Azimuth'})
    dsx['lon'] = (('r','az'),sar_dict.isel(time=0).lon.data,{'units':'degrees east','long_name':'Longitude'})
    dsx['lat'] = (('r','az'),sar_dict.isel(time=0).lat.data,{'units':'degrees north','long_name':'Latitude'})
    dsx['dir_trck'] = ('info',[sar_dict.isel(time=0).rotation_angle.data],{'units':'degrees north from east','long_name':'TC heading direction'})
    dsx['wind'] = (('r','az'),sar_dict.isel(time=0).wind_speed.data,{'units':'m/s','long_name':'Wind Speed'})
    dsx['u_al'] = (('r','az'),sar_dict.along_wind_streaks_orientation_component.isel(time=0).data,{'units':'None','long_name':'Along track wind streak orientation'})
    dsx['u_ac'] = (('r','az'),sar_dict.across_wind_streaks_orientation_component.isel(time=0).data,{'units':'None','long_name':'Across track wind streak orientation'})
    dsx['u_r'] = (('r','az'),sar_dict.radial_wind_streaks_orientation_component.isel(time=0).data,{'units':'None','long_name':'Radial wind streak orientation'})
    dsx['u_t'] = (('r','az'),sar_dict.tangential_wind_streaks_orientation_component.isel(time=0).data,{'units':'None','long_name':'Tangential wind streak orientation'})
    dsx['lon_eye'] = ('info',[np.array(list(parse.parse('POINT ({} {})',str(sar_dict.eye_center.data)))).astype(np.float64)[0]],{'long_name':'TC center longitude'})
    dsx['lat_eye'] = ('info',[np.array(list(parse.parse('POINT ({} {})',str(sar_dict.eye_center.data)))).astype(np.float64)[1]],{'long_name':'TC center latitude'})
    dsx['rimw'] = dsx.r.isel(r=dsx.wind.mean(dim='az').argmax())
    dsx['uu'] = (('r','az'),(dsx.u_ac*np.cos(dsx.dir_trck*np.pi/180)-dsx.u_al*np.sin(dsx.dir_trck*np.pi/180)).data.squeeze(),{'long_name':'Zonal wind streak component'})
    dsx['vv'] = (('r','az'),(np.sign(dsx.lat)*(dsx.u_al*np.cos(dsx.dir_trck*np.pi/180)+dsx.u_ac*np.sin(dsx.dir_trck*np.pi/180))).data.squeeze(),{'long_name':'Meridional wind streak component'})
    dsx['dist_eye_border'] = ('info',[imgproc.comp_dist_pnt_border(dsx.lon.data,dsx.lat.data,dsx.wind.to_masked_array(),dsx.lon_eye.data,dsx.lat_eye.data)],{'unit':'km','long_name':'distance between TC center and image border'})
    vars_pol = ['r','az','lon','lat','wind','uu','vv','lon_eye','lat_eye','dir_trck','rimw','dist_eye_border']
    dsx = dsx[vars_pol]
    outname = os.path.split(img)[-1][-1].split('.nc')[0]
    cndqual = ((dsx.wind.max()>33.)&(dsx.wind.mean(dim='az').argmax(dim='r')!=0.))
    #(sar_dict.center_quality_flag>=0)&(sar_dict.center_quality_flag<=2.)&
    return date,dsx,outname,cndqual

def generate_output_file_netcdf(dict_data,outpath,file_name,short_name):
    
    if not os.path.isdir(outpath+file_name):
        os.system('mkdir -p '+outpath)
    if os.path.isfile(outpath+'/'+short_name+'_'+file_name+'.nc'):
        os.system('rm '+outpath+'/'+short_name+'_'+file_name+'.nc')
    dataset = nc4.Dataset(outpath+'/'+short_name+'_'+file_name+'.nc','w')
    dims_created = []
    dataset.createDimension('Time',None)
    for i in range(0,len(dict_data)):
    
        vals = dict_data[list(dict_data.keys())[i]]
        if type(vals)==list:
            vals = np.ma.array(vals)
        if len(np.shape(vals))>0:
            dtype_raw = vals.dtype
            if dtype_raw==np.ndarray:
                dtype_raw = vals.dtype
            vals_in  = vals
            while dtype_raw==np.dtype('O'):
                vals_in = vals_in[0]
                dtype_raw = type(vals_in)
                if dtype_raw==datetime.datetime:
                    vals_in = np.array([datetime.datetime.strftime(tt,'%Y/%m/%d-%H:%M:%S') for tt in vals])
                    dtype_raw = 'S20'
            if dtype_raw==np.dtype('<U'):
                dtype_raw = 'S20'
            dim = vals.shape
        else:
            dim = [1]
            if ('string' in str(type(vals)))|('unicode' in str(type(vals))):
                dtype_raw = 'S12'
            elif type(vals)==datetime.datetime:
                vals = datetime.datetime.strftime(vals,'%Y/%m/%d-%H:%M:%S')
                dtype_raw = 'S20'
            else:    
                dtype_raw = type(vals)
            vals = vals
        dims_var = ['Time']
        for d in dim:
            if not 'dimlen_'+str(d) in dims_var:
                dims_var.append('dimlen_'+str(d))
                if not 'dimlen_'+str(d) in dims_created:
                    dataset.createDimension('dimlen_'+str(d),d)
                    dims_created.append('dimlen_'+str(d))     
            else:
                dims_var.append('dimlen_'+str(d)+'_b')
                if not 'dimlen_'+str(d)+'_b' in dims_created:
                    dataset.createDimension('dimlen_'+str(d)+'_b',d)
                    dims_created.append('dimlen_'+str(d)+'_b')
        dat = dataset.createVariable(list(dict_data.keys())[i],dtype_raw,dims_var)
        if len(np.shape(vals))>0:
    #            print(list(dict_data.columns)[i])
            if not 'S' in str(dtype_raw):
                dat[:] = np.ma.array([vals],dtype=dtype_raw)
            else:
                dat[:] = np.array([vals],dtype=dtype_raw)
        else:
            dat[0,0] = vals
    dataset.close()

def extract_vars_from_nclist(list_imgs,inds,vlist):
    nc = nc4.Dataset(list_imgs[0],'r')
    if len(np.shape(nc.variables[vlist[0]][:].squeeze()))>0:
        arr_list = np.ma.zeros(np.concatenate(((len(vlist),len(inds)),np.shape(nc.variables[vlist[0]][:].squeeze()))))
        arr_list.mask = arr_list*0.
    else:
        arr_list = np.ma.zeros((len(vlist),len(inds)))
        arr_list.mask = arr_list*0.
    for ii in range(0,len(inds)):
        ifl = inds[ii]
        nc = nc4.Dataset(list_imgs[ifl],'r')
        for v in range(0,len(vlist)):
            arr_list[v,ii] = nc.variables[vlist[v]][:].squeeze()
    dct_vars = dict(zip(vlist,arr_list))
    return dct_vars
    
def generate_output_file_netcdf_flat(dict_data,outpath,file_name,short_name):
    
    if not os.path.isdir(outpath+file_name):
        os.system('mkdir -p '+outpath)
    if os.path.isfile(outpath+'/'+short_name+'_'+file_name+'.nc'):
        os.system('rm '+outpath+'/'+short_name+'_'+file_name+'.nc')
    dataset = nc4.Dataset(outpath+'/'+short_name+'_'+file_name+'.nc','w')
    dataset.createDimension('Time',None)
    for i in range(0,len(dict_data)):
    
        vals = dict_data[list(dict_data.keys())[i]]
        if type(vals)==list:
            vals = np.ma.array(vals)
        if len(np.shape(vals))>0:
            dtype_raw = vals.dtype
            if dtype_raw==np.ndarray:
                dtype_raw = vals.dtype
            vals_in  = vals
            while dtype_raw==np.dtype('O'):
                vals_in = vals_in[0]
                dtype_raw = type(vals_in)
                if dtype_raw==datetime.datetime:
                    vals_in = np.array([datetime.datetime.strftime(tt,'%Y/%m/%d-%H:%M:%S') for tt in vals])
                    dtype_raw = 'S20'
            if dtype_raw==np.dtype('<U'):
                dtype_raw = 'S20'
        else:
            if ('string' in str(type(vals)))|('unicode' in str(type(vals))):
                dtype_raw = 'S12'
            elif type(vals)==datetime.datetime:
                vals = datetime.datetime.strftime(vals,'%Y/%m/%d-%H:%M:%S')
                dtype_raw = 'S20'
            else:    
                dtype_raw = type(vals)
            vals = vals
        dims_var = ['Time']
        dat = dataset.createVariable(list(dict_data.keys())[i],dtype_raw,dims_var)
        if len(np.shape(vals))>0:
    #            print(list(dict_data.columns)[i])
            if not 'S' in str(dtype_raw):
                dat[:] = np.ma.array(vals,dtype=dtype_raw)
            else:
                dat[:] = np.array(vals,dtype=dtype_raw)
        else:
            dat[0,0] = vals
    dataset.close()


def open_netcdf_to_dict(fl,print_b=True):
    dict_out = {}
    nc = nc4.Dataset(fl)
    for vname in list(nc.variables.keys()):
        if print_b:
            print(vname)
        dict_out[vname]=nc.variables[vname][:].squeeze()
    return dict_out