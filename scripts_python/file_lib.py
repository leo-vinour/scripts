#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Feb  8 11:21:50 2023

@author: lvinour
"""
import os
import numpy as np
import netCDF4 as nc4


def open_netcdf_to_dict(fl,print_b=True):
    dict_out = {}
    nc = nc4.Dataset(fl)
    for vname in list(nc.variables.keys()):
        if print_b:
            print(vname)
        dict_out[vname]=nc.variables[vname][:].squeeze()
    return dict_out

def generate_output_file_netcdf(dict_data,outpath,file_name,short_name):

    if not os.path.isdir(outpath+file_name):
        os.system('mkdir -p '+outpath+file_name)
    if os.path.isfile(outpath+file_name+'/'+short_name+'_'+file_name+'.nc'):
        os.system('rm '+outpath+file_name+'/'+short_name+'_'+file_name+'.nc')
    dataset = nc4.Dataset(outpath+file_name+'/'+short_name+'_'+file_name+'.nc','w')
    dims_created = []
    dataset.createDimension('Time',None)
    for i in range(0,len(list(dict_data.columns))):
        
        vals = dict_data.values[0][np.array(list(dict_data.columns))==dict_data.columns[i]][0]
        if type(vals)==list:
            vals = np.ma.array(vals)
        if len(np.shape(vals))>0:
            dtype_raw = vals.dtype
            if dtype_raw==np.dtype('O'):
                dtype_raw = type(vals[0])
            if dtype_raw==np.dtype('<U'):
                dtype_raw = 'S20'
            dim = vals.shape
        else:
            dim = [1]
            if ('string' in str(type(vals)))|('unicode' in str(type(vals))):
                dtype_raw = 'S12'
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
        dat = dataset.createVariable(dict_data.columns[i],dtype_raw,dims_var)
        if len(np.shape(vals))>0:
#            print(list(dict_data.columns)[i])
            if not 'S' in str(dtype_raw):
                dat[:] = np.ma.array([vals],dtype=dtype_raw)
            else:
                dat[:] = np.array([vals],dtype=dtype_raw)
        else:
            dat[0,0] = vals
    dataset.close()
    
def dict_to_netcdf(dict_data,outpath,file_name,short_name):

    if not os.path.isdir(outpath+file_name):
        os.system('mkdir -p '+outpath+file_name)
    if os.path.isfile(outpath+file_name+'/'+short_name+'_'+file_name+'.nc'):
        os.system('rm '+outpath+file_name+'/'+short_name+'_'+file_name+'.nc')
    dataset = nc4.Dataset(outpath+file_name+'/'+short_name+'_'+file_name+'.nc','w')
    dims_created = []
    dataset.createDimension('Time',None)
    for i in range(0,len(list(dict_data.keys()))):
    
        vals = dict_data[list(dict_data.keys())[i]]
        if type(vals)==list:
            vals = np.ma.array(vals)
        if len(np.shape(vals))>0:
            dtype_raw = vals.dtype
            if dtype_raw==np.dtype('O'):
                dtype_raw = type(vals[0])
                if len(np.shape(vals))>1:
                    dtype_raw = type(vals[0,0])
            if dtype_raw==np.dtype('<U'):
                dtype_raw = 'S80'
                if len(np.shape(vals))>1:
                    dtype_raw = type(vals[0,0])
            dim = vals.shape
        else:
            dim = [1]
            if ('string' in str(type(vals)))|('unicode' in str(type(vals))):
                dtype_raw = 'S80'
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
            if not (('S' in str(dtype_raw))|('U' in str(dtype_raw))):
                dat[:] = np.ma.array([vals],mask=np.array([vals])*0,dtype=dtype_raw)
            else:
                dat[:] = np.array([vals],dtype=dtype_raw)
        else:
            dat[0,0] = vals
    dataset.close()
    
    