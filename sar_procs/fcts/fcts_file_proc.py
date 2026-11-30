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