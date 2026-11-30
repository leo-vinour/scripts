#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Wed May  5 16:31:31 2021

@author: lvinour
"""

import numpy as np
import scipy as scp
from basic_functions import haversine,tonan_outliers

class WF(object):
    lon=[]
    lat=[]
    wind_speed=[]
    dict_vars = {}
    
    def __init__(self, lon, lat, wind_speed):
        self.dx = tonan_outliers(np.concatenate((haversine(lon[0:-1],lat[0:-1],lon[1::],lat[1::]),[haversine(lon[-2],lat[-2],lon[-1],lat[-1])]),axis=0),m=100)
        self.dy = tonan_outliers(np.concatenate((haversine(lon[:,0:-1],lat[:,0:-1],lon[:,1::],lat[:,1::]),np.transpose([haversine(lon[:,-2],lat[:,-2],lon[:,-1],lat[:,-1])])),axis=1),m=100)
        self.mask = wind_speed.mask
        self.lon = lon
        self.lat = lat
        self.wind_speed = wind_speed
    
    def add_vars(self,dict_vars):
        for var in dict_vars.keys():
            setattr(self,var,dict_vars[var])
    

def make_wind_field(lon,lat,wind_speed,addvars=[]):
    
    wind_field = WF(lon,lat,wind_speed)
    if addvars!=[]:
        wind_field.add_vars(addvars)

    return wind_field

def spectreT(var):
     return np.conj(var[0]) * var[0]

def spectreV(var):
     return np.conj(var[0]) * var[0] + np.conj(var[1]) * var[1]
    
def spectreC(var):
     return np.real(np.conj(var[2])*var[0]) + np.real(np.conj(var[3])*var[1])

# perio = periodogram(vin, fs=1./ddim, window=None, nfft=None, detrend=None, return_onesided=False, scaling='spectrum', axis=dim)

def spectre1D(vin, dim=-1, ddim=1., detrend=None, periodise=None):
    """vin: variable list [u1] or [u1, v1, u2, v2]
       dim: dimension on which to perform the spectrum
       ddim: delta between points along the dimension dim"""

    v_fft = []
    for _i,_v in enumerate(vin):
        if detrend: _v = detrending(_v, dim=dim)
        if periodise=='windowing': _v = windowing(_v, dim=dim)
        elif periodise=='mirroring': _v = mirroring(_v, dim=dim)
            
        v_fft.append(np.fft.rfft(_v, n=None, axis=dim, norm=None))

    if len(vin)==1: spec_type=spectreT(v_fft)
    elif len(vin)==2: spec_type=spectreV(v_fft)
    elif len(vin)==4: spec_type=spectreC(v_fft)
    else: print('error: bad number of variables in var list'), exit()

    nspec = np.shape(vin[0])[dim]    
    spec = 1./nspec**2 * spec_type
    freqspec = np.fft.rfftfreq(nspec,d=ddim)
    
    return freqspec, spec

def detrending(vin, dim=-1):
    vout = vin - np.nanmean(vin, axis=dim, keepdims=True)
    return vout
    
def windowing(vin, alpha=0.5, dim=-1):
    # move the dimension we want to work on at the end
    vtmp = np.moveaxis(vin, dim, -1)
    # define tukeywin for this dimension
    mywin = scp.signal.tukey(np.shape(vin)[dim], alpha=alpha, sym=False)
    # apply tukeywin on my temporary variable
    vtmp = vtmp * np.broadcast_to(mywin, vtmp.shape)
    # move back the dimensions in the right order
    vout = np.moveaxis(vtmp, -1, dim)
    return vout

def mirroring(vin, dim=-1):
    vout = np.concatenate((vin, np.flip(vin, dim)), axis=dim)
    return vout

def extract_nomask_segments_indices(mask, masked_val=1, **kwargs):
    
    if mask.ndim != 1 : print('error: mask entry should have 1 dimension only'); exit()
    
    # create a temporary var representing the mask where masked values are equal to 1
    if masked_val==1: var = mask.copy()
    elif masked_val==0: var = mask*(-1)+1
    
    ind_mask = np.where(var==0)[0]
    indseg = np.where(np.diff(ind_mask) !=1)[0]
    seg = np.array_split(ind_mask,indseg+1)

    return seg, len(seg)

def compute_spec_on_segments(specdim, simu, vin):
    vin_tmp = []
    if specdim=='meridional': 
        mask = np.moveaxis(simu.mask, 0, -1)
        dspec = np.moveaxis(simu.dy, 0, -1)
        for myvar in vin:
            vin_tmp.append(np.moveaxis(getattr(simu, myvar),0,-1))
    if specdim=='zonal' or specdim=='temporal': 
        mask = simu.mask
        dspec = simu.dx
        for myvar in vin:
            vin_tmp.append(getattr(simu, myvar))    
            
    k_allseg = []
    s_allseg = []
    ind_allseg = []
    len_allseg = []
    # loop on other dimension
    for _j in np.arange(np.shape(mask)[0]):
        indseg, nseg = extract_nomask_segments_indices(mask[_j,:], masked_val=1)
        if len(indseg[0]) !=0:
            for _n in np.arange(nseg):                
                # EXTRACTING VARS ON GIVEN INDICES
                vout = []
                for myvar in vin_tmp:
                    vout.append(myvar[_j, indseg[_n]])
                # COMPUTING SPECTRUM FOR SEGMENT
                if specdim=='temporal':
                    # to check if ok in temporal
                    k_seg, s_seg = spectre1D(vout, dim=0, ddim=5*24*3600, detrend=1, periodise='windowing')
                    k_allseg.append(k_seg)
                    s_allseg.append(s_seg)
                    len_allseg.append(len(vout)*5*24*3600)
                else:
                    k_seg, s_seg = spectre1D(vout, dim=-1, ddim=np.mean(dspec[_j,indseg[_n]]), detrend=1, periodise='windowing')
                    k_allseg.append(k_seg*2*np.pi)
                    s_allseg.append(s_seg)
                    #s_allseg.append(np.mean(s_seg,0))
                    ind_allseg.append(_j)
                    len_allseg.append(len(vout)*np.mean(dspec[_j,indseg[_n]]))
    
    return k_allseg, s_allseg, ind_allseg, len_allseg
