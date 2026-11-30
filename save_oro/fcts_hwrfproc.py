#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Feb  7 10:34:31 2023

@author: lvinour
"""
import numpy as np
#import netCDF4 as nc4
#import colormap
# import matplotlib as mpl

def subsamp_d3D(dxar,z=0,zvect=[]):
    if type(z)==np.int:
        return dxar.isel(isobaricInhPa=z)
    else:
        return dxar.isel(isobaricInhPa=np.abs(zvect-z).argmin())
    
# def open_netcdf_to_dict(fl,print_b=True):
#     dict_out = {}
#     nc = nc4.Dataset(fl)
#     for vname in list(nc.variables.keys()):
#         if print_b:
#             print(vname)
#         dict_out[vname]=nc.variables[vname][:].squeeze()
#     return dict_out

# def make_cmap(color_names):
#     R = []
#     G = []
#     B = []
#     for col in color_names:
#         R.append(mpl.colors.to_rgba(col)[0])
#         G.append(mpl.colors.to_rgba(col)[1])
#         B.append(mpl.colors.to_rgba(col)[2])
#     dict_colors = {'red':R,'green':G,'blue':B}
#     c = colormap.Colormap()
#     cmap = c.cmap(dict_colors)
#     return cmap

def haversine(lon1,lat1,lon2,lat2):

    """
    Calculate the great circle distance between two points 
    on the earth (specified in decimal degrees)
    """
    # convert decimal degrees to radians 
    [lon1, lat1, lon2, lat2] = [np.radians(lon1), np.radians(lat1), np.radians(lon2), np.radians(lat2)]

    # haversine formula 
    dlon = lon2 - lon1 
    dlat = lat2 - lat1 
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a)) 
    r = 6371 # Radius of earth in kilometers. Use 3956 for miles

    return c * r