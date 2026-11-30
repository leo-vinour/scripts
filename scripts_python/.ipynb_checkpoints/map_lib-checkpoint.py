#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Feb  8 11:24:01 2023

@author: lvinour
"""
import numpy as np
from mpl_toolkits.basemap import Basemap

def def_map(lon,lat,lon_spc,lat_spc,ax=None):
    map = Basemap(projection = 'merc',llcrnrlon = np.nanmin(lon)-lon_spc,llcrnrlat = np.nanmin(lat)-lat_spc,urcrnrlon = np.nanmax(lon)+lon_spc,urcrnrlat \
                  = np.nanmax(lat)+lat_spc,resolution='l',ax=ax)
    return map
