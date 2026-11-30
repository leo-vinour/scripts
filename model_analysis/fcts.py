#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Fri Apr  8 11:21:43 2022

@author: lvinour
"""

import netCDF4 as nc4
import datetime
import numpy as np
import colormap
import matplotlib as mpl



def vort_div_wrf(lon,lat,u,v):
    dvdx = (v[:,1::]-v[:,0:-1:])/(1000*haversine(lon[:,1::],lat[:,1::],lon[:,0:-1:],lat[:,0:-1:]))
    dudy = (u[1::,:]-u[0:-1:,:])/(1000*haversine(lon[1::,:],lat[1::,:],lon[0:-1:,:],lat[0:-1:,:]))
    dudx = (u[:,1::]-u[:,0:-1:])/(1000*haversine(lon[:,1::],lat[:,1::],lon[:,0:-1:],lat[:,0:-1:]))
    dvdy = (v[1::,:]-v[0:-1:,:])/(1000*haversine(lon[1::,:],lat[1::,:],lon[0:-1:,:],lat[0:-1:,:]))
    
    dvdx = np.ma.hstack((dvdx,dvdx[:,-1:]))
    dudy = np.ma.vstack((dudy,dudy[-1:,:]))
    dudx = np.ma.hstack((dudx,dudx[:,-1:]))
    dvdy = np.ma.vstack((dvdy,dvdy[-1:,:]))
    
    vort = dvdx-dudy
    div = dudx+dvdy
    return vort,div


def open_WRF_file(ncfile,date=[],addvars = [],get_uv = False):

    """ open WRF file and extract 2D variables """
    """ ncfile : path to netCDF WRF output file """
    """ date : either date of desired output (in datetime.datetime format), or integer index of desired output, or [] (default) = all outputs"""
    """ addvars = optional set of additional variables : VORTICITY, DIVERGENCE, or PRECIP_SURF (surface precipitation) can be computed"""
    """ get_uv = option for adding U10 and V10 to the outputs in addition to U and U_dir """
    
    nc = nc4.Dataset(ncfile,'r')
    t_vect = np.array([datetime.datetime.strptime(''.join(ii),'%Y-%m-%d_%H:%M:%S') for ii in nc.variables['Times'][:]])
    if date==[]:
        i_date = np.arange(0,len(t_vect))
    elif type(date)==np.int:
        i_date = date
    else:
        i_date = np.where(t_vect==date)[0]
    lon = nc.variables['XLONG'][i_date].squeeze()
    lat = nc.variables['XLAT'][i_date].squeeze()
    U10 = nc.variables['U10'][i_date].squeeze()
    V10 = nc.variables['V10'][i_date].squeeze()
    psfc = nc.variables['PSFC'][i_date].squeeze()
    msk = nc.variables['LANDMASK'][i_date].squeeze()
    vars_added = []
    if addvars!=[]:
        for addvar in addvars:
            if addvar=='VORTICITY':
                var = vort_div_wrf(lon,lat,U10,V10)[0]
            elif addvar=='DIVERGENCE':
                var = vort_div_wrf(lon,lat,U10,V10)[1]
            elif addvar=='PRECIP_SURF':
                if ('RAINNC' in list(nc.variables)) & ('RAINC' in list(nc.variables)):
                    if i_date>0:
                        rain_tot_date = (nc.variables['RAINNC'][i_date].squeeze()+nc.variables['RAINC'][i_date].squeeze())*24
                        rain_tot_date_a = (nc.variables['RAINNC'][i_date-1].squeeze()+nc.variables['RAINC'][i_date-1].squeeze())*24
                        var = (rain_tot_date-rain_tot_date_a).squeeze()
                    else:
                        rain_tot_date = (nc.variables['RAINNC'][i_date+1].squeeze()+nc.variables['RAINC'][i_date+1].squeeze())*24
                        rain_tot_date_a = (nc.variables['RAINNC'][i_date].squeeze()+nc.variables['RAINC'][i_date].squeeze())*24
                        var = (rain_tot_date-rain_tot_date_a).squeeze()
                else:
                    var = np.ma.copy(U10)*0.
            else:
                if addvar in list(nc.variables):
                    var = nc.variables[addvar][i_date].squeeze()
                else:
                    var = np.ma.copy(U10)*0.
            vars_added.append(var)
    U = np.sqrt(U10**2+V10**2)
    U_dir = np.arctan(V10/U10)
    U.mask = msk
    U_dir.mask = msk
    psfc.mask = msk    
    nc.close()
    
    dict_out = {'LON':lon,'LAT':lat,'U':U,'U_dir':U_dir,'PSFC':psfc}
    
    if addvars != []:
        for vv in range(0,len(addvars)):
            dict_out[addvars[vv]]=vars_added[vv]
    if get_uv:
        dict_out['u']=U10
        dict_out['v']=V10
    return dict_out

def open_WRF_file_3D(ncfile,date,var_names,inds_xy=[]):

    nc = nc4.Dataset(ncfile,'r')
    i_date = date
    lon = nc.variables['XLONG'][i_date].squeeze()
    lat = nc.variables['XLAT'][i_date].squeeze()
    vars_list = []
    for var_name in var_names:
        if var_name in list(nc.variables):
            var = nc.variables[var_name][i_date].squeeze()
        else:
            var = np.ma.copy(lon)*0.
        if len(inds_xy)>0:
            var = var[:,inds_xy[0],inds_xy[1]]
        vars_list.append(var)
    nc.close()
    if len(inds_xy)>0:
        lon = lon[inds_xy[0],inds_xy[1]]
        lat = lat[inds_xy[0],inds_xy[1]]
    
    return lon,lat,vars_list

def harmonize_orientation(dirs,mode='first'):

    """ This function modifies the values of orientation of consecutive fitted ellipses, so that these values are coherent with each other. \
    For example, if the first ellipse has an orientation of 70 degrees and the next one of -80 degrees, the second one will be corrected \
    to -80+180=100 degrees. The purpose is to have coherent vectors of orientations, for eye rotation assessment.\n\n \
    input : vector with orientations of different ellipses\n\n output : same vectors with coherent orientation values """
    dirs_out = dirs.copy()
    for i in range(1,len(dirs_out)):
        dir_0 = dirs_out[0] %180
        if mode=='first':
            if np.abs(dir_0-dirs_out[i])>90:
                vect_possible = dirs_out[i]+180*np.arange(-3,4)
                dirs_out[i] = vect_possible[np.abs(vect_possible-dir_0).argmin()]
        elif mode=='previous':
            if np.abs(dirs_out[i-1]-dirs_out[i])>90:
                vect_possible = dirs_out[i]+180*np.arange(-3,4)
                dirs_out[i] = vect_possible[np.abs(vect_possible-dirs_out[i-1]).argmin()]
#            if np.abs(dirs_out[i-1]-(dirs_out[i]+180))<np.abs(dirs_out[i-1]-dirs_out[i]):
#                dirs[i]+=180
#            elif np.abs(dirs_out[i-1]-(dirs_out[i]-180))<np.abs(dirs_out[i-1]-dirs_out[i]):
#                dirs_out[i]-=180

    return dirs_out

def comp_dir_storm(slice_time,time_trck,lon_trck,lat_trck):
    """ This function computes TC track direction at a given time given eye positions and dates. Direction is returned in radians north from east (trigo circle convention)"""
    if slice_time==time_trck[0]:
        dates_be = np.array([0])
        dates_af = np.arange(1,len(time_trck))
    elif slice_time==time_trck[-1]:
        dates_be = np.arange(0,len(time_trck)-1)
        dates_af = np.array([len(time_trck)-1])
    else:
        dates_be = np.where(slice_time-np.asarray(time_trck)>datetime.timedelta(0,0,0))[0]
        dates_af = np.where(slice_time-np.asarray(time_trck)<=datetime.timedelta(0,0,0))[0]
    if time_trck[0]-slice_time > datetime.timedelta(0):
        trck_be = np.array([0])
        trck_af = np.array([1])
    elif slice_time-time_trck[-1] > datetime.timedelta(0):
        trck_be = np.array([len(time_trck)-2])
        trck_af = np.array([len(time_trck)-1])
    else:
        trck_be = dates_be[np.where(slice_time-np.asarray(time_trck[dates_be])==np.min(slice_time-np.asarray(time_trck[dates_be])))[0][0]]
        trck_af = dates_af[np.where(np.asarray(time_trck[dates_af]-slice_time)==np.min(np.asarray(time_trck[dates_af])-slice_time))[0][0]]
    if lon_trck[trck_af]==lon_trck[trck_be]:
        theta = np.sign(lat_trck[trck_af]-lat_trck[trck_be])*np.pi/2
    else:
        theta = np.arctan((lat_trck[trck_af]-lat_trck[trck_be])/(lon_trck[trck_af]-lon_trck[trck_be]))+(np.sign(lon_trck[trck_af]-lon_trck[trck_be])-1)*np.pi/2
    return theta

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

def make_cmap(color_names):
    R = []
    G = []
    B = []
    for col in color_names:
        R.append(mpl.colors.to_rgba(col)[0])
        G.append(mpl.colors.to_rgba(col)[1])
        B.append(mpl.colors.to_rgba(col)[2])
    dict_colors = {'red':R,'green':G,'blue':B}
    c = colormap.Colormap()
    cmap = c.cmap(dict_colors)
    return cmap