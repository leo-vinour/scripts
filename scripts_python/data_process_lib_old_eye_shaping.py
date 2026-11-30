#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Fri Jun  8 11:59:09 2018

@author: lvinour
"""

""" Library for model and satellite data processing """

import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
import numpy as np
import math
import datetime
import os
import netCDF4 as nc4
import shapely.geometry as shp
import scipy as scp
import scipy.signal as signal
import scipy.interpolate as interp
from scipy.spatial import ConvexHull, Delaunay
from extract_track import extract_track
from shapely.ops import cascaded_union, polygonize
from polylabel import polylabel
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib as mpl
import manga_cm
from data_plot_lib import plot_colourline
from sklearn.model_selection import ParameterGrid
from fit_ellipse import fit_ellipse, get_parameters, residuals, jac
from scipy import optimize
mangacm = manga_cm.manga_cm()

#%% general functions


def nan_helper(y):
    """Helper to handle indices and logical indices of NaNs.

    Input:
        - y, 1d numpy array with possible NaNs
    Output:
        - nans, logical indices of NaNs
        - index, a function, with signature indices= index(logical_indices),
          to convert logical indices of NaNs to 'equivalent' indices
    Example:
        >>> # linear interpolation of NaNs
        >>> nans, x= nan_helper(y)
        >>> y[nans]= np.interp(x(nans), x(~nans), y[~nans])
    """

    return np.isnan(y), lambda z: z.nonzero()[0]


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

def dist_deg(lon1,lat1,lon2,lat2):
    
    dist = [np.sqrt((lon1[i]-lon2)**2+(lat1[i]-lat2)**2) for i in range(0,len(lon1))]
    
    return dist

def mask_outliers(data,m=2):
    data = data.copy()
    data.mask[np.isnan(data)]=1
    difference = np.abs(data - np.ma.median(data))
    median_difference = np.ma.median(difference)
    if median_difference == 0:
        s = 0
    else:
        s = difference / float(median_difference)
    mask = s > m
    data.mask[mask] = 1
    return data

def tonan_outliers(data,m=2):
    data = data.copy()
    difference = np.abs(data - np.nanmedian(data))
    median_difference = np.nanmedian(difference)
    if median_difference == 0:
        s = 0
    else:
        s = difference / float(median_difference)
    mask = s > m
    data[mask] = np.nan
    return data

def weight_data(data,m=2):
    data = data.copy()
    difference = np.abs(data - np.nanmedian(data))
    median_difference = np.nanmedian(difference)
    if median_difference == 0:
        s = 0
    else:
        s = difference / float(median_difference)
    weight = np.ones(np.shape(data))
    mask = s>m
    weight[mask] = 1/s[mask]
    
    return weight

def basin_code_name(code):
    if code == 'AL':
        basin = 'Northern Atlantic'
    elif code == 'EP':
        basin = 'Eastern Pacific'
    elif code == 'CP':
        basin = 'Central Pacific'
    elif code == 'WP':
        basin = 'Western Pacific'
    elif code == 'SH':
        basin = 'Southern Hemisphere'
    elif code == 'IO':
        basin = 'Northern Indian Ocean'
    elif code == 'LS':
        basin = 'Southern Atlantic'
    else:
        basin = 'Unknown'
    return basin

def cat_saff_simp(spd):
    spd_knt = spd*1.944
    if spd_knt < 34:
        cat='TD'
    elif ((spd_knt >=34) & (spd_knt < 65)):
        cat='TS'
    elif ((spd_knt >=65) & (spd_knt < 83)):
        cat=str(1)
    elif ((spd_knt >=83) & (spd_knt < 96)):
        cat=str(2)
    elif ((spd_knt >=96) & (spd_knt < 113)):
        cat=str(3)
    elif ((spd_knt >=113) & (spd_knt < 137)):
        cat=str(4)
    elif (spd_knt >=137):
        cat=str(5)
    return cat

def extract_infos_bt(cycname,date,year):
    track, spd, pres, time, basin, RMW, R34 = extract_track(cycname,year)
    time = np.array([datetime.datetime.strptime(i,'%Y%m%d%H') for i in time])
    spd_slp = np.gradient(spd)/np.gradient([i.total_seconds() for i in (time-time[0])])*3600*24
    pres_slp = np.gradient(pres)/np.gradient([i.total_seconds() for i in (time-time[0])])*3600*24
    trspd = haversine(track[0][0:-2],track[1][0:-2],track[0][2::],track[1][2::])/2*1000
    trspd = np.hstack((haversine(track[0][0],track[1][0],track[0][1],track[1][1]),trspd,haversine(track[0][-2], \
                       track[1][-2],track[0][-1],track[1][-1])))
    trspd = ((trspd/np.gradient([i.total_seconds() for i in (time-time[0])]))).tolist()

    trspd_slp = np.gradient(trspd)/np.gradient([i.total_seconds() for i in (time-time[0])])*3600*24
    try:
        dir_trck = theta_s1(date,time,np.array(track[0]),np.array(track[1]))[0]
    except:
        dir_trck = 'nodir'
    x_eye_t = np.interp((date-time[0]).total_seconds(), [(tt-time[0]).total_seconds() for tt in time], track[0])
    y_eye_t = np.interp((date-time[0]).total_seconds(), [(tt-time[0]).total_seconds() for tt in time], track[1])
    spd_t = np.interp((date-time[0]).total_seconds(), [(tt-time[0]).total_seconds() for tt in time], spd)
    pres_t = np.interp((date-time[0]).total_seconds(), [(tt-time[0]).total_seconds() for tt in time], pres)
    RMW_t = np.interp((date-time[0]).total_seconds(), [(tt-time[0]).total_seconds() for tt in time], RMW)
    R34_t = np.interp((date-time[0]).total_seconds(), [(tt-time[0]).total_seconds() for tt in time], R34)
    trspd_t = np.interp((date-time[0]).total_seconds(), [(tt-time[0]).total_seconds() for tt in time], trspd)
    spd_slp_t = np.interp((date-time[0]).total_seconds(), [(tt-time[0]).total_seconds() for tt in time], spd_slp)
    pres_slp_t = np.interp((date-time[0]).total_seconds(), [(tt-time[0]).total_seconds() for tt in time], pres_slp)
    trspd_slp_t = np.interp((date-time[0]).total_seconds(), [(tt-time[0]).total_seconds() for tt in time], trspd_slp)
    category = cat_saff_simp(spd_t)

    return basin,[x_eye_t,y_eye_t,spd_t,category,pres_t,RMW_t,R34_t,trspd_t,spd_slp_t,pres_slp_t,trspd_slp_t,dir_trck]

def alpha_shape(points, alpha):

    if len(points) < 4:
        # When you have a triangle, there is no sense in computing an alpha
        # shape.
        return shp.MultiPoint(list(points)).convex_hull

    def add_edge(edges, edge_points, coords, i, j):
        if (i, j) in edges or (j, i) in edges:
            # already added
            return
        edges.add( (i, j) )
        edge_points.append(coords[ [i, j] ])

    coords = np.array([point.coords[0] for point in points])

    tri = Delaunay(coords)
    edges = set()
    edge_points = []
    # loop over triangles:
    # ia, ib, ic = indices of corner points of the triangle
    for ia, ib, ic in tri.vertices:
        pa = coords[ia]
        pb = coords[ib]
        pc = coords[ic]

        # Lengths of sides of triangle
        a = math.sqrt((pa[0]-pb[0])**2 + (pa[1]-pb[1])**2)
        b = math.sqrt((pb[0]-pc[0])**2 + (pb[1]-pc[1])**2)
        c = math.sqrt((pc[0]-pa[0])**2 + (pc[1]-pa[1])**2)

        # Semiperimeter of triangle
        s = (a + b + c)/2.0

        # Area of triangle by Heron's formula
        area = math.sqrt(s*(s-a)*(s-b)*(s-c))
        circum_r = a*b*c/(4.0*area)

        # Here's the radius filter.
        #print circum_r
        if circum_r < 1.0/alpha:
            add_edge(edges, edge_points, coords, ia, ib)
            add_edge(edges, edge_points, coords, ib, ic)
            add_edge(edges, edge_points, coords, ic, ia)

    m = shp.MultiLineString(edge_points)
    triangles = list(polygonize(m))
    return cascaded_union(triangles), edge_points


#%%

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

def squeeze_vars(variables):
    variables_sqz = []
    for var in variables:
        var = np.squeeze(var)
        variables_sqz.append(var)
    return variables_sqz

def compute_spd_dir_wrf(U,V):
    spd = np.sqrt(U**2+V**2)
    wdir = np.arctan(V/U)
    return spd,wdir

def compute_PT_wrf(P,T,PB):
    P = P + PB
    Theta = T+ 300
    T = Theta*(P/100000.)**(2./7.)
    return P,T

def compute_shear_wrf(U,Z):
    shear = (U[1::]-U[0:-1])/(Z[1::]-Z[0:-1])
    shear = np.concatenate([shear,[shear[-1]]])*1000
    return shear

def precip_WRF_3D(Z,P,T,Qrain):
    R = 287.05
    rho = P/(R*T)
    precip = np.ma.zeros(np.shape(Z))
    precip.mask = Qrain.mask
    precip[0:-1,:,:] = Qrain[0:-1]*rho[0:-1]*(Z[1::,:,:]-Z[0::-1,:,:])
    precip[-1,:,:] = precip[-2,:,:]
    precip.mask[precip <= 0] = True
    return precip

def precip_WRF_CV(Z,P,T,Qrain):
    R = 287.05
    rho = P/(R*T)
    precip = np.ma.zeros(np.shape(Z))
    precip.mask = Qrain.mask
    precip[:,0:-1,:] = Qrain[:,0:-1]*rho[:,0:-1]*(Z[:,1::,:]-Z[:,0::-1,:])
    precip[:,-1,:] = precip[:,-2,:]
    precip.mask[precip <= 0] = True
    return precip

def define_POLYGON(lat,lon):
    lon[lon<0] = lon[lon<0+360]
    latmin = np.min(lat)
    latmax = np.max(lat)
    if latmin==latmax:
        lonmin = np.min(lon)
        lonmax = np.max(lon)
        alpha = 0
        lon_ul = lonmax+4*np.cos(alpha)-4*np.sin(alpha)
        lat_ul = latmax+4*np.sin(alpha)+4*np.cos(alpha)
        lon_ur = lonmax+4*np.cos(alpha)+4*np.sin(alpha)
        lat_ur = latmax+4*np.sin(alpha)-4*np.cos(alpha)
        lon_ll = lonmin-4*np.cos(alpha)-4*np.sin(alpha)
        lat_ll = latmin-4*np.sin(alpha)+4*np.cos(alpha)
        lon_lr = lonmin-4*np.cos(alpha)+4*np.sin(alpha)
        lat_lr = latmin-4*np.sin(alpha)-4*np.cos(alpha)        
    else:
        lonmin = lon[np.where(lat==latmin)[0][0]]
        lonmax = lon[np.where(lat==latmax)[0][0]]
        if lonmin==lonmax:
            alpha = np.pi/2
        else:
            alpha = np.arctan(float(latmax-latmin)/float(lonmax-lonmin))
        lon_ul = lonmax+np.sign(alpha)*4*np.cos(alpha)-4*np.sin(alpha)
        lat_ul = latmax+np.sign(alpha)*4*np.sin(alpha)+4*np.cos(alpha)
        lon_ur = lonmax+np.sign(alpha)*4*np.cos(alpha)+4*np.sin(alpha)
        lat_ur = latmax+np.sign(alpha)*4*np.sin(alpha)-4*np.cos(alpha)
        lon_ll = lonmin-np.sign(alpha)*4*np.cos(alpha)-4*np.sin(alpha)
        lat_ll = latmin-np.sign(alpha)*4*np.sin(alpha)+4*np.cos(alpha)
        lon_lr = lonmin-np.sign(alpha)*4*np.cos(alpha)+4*np.sin(alpha)
        lat_lr = latmin-np.sign(alpha)*4*np.sin(alpha)-4*np.cos(alpha)
    lon = np.array([lon_ul, lon_ur, lon_lr, lon_ll])
    lat = np.array([lat_ul, lat_ur, lat_lr, lat_ll])
    lon[lon<0]=lon[lon<0]+360.
    lon[lon>=360]=lon[lon>=360]-360.
    lat[lat>90]=90.
    lat[lat<-90]=-90.
    POLYGON = shp.Polygon(((lon[0], lat[0]), (lon[1], lat[1]), (lon[2], lat[2]), (lon[3], lat[3])))
    return POLYGON

def extract_WRF_near_eye(lon,lat,var_list,lon_eye,lat_eye,dist,shape):
    vars_near = []
    for var in var_list:
        lon_near = []
        lat_near = []
        var_near = []
        for tt in range(0,len(lon_eye)):
            if shape == 'circle':
                i_near,j_near = np.where(haversine(lon,lat,lon_eye[tt],lat_eye[tt])<=dist)
            elif shape == 'square':
                i_near,j_near = np.where((haversine(lon,lat,lon,lat_eye[tt])<=dist)&(haversine(lon,lat,lon_eye[tt],lat)<=dist))
            xx = np.arange(np.min(lon[i_near,j_near]),np.max(lon[i_near,j_near]),np.mean(np.sqrt((lon[:,1::]-lon[:,0:-1:])**2+(lat[:,1::]-lat[:,0:-1:])**2)))
            yy = np.arange(np.min(lat[i_near,j_near]),np.max(lat[i_near,j_near]),np.mean(np.sqrt((lon[1::,:]-lon[0:-1:,:])**2+(lat[1::,:]-lat[0:-1:,:])**2)))
            xx,yy = np.meshgrid (xx,yy)
            var_mesh = interp.griddata((lon[i_near,j_near],lat[i_near,j_near]),var[tt,i_near,j_near],(xx,yy),'linear')
            var_mesh = np.ma.array(var_mesh)
            var_mesh.mask = interp.griddata((lon[i_near,j_near],lat[i_near,j_near]),var.mask[tt,i_near,j_near],(xx,yy),'linear')
            lon_near.append(xx)
            lat_near.append(yy)
            var_near.append(var_mesh)
        vars_near.append(var_near)
    return lon_near,lat_near,vars_near

def track_eye(time,lon,lat,psfc,U10,start_index,end_index,ix,jx):

    lon_eye = []
    lat_eye = []
    Pmin = []
    Umax = []
    t_eye = []
    for tt in range(start_index,end_index):
        if tt==start_index:
            cond_near = (np.sqrt((lon-lon[jx,ix])**2+(lat-lat[jx,ix])**2)<1)
            i_near,j_near = np.where(cond_near)
            t_eye.append(time[tt])
            psfc_min = np.nanmin(psfc[tt,i_near,j_near])
            Pmin.append(psfc_min*0.01)
            umax = np.nanmax(U10[tt,i_near,j_near])
            Umax.append(umax)
            i_eye_p, j_eye_p = np.where(np.logical_and((psfc[tt,:,:] == psfc_min), cond_near))
            i_eye_u, j_eye_u = np.where(np.logical_and((U10[tt,:,:] == umax), cond_near))
            lon_eye.append(lon[i_eye_p[0],j_eye_p[0]])
            lat_eye.append(lat[i_eye_p[0],j_eye_p[0]])
        else:
            try:
                cond_near = (np.sqrt((lon-lon_eye[tt-start_index-1])**2+(lat-lat_eye[tt-start_index-1])**2)<2)
                i_near, j_near = np.where(cond_near)
                psfc_min = np.nanmin(psfc[tt,i_near,j_near])
                t_eye.append(time[tt])
                Pmin.append(psfc_min*0.01)
                umax = np.nanmax(U10[tt,i_near,j_near])
                Umax.append(umax)
                i_eye_p, j_eye_p = np.where(np.logical_and((psfc[tt,:,:] == psfc_min), cond_near))
                i_eye_u, j_eye_u = np.where(np.logical_and((U10[tt,:,:] == umax), cond_near))
                lon_eye.append(lon[i_eye_p[0],j_eye_p[0]])
                lat_eye.append(lat[i_eye_p[0],j_eye_p[0]])
            except:
                continue
    return t_eye, lon_eye, lat_eye, Umax, Pmin

def track_eye_wrf_t(lon,lat,wind,psfc):
    psfc_min = np.nanmin(psfc)
    wind_max = np.nanmax(wind)
    i_eye_p,j_eye_p = np.where(psfc==psfc_min)
    i_eye_u,j_eye_u = np.where(wind==wind_max)
    lon_eye = lon[i_eye_p[0],j_eye_p[0]]
    lat_eye = lat[i_eye_p[0],j_eye_p[0]]
    return lon_eye,lat_eye,wind_max

def track_eye_umax_pmin(time,lon,lat,psfc,U10,start_index,end_index,ix,jx):

    lon_eye = []
    lat_eye = []
    Pmin = []
    Umax = []
    t_eye = []
    lons_umax=[]
    lats_umax=[]
    lons_pmin = []
    lats_pmin = []
    for tt in range(start_index,end_index):
        if tt==start_index:
            cond_near = (np.sqrt((lon-lon[jx,ix])**2+(lat-lat[jx,ix])**2)<1)
            i_near,j_near = np.where(cond_near)
            t_eye.append(time[tt])
            psfc_min = np.nanmin(psfc[tt,i_near,j_near])
            Pmin.append(psfc_min*0.01)
            umax = np.nanmax(U10[tt,i_near,j_near])
            Umax.append(umax)
            lon_umax = lon[np.where(U10[tt]==umax)][0]
            lat_umax = lat[np.where(U10[tt]==umax)][0]
            lon_pmin = lon[np.where(psfc[tt]==psfc_min)][0]
            lat_pmin = lat[np.where(psfc[tt]==psfc_min)][0]
            lons_umax.append(lon_umax)
            lats_umax.append(lat_umax)
            lons_pmin.append(lon_pmin)
            lats_pmin.append(lat_pmin)
            i_eye_p, j_eye_p = np.where(np.logical_and((psfc[tt,:,:] == psfc_min), cond_near))
            i_eye_u, j_eye_u = np.where(np.logical_and((U10[tt,:,:] == umax), cond_near))
            lon_eye.append(lon[i_eye_p[0],j_eye_p[0]])
            lat_eye.append(lat[i_eye_p[0],j_eye_p[0]])
        else:
            try:
                cond_near = (np.sqrt((lon-lon_eye[tt-start_index-1])**2+(lat-lat_eye[tt-start_index-1])**2)<2)
                i_near, j_near = np.where(cond_near)
                psfc_min = np.nanmin(psfc[tt,i_near,j_near])
                t_eye.append(time[tt])
                Pmin.append(psfc_min*0.01)
                umax = np.nanmax(U10[tt,i_near,j_near])
                lon_umax = lon[np.where(U10[tt]==umax)][0]
                lat_umax = lat[np.where(U10[tt]==umax)][0]
                lon_pmin = lon[np.where(psfc[tt]==psfc_min)][0]
                lat_pmin = lat[np.where(psfc[tt]==psfc_min)][0]
                lons_umax.append(lon_umax)
                lats_umax.append(lat_umax)
                lons_pmin.append(lon_pmin)
                lats_pmin.append(lat_pmin)
                Umax.append(umax)
                i_eye_p, j_eye_p = np.where(np.logical_and((psfc[tt,:,:] == psfc_min), cond_near))
                i_eye_u, j_eye_u = np.where(np.logical_and((U10[tt,:,:] == umax), cond_near))
                lon_eye.append(lon[i_eye_p[0],j_eye_p[0]])
                lat_eye.append(lat[i_eye_p[0],j_eye_p[0]])
            except:
                continue
    return t_eye, lon_eye, lat_eye, Umax, Pmin, lons_umax, lats_umax, lons_pmin, lats_pmin

def min_dist_along_radius(ii,jj,lon_eye,lat_eye,theta,grd_spc,lon,lat,rad,angle):
    x_rf = lon_eye+rad*np.sin(theta+angle)
    y_rf = lat_eye+rad*np.cos(theta+angle)
    if np.nanmin(np.sqrt((lon-x_rf)**2+(lat-y_rf)**2)) <= grd_spc:
        i,j = np.where(np.sqrt((lon-x_rf)**2+(lat-y_rf)**2)==np.nanmin(np.sqrt((lon-x_rf)**2+(lat-y_rf)**2)))
        ii.append(i[0])
        jj.append(j[0])
    else:
        ii.append(np.nan)
        jj.append(np.nan)
    return ii,jj

def cross_45(lon,lat,t_eye,lon_eye,lat_eye,rad):
    theta_l = []
    R=np.arange(0,rad,0.05)
    indi_rf = []
    indj_rf = []
    indi_lb = []
    indj_lb = []
    indi_lf = []
    indj_lf = []
    indi_rb = []
    indj_rb = []
    
    grid_space = np.sqrt(np.mean(np.diff(lon[0]))**2+np.mean(np.diff(lat[0]))**2)
    
    for ii in range(0,len(t_eye)):
        if ii == 0:
            if lat_eye[ii+1]==lat_eye[ii]:
                theta_l.append(np.sign(lon_eye[ii+1]-lon_eye[ii])*np.pi/2)
            else:
                theta_l.append(np.arctan((lon_eye[ii+1]-lon_eye[ii])/(lat_eye[ii+1]-lat_eye[ii]))+(np.sign(lat_eye[ii+1]-lat_eye[ii])-1)/(-2)*np.pi)
        elif ii==len(t_eye)-1:
            if lat_eye[ii]==lat_eye[ii-1]:
                theta_l.append(np.sign(lon_eye[ii]-lon_eye[ii-1])*np.pi/2)
            else:
                theta_l.append(np.arctan((lon_eye[ii]-lon_eye[ii-1])/(lat_eye[ii]-lat_eye[ii-1]))+(np.sign(lat_eye[ii]-lat_eye[ii-1])-1)/(-2)*np.pi)
        else:
            if lat_eye[ii+1]==lat_eye[ii-1]:
                theta_l.append(np.sign(lon_eye[ii+1]-lon_eye[ii-1])*np.pi/2)
            else:
                theta_l.append(np.arctan((lon_eye[ii+1]-lon_eye[ii-1])/(lat_eye[ii+1]-lat_eye[ii-1]))+(np.sign(lat_eye[ii+1]-lat_eye[ii-1])-1)/(-2)*np.pi)
        i_rf = []
        j_rf = []
        i_lb = []
        j_lb = []
        i_lf = []
        j_lf = []
        i_rb = []
        j_rb = []
        for radius in R:
            i_rf,j_rf = min_dist_along_radius(i_rf,j_rf,lon_eye[ii],lat_eye[ii],theta_l[ii],grid_space,lon,lat,radius,np.pi/4)
            i_lb,j_lb = min_dist_along_radius(i_lb,j_lb,lon_eye[ii],lat_eye[ii],theta_l[ii],grid_space,lon,lat,-radius,np.pi/4)
            i_lf,j_lf = min_dist_along_radius(i_lf,j_lf,lon_eye[ii],lat_eye[ii],theta_l[ii],grid_space,lon,lat,radius,-np.pi/4)
            i_rb,j_rb = min_dist_along_radius(i_rb,j_rb,lon_eye[ii],lat_eye[ii],theta_l[ii],grid_space,lon,lat,-radius,-np.pi/4)
        indi_rf.append(i_rf)
        indj_rf.append(j_rf)
        indi_lb.append(i_lb)
        indj_lb.append(j_lb)
        indi_lf.append(i_lf)
        indj_lf.append(j_lf)
        indi_rb.append(i_rb)
        indj_rb.append(j_rb)
    return R,indi_rf,indj_rf,indi_lb,indj_lb,indi_lf,indj_lf,indi_rb,indj_rb


def create_nc_dataset_crossview_3D(variables,shape,time,R,outfile):

    dataset = nc4.Dataset(outfile,'w',format='NETCDF4_CLASSIC')
    dataset.createDimension('level',shape[1])
    dataset.createDimension('radius',shape[2])
    dataset.createDimension('time',shape[0])

    times = dataset.createVariable('Times','c',('time',))    
    radius = dataset.createVariable('Radius (degrees)',np.float32,('radius',))
    time_str = np.array([t.strftime('%Y%m%d_%H%M%S') for t in time])
    times[:] = time_str
    radius[:] = R
    for i in range(0,len(variables)):
        var = dataset.createVariable(variables[i][1],np.float32,('time','level','radius'))
        var[:] = variables[i][0]
    
    dataset.close()
    
def avg_vars_crossview(variables, files, ind, R_model):
    nc_rf = nc4.Dataset(files[0],'r')
    nc_lb = nc4.Dataset(files[1],'r')
    nc_lf = nc4.Dataset(files[2],'r')
    nc_rb = nc4.Dataset(files[3],'r')
    
    vars_out = []
    for var in variables:
        if var == 'Z':
            g=9.81
            PH_rf = nc_rf.variables['PH_rf'][ind]
            PHB_rf = nc_rf.variables['PHB_rf'][ind]
            Z_rf = np.nanmean((PH_rf+PHB_rf)/g, axis = 0)
            PH_lb = nc_lb.variables['PH_lb'][ind]
            PHB_lb = nc_lb.variables['PHB_lb'][ind]
            Z_lb = np.nanmean((PH_lb+PHB_lb)/g, axis = 0)
            var_rflb = np.concatenate([Z_lb[:,::-1],Z_rf], axis = 1)
            PH_lf = nc_lf.variables['PH_lf'][ind]
            PHB_lf = nc_lf.variables['PHB_lf'][ind]
            Z_lf = np.nanmean((PH_lf+PHB_lf)/g, axis = 0)
            PH_rb = nc_rb.variables['PH_rb'][ind]
            PHB_rb = nc_rb.variables['PHB_rb'][ind]
            Z_rb = np.nanmean((PH_rb+PHB_rb)/g, axis = 0)
            var_lfrb = np.concatenate([Z_rb[:,::-1],Z_lf], axis = 1)
        else:
            var_rf = nc_rf.variables[var+'_rf'][ind]
            var_lb = nc_lb.variables[var+'_lb'][ind]
            var_lf = nc_lf.variables[var+'_lf'][ind]
            var_rb = nc_rb.variables[var+'_rb'][ind]
            var_rflb = np.concatenate([np.nanmean(var_lb,axis=0)[:,::-1], np.nanmean(var_rf,axis=0)], axis = 1)
            var_lfrb = np.concatenate([np.nanmean(var_rb,axis=0)[:,::-1], np.nanmean(var_lf,axis=0)], axis = 1)
        vars_out.append([var_rflb,var_lfrb])
    R = np.zeros(np.shape(vars_out[0][0]))
    for  i in range(0,np.shape(R)[0]):
        R[i,:] = np.concatenate([-R_model[::-1],R_model])
    vars_out.append([R,R])
    return vars_out
    
    
#%%

def proc_research_eye(lon,lat,lon_eye_bt,lat_eye_bt,var,rad,lon_eye_hwnd,lat_eye_hwnd,dist_search_2):

    i_close,j_close = np.ma.where(haversine(lon,lat,lon_eye_hwnd,lat_eye_hwnd)<=dist_search_2)
    i_lwind,j_lwind = np.ma.where((var<np.ma.min(var[i_close,j_close])+0.1*(np.ma.max(var[i_close,j_close])-np.ma.min(var[i_close,j_close])))& \
                                  (haversine(lon,lat,lon_eye_hwnd,lat_eye_hwnd)<=dist_search_2))      
    i_eye_l = int(np.floor(np.ma.median(i_lwind)))
    j_eye_l = int(np.floor(np.ma.median(j_lwind)))
    lon_eye_lwnd = lon[i_eye_l,j_eye_l]
    lat_eye_lwnd = lat[i_eye_l,j_eye_l]

    i_close,j_close = np.ma.where(haversine(lon,lat,lon_eye_lwnd,lat_eye_lwnd)<=dist_search_2)
    i_lwind_new,j_lwind_new = np.ma.where((var<np.ma.min(var[i_close,j_close])+0.1*(np.ma.max(var[i_close,j_close])-np.ma.min(var[i_close,j_close])))& \
                          (haversine(lon,lat,lon_eye_lwnd,lat_eye_lwnd)<=dist_search_2))
    i_eye_l = int(np.floor(np.ma.median(i_lwind_new)))
    j_eye_l = int(np.floor(np.ma.median(j_lwind_new)))
    lon_eye_lwnd_new = lon[i_eye_l,j_eye_l]
    lat_eye_lwnd_new = lat[i_eye_l,j_eye_l]
    n_iter = 0
    dist = 2*haversine(lon_eye_lwnd,lat_eye_lwnd,lon_eye_lwnd_new,lat_eye_lwnd_new)
    while(haversine(lon_eye_lwnd,lat_eye_lwnd,lon_eye_lwnd_new,lat_eye_lwnd_new) != dist):
        n_iter += 1
        if n_iter > 10:
            break
        dist = haversine(lon_eye_lwnd,lat_eye_lwnd,lon_eye_lwnd_new,lat_eye_lwnd_new)
        lon_eye_lwnd,lat_eye_lwnd = lon_eye_lwnd_new,lat_eye_lwnd_new
        i_close,j_close = np.ma.where(haversine(lon,lat,lon_eye_lwnd,lat_eye_lwnd)<=dist_search_2)
        i_lwind_new,j_lwind_new = np.ma.where((var<np.ma.min(var[i_close,j_close])+0.1*(np.ma.max(var[i_close,j_close])-np.ma.min(var[i_close,j_close]))) & \
                                              (haversine(lon,lat,lon_eye_lwnd,lat_eye_lwnd)<=dist_search_2))
        i_eye_l = int(np.floor(np.ma.median(i_lwind_new)))
        j_eye_l = int(np.floor(np.ma.median(j_lwind_new)))
        lon_eye_lwnd_new = lon[i_eye_l,j_eye_l]
        lat_eye_lwnd_new = lat[i_eye_l,j_eye_l]

    return lon_eye_lwnd_new,lat_eye_lwnd_new,i_lwind_new,j_lwind_new,dist_search_2,n_iter

def track_eye_sar(lon,lat,lon_eye_bt,lat_eye_bt,spd,nd,rad,outpath,safe,redo=0):
    if (not os.path.isfile(outpath+'data/'+safe+'/lon_lat_eye_'+safe+'.txt')) | (os.path.isfile(outpath+'data/'+safe+'/lon_lat_eye_'+safe+'.txt') & (redo==1)):
        dist_search_1 = rad

        var = spd
        i_close,j_close = np.where((haversine(lon,lat,lon_eye_bt,lat_eye_bt)<=dist_search_1))
        var_no_outl = var.copy()
        var_no_outl[var_no_outl.mask==True] = np.nan
        var_no_outl[np.where(var>=np.nanquantile(var_no_outl[i_close,j_close],1.-200./np.size(var_no_outl)))] = np.nan
        
        i_hwind,j_hwind = np.ma.where((var_no_outl >= np.nanquantile(var_no_outl[haversine(lon,lat,lon_eye_bt,lat_eye_bt)<=dist_search_1],0.75)) & \
                                      (haversine(lon,lat,lon_eye_bt,lat_eye_bt)<=dist_search_1))
        i_eye_h = int(np.floor(np.ma.mean(i_hwind)))
        j_eye_h = int(np.floor(np.ma.mean(j_hwind)))
        lon_eye_hwnd = lon[i_eye_h,j_eye_h]
        lat_eye_hwnd = lat[i_eye_h,j_eye_h]

        dist_search_2 = max(rad/2,1.5*haversine(lon_eye_hwnd,lat_eye_hwnd,lon_eye_bt,lat_eye_bt))

        lon_eye,lat_eye,i_lwind,j_lwind,dist_search_2,n_iter = proc_research_eye(lon,lat,lon_eye_bt,lat_eye_bt,spd,rad,lon_eye_hwnd,lat_eye_hwnd,dist_search_2)
        i_iter = 0
        while(min(haversine(lon_eye,lat_eye,lon_eye_hwnd,lat_eye_hwnd),haversine(lon_eye,lat_eye,lon_eye_bt,lat_eye_bt))>rad/2):
            i_iter+=1
            if i_iter > 10:
                lon_eye,lat_eye = lon_eye_bt,lat_eye_bt
                break
            dist_search_2 = dist_search_2*0.8
            lon_eye,lat_eye,i_lwind,j_lwind,dist_search_2,n_iter = proc_research_eye(lon,lat,lon_eye_bt,lat_eye_bt,spd,rad,lon_eye_hwnd,lat_eye_hwnd,dist_search_2)

        msk_hwind = spd*0
        msk_lwind = spd*0
        msk_hwind[np.ma.where(haversine(lon,lat,lon_eye_bt,lat_eye_bt)<=dist_search_1)]=1
        msk_lwind[np.ma.where(haversine(lon,lat,lon_eye_hwnd,lat_eye_hwnd)<=dist_search_2)]=1

        flout = open(outpath+'data/'+safe+'/lon_lat_eye_'+safe+'.txt','w')
        flout.write(str(lon_eye)+', '+str(lat_eye))
        flout.close()

        fig,ax = plt.subplots(figsize=(10,10))
        ax.set_title(outpath.split('/')[-1])
        pcol = ax.pcolormesh(lon,lat,spd,cmap='gray')
        cntl = ax.contour(lon,lat,msk_lwind,levels=1,colors='b',linestyles='dashed',zorder=1)
        cnth = ax.contour(lon,lat,msk_hwind,levels=1,colors='g',linestyles='dashed',zorder=1)
        hw = ax.plot(lon[i_hwind,j_hwind],lat[i_hwind,j_hwind],'o',color='turquoise',markeredgewidth=0.5,markersize=2.5,label='High wind points (>75%)')
        lw = ax.plot(lon[i_lwind,j_lwind],lat[i_lwind,j_lwind],'o',color='darkred',markeredgewidth=0.5,markersize=2.5,label='Low wind points (<10%)')
        bt = ax.plot(lon_eye_bt,lat_eye_bt,'+g',label='Best-track eye')
        blw = ax.plot(lon_eye,lat_eye,'or',label='Estimated eye position')
        bhw = ax.plot(lon_eye_hwnd,lat_eye_hwnd,'xb',label='High wind barycenter')
        h1,_=cntl.legend_elements()
        h2,_=cnth.legend_elements()
        plt.grid(True),
        ax1 = plt.gca()
        ax1.legend([h1[0],h2[0],hw[0],lw[0],bt[0],blw[0],bhw[0]],['Search Radius for Hwind Barycenter','Search Radius for eye estim.','High wind points (>75%)','Low wind points (<10%)','Best-track eye','Estimated eye position','High wind barycenter'],prop={'size': 12}),
        divider = make_axes_locatable(ax1)
        cax = divider.append_axes("right", size = "2%", pad=0.02)
        cbar = plt.colorbar(pcol,cax=cax)
        cbar.ax.set_ylabel('Wind Speed (m/s)')
        plt.savefig(outpath+'data/'+safe+'/eye_pos_algo_'+safe+'.png')
        plt.close(fig)
    else:
        flin = open(outpath+'data/'+safe+'/lon_lat_eye_'+safe+'.txt','r')
        lines = flin.readlines()
        lon_eye = float(lines[0].split(', ')[0])
        lat_eye = float(lines[0].split(', ')[1])
    return lon_eye,lat_eye

def cmp_ellipse_accuracy(lons_shp,lats_shp,h,k,a,b,tau,az):

    # parametric equation of the ellipse
    
    az_rad = az*np.pi/180.-tau
    lons_el = h+np.cos(tau)*a*np.cos(az_rad)-np.sin(tau)*b*np.sin(az_rad)
    lats_el = k+np.sin(tau)*a*np.cos(az_rad)+np.cos(tau)*b*np.sin(az_rad)
    
    # ellipse accuracy : defined as the sum of differences between ellipse points and closest shape point
    
    dist = np.array([np.min(dist_deg(lons_shp,lats_shp,lons_el[i],lats_el[i])) for i in range(0,len(az))])
    #dist = np.sqrt((lons_shp-lons_el)**2+(lats_shp-lats_el)**2)
    accuracy = np.sum(dist)

    return lons_el,lats_el,accuracy

def make_param_ranges(param_list,ranges,extents):
    #this function generates ranges of parameters given the parameters, the ranges ([min,max]) and the extent (number of points in the range)
    params_out = []
    for i in range(0,len(param_list)):
        p = param_list[i]
        param_out = np.linspace(p+ranges[i][0],p+ranges[i][1],extents[i])
        params_out.append(param_out)
    return params_out

def fit_ellipse_to_eye(lon_eye,lat_eye,lons_shp,lats_shp,azim):

    # least-squares method for ellipse fitting to shape signal (source : http://cseweb.ucsd.edu/~mdailey/Face-Coord/ellipse-specific-fitting.pdf)
    x,y = np.array(lons_shp),np.array(lats_shp)
    X = np.transpose(np.array([x,y]))
    param_el_lsq = fit_ellipse(X)
    [a,b],[h,k],tau = get_parameters(param_el_lsq)
    params_el = h,k,a,b,tau
    lons_el,lats_el,accur = cmp_ellipse_accuracy(lons_shp,lats_shp,h,k,a,b,tau,azim)

#    # least-squares method for ellipse fitting (alternative method)

#    p0 = (lon_eye,lat_eye,np.mean(dist_deg(lons_shp,lats_shp,lon_eye,lat_eye)),np.mean(dist_deg(lons_shp,lats_shp,lon_eye,lat_eye)),0.)
#    alpha = lons_shp
#    beta = lats_shp
#    theta = az_rad
#    plsq = optimize.least_squares(residuals, p0, jac=jac, method='lm', args=(alpha, beta, theta), loss='linear', verbose=2)
#    print(p0-plsq.x)

#    h,k,a,b,tau = plsq.x
#    lons_el_new,lats_el_new,accur = cmp_ellipse_accuracy(lons_shp,lats_shp,h,k,a,b,tau,azim)    


#    #ellipse fitting on an eye-similar shape
#    h = lon_eye
#    k = lat_eye
#    a = np.mean(dist_deg(lons_shp,lats_shp,lon_eye,lat_eye))
#    b = np.mean(dist_deg(lons_shp,lats_shp,lon_eye,lat_eye))
#    tau = 0.
#    h_r,k_r,a_r,b_r,tau_r = make_param_ranges([h,k,a,b,tau],[[-0.05,0.05],[-0.05,0.05],[-0.2,0.2],[-0.2,0.2],[0,np.pi]],[5,5,9,9,20])
#    grid = ParameterGrid({'h':h_r,'k':k_r,'a':a_r,'b':b_r,'tau':tau_r})
#    acc_coefs = []
#    ii=0
#    for params in grid:
#        print ii
#        lons_el,lats_el,acc = cmp_ellipse_accuracy(lons_shp,lats_shp,params['h'],params['k'],params['a'],params['b'],params['tau'],azim)
#        acc_coefs.append(acc)
#        ii+=1
#    params_new = grid[np.array(acc_coefs).argmin()]
#    lons_el_new,lats_el_new,acc_best = cmp_ellipse_accuracy(lons_shp,lats_shp,params_new['h'],params_new['k'],params_new['a'],params_new['b'],params_new['tau'],azim)

#    h,k,a,b,tau = params_new['h'],params_new['k'],params_new['a'],params_new['b'],params_new['tau']
#    h_r,k_r,a_r,b_r,tau_r = make_param_ranges([h,k,a,b,tau],[[-0.02,0.02],[-0.02,0.02],[-0.05,0.05],[-0.05,0.05],[-5*np.pi/180.,5*np.pi/180.]],[5,5,10,10,10])
#    grid = ParameterGrid({'h':h_r,'k':k_r,'a':a_r,'b':b_r,'tau':tau_r})
#    acc_coefs = []
#    for params in grid:
#        lons_el,lats_el,acc = cmp_ellipse_accuracy(lons_shp,lats_shp,params['h'],params['k'],params['a'],params['b'],params['tau'],azim)
#        acc_coefs.append(acc)
#    params_new = grid[np.array(acc_coefs).argmin()]
#    lons_el_new,lats_el_new,acc_best = cmp_ellipse_accuracy(lons_shp,lats_shp,params_new['h'],params_new['k'],params_new['a'],params_new['b'],params_new['tau'],azim)

    return lons_el,lats_el,accur,params_el

def get_avg_azim_wind(wind_pol,i,k):
    if (i < k):
        wind_avg_azim = np.mean(wind_pol[:,0:2*k+1],axis=1)
    elif (i > len(wind_pol[0])-k-1):
        wind_avg_azim = np.mean(wind_pol[:,-2*k::],axis=1)
    else:
        wind_avg_azim = np.mean(wind_pol[:,i-k:i+k+1],axis=1)
    return wind_avg_azim

def shape_eye(r_vect,theta_vect,windspd_pol,rmax1):
    wind_ranges = np.arange(0,np.ma.max(windspd_pol),1)
    nb_azim_ranges = []
    rmaxwnds = []
    for i in range(0,len(wind_ranges)):
        nb_azim_i = 0
        for j in range(0,len(theta_vect)):
            windspd_azim = get_avg_azim_wind(windspd_pol,j,3)
            windspd_azim.mask[np.where((r_vect >= rmax1[j])|(windspd_azim > np.min(windspd_azim)+0.8*(np.max(windspd_azim)-np.min(windspd_azim))))]=True
            rmaxwnd = r_vect[np.where(windspd_azim==np.ma.max(windspd_azim))[0][0]]
            rmaxwnds.append(rmaxwnd)
            if (len(np.where(windspd_azim.mask==False)[0])>0)&(not np.isnan(rmaxwnd)):
                minazimwnd_rmw = np.min(windspd_azim[np.where(r_vect<rmaxwnd)])
                if not np.ma.is_masked(minazimwnd_rmw):
                    nb_wind_inrange = len(np.ma.where((windspd_azim<=wind_ranges[i]+5) & (windspd_azim>wind_ranges[i]-5))[0])
                    if nb_wind_inrange > 0:
                        nb_azim_i+=1
        nb_azim_ranges.append(nb_azim_i)
    if any(np.array(nb_azim_ranges)>=len(theta_vect)-5):
        wind_max_ring = np.max(np.array(wind_ranges)[np.where(np.array(nb_azim_ranges)>=len(theta_vect)-5)])
    else:
        wind_max_ring = wind_ranges[np.max(np.where(np.array(nb_azim_ranges)==np.max(nb_azim_ranges))[0])]
    rads_shp = []
    rmaxwinds = []
    for j in range(0,len(theta_vect)):
        windspd_azim = get_avg_azim_wind(windspd_pol,j,3)
        if np.isnan(rmax1[j]):
            windspd_azim_cop = windspd_azim.copy()
            #windspd_azim_cop.mask[np.where(windspd_azim_cop > np.ma.min(windspd_azim_cop)+0.8*(np.ma.max(windspd_azim_cop)-np.ma.min(windspd_azim_cop)))]=True
            rmaxwnd = r_vect[np.ma.where(windspd_azim_cop==np.ma.max(windspd_azim_cop))[0][0]]
        else:
            rmaxwnd = rmax1[j]
        rmaxwinds.append(rmaxwnd)
        if (len(np.where(windspd_azim.mask==False)[0])>0):
            minazimwnd_rmw = np.min(windspd_azim[np.where(r_vect<rmaxwnd)])
            if not np.ma.is_masked(minazimwnd_rmw):
                windspd_azim.mask[np.where((r_vect>rmaxwnd)|(r_vect<0.5*rmaxwnd))]=True
                #windspd_azim.mask[np.where(r_vect>0.8*np.ma.median(rmaxwnds))]=True
                rads_shp.append(r_vect[np.ma.where(np.ma.abs(np.ma.array(windspd_azim-wind_max_ring))==np.ma.min(np.ma.abs(np.ma.array(windspd_azim-wind_max_ring))))[0][0]])
        else:
            rads_shp.append(np.nan)
    return rads_shp

def smth_butter(sig,b,a):
    #make periodic signal
    sig_per = np.hstack((sig,sig,sig))
    #Apply Butterworth filter
    b,a = signal.butter(b,a)
    sig_flt = signal.filtfilt(b,a,sig_per)
    #Extract 1 period to get back the original shape
    sig_flt = sig_flt[len(sig):2*len(sig)]
    return sig_flt

def rmv_npts(array,n_pts,high_low = 'high'):
    array_no_outl = array.copy()
    array_no_outl[array_no_outl.mask==True] = np.nan
    if high_low == 'high':
        array_no_outl[np.where(array>=np.nanquantile(array_no_outl,1.-n_pts/np.size(array)))] = np.nan
    elif high_low == 'low':
        array_no_outl[np.where(array<=np.nanquantile(array_no_outl,n_pts/np.size(array)))] = np.nan
    array = array_no_outl.copy()
    array.mask[np.isnan(array)]=True
    return array_no_outl

def center_eye(lon,lat,lon_eye,lat_eye,windspd,rad,outpath,safe,redo=0):
    if (not os.path.isfile(outpath+'data/'+safe+'/lon_lat_eye_centered_'+safe+'.txt')) | (os.path.isfile(outpath+'data/'+safe+'/lon_lat_eye_centered_'+safe+'.txt') & (redo==1)):
        try:
            windspd = rmv_npts(windspd,200,'high')
            r_vect = np.linspace(0,3,301,endpoint=True)
            theta_vect = np.linspace(0,360,361,endpoint=True)
            lon_pol = []
            lat_pol = []
            for r in r_vect:
                thetar = theta_vect*np.pi/180.
                lon_pol.append(lon_eye+r*np.cos(thetar))
                lat_pol.append(lat_eye+r*np.sin(thetar))
            lon_pol = np.array(lon_pol)
            lat_pol = np.array(lat_pol)
            windspd_pol = interp.griddata((lon.ravel(),lat.ravel()),windspd.ravel(),(lon_pol,lat_pol),'nearest')
            windspd_pol = rmv_outside_field(lon,lat,lon_pol,lat_pol,windspd_pol)
            theta_vmax = int(theta_vect[np.where(windspd_pol==np.max(windspd_pol))[0][0]])
            windspd_az_vmax = get_avg_azim_wind(windspd_pol.copy(),theta_vmax,3)
            windspd_az_vmax_smth = smth_butter(windspd_az_vmax,3,0.05)
            windspd_azim_grd = gradient_xlen(windspd_az_vmax_smth,5)
            rmaxwnd_vmax = r_vect[np.where(windspd_az_vmax==np.max(windspd_az_vmax))[0][0]]
            i_maxgrd = np.where(windspd_azim_grd == np.max(windspd_azim_grd[r_vect <= rmaxwnd_vmax]))[0][0]
            wind_value_contour = np.floor(windspd_az_vmax_smth[i_maxgrd])
            rads_shp = []
            rmaxwinds = []
            for j in range(0,len(theta_vect)):
                windspd_azim = get_avg_azim_wind(windspd_pol,j,3)
                windspd_azim_smth = smth_butter(windspd_azim,3,0.05)
                #windspd_azim_cop.mask[np.where(windspd_azim_cop > np.ma.min(windspd_azim_cop)+0.8*(np.ma.max(windspd_azim_cop)-np.ma.min(windspd_azim_cop)))]=True
                rmaxwnd = r_vect[np.ma.where(windspd_azim_smth==np.ma.max(windspd_azim_smth))[0][0]]
                rmaxwinds.append(rmaxwnd)
                if (len(np.where(windspd_azim.mask==False)[0])>0):
                    minazimwnd_rmw = np.min(windspd_azim_smth[np.where(r_vect<rmaxwnd)])
                    if not np.ma.is_masked(minazimwnd_rmw):
                        windspd_azim.mask[np.where(r_vect>rmaxwnd)]=True
                        #windspd_azim.mask[np.where(r_vect>0.8*np.ma.median(rmaxwnds))]=True
                        k = 3.
                        while (np.size(np.ma.where(np.ma.abs(np.ma.array(windspd_azim-wind_value_contour))<=k))<=1.):
                            k+=1.
                        rads_shp.append(np.min(r_vect[np.ma.where(np.ma.abs(np.ma.array(windspd_azim-wind_value_contour))<=5.)]))

            rmax = []
            for j in range(0,len(theta_vect)):
                windspd_azim = get_avg_azim_wind(windspd_pol.copy(),j,3)
                windspd_azim_smth = smth_butter(windspd_azim,3,0.05)
                rmaxwnd_j = r_vect[np.where(windspd_azim==np.max(windspd_azim))[0][0]]
                windspd_azim_grd = gradient_xlen(windspd_azim_smth,5)
                i_maxgrd = np.where(windspd_azim_grd[r_vect <= rmaxwnd_j] == np.max(windspd_azim_grd[r_vect <= rmaxwnd_j]))[0][0]
                rmax.append(r_vect[i_maxgrd])
            rmax = np.array(rmax)
            rmaxgradflt = tonan_outliers(np.gradient(np.gradient(rmax)),10)
            rmax[np.isnan(rmaxgradflt)]=np.nan
            nans,rmaxind = nan_helper(rmax)
            rmax[nans] = np.interp(rmaxind(nans),rmaxind(~nans),rmax[~nans])
            lons_maxwnd = [lon_eye+rmax[i]*np.cos(theta_vect[i]*np.pi/180) for i in range(0,len(theta_vect))]
            lats_maxwnd = [lat_eye+rmax[i]*np.sin(theta_vect[i]*np.pi/180) for i in range(0,len(theta_vect))]
            lons_el_maxwnd,lats_el_maxwnd,accur_maxwnd,params_el_maxwnd = fit_ellipse_to_eye(lons_maxwnd, \
                                                                lats_maxwnd,lons_maxwnd,lats_maxwnd,theta_vect)
            rmax_el = np.array(dist_deg(lons_el_maxwnd,lats_el_maxwnd,lon_eye,lat_eye))
            rads_shp = shape_eye(r_vect,theta_vect,windspd_pol,rmax_el)
            rads_shp_flt = smth_butter(rads_shp,3,0.05)
            lons_shp = [lon_eye+rads_shp_flt[i]*np.cos(theta_vect[i]*np.pi/180) for i in range(0,len(theta_vect))]
            lats_shp = [lat_eye+rads_shp_flt[i]*np.sin(theta_vect[i]*np.pi/180) for i in range(0,len(theta_vect))]
            poly_shp = shp.Polygon(np.column_stack([lons_shp,lats_shp]))
            lon_eye_new = polylabel(poly_shp).x
            lat_eye_new = polylabel(poly_shp).y
            flout = open(outpath+'data/'+safe+'/lon_lat_eye_centered_'+safe+'.txt','w')
            flout.write(str(lon_eye)+', '+str(lat_eye))
            flout.close()
            fig = plt.figure()
            plt.xlim((np.min(lons_shp)-1,np.max(lons_shp)+1))
            plt.ylim((np.min(lats_shp)-1,np.max(lats_shp)+1))
            plt.pcolormesh(lon,lat,windspd,cmap='gray')
            plt.plot(lon_eye,lat_eye,'o',markersize=10, markerfacecolor='r',markeredgecolor='k',label='before centering')
            plt.plot(lon_eye_new,lat_eye_new,'o',markersize=10, markerfacecolor='y',markeredgecolor='k',label='centered')
            plt.plot(lons_shp,lats_shp,'m',linewidth=2.,label='shape estimation for re-centering')
            plt.plot(lons_el_maxwnd,lats_el_maxwnd,'w',linewidth=2.,label='ellipse fitting on max. wind radius')
            plt.legend()
            plt.grid(True)
            plt.title(safe)
            plt.savefig(outpath+'plots/'+safe+'/lon_lat_eye_centered_'+safe+'.png')
            plt.close(fig)
        except:
            lon_eye_new,lat_eye_new = lon_eye,lat_eye    
    else:
        flin = open(outpath+'data/'+safe+'/lon_lat_eye_centered_'+safe+'.txt','r')
        lines = flin.readlines()
        lon_eye_new = float(lines[0].split(', ')[0])
        lat_eye_new = float(lines[0].split(', ')[1])  
    
    return lon_eye_new,lat_eye_new
    
                
def winddir_sense(lon,lat,spd,winddir):
    winddir = np.deg2rad(winddir)
    lon_eye_s1,lat_eye_s1 = track_eye_sar(lon,lat,spd)
    udir = np.zeros(np.shape(winddir))
    vdir = np.zeros(np.shape(winddir))
    if lat_eye_s1 >= 0:
        udir = np.sin(winddir)
        vdir = np.cos(winddir)
        
#        udir[np.where((lon>=lon_eye_s1) & (lat>=lat_eye_s1))] = -np.abs(np.sin(winddir[np.where((lon>=lon_eye_s1) & (lat>=lat_eye_s1))]))
#        vdir[np.where((lon>=lon_eye_s1) & (lat>=lat_eye_s1))] = np.abs(np.cos(winddir[np.where((lon>=lon_eye_s1) & (lat>=lat_eye_s1))]))
#        udir[np.where((lon>=lon_eye_s1) & (lat<lat_eye_s1))] = np.abs(np.sin(winddir[np.where((lon>=lon_eye_s1) & (lat<lat_eye_s1))]))
#        vdir[np.where((lon>=lon_eye_s1) & (lat<lat_eye_s1))] = np.abs(np.cos(winddir[np.where((lon>=lon_eye_s1) & (lat<lat_eye_s1))]))
#        udir[np.where((lon<lon_eye_s1) & (lat>=lat_eye_s1))] = -np.abs(np.sin(winddir[np.where((lon<lon_eye_s1) & (lat>=lat_eye_s1))]))
#        vdir[np.where((lon<lon_eye_s1) & (lat>=lat_eye_s1))] = -np.abs(np.cos(winddir[np.where((lon<lon_eye_s1) & (lat>=lat_eye_s1))]))
#        udir[np.where((lon<lon_eye_s1) & (lat<lat_eye_s1))] = np.abs(np.sin(winddir[np.where((lon<lon_eye_s1) & (lat<lat_eye_s1))]))
#        vdir[np.where((lon<lon_eye_s1) & (lat<lat_eye_s1))] = -np.abs(np.cos(winddir[np.where((lon<lon_eye_s1) & (lat<lat_eye_s1))])) 
    return udir,vdir
    
def mask_modif_s1(lon,lat,mask,spd):
    lon_eye,lat_eye = track_eye_sar(lon,lat,spd)
    mask[np.where(haversine(lon,lat,lon_eye,lat_eye)<=100)]=0
    

def regrid_s1_xy(lon,lat,variables,method,cf):
    dx = np.mean(np.sqrt((lon[1::,:]-lon[0:-1:,:])**2+(lat[1::,:]-lat[0:-1:,:])**2))
    dy = np.mean(np.sqrt((lon[:,1::]-lon[:,0:-1:])**2+(lat[:,1::]-lat[:,0:-1:])**2))
    lon_new = np.arange(np.min(lon),np.max(lon),dx*cf)
    lat_new = np.arange(np.min(lat),np.max(lat),dy*cf)
    LON_new,LAT_new = np.meshgrid(lon_new,lat_new)
    vars_interp=[]
    for variable in variables:
        variable_interp = interp.griddata((lon.ravel(),lat.ravel()),variable.ravel(),(LON_new,LAT_new),method=method)
        variable_interp = np.ma.array(variable_interp)
        if len(np.shape(variable.mask))>1:
            variable_interp.mask = interp.griddata((lon.ravel(),lat.ravel()),variable.mask.ravel(),(LON_new,LAT_new),method=method)
        else:
            variable_interp.mask = variable.mask
        vars_interp.append(variable_interp)

    return LON_new,LAT_new,vars_interp


def vort_div_s1(lon,lat,u,v,fac):
    
    dvdx = ((v[:,1:-1:]-v[:,0:-2:])/(1000*haversine(lon[:,1:-1:],lat[:,1:-1:],lon[:,0:-2:],lat[:,0:-2:]))+(v[:,2::]-v[:,1:-1:])/(1000*haversine(lon[:,2::],lat[:,2::],lon[:,1:-1:],lat[:,1:-1:])))/2
    dudy = ((u[1:-1:,:]-u[0:-2:,:])/(1000*haversine(lon[1:-1:,:],lat[1:-1:,:],lon[0:-2:,:],lat[0:-2:,:]))+(u[2::,:]-u[1:-1:,:])/(1000*haversine(lon[2::,:],lat[2::,:],lon[1:-1:,:],lat[1:-1:,:])))/2    
    dudx = ((u[:,1:-1:]-u[:,0:-2:])/(1000*haversine(lon[:,1:-1:],lat[:,1:-1:],lon[:,0:-2:],lat[:,0:-2:]))+(u[:,2::]-u[:,1:-1:])/(1000*haversine(lon[:,2::],lat[:,2::],lon[:,1:-1:],lat[:,1:-1:])))/2
    dvdy = ((v[1:-1:,:]-v[0:-2:,:])/(1000*haversine(lon[1:-1:,:],lat[1:-1:,:],lon[0:-2:,:],lat[0:-2:,:]))+(v[2::,:]-v[1:-1:,:])/(1000*haversine(lon[2::,:],lat[2::,:],lon[1:-1:,:],lat[1:-1:,:])))/2

    dvdy = np.ma.vstack((dvdy,dvdy[-2:,:]))
    dudx = np.ma.hstack((dudx,dudx[:,-2:]))
    dudy = np.ma.vstack((dudy,dudy[-2:,:]))
    dvdx = np.ma.hstack((dvdx,dvdx[:,-2:]))

    vort = dvdx-dudy
    div = dudx+dvdy
    if fac != []:
        vort = mask_outliers(vort,fac)
        div = mask_outliers(div,fac)

    return lon,lat,vort,div

def track_dir_s1(slice_time,time_trck,lon_trck,lat_trck):
    dates_be = np.where(slice_time-np.asarray(time_trck)>=datetime.timedelta(0,0,0))[0]
    trck_be = dates_be[np.where(slice_time-np.asarray(time_trck[dates_be])==np.min(slice_time-np.asarray(time_trck[dates_be])))]
    dates_af = np.where(slice_time-np.asarray(time_trck)<=datetime.timedelta(0,0,0))[0]
    trck_af = dates_af[np.where(np.asarray(time_trck[dates_af]-slice_time)==np.min(np.asarray(time_trck[dates_af])-slice_time))]
    if lat_trck[trck_af]==lat_trck[trck_be]:
        theta = np.sign(lon_trck[trck_af]-lon_trck[trck_be])*np.pi/2
    else:
        theta = np.arctan((lon_trck[trck_af]-lon_trck[trck_be])/(lat_trck[trck_af]-lat_trck[trck_be]))+(np.sign(lat_trck[trck_af]-lat_trck[trck_be])-1)/(-2)*np.pi
    return theta

def theta_s1(slice_time,time_trck,lon_trck,lat_trck):
    dates_be = np.where(slice_time-np.asarray(time_trck)>=datetime.timedelta(0,0,0))[0]
    dates_af = np.where(slice_time-np.asarray(time_trck)<=datetime.timedelta(0,0,0))[0]
    if time_trck[0]-slice_time > datetime.timedelta(0):
        trck_be = np.array([0])
        trck_af = np.array([1])
    elif slice_time-time_trck[-1] > datetime.timedelta(0):
        trck_be = np.array([len(time_trck)-2])
        trck_af = np.array([len(time_trck)-1])
    else:
        trck_be = dates_be[np.where(slice_time-np.asarray(time_trck[dates_be])==np.min(slice_time-np.asarray(time_trck[dates_be])))]
        trck_af = dates_af[np.where(np.asarray(time_trck[dates_af]-slice_time)==np.min(np.asarray(time_trck[dates_af])-slice_time))]
    if lon_trck[trck_af]==lon_trck[trck_be]:
        theta = np.sign(lat_trck[trck_af]-lat_trck[trck_be])*np.pi/2
    else:
        theta = np.arctan((lat_trck[trck_af]-lat_trck[trck_be])/(lon_trck[trck_af]-lon_trck[trck_be]))+(np.sign(lon_trck[trck_af]-lon_trck[trck_be])-1)*np.pi/2
    return theta

def sliding_outlier_detection(data, stepSize, ni=1, nj=1):
	# slide a window across the image
    data_window = 0.0
    for i in range(ni, data.shape[0]-ni, stepSize):
        for j in range(nj, data.shape[1]-nj, stepSize):
            data_window = data[i-ni:i+ni+1, j-nj:j+nj+1]
			# yield the current window
            yield(i, j, data_window)

def mask_outlier_points(lon,lat,windspd,variables,outpath,safe,redo=0):
    if (not os.path.isfile(outpath+'data/'+safe+'/outliers_detected_'+safe+'.nc')) | (redo==1):
        wspdcop = windspd.copy()
        grad = np.sqrt((np.gradient(wspdcop)[0]**2+np.gradient(wspdcop)[1]**2))
        wspdcop.mask = grad.mask
        diffs = np.ma.zeros(np.shape(wspdcop))
        diffs.mask = wspdcop.mask.copy()
        for (i,j,window) in sliding_outlier_detection(wspdcop,1,ni=1,nj=1):
            center = window[1,1]
            window_nocenter = window.copy()
            window_nocenter.mask[np.array([1,0,0,2,2]),np.array([1,0,2,0,2])]=True
            if ((window.tolist() != 0) & (np.ma.mean(window.mask)<1.)):
                diffs[i,j]=np.ma.abs(center-np.ma.mean(window_nocenter))
        diffs_msk = mask_outliers(diffs,50)
        wspdcop.mask = diffs_msk.mask
        diff_line = np.ma.diff(wspdcop,axis=0)
        diff_line=np.vstack((diff_line,diff_line[-1]))
        diff_line.mask = wspdcop.mask
        diff_col = np.ma.diff(wspdcop,axis=1)
        diff_col = np.column_stack((diff_col,diff_col[:,-1]))
        diff_col.mask = wspdcop.mask
        lines_out = tonan_outliers(np.ma.mean(diff_line,axis=1),m=10)
        columns_out = tonan_outliers(np.ma.mean(diff_col,axis=0),m=10)
        msk_test_2 = wspdcop.mask.copy()*0
        msk_test_2[np.where(np.isnan(lines_out))] = True
        msk_test_2[:,np.where(np.isnan(columns_out))] = True
        wspdcop.mask[np.where(np.isnan(lines_out))] = True
        wspdcop.mask[:,np.where(np.isnan(columns_out))] = True
        vars_out = [wspdcop]
        for var in variables:
            varcop = var.copy()
            varcop.mask = wspdcop.mask
            vars_out.append(varcop)
            
        #fig,axes = plt.subplots(nrows=4,ncols=5, sharey=True)
        
        fig = plt.figure(constrained_layout=True,figsize=(20,10))
        gs = mpl.gridspec.GridSpec(nrows=4, ncols=6)
        ax1 = fig.add_subplot(gs[0:3,0:2])
        ax1.set_title(safe)
        pcol = ax1.pcolormesh(np.abs(diffs),norm=mpl.colors.LogNorm(),cmap='gray')
        plt.grid(True),
        divider = make_axes_locatable(ax1)
        cax = divider.append_axes("right", size = "2%", pad=0.02)
        cbar = plt.colorbar(pcol,cax=cax)
        cbar.ax.set_ylabel('Wind Speed (m/s)')
        ax2 = fig.add_subplot(gs[0:3,4::])
        pcol = ax2.pcolormesh(windspd,cmap=mangacm)
        out = ax2.contour(diffs_msk.mask,levels=1,colors='red',zorder=3)
        col_lin = ax2.contour(msk_test_2,levels=1,colors='skyblue',zorder=1)
        h3,_=out.legend_elements()
        h4,_=col_lin.legend_elements()
        ax2.legend((h3[0],h4[0]),('Corrected mask with detected outliers','Masked lines and columns','Estimated eye position'),loc='lower left',prop={'size': 12}),
        plt.grid(True),
        divider = make_axes_locatable(ax2)
        cax = divider.append_axes("right", size = "2%", pad=0.02)
        cbar = plt.colorbar(pcol,cax=cax)
        cbar.ax.set_ylabel('Wind Speed (m/s)')
        ax3 = fig.add_subplot(gs[3::,4::])
        ax3.plot(np.arange(0,len(columns_out)),np.log(np.abs(np.ma.mean(diff_col,axis=0))),'gray')
        ax3.set_xlim([0,len(columns_out)])
        ax3.set_ylabel('Log(Column means of line-wise wind gradients)',fontsize='xx-small')
        ax4 = fig.add_subplot(gs[0:3,3:4])
        ax4.plot(np.log(np.abs(np.ma.mean(diff_line,axis=1))),np.arange(0,len(lines_out)),'gray')
        ax4.set_ylim([0,len(lines_out)])
        ax4.set_xlabel('Log(Line means of column-wise wind gradients)',fontsize='xx-small')
        plt.savefig(outpath+'plots/'+safe+'/mask_outliers_'+safe+'.png')
        plt.close(fig)
        
        dataset = nc4.Dataset(outpath+'data/'+safe+'/outliers_detected_'+safe+'.nc','w',format='NETCDF4')
        dataset.createDimension('owiAzSize',np.shape(lon)[0])
        dataset.createDimension('owiRaSize',np.shape(lon)[1])
        for i in range(0,len(vars_out)):
            var_i = dataset.createVariable('var'+str(i),np.float32,('owiAzSize','owiRaSize'))
            var_i[:] = vars_out[i]
        msk = dataset.createVariable('mask',np.float32,('owiAzSize','owiRaSize'))
        msk[:] = wspdcop.mask
        dataset.close()
    else:
        nc = nc4.Dataset(outpath+'data/'+safe+'/outliers_detected_'+safe+'.nc','r',format='NETCDF4')
        vars_out = []
        for i in range(0,len(variables)+1):
            vars_out.append(nc.variables['var'+str(i)][:])
        wspdcop = vars_out[0]
        wspdcop.mask = nc.variables['mask'][:]

    return vars_out,wspdcop.mask

def mask_hetero(lon,lat,windspd,variables,FB,lon_eye,lat_eye,rad,outpath,safe,plot=True):

    i_near_eye,j_near_eye = np.where(haversine(lon,lat,lon_eye,lat_eye)<=rad)
    wspdcop = windspd.copy()
    msk = wspdcop.mask
    msk_hetero = 1-FB
    msk_hetero[i_near_eye,j_near_eye]=0
    msk[msk_hetero==1]=1
    wspdcop.mask=msk
    vars_out = [wspdcop]
    for var in variables:
        varcop = var.copy()
        varcop.mask = wspdcop.mask
        vars_out.append(varcop)
        
    msk_rad = msk_hetero.copy()*0
    msk_rad[i_near_eye,j_near_eye]=1
    
    if plot==True:
        fig = plt.figure(constrained_layout=True,figsize=(20,10))
        gs = mpl.gridspec.GridSpec(nrows=1, ncols=2)
        ax1 = fig.add_subplot(gs[0,0])
        ax1.set_title(outpath.split('/')[-2])
        pcol = ax1.pcolormesh(lon,lat,windspd,cmap='gray')
        cnt = ax1.contour(lon,lat,1-FB,levels=1,colors='y',zorder=1)
        ax1.plot(lon_eye,lat_eye,'or',zorder=3)
        radius = ax1.contour(lon,lat,msk_rad,levels=1,colors='r',linestyles='dashed',zorder=2)
        ax1.grid(True)
        h1,_ = cnt.legend_elements()
        h2,_ = radius.legend_elements()
        ax1.legend((h1[0],h2[0]),('Binary Filter for heterogeneity','radius of mask removal = '+'%.1f' %(rad)))
        divider = make_axes_locatable(ax1)
        cax = divider.append_axes("right", size = "2%", pad=0.02)
        cbar = plt.colorbar(pcol,cax=cax)
        cbar.ax.set_ylabel('Wind Speed (m/s)')
        ax2 = fig.add_subplot(gs[0,1])
        pcol = ax2.pcolormesh(lon,lat,wspdcop,cmap=mangacm)
        ax2.grid(True)
        divider = make_axes_locatable(ax2)
        cax = divider.append_axes("right", size = "2%", pad=0.02)
        cbar = plt.colorbar(pcol,cax=cax)
        cbar.ax.set_ylabel('Wind Speed (m/s)')
        plt.savefig(outpath+'plots/'+safe+'/mask_hetero_'+safe+'.png')
        plt.close(fig)
    
    return vars_out,wspdcop.mask
   

def RMW_SAR(lon_eye,lat_eye,radius,azim,windspd_pol):
    rmw = 0.0
    spd_r = []
    for i in range(0,len(radius)):
        if len(np.where(windspd_pol.mask[i,:]!=True)[0])>0:
            spd_r.append(np.nanmean(windspd_pol[i,:]))
        else:
            spd_r.append(np.nan)
    rmw = radius[np.where(spd_r==np.nanmax(spd_r))[0][0]]
    rmw = haversine(lon_eye,lat_eye,lon_eye+rmw,lat_eye)
    return float(rmw)

def closest(lonvect,latvect,lontgt,lattgt):
    if len(np.shape(lonvect))==2:
        i_closest,j_closest = [],[]

        for i in range(0,len(lontgt)):
            dist = np.sqrt((lonvect-lontgt[i])**2+(latvect-lattgt[i])**2)
            i_clo,j_clo = np.where(dist==np.min(dist))
            i_closest.append(i_clo[0])
            j_closest.append(j_clo[0])
        return np.array(i_closest),np.array(j_closest)
    elif len(np.shape(lonvect))==1:
        i_closest = []
        for i in range(0,len(lontgt)):
            dist = np.sqrt((lonvect-lontgt[i])**2+(latvect-lattgt[i])**2)
            i_clo = np.where(dist==np.min(dist))
            i_closest.append(i_clo[0])
        return np.array(i_closest)

def isin_coords(coords,array_coords):
    if any(i.tolist()==coords.tolist() for i in array_coords):
        return True
    else:
        return False

def check_eye_bt_in_field(lon,lat,lon_eye_bt,lat_eye_bt):
    hull = ConvexHull(np.transpose([lon.ravel(),lat.ravel()]))
    poly = shp.Polygon(hull.points[hull.vertices])
    polyedges = poly.exterior.xy
    i_close = closest(polyedges[0],polyedges[1],[lon_eye_bt],[lat_eye_bt])
    if poly.contains(shp.Point((lon_eye_bt,lat_eye_bt)))==False:
        return haversine(polyedges[0][i_close[0][0]],polyedges[1][i_close[0][0]],lon_eye_bt,lat_eye_bt)
    else:
        return 0
    
def rmv_outside_field(lon,lat,lon2,lat2,var):
    hull = ConvexHull(np.transpose([lon.ravel(),lat.ravel()]))
    poly = shp.Polygon(hull.points[hull.vertices])
    for i in range(0,np.shape(lon2)[0]):
        for j in range(0,np.shape(lon2)[1]):
            if poly.contains(shp.Point(lon2[i,j],lat2[i,j]))==False:
                var.mask[i,j]=True
    return var

def cart2pol(r_vect,theta_vect,x_c,y_c,xx,yy,variables,outpath,safe,method='nearest',redo=0):
    if (not os.path.isfile(outpath+'pol_var.nc')) | (redo==1):
        lon_pol = []
        lat_pol = []
        vars_pol = []
        for r in r_vect:
            thetar = theta_vect*np.pi/180.
            lon_pol.append(x_c+r*np.cos(thetar))
            lat_pol.append(y_c+r*np.sin(thetar))
        lon_pol = np.array(lon_pol)
        lat_pol = np.array(lat_pol)
        for var in variables:
            var_pol = interp.griddata((xx.ravel(),yy.ravel()),var.ravel(),(lon_pol,lat_pol),method)
            var_pol = rmv_outside_field(xx,yy,lon_pol,lat_pol,var_pol)
            vars_pol.append(var_pol)
        dataset = nc4.Dataset(outpath+'pol_var.nc','w',format='NETCDF4')
        dataset.createDimension('radius',len(r_vect))
        dataset.createDimension('azimuth',len(theta_vect))
        lonpol = dataset.createVariable('lon_pol',np.float32,('radius','azimuth'))
        lonpol[:] = lon_pol
        latpol = dataset.createVariable('lat_pol',np.float32,('radius','azimuth'))
        latpol[:] = lat_pol
        for i in range(0,len(vars_pol)):
            var_i = dataset.createVariable('var'+str(i),np.float32,('radius','azimuth'))
            var_i[:] = vars_pol[i]
        dataset.close()
    else:
        nc = nc4.Dataset(outpath+'data/'+safe+'/pol_var_'+safe+'.nc','r',format='NETCDF4')
        lon_pol = nc.variables['lon_pol'][:]
        lat_pol = nc.variables['lat_pol'][:]
        vars_pol = []
        for i in range(0,len(variables)):
            vars_pol.append(nc.variables['var'+str(i)][:])
        nc.close()
    return lon_pol,lat_pol,vars_pol

def R34_maxwnd_SAR(radius,azim,lon_eye,lat_eye,lon_pol,lat_pol,windspd_pol,theta,rimw):
    r34 = []
    r34_rf = []
    r34_lf = []
    r34_rb = []
    r34_lb = []
    r34_rf_m = []
    r34_lf_m = []
    r34_rb_m = []
    r34_lb_m = []
    r_maxwnd_deg = []
    r_maxwnd_m = []
    maxwnd = []
    maxwnd_rf = []
    maxwnd_lf = []
    maxwnd_rb = []
    maxwnd_lb = []
    for j in range(0,len(azim)):
        i_close = np.where((haversine(lon_pol[:,j],lat_pol[:,j],lon_eye,lat_eye)<=2*rimw) & \
                        (haversine(lon_pol[:,j],lat_pol[:,j],lon_eye,lat_eye)>=0.2*rimw) & (windspd_pol.mask[:,j]!=True))[0]        
        if len(i_close)>0:
            windspd_azim = windspd_pol[i_close,j]
            maxwnd_azim = np.max(windspd_azim)
            i_maxwnd = np.where(windspd_azim==maxwnd_azim)[0][0]
            r_maxwnd_deg.append(dist_deg([lon_eye],[lat_eye],lon_pol[i_close[i_maxwnd],j],lat_pol[i_close[i_maxwnd],j])[0])
            r_maxwnd_m.append(haversine(lon_eye,lat_eye,lon_pol[i_close[i_maxwnd],j],lat_pol[i_close[i_maxwnd],j]))
            maxwnd.append(maxwnd_azim)
            if ((((azim[j] - ((theta*180/np.pi) % 360)) % 360) < 90) & (((azim[j] - ((theta*180/np.pi) % 360)) % 360) >= 0)):
                maxwnd_lf.append(maxwnd_azim)
            elif ((((azim[j] - ((theta*180/np.pi) % 360)) % 360) < 180) & (((azim[j] - ((theta*180/np.pi) % 360)) % 360) >= 90)):
                maxwnd_lb.append(maxwnd_azim)
            elif ((((azim[j] - ((theta*180/np.pi) % 360)) % 360) < 270) & (((azim[j] - ((theta*180/np.pi) % 360)) % 360) >= 180)):
                maxwnd_rb.append(maxwnd_azim)
            elif ((((azim[j] - ((theta*180/np.pi) % 360)) % 360) < 360) & (((azim[j] - ((theta*180/np.pi) % 360)) % 360) >= 270)):
                maxwnd_rf.append(maxwnd_azim)
        else:
            r_maxwnd_deg.append(np.nan)
            r_maxwnd_m.append(np.nan)
            maxwnd.append(np.nan)

        i_34 = np.where((windspd_pol[:,j]<=34*0.514) & (haversine(lon_pol[:,j],lat_pol[:,j],lon_eye,lat_eye)>r_maxwnd_m[j]) & \
                        (windspd_pol.mask[:,j]!=True))[0]
        if len(i_34)>0:
            i_rad34 = closest(lon_pol[i_34,j],lat_pol[i_34,j],[lon_eye],[lat_eye])[0][0]
            r34_azim_deg = dist_deg([lon_eye],[lat_eye],lon_pol[i_34[i_rad34],j],lat_pol[i_34[i_rad34],j])[0]
            r34_azim_m = haversine(lon_eye,lat_eye,lon_pol[i_34[i_rad34],j],lat_pol[i_34[i_rad34],j])
            r34.append(r34_azim_deg)
            if ((((azim[j] - ((theta*180/np.pi) % 360)) % 360) < 90) & (((azim[j] - ((theta*180/np.pi) % 360)) % 360) >= 0)):
                r34_lf.append(r34_azim_deg)
                r34_lf_m.append(r34_azim_m)
            elif ((((azim[j] - ((theta*180/np.pi) % 360)) % 360) < 180) & (((azim[j] - ((theta*180/np.pi) % 360)) % 360) >= 90)):
                r34_lb.append(r34_azim_deg)         
                r34_lb_m.append(r34_azim_m)
            elif ((((azim[j] - ((theta*180/np.pi) % 360)) % 360) < 270) & (((azim[j] - ((theta*180/np.pi) % 360)) % 360) >= 180)):
                r34_rb.append(r34_azim_deg)      
                r34_rb_m.append(r34_azim_m)
            elif ((((azim[j] - ((theta*180/np.pi) % 360)) % 360) < 360) & (((azim[j] - ((theta*180/np.pi) % 360)) % 360) >= 270)):
                r34_rf.append(r34_azim_deg)
                r34_rf_m.append(r34_azim_m)
        else:
            r34.append(np.nan)

    return r34, r_maxwnd_deg, r_maxwnd_m, maxwnd, np.array([np.mean(r34_lf),np.mean(r34_lb),np.mean(r34_rb),np.mean(r34_rf)]), \
            np.array([np.mean(r34_lf_m),np.mean(r34_lb_m),np.mean(r34_rb_m),np.mean(r34_rf_m)]), \
            np.array([np.max(maxwnd_lf or np.nan),np.max(maxwnd_lb or np.nan),np.max(maxwnd_rb or np.nan),np.max(maxwnd_rf or np.nan)])

def gradient_xlen(data,dx):
    gradient = np.zeros(np.shape(data))
    for i in range(0,len(data)):
        if (i<dx) | (i>=len(data)-dx):
            gradient[i] = 0.
        else:
            gradient[i] = data[i+dx]-data[i-dx]
    return gradient

def eval_asymmetry(lon_eye,lat_eye,radius,azim,lon_pol,lat_pol,windspd_pol,theta,wnds,rmaxwnd):
    
    i_max = np.array(wnds).argmax()
    
    i_rmaxwnd = np.array([np.where((radius<=3*ri) & (radius>=0.5*ri))[0] for ri in rmaxwnd])
    n_pts = float(len(i_rmaxwnd)*len(azim))
    j_lf = np.where((((azim - ((theta*180/np.pi) % 360)) % 360) < 90) & (((azim - ((theta*180/np.pi) % 360)) % 360) >= 0))[0]
    j_lb = np.where((((azim - ((theta*180/np.pi) % 360)) % 360) < 180) & (((azim - ((theta*180/np.pi) % 360)) % 360) >= 90))[0]
    j_rb = np.where((((azim - ((theta*180/np.pi) % 360)) % 360) < 270) & (((azim - ((theta*180/np.pi) % 360)) % 360) >= 180))[0]
    j_rf = np.where((((azim - ((theta*180/np.pi) % 360)) % 360) < 360) & (((azim - ((theta*180/np.pi) % 360)) % 360) >= 270))[0]
    
    if lat_eye >= 0:
        asym_coef_main = np.mean(np.array(wnds)[j_rf])-np.mean(np.array(wnds)[j_lb])
        asym_coef_sec = np.mean(np.array(wnds)[j_lf])-np.mean(np.array(wnds)[j_rb])
    elif lat_eye < 0:
        asym_coef_main = np.mean(np.array(wnds)[j_lf])-np.mean(np.array(wnds)[j_rb])
        asym_coef_sec = np.mean(np.array(wnds)[j_rf])-np.mean(np.array(wnds)[j_lb])
    
    if i_max in j_lf:
        qdt_maxwind = 1
    elif i_max in j_lb:
        qdt_maxwind = 2
    elif i_max in j_rb:
        qdt_maxwind = 3
    elif i_max in j_rf:
        qdt_maxwind = 4
    
    hwinds_lf = 0
    for jj in j_lf:
        hwinds_lf_jj = len(np.where(windspd_pol[i_rmaxwnd[jj],jj]>=np.max(windspd_pol)-0.2*(np.max(windspd_pol)-np.min(windspd_pol)))[0])
        hwinds_lf += hwinds_lf_jj
    hwinds_lb = 0
    for jj in j_lb:
        hwinds_lb_jj = len(np.where(windspd_pol[i_rmaxwnd[jj],jj]>=np.max(windspd_pol)-0.2*(np.max(windspd_pol)-np.min(windspd_pol)))[0])
        hwinds_lb += hwinds_lb_jj
    hwinds_rb = 0
    for jj in j_rb:
        hwinds_rb_jj = len(np.where(windspd_pol[i_rmaxwnd[jj],jj]>=np.max(windspd_pol)-0.2*(np.max(windspd_pol)-np.min(windspd_pol)))[0])
        hwinds_rb += hwinds_rb_jj
    hwinds_rf = 0
    for jj in j_rf:
        hwinds_rf_jj = len(np.where(windspd_pol[i_rmaxwnd[jj],jj]>=np.max(windspd_pol)-0.2*(np.max(windspd_pol)-np.min(windspd_pol)))[0])
        hwinds_rf += hwinds_rf_jj
    return np.array([asym_coef_main,asym_coef_sec]),np.array([hwinds_lf/n_pts,hwinds_lb/n_pts,hwinds_rb/n_pts,hwinds_rf/n_pts]),qdt_maxwind

def eye_shaping(lon,lat,windspd):
    i_low = np.ma.where(windspd <= np.min(windspd)+0.2*(np.max(windspd)-np.min(windspd)))
    pts = [shp.Point(lon[i_low[0][i],i_low[1][i]],lat[i_low[0][i],i_low[1][i]]) for i in range(len(i_low[0]))]
    concave_hull, edge_points = alpha_shape(pts, alpha=5.)
    return concave_hull.exterior.xy[0],concave_hull.exterior.xy[1]

def fft_spec(azim,sig):
    freq = scp.fftpack.fftfreq(sig.size, d=(azim[1]-azim[0])/len(azim))
    ii = freq >= 0
    freq = freq[ii]
    if len(np.where(np.isnan(sig)==False)[0])>0:
        fft = scp.fftpack.fft(sig)
        fft = np.abs(fft[ii])
        #fft_radmax = fft_radmax/np.max(fft_radmax)
        fft_slp2 = np.diff(fft,2)
        fft_slp2 = np.hstack((fft_slp2,[fft_slp2[-1],fft_slp2[-1]]))
        ind_peaks = np.where(fft_slp2<=0)[0][0:-1]+1
        azim_pks_energy = fft[ind_peaks]
        azim_pks = freq[ind_peaks[np.where(azim_pks_energy>=0.1)]]
        azim_pks_energy = fft[ind_peaks[np.where(azim_pks_energy>=0.1)]]
        azim_pk = freq[fft.argmax()]
        azim_pk_energy = np.max(fft)
        if not azim_pk in azim_pks:
            azim_pks = np.hstack((azim_pk,azim_pks))
            azim_pks_energy = np.hstack((azim_pk_energy,azim_pks_energy))
        integral_spc = []
        for k in range(0, len(freq)-1):
            h = freq[k+1]-freq[k]
            B = (fft[k]+fft[k+1])/2
            area = h*B
            integral_spc.append(area)
        integral_spc.append(integral_spc[-1])
        integral_spc_cumul = []
        for k in range(0, len(freq)-1):
            integral_spc_cumul.append(np.sum(integral_spc[0:k]))
        integral_spc_cumul.append(integral_spc_cumul[-1])
        integral = np.sum(integral_spc)
        i_90 = np.abs(integral_spc_cumul-0.9*integral).argmin()
        f90 = freq[i_90]
        e90 = fft[i_90]
        if len(azim_pks)>1:
            i_sec = np.where(freq==azim_pks[1])[0][0]-1
            int_main = np.sum(integral_spc[0:i_sec])/integral
            int_sec = np.sum(integral_spc[i_sec:i_90])/integral
        else:
            i_sec = 0
            int_main = np.sum(integral_spc[0:i_90])/integral
            int_sec = 0
    else:
        fft,azim_pks,azim_pks_energy,integral,f90,e90,i_sec,int_main,int_sec = [freq*np.nan,np.array([]),np.array([]), \
                                                                            np.nan,np.nan,np.nan,np.nan,np.nan,np.nan]
    return freq,fft,azim_pks,azim_pks_energy,integral,f90,e90,i_sec,int_main,int_sec

def sig_proc(sig,b,a):
    sig_norm = sig - np.nansum(sig)/len(sig[~np.isnan(sig)])
    sig_norm_per = np.hstack((sig_norm,sig_norm,sig_norm))
    sig_per = np.hstack((sig,sig,sig))
    sig_norm_flt = signal.filtfilt(b,a,sig_norm_per)
    sig_norm_flt = sig_norm_flt[len(sig):2*len(sig)]
    sig_flt = signal.filtfilt(b,a,sig_per)
    sig_flt = sig_flt[len(sig):2*len(sig)]
    return [sig_norm_flt,sig_flt]

def shape_extractions(radius,azim,lon_eye,lat_eye,lon_pol,lat_pol,windspd_pol,theta,rmaxwnd,r34,maxwnd,outpath,safe):
    
    try:
        rads_shp = shape_eye(radius,azim,windspd_pol,rmaxwnd)
    except :
        rads_shp = azim*np.nan
    lons_shp = [lon_eye+rads_shp[i]*np.cos(azim[i]*np.pi/180) for i in range(0,len(azim))]
    lats_shp = [lat_eye+rads_shp[i]*np.sin(azim[i]*np.pi/180) for i in range(0,len(azim))]

#    lons_maxgrd = []
#    lats_maxgrd = []
#    lons_minwnd = []
#    lats_minwnd = []    
#    rminwnd = []
    
#    for j in range(0,len(azim)):
#        windspd_azim = windspd_pol[:,j]
#        if (len(np.where(windspd_azim.mask==False)[0])>0)&(not np.isnan(rmaxwnd[j])):
#            minazimwnd_rmw = np.min(windspd_azim[np.where(radius<rmaxwnd[j])])
#            if not np.ma.is_masked(minazimwnd_rmw):
#                iwindlow = np.max(np.where((windspd_azim <= minazimwnd_rmw+0.2*(np.max(windspd_azim)-minazimwnd_rmw))&(radius<rmaxwnd[j]))[0])
#                rad_minwnd = radius[iwindlow]
#                lons_minwnd.append(lon_eye+rad_minwnd*np.cos(azim[j]*np.pi/180))
#                lats_minwnd.append(lat_eye+rad_minwnd*np.sin(azim[j]*np.pi/180))
#                rminwnd.append(rad_minwnd)
#                b,a = signal.butter(1,0.05)
#                windspd_azim_smth = signal.filtfilt(b,a,windspd_azim)
#                i_inrMw = np.where(dist_deg(lon_pol[:,j],lat_pol[:,j],[lon_eye],[lat_eye])<=rmaxwnd[j])[0]
#                i_outrmw = np.where(dist_deg(lon_pol[:,j],lat_pol[:,j],[lon_eye],[lat_eye])>=rad_minwnd)[0]
#                if (len(i_inrMw)>=1) & (len(i_outrmw)>=1):
#                    if len(np.where(np.array([ii in i_inrMw for ii in i_outrmw])==True)[0])<1:
#                        i_inrmw = np.array([np.max(i_inrMw),np.min(i_outrmw)])
#                    else:
#                        i_inrmw = np.intersect1d(i_inrMw,i_outrmw)
#                    windspd_azim_grd = gradient_xlen(windspd_azim_smth,5)
#                    i_maxgrd = np.where(windspd_azim_grd[i_inrmw] == np.max(windspd_azim_grd[i_inrmw]))[0]
#                    wind_maxgrd.append(windspd_azim_smth[i_inrmw[i_maxgrd]][0])
#                    lons_maxgrd.append(lon_pol[i_inrmw[i_maxgrd],j][0])
#                    lats_maxgrd.append(lat_pol[i_inrmw[i_maxgrd],j][0])
#                else:
#                    wind_maxgrd.append(np.nan)
#                    lons_maxgrd.append(np.nan)
#                    lats_maxgrd.append(np.nan)
#            else:
#                wind_maxgrd.append(np.nan)
#                lons_maxgrd.append(np.nan)
#                lats_maxgrd.append(np.nan)
#        else:
#            wind_maxgrd.append(np.nan)
#            lons_maxgrd.append(np.nan)
#            lats_maxgrd.append(np.nan)
    locs_shp = np.array([lons_shp,lats_shp])
    rshp = dist_deg([lon_eye],[lat_eye],locs_shp[0],locs_shp[1])[0]
    
    rmaxwnd = np.array(rmaxwnd)
    r34 = np.array(r34)
    maxwnd = np.array(maxwnd)
    
    b,a = signal.butter(3,0.05)
    vars_flt = []
    vars_ffts = []
    lonlat_smth = []
    for var in [rmaxwnd,r34,maxwnd,rshp]:
        [var_norm_flt,var_flt] = sig_proc(var,b,a)
        freq,fftransform,azim_pks,azim_pks_energy,integral,f90,e90,i_sec,int_main,int_sec = fft_spec(azim,var_norm_flt)
        lons_smth = [lon_eye+var_flt[i]*np.cos(azim[i]*np.pi/180) for i in range(0,len(azim))]
        lats_smth = [lat_eye+var_flt[i]*np.sin(azim[i]*np.pi/180) for i in range(0,len(azim))]
        
        vars_flt.append([var_norm_flt,var_flt])
        vars_ffts.append([freq,fftransform,azim_pks,azim_pks_energy,integral,f90,e90,i_sec,int_main,int_sec])
        lonlat_smth.append([lons_smth,lats_smth])

    [[rmaxwnd_norm_flt,rmaxwnd_flt],[r34_norm_flt,r34_flt],[maxwnd_norm_flt,maxwnd_flt],[rshp_norm_flt,rshp_flt]] = vars_flt
    [[freq,fft_shp,azim_pks_shp,azim_pks_energy_shp,integral_shp,f90_shp,e90_shp,i_sec_shp,int_main_shp,int_sec_shp],\
     [freq,fft_rmw,azim_pks_rmw,azim_pks_energy_rmw,integral_rmw,f90_rmw,e90_rmw,i_sec_rmw,int_main_rmw,int_sec_rmw],\
     [freq,fft_r34,azim_pks_r34,azim_pks_energy_r34,integral_r34,f90_r34,e90_r34,i_sec_r34,int_main_r34,int_sec_r34],\
     [freq,fft_mwnd,azim_pks_mwnd,azim_pks_energy_mwnd,integral_mwnd,f90_mwnd,e90_mwnd,i_sec_mwnd,int_main_mwnd,int_sec_mwnd]] = vars_ffts
    [[lons_shp_smth,lats_shp_smth],[lons_rmw_smth,lats_rmw_smth],[lons_r34_smth,lats_r34_smth],[lons_mw_smth,lats_mw_smth]] = lonlat_smth

    locs_shp_smth = np.array([lons_shp_smth,lats_shp_smth])
    lons_rmw = [lon_eye+rmaxwnd[i]*np.cos(azim[i]*np.pi/180) for i in range(0,len(azim))]
    lats_rmw = [lat_eye+rmaxwnd[i]*np.sin(azim[i]*np.pi/180) for i in range(0,len(azim))]
    locs_rmw = np.array([lons_rmw,lats_rmw])
    locs_rmw_smth = np.array([lons_rmw_smth,lats_rmw_smth])
    lons_r34 = [lon_eye+r34[i]*np.cos(azim[i]*np.pi/180) for i in range(0,len(azim))]
    lats_r34 = [lat_eye+r34[i]*np.sin(azim[i]*np.pi/180) for i in range(0,len(azim))]
    locs_r34 = np.array([lons_r34,lats_r34])
    locs_r34_smth = np.array([lons_r34_smth,lats_r34_smth])
    lons_mw = [lon_eye+maxwnd[i]*np.cos(azim[i]*np.pi/180) for i in range(0,len(azim))]
    lats_mw = [lat_eye+maxwnd[i]*np.sin(azim[i]*np.pi/180) for i in range(0,len(azim))]
    locs_mw = np.array([lons_mw,lats_mw])
    locs_mw_smth = np.array([lons_mw_smth,lats_mw_smth])

    freqs = [freq,freq,freq,freq]
    ffts = [fft_shp,fft_rmw,fft_r34,fft_mwnd]
    azim_pks = [azim_pks_shp,azim_pks_rmw,azim_pks_r34,azim_pks_mwnd]
    azim_pks_energy = [azim_pks_energy_shp,azim_pks_energy_rmw,azim_pks_energy_r34,azim_pks_energy_mwnd]
    integral = [integral_shp,integral_rmw,integral_r34,integral_mwnd]
    int_main = [int_main_shp,int_main_rmw,int_main_r34,int_main_mwnd]
    int_sec = [int_sec_shp,int_sec_rmw,int_sec_r34,int_sec_mwnd]
    f90 = [f90_shp,f90_rmw,f90_r34,f90_mwnd]
    e90 = [e90_shp,e90_rmw,e90_r34,e90_mwnd]
    locs = [locs_shp,locs_rmw,locs_r34,locs_mw]
    locs_smth = [locs_shp_smth,locs_rmw_smth,locs_r34_smth,locs_mw_smth]

    fig = plt.figure(figsize=(30,30)) #constrained_layout=True,
    gs = mpl.gridspec.GridSpec(nrows=7, ncols=8)
    ax1 = fig.add_subplot(gs[0:4,0:4])
    ax1.set_title(outpath.split('/')[-2])
    pcol = ax1.pcolormesh(lon_pol,lat_pol,windspd_pol,cmap=mangacm)
    ax1.plot(lon_eye,lat_eye,'+',color='m',linewidth=2.)
    ax1.plot(lons_shp,lats_shp,color='darkgrey')
    ax1.plot(lons_shp_smth,lats_shp_smth,linewidth=2.,color='k',label='Max. Radial Gradient')
    ax1.plot(lons_rmw,lats_rmw,color='firebrick')
    plot_colourline(lons_rmw_smth,lats_rmw_smth,maxwnd_flt,[],cmap='RdPu_r',zorder=0,linewidth=3.,label='RMW (colour = wind value)')
    ax1.plot(lons_r34,lats_r34,color='navy',label='34 knots wind radii')
    ax1.plot(lons_r34_smth,lats_r34_smth,linewidth=3.,color='skyblue')
    ax1.legend(loc='lower right')
    ax1.grid(True),
    divider = make_axes_locatable(ax1)
    cax = divider.append_axes("right", size = "2%", pad=0.1)
    cbar = plt.colorbar(pcol,cax=cax)
    cbar.ax.set_ylabel('Wind Speed (m/s)')
    ax2 = fig.add_subplot(gs[0:1,5:8])
    ax2.plot(azim,rshp,color = 'darkgrey',label='azimuthal distribution')
    ax2.plot(azim,rshp_flt,color='k',label='smoothed signal')
    ax2.legend(loc=1,fontsize=6)
    t = ax2.text(0.01,0.8,'Max. Wind Speed Radial Gradient',transform=ax2.transAxes)
    t.set_bbox(dict(facecolor='c', alpha=0.5, edgecolor='darkcyan'))
    ax2.set_xlim(left=0,right=360)
    ax3 = fig.add_subplot(gs[1:2,5:8])
    ax3.plot(azim,rmaxwnd,color='firebrick',label='azimuthal distribution')
    ax3.plot(azim,rmaxwnd_flt,color='red',label='smoothed signal')
    ax3.legend(loc=1,fontsize=6)
    t = ax3.text(0.01,0.8,'RMW',transform=ax3.transAxes)
    t.set_bbox(dict(facecolor='c', alpha=0.5, edgecolor='darkcyan'))
    ax3.set_xlim(left=0,right=360)
    ax4 = fig.add_subplot(gs[2:3,5:8])
    ax4.plot(azim,r34,color='navy',label='azimuthal distribution')
    ax4.plot(azim,r34_flt,color='skyblue',label='smoothed signal')
    ax4.legend(loc=1,fontsize=6)
    t = ax4.text(0.01,0.8,'34-knots min. radius',transform=ax4.transAxes)
    t.set_bbox(dict(facecolor='c', alpha=0.5, edgecolor='darkcyan'))
    ax4.set_xlim(left=0,right=360)
    ax5 = fig.add_subplot(gs[3:4,5:8])
    ax5.plot(azim,maxwnd,color='darkgreen',label='azimuthal distribution')
    ax5.plot(azim,maxwnd_flt,color='chartreuse',label='smoothed signal')
    ax5.legend(loc=1,fontsize=6)
    t = ax5.text(0.01,0.8,'Max. Wind Speed',transform=ax5.transAxes)
    t.set_bbox(dict(facecolor='c', alpha=0.5, edgecolor='darkcyan'))
    ax5.set_xlim(left=0,right=360)
    ax5.set_xlabel('Azimuth (degrees)')
    if len(np.where(np.isnan(fft_shp)==False)[0])>0:
        ax6 = fig.add_subplot(gs[4:6,0:2])
        ax6.plot(freq,fft_shp,'k')
        ax6.stem(freq,fft_shp,'k')
        ax6.axvline(freq[i_sec_shp],label='limit between main and secondary frequencies',color='y',linestyle='--'),
        ax6.axhline(y=e90_shp,color='r',linestyle='-.'),
        ax6.axvline(x=f90_shp,color='r',linestyle='-.',label='90% of total area under the curve'),
        ax6.legend(),
        ax6.set_title('Radial gradient : integral='+'%.3f' %(integral_shp)+', int_main='+'%.3f' %(int_main_shp)+', f90='+'%.3f' %(f90_shp),fontsize=8),
        ax6.set_xlim(-0.1,20),
        ax6.axhline(y=0.1,color='darkgrey',label='threshold for peak detection'),
        ax6.stem(azim_pks_shp,azim_pks_energy_shp,linefmt='g',markerfmt='none', basefmt='none',label='detected peaks')
        ax6.legend(fontsize='x-small')
        ax7 = fig.add_subplot(gs[6:7,0:2], frameon=True, xticks=[], yticks=[])
        ax7.axis('off')
        cols = np.arange(1,11)
        cols_str = ['WN']
        cols_str.extend([str(ii) for ii in cols])
        cols_str = [cols_str]
        col2 = ['EL']
        col2.extend(['%.2f' %(i) for i in fft_shp[np.array(cols)]])
        cols_str.append(col2)
        colors = np.array(['whitesmoke' for ii in range(0,len(cols_str[0]))])
        colors[np.where(np.isin(cols,azim_pks_shp)==True)[0]+1]='seagreen'
        colors = np.vstack((colors,colors))
        table = ax7.table(cellText=cols_str,cellColours=colors,loc='center')
        prop = table.properties()
        cells = prop['child_artists']
        for cell in cells:
            cell.set_height(0.2)
            cell.set_fontsize(14)
    if len(np.where(np.isnan(fft_rmw)==False)[0])>0:
        ax8 = fig.add_subplot(gs[4:6,2:4])
        ax8.plot(freq,fft_rmw,'k')
        ax8.stem(freq,fft_rmw,'k')
        ax8.axvline(freq[i_sec_rmw],label='limit between main and secondary frequencies',color='y',linestyle='--'),
        ax8.axhline(y=e90_rmw,color='r',linestyle='-.'),
        ax8.axvline(x=f90_rmw,color='r',linestyle='-.',label='90% of total area under the curve'),
        ax8.set_title('RMW : integral='+'%.3f' %(integral_rmw)+', int_main='+'%.3f' %(int_main_rmw)+', f90='+'%.3f' %(f90_rmw),fontsize=8),
        ax8.set_xlim(-0.1,20),
        ax8.axhline(y=0.1,color='darkgrey',label='threshold for peak detection'),
        ax8.stem(azim_pks_rmw,azim_pks_energy_rmw,linefmt='g',markerfmt='none', basefmt='none',label='detected peaks')
        ax8.legend(fontsize='x-small')
        ax9 = fig.add_subplot(gs[6:7,2:4], frameon=True, xticks=[], yticks=[])
        ax9.axis('off')
        cols = np.arange(1,11)
        cols_str = ['WN']
        cols_str.extend([str(ii) for ii in cols])
        cols_str = [cols_str]
        col2 = ['EL']
        col2.extend(['%.2f' %(i) for i in fft_rmw[np.array(cols)]])
        cols_str.append(col2)
        colors = np.array(['whitesmoke' for ii in range(0,len(cols_str[0]))])
        colors[np.where(np.isin(cols,azim_pks_rmw)==True)[0]+1]='seagreen'
        colors = np.vstack((colors,colors))
        table = ax9.table(cellText=cols_str,cellColours=colors,loc='center')
        prop = table.properties()
        cells = prop['child_artists']
        for cell in cells:
            cell.set_height(0.2)
            cell.set_fontsize(14)
    if len(np.where(np.isnan(fft_r34)==False)[0])>0:
        ax10 = fig.add_subplot(gs[4:6,4:6])
        ax10.plot(freq,fft_r34,'k')
        ax10.stem(freq,fft_r34,'k')
        ax10.axvline(freq[i_sec_r34],label='limit between main and secondary frequencies',color='y',linestyle='--'),
        ax10.axhline(y=e90_r34,color='r',linestyle='-.'),
        ax10.axvline(x=f90_r34,color='r',linestyle='-.',label='90% of total area under the curve'),
        ax10.set_title('R34 : integral='+'%.3f' %(integral_r34)+', int_main='+'%.3f' %(int_main_r34)+', f90='+'%.3f' %(f90_r34),fontsize=8),
        ax10.set_xlim(-0.1,20),
        #plt.ylim(0,1.1),
        ax10.axhline(y=0.1,color='darkgrey',label='threshold for peak detection'),
        ax10.stem(azim_pks_r34,azim_pks_energy_r34,linefmt='g',markerfmt='none', basefmt='none',label='detected peaks')
        ax10.legend(fontsize='x-small')
        ax11 = fig.add_subplot(gs[6:7,4:6], frameon=True, xticks=[], yticks=[])
        ax11.axis('off')
        cols = np.arange(1,11)
        cols_str = ['WN']
        cols_str.extend([str(ii) for ii in cols])
        cols_str = [cols_str]
        col2 = ['EL']
        col2.extend(['%.2f' %(i) for i in fft_r34[np.array(cols)]])
        cols_str.append(col2)
        colors = np.array(['whitesmoke' for ii in range(0,len(cols_str[0]))])
        colors[np.where(np.isin(cols,azim_pks_r34)==True)[0]+1]='seagreen'
        colors = np.vstack((colors,colors))
        table = ax11.table(cellText=cols_str,cellColours=colors,loc='center')
        prop = table.properties()
        cells = prop['child_artists']
        for cell in cells:
            cell.set_height(0.2)
            cell.set_fontsize(14)
    if len(np.where(np.isnan(fft_mwnd)==False)[0])>0:
        ax12 = fig.add_subplot(gs[4:6,6:8])
        ax12.plot(freq,fft_mwnd,'k')
        ax12.stem(freq,fft_mwnd,'k')
        ax12.axvline(freq[i_sec_mwnd],label='limit between main and secondary frequencies',color='y',linestyle='--'),
        ax12.axhline(y=e90_mwnd,color='r',linestyle='-.'),
        ax12.axvline(x=f90_mwnd,color='r',linestyle='-.',label='90% of total area under the curve'),
        ax12.set_title('MWS : integral='+'%.3f' %(integral_mwnd)+', int_main='+'%.3f' %(int_main_mwnd)+', f90='+'%.3f' %(f90_mwnd),fontsize=8),
        ax12.set_xlim(-0.1,20),
        #plt.ylim(0,1.1),
        ax12.axhline(y=0.1,color='darkgrey',label='threshold for peak detection'),
        ax12.stem(azim_pks_mwnd,azim_pks_energy_mwnd,linefmt='g',markerfmt='none', basefmt='none',label='detected peaks')
        ax12.legend(fontsize='x-small')
        ax13 = fig.add_subplot(gs[6:7,6:8], frameon=True, xticks=[], yticks=[])
        ax13.axis('off')
        cols = np.arange(1,11)
        cols_str = ['WN']
        cols_str.extend([str(ii) for ii in cols])
        cols_str = [cols_str]
        col2 = ['EL']
        col2.extend(['%.2f' %(i) for i in fft_mwnd[np.array(cols)]])
        cols_str.append(col2)
        colors = np.array(['whitesmoke' for ii in range(0,len(cols_str[0]))])
        colors[np.where(np.isin(cols,azim_pks_mwnd)==True)[0]+1]='seagreen'
        colors = np.vstack((colors,colors))
        table = ax13.table(cellText=cols_str,cellColours=colors,loc='center')
        prop = table.properties()
        cells = prop['child_artists']
        for cell in cells:
            cell.set_height(0.2)
            cell.set_fontsize(14)
    plt.subplots_adjust(hspace = 0.8)
    plt.savefig(outpath+'plots/'+safe+'/spectral_analysis_'+safe+'.png')
    plt.close(fig)
    return locs,locs_smth,[freqs,ffts],[integral,int_main,int_sec,f90,e90]

def open_SAR_image(slice_SAR):
    print 'extracting SAR image info for file '+slice_SAR.split('/')[-2]+'...'
    nc = nc4.Dataset(slice_SAR,'r')
    lon = nc.variables['owiLon'][:]
    lat = nc.variables['owiLat'][:]
    nrcs = nc.variables['owiNrcs'][:]
    prepro = nc.groups['owiPreProcessing']
    F_3 = prepro.variables['Filter_3'][:]
    FB_2 = prepro.variables['FilterBinary_2'][:]
    nd = prepro.variables['ND_2'][:]
    winddir = prepro.variables['estimWindDir_2'][:]
    winddir[winddir<0] = winddir[winddir<0]+360
    try:
        UV = nc.groups['owiInversionTables_UV']
        windspd = UV.variables['owiWindSpeed_Tab_dualpol_2steps'][:]
    except:
        UV = nc.groups['owiInversionTables']
        windspd = UV.variables['owiWindSpeed_Tab_dualpol_2steps'][:]
    if len(np.shape(windspd.mask))==0:
        windspd.mask = np.zeros(np.shape(windspd))
    nrcs.mask = windspd.mask
    nd.mask = windspd.mask
    if len(np.where(np.isnan(lon))[0])>0:
        windspd.mask[np.where(np.isnan(lon))]=True
        lon[np.where(np.isnan(lon))] = np.nanmin(lon)
        lat[np.where(np.isnan(lat))] = np.nanmin(lat)
    nc.close()
    return lon,lat,windspd,winddir,nrcs,nd,FB_2,F_3

def coords_along_radius(x,y,lons,lats,spd):
    lon = []
    lat = []
    wind = []
    if np.nanmin(np.sqrt((lons-x)**2+(lats-y)**2)) <= 2*np.abs(np.diff(lons)[0,0]): 
        ii,jj = np.where(np.sqrt((lons-x)**2+(lats-y)**2)==np.nanmin(np.sqrt((lons-x)**2+(lats-y)**2)))
        i = ii[0]
        j = jj[0]
        lon.append(lons[i,j])
        lat.append(lats[i,j])
        wind.append(spd[i,j])
    else:
        lon.append(np.nan)
        lat.append(np.nan)
        wind.append(np.nan)
    return lon,lat,wind

def cross_45_sat(lon_eye,lat_eye,theta,lons,lats,spd,radius):
    R=np.arange(0,radius,0.05)
    for radius in R:
        x_rf = lon_eye +radius*np.sin(theta +np.pi/4)
        y_rf = lat_eye +radius*np.cos(theta +np.pi/4)
        x_lb = lon_eye +radius*np.sin(theta +5*np.pi/4)
        y_lb = lat_eye +radius*np.cos(theta +5*np.pi/4)
        x_lf = lon_eye +radius*np.sin(theta +7*np.pi/4)
        y_lf = lat_eye +radius*np.cos(theta +7*np.pi/4)
        x_rb = lon_eye +radius*np.sin(theta +3*np.pi/4)
        y_rb = lat_eye +radius*np.cos(theta +3*np.pi/4)
        lon_rf,lat_rf,wind_rf = coords_along_radius(x_rf,y_rf,lons,lats,spd)
        lon_lb,lat_lb,wind_lb = coords_along_radius(x_lb,y_lb,lons,lats,spd)
        lon_lf,lat_lf,wind_lf = coords_along_radius(x_lf,y_lf,lons,lats,spd)
        lon_rb,lat_rb,wind_rb = coords_along_radius(x_rb,y_rb,lons,lats,spd)
    return R,lon_rf,lat_rf,wind_rf,lon_lb,lat_lb,wind_lb,lon_lf,lat_lf,wind_lf,lon_rb,lat_rb,wind_rb

def make_nearest_ncfiles(list_obs,obs_type,list_model_files,path_model_outputs):
    list_nearest_files = []
    for nc_slice in list_obs:
        if obs_type == "S1":
            date = nc_slice[0].split('/')[-1].split('-')[4]
        date = datetime.datetime.strptime(date,'%Y%m%dt%H%M%S')
        slice_matching_files = []
        for model_out in list_model_files:
            nc = nc4.Dataset(path_model_outputs+model_out,'r')
            time_model = nc4.chartostring(nc.variables['Times'][:], encoding = 'utf-8')
            time_model = np.asarray([datetime.datetime.strptime(i,'%Y-%m-%d_%H:%M:%S') for i in time_model])
            try:
                rainc = nc.variables['RAINC'][:]
                rainnc = nc.variables['RAINNC'][:]
                rain_tot = rainnc+rainc
            except:
                rainnc = nc.variables['RAINNC'][:]
                rain_tot = rainnc
            nc.close()
            rain_6h=[rain_tot[0,:,:]]
            for tt in range(1,len(time_model)):
                rain_6h.append((rain_tot[tt,:,:]-rain_tot[tt-1,:,:])*24)
            if time_model[0]>date or time_model[-1]<date:
                slice_matching_files.append([])
            else:
                time_af = np.where(time_model-date==np.min([i for i in time_model-date if i>datetime.timedelta(0)]))[0]
                time_be = np.where(date-time_model==np.min([i for i in date-time_model if i>datetime.timedelta(0)]))[0]

                outfile1 = path_model_outputs+model_out[0:-3]+'_'+time_model[time_be[0]].strftime('%Y-%m-%d_%H:%M:%S')+'.nc'
                outfile2 = path_model_outputs+model_out[0:-3]+'_'+time_model[time_af[0]].strftime('%Y-%m-%d_%H:%M:%S')+'.nc'
                if os.path.isfile(outfile1):
                    os.system('rm '+outfile1)
                if os.path.isfile(outfile2):
                    os.system('rm '+outfile2)
                os.system('ncks -F -d Time,'+str(time_be[0]+1)+' '+path_model_outputs+model_out+' '+outfile1)
                os.system('ncks -F -d Time,'+str(time_af[0]+1)+' '+path_model_outputs+model_out+' '+outfile2)
                nc1 = nc4.Dataset(outfile1, 'r+')
                time = nc1.createVariable('time_ordinal',np.float64,('Time'))
                rain_d = nc1.createVariable('daily_rain',np.float64,('Time','south_north','west_east'))
                time[:] = datetime.date.toordinal(time_model[time_be][0])+(time_model[time_be][0].hour)/24.
                rain_d[:] = np.expand_dims(rain_6h[time_be[0]],axis=0)
                nc1.close()
                nc2 = nc4.Dataset(outfile2, 'r+')
                time = nc2.createVariable('time_ordinal',np.float64,('Time'))
                rain_d = nc2.createVariable('daily_rain',np.float64,('Time','south_north','west_east'))
                time[:] = datetime.date.toordinal(time_model[time_af][0])+time_model[time_af][0].hour/24.
                rain_d[:] = np.expand_dims(rain_6h[time_af[0]],axis=0)
                nc2.close()
                slice_matching_files.append([outfile1,outfile2])
        list_nearest_files.append(slice_matching_files)
    return list_nearest_files

def define_polygon_s1(lons_s1,lats_s1):
    ind_lonmin = np.where(lons_s1==np.min(lons_s1))
    ind_latmin = np.where(lats_s1==np.min(lats_s1))
    ind_lonmax = np.where(lons_s1==np.max(lons_s1))
    ind_latmax = np.where(lats_s1==np.max(lats_s1))
    poly = shp.Polygon(((lons_s1[ind_lonmin], lats_s1[ind_lonmin]), (lons_s1[ind_latmin], lats_s1[ind_latmin]), \
                        (lons_s1[ind_lonmax], lats_s1[ind_lonmax]), (lons_s1[ind_latmax], lats_s1[ind_latmax])))
    return poly

def points_out_of_polygon(lon,lat,polygon):
    i_out_s1 = []
    j_out_s1 = []
    for i in range(0,np.shape(lon)[0]):
        for j in range(0,np.shape(lat)[1]):
            point = shp.Point(lon[i,j],lat[i,j])
            if polygon.contains(point)==False:
                i_out_s1.append(i)
                j_out_s1.append(j)
    return i_out_s1,j_out_s1

#%%

def extract_GPM_near_eye(polygon,lon,lat,precip,alti):
    i_in = []
    j_in = []
    for ii in range(0,np.shape(lon)[0]):
        for jj in range(0,np.shape(lon)[1]):
            if shp.point.Point(lon[ii,jj],lat[ii,jj]).within(polygon):
                i_in.append(ii)
                j_in.append(jj)
    i_in = np.array(i_in)
    j_in = np.array(j_in)
    lons = lon[i_in,j_in]
    lats = lat[i_in,j_in]
    precip = precip[i_in,j_in]
    lon = precip*0
    lat = precip*0
    alt = precip*0
    for ii in range(0,np.shape(precip)[1]):
        lon[:,ii]=lons
        lat[:,ii]=lats
    for ii in range(0,np.shape(precip)[0]):
        alt[ii,:]=alti[i_in[ii],j_in[ii]]
    precip_masked = precip.ravel()
    precip = precip_masked[np.where(precip_masked.mask == False)]
    lons = lon.ravel()
    lons = lons[np.where(precip_masked.mask == False)]
    lats = lat.ravel()
    lats = lats[np.where(precip_masked.mask == False)]
    alti = alt.ravel()
    alti = alti[np.where(precip_masked.mask == False)]
    alti = np.asarray(alti)*0.001
    return lons,lats,precip,alti

def crossview_GPM(variables, ind_cross, quarter_str):
    vars_out = []
    for i in range(0,len(variables)):
        for j in range(0,len(ind_cross)):
            indi = ind_cross[j][0]
            indj = ind_cross[j][1]
            for ii in range(0,len(indi)):
                if ii == 0:
                    if np.isnan(indi[ii]):
                        var = np.ma.array(np.nan*variables[i][0,0],mask=True)
                    else:
                        var = np.ma.array(variables[i][indi[ii],indj[ii]])
                else:
                    if np.isnan(indi[ii]):
                        var = np.ma.vstack([var,np.ma.array(np.nan*variables[i][0,0],mask=True)])
                    else:
                        var = np.ma.vstack([var,variables[i][indi[ii],indj[ii]]])
            if quarter_str[j] == 'rf':
                var_rf = var
            elif quarter_str[j] == 'lf':
                var_lf = var
            elif quarter_str[j] == 'lb':
                var_lb = var
            elif quarter_str[j] == 'rb':
                var_rb = var
        var_lfrb = np.ma.concatenate([var_rb,var_lf])
        var_rflb = np.ma.concatenate([var_lb,var_rf])
        vars_out.append([var_lfrb,var_rflb])
    return vars_out

def coords_along_radius_gpm(x,y,lons,lats):
    if np.nanmin(np.sqrt((lons-x)**2+(lats-y)**2)) <= 2*np.abs(np.diff(lons)[0,0]): 
        ii,jj = np.where(np.sqrt((lons-x)**2+(lats-y)**2)==np.nanmin(np.sqrt((lons-x)**2+(lats-y)**2)))
        i = ii[0]
        j = jj[0]
    else:
        i = np.nan
        j = np.nan
    return i,j

def cross_45_GPM(lon_eye,lat_eye,theta,lons,lats,radius):
    R=np.arange(0,radius,0.05)
    [irf,jrf,ilb,jlb,ilf,jlf,irb,jrb] = [[],[],[],[],[],[],[],[]]
    for rad in R:
        x_rf = lon_eye +rad*np.sin(theta +np.pi/4)
        y_rf = lat_eye +rad*np.cos(theta +np.pi/4)
        x_lb = lon_eye +rad*np.sin(theta +5*np.pi/4)
        y_lb = lat_eye +rad*np.cos(theta +5*np.pi/4)
        x_lf = lon_eye +rad*np.sin(theta +7*np.pi/4)
        y_lf = lat_eye +rad*np.cos(theta +7*np.pi/4)
        x_rb = lon_eye +rad*np.sin(theta +3*np.pi/4)
        y_rb = lat_eye +rad*np.cos(theta +3*np.pi/4)
        i_rf,j_rf = coords_along_radius_gpm(x_rf,y_rf,lons,lats)
        i_lb,j_lb = coords_along_radius_gpm(x_lb,y_lb,lons,lats)
        i_lf,j_lf = coords_along_radius_gpm(x_lf,y_lf,lons,lats)
        i_rb,j_rb = coords_along_radius_gpm(x_rb,y_rb,lons,lats)
        irf.append(i_rf)
        jrf.append(j_rf)
        ilb.append(i_lb)
        jlb.append(j_lb)
        ilf.append(i_lf)
        jlf.append(j_lf)
        irb.append(i_rb)
        jrb.append(j_rb)
    return R,irf,jrf,ilb,jlb,ilf,jlf,irb,jrb

def extract_cross_var(var,indi,indj):
    indi = np.array(indi)
    indj = np.array(indj)
    if len(np.shape(var)) == 2:
        var_out = np.zeros(np.shape(indi))
        var_out[~np.isnan(indi)] = var[[indi[~np.isnan(indi)].astype(int)],[indj[~np.isnan(indj)].astype(int)]]
        var_out[np.where(np.isnan(indi))[0]] = np.nan
    elif len(np.shape(var)) == 3:
        var_out = np.zeros([np.shape(indi)[0],np.shape(var)[0]])
        var_out[~np.isnan(indi)] = np.transpose(var[:,indi[~np.isnan(indi)].astype(int),indj[~np.isnan(indj)].astype(int)])
        var_out[:,np.where(np.isnan(indi))] = np.nan
    return var_out

#%% SST


def mean_SST_along_track(list_files,type_SST,lon_eye,lat_eye,radius):
    
    mean_SST = []
    
    for i in range(0,len(lon_eye)-1):
        file_sst = list_files[i]
        if isinstance(file_sst,str):
            if type_SST == 'GDAS':
                nc = nc4.Dataset(file_sst,'r')
                sst = nc.variables['SKINTEMP'][0,:,:]
                sst = np.ma.array(sst)
                sst = sst.ravel()
                landmsk = nc.variables['LANDMASK'][0,:,:]
                landmsk = landmsk.ravel()
                sst.mask = landmsk
                lats = nc.variables['XLAT_M'][0,:,:]
                lats = lats.ravel()
                lons = nc.variables['XLONG_M'][0,:,:]
                lons[lons<0] = lons[lons<0]+360
                lons = lons.ravel()
                nc.close()
            elif type_SST == 'CFS':
                nc = nc4.Dataset(file_sst,'r')
                sst = nc.variables['SKINTEMP'][0,:,:]
                sst = np.ma.array(sst)
                sst = sst.ravel()
                landmsk = nc.variables['LANDMASK'][0,:,:]
                landmsk = landmsk.ravel()
                sst.mask = landmsk
                lats = nc.variables['XLAT_M'][0,:,:]
                lats = lats.ravel()
                lons = nc.variables['XLONG_M'][0,:,:]
                lons[lons<0] = lons[lons<0]+360
                lons = lons.ravel()
                nc.close()
            elif type_SST == 'Odyssea':
                nc = nc4.Dataset(file_sst,'r')
                sst = nc.variables['analysed_sst'][0,:,:]
                sst = np.ma.array(sst)
                landmsk = nc.variables['mask'][0,:,:]
                sst.mask[landmsk!=1.]=True
                lat = nc.variables['lat'][:]
                lon = nc.variables['lon'][:]
                lon[lon<0] = lon[lon<0]+360
                lons,lats=np.meshgrid(lon,lat)
                i_indomain = np.where((lons>np.min(lon_eye)-5) & (lons<np.max(lon_eye)+5) & (lats>np.min(lat_eye)-5) & (lats<np.max(lat_eye)+5))
                [sst,lons,lats] = [sst[i_indomain],lons[i_indomain],lats[i_indomain]]
                nc.close()
            i_near = np.where(haversine(lons,lats,lon_eye[i],lat_eye[i]) <= radius)
            mean_SST.append(np.ma.mean(sst[i_near])-273.15)
        else:
            mean_SST.append(np.nan)
    mean_SST = np.array(mean_SST)
        
    return mean_SST

def mean_MURSST(files, lon_eye, lat_eye, radius):
    for flsst in files:
        nc = nc4.Dataset(flsst,'r')
        sst = nc.variables['analysed_sst'][0]
        sst = np.ma.array(sst)
        landmsk = nc.variables['mask'][0,:,:]
        sst.mask = np.zeros(np.size(sst))
        sst.mask[landmsk!=1.]=True
        lat = nc.variables['lat'][:]
        lon = nc.variables['lon'][:]
        lon[lon<0] = lon[lon<0]+360
        lons,lats=np.meshgrid(lon,lat)
        nc.close()
    i_near = np.where(haversine(lons,lats,lon_eye,lat_eye) <= radius)
    mean_SST = np.ma.mean(sst[i_near])-273.15
    return mean_SST
    