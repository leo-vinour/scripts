
#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Fri Jun  8 11:59:09 2018

@author: lvinour
"""

""" Library for model and satellite data processing """

import matplotlib
matplotlib.use('Agg')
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
from scipy.stats import norm
from scipy.spatial import ConvexHull, Delaunay
from extract_track import extract_track, extract_track_ibtracs
from shapely.ops import cascaded_union, polygonize
from polylabel import polylabel
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib as mpl
import manga_cm
from data_plot_lib import plot_colourline, def_map_objects,make_cmap, plot_track, cmap_trck
from sklearn.model_selection import ParameterGrid
import sklearn.preprocessing as skprepro
from fit_ellipse import fit_ellipse, get_parameters, residuals, jac
from scipy import optimize
import cv2
import cmocean
import imageio
import subprocess
from scipy.stats import linregress
from basic_functions import nan_helper,def_map,haversine,dist_deg,scale,dist_pnt_line,mask_outliers,interp_nan,sliding_window,\
tonan_outliers,weight_data,smth_butter,comp_dir_storm,alpha_shape,diff_interp,smth_mean,smth_sig_expvar_pct
mangacm = manga_cm.manga_cm()

cm_cyc = make_cmap(['k','darkslategrey','teal','darkturquoise',
                    'turquoise','paleturquoise','lightcyan','azure','ivory','gold','darkorange','orangered','firebrick','m','magenta'])

#%%  Best-track processing functions

def basin_code_name(code):
    if (code == 'AL') | (code == 'NA'):
        basin = 'Northern Atlantic'
    elif code == 'EP':
        basin = 'Eastern Pacific'
    elif code == 'CP':
        basin = 'Central Pacific'
    elif code == 'WP':
        basin = 'Western Pacific'
    elif code == 'SH':
        basin = 'Southern Hemisphere'
    elif code == 'SI':
        basin = 'Southern Indian'
    elif code == 'SP':
        basin = 'Southern Pacific'
    elif (code == 'IO') | (code == 'NI'):
        basin = 'Northern Indian'
    elif (code == 'LS') | (code == 'SA'):
        basin = 'Southern Atlantic'
    else:
        basin = 'Unknown'
    return basin

def basin_name_code(name):
    if name == 'Northern Atlantic':
        basin = 'NA'
    elif name == 'Eastern Pacific':
        basin = 'EP'
    elif name == 'Central Pacific':
        basin = 'CP'
    elif name == 'Western Pacific':
        basin = 'WP'
    elif name == 'Southern Hemisphere':
        basin = 'SH'
    elif name == 'Southern Indian':
        basin = 'SI'
    elif name == 'Southern Pacific':
        basin = 'SP'
    elif name == 'Northern Indian':
        basin = 'IO'
    elif name == 'Southern Atlantic':
        basin = 'SA'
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


def extract_infos_bt(cycname,date,file_bt_ibtracs,ncfl_ibtracs,i_cyc,path_atcf,type_bt='atcf',ibt_agency=None):

    if type_bt=='atcf':
        track, spd, pres, time, basin, RMW, R34, bt_file = extract_track(cycname,date,path_atcf)
        time_obj = np.array([datetime.datetime.strptime(i,'%Y%m%d%H') for i in time])
        storm_dir = np.array([comp_dir_storm(date_ii,time_obj,np.array(track[0]),np.array(track[1])) for date_ii in time_obj])
        eye_diam = np.ma.copy(RMW)
        eye_diam.mask = eye_diam*0+1
        trspd = haversine(track[0][0:-2],track[1][0:-2],track[0][2::],track[1][2::])/2*1000
        trspd = np.hstack((haversine(track[0][0],track[1][0],track[0][1],track[1][1]),trspd,haversine(track[0][-2], \
                           track[1][-2],track[0][-1],track[1][-1])))
        trspd = ((trspd/np.gradient([i.total_seconds() for i in (time_obj-time_obj[0])]))).tolist()
        time = np.array([datetime.datetime.strftime(i,'%Y-%m-%d %H:%M:%S') for i in time_obj])

    elif type_bt == 'ibtracs':
        track, spd, pres, time, basin, RMW, R34, eye_diam, trspd, storm_dir,bt_file = extract_track_ibtracs(cycname,date, \
                                                                                        file_bt_ibtracs,ncfl_ibtracs,i_cyc,prefered_agency=ibt_agency)

    " change data format when necessary and compute rates of desired variables "
    time = np.array([datetime.datetime.strptime(i,'%Y-%m-%d %H:%M:%S') for i in time])
    if (len(spd) > 6)&(len(np.where(spd>0)[0])>0):
        order=min(1,len(spd)/3-1)
        spd_smth = smth_sig_expvar_pct(spd,expvar_frac=0.8,order=order,per_bool=False)
    else:
        spd_smth=spd

    "Interpolate variables at acquisition time"
    vect_time_secs = np.array([(tt-time[0]).total_seconds() for tt in time])
    x_eye_t = np.interp((date-time[0]).total_seconds(), vect_time_secs, track[0])
    y_eye_t = np.interp((date-time[0]).total_seconds(), vect_time_secs, track[1])
    spd_t = np.interp((date-time[0]).total_seconds(), vect_time_secs[~spd.mask], spd[~spd.mask].data)
    spd_smth_t = np.interp((date-time[0]).total_seconds(), vect_time_secs, spd_smth)
    pres_t = np.interp((date-time[0]).total_seconds(), vect_time_secs[~pres.mask], pres[~pres.mask].data)
    RMW_t = np.interp((date-time[0]).total_seconds(), vect_time_secs[~RMW.mask], RMW[~RMW.mask].data)
    R34_t = np.zeros(len(R34[0]))
    for ii in range(0,len(R34[0])):
        #print 'interp. R34'+str(ii)
        R34_ii = R34[:,ii]
        try:
            R34_t[ii] = np.interp((date-time[0]).total_seconds(), vect_time_secs[~R34_ii.mask], R34_ii[~R34_ii.mask].data)
        except:
            print(R34_ii)
            R34_ii = np.ma.array(np.zeros(len(R34)),mask = np.zeros(len(R34)))
            R34_t[ii] = np.interp((date-time[0]).total_seconds(), vect_time_secs[~R34_ii.mask], R34_ii[~R34_ii.mask].data)
    #R34_t = [np.interp((date-time[0]).total_seconds(), vect_time_secs[~R34.mask[:,ii]], R34[:,ii][~R34.mask[:,ii]].data) for ii in range(0,np.shape(R34)[1])]
    storm_dir_t = np.interp((date-time[0]).total_seconds(), vect_time_secs, storm_dir)    
    trspd_t = np.interp((date-time[0]).total_seconds(), vect_time_secs, trspd)
    category = cat_saff_simp(spd_t)
    
    dict_out = {'X_EYE':x_eye_t,'Y_EYE':y_eye_t,'SPD':spd_t,'SPD_SMTH':spd_smth_t,'CAT':category,'PRES':pres_t,'RMW':RMW_t,'R34':R34_t,
                'TRSPD':trspd_t,'STORM_DIR':storm_dir_t,'BT_SCFILE':bt_file,'TIME_VECT':time,'XEYE_VECT':track[0],
                'YEYE_VECT':track[1],'INTENS_VECT':spd,'RMW_VECT':RMW,'TRSPD_VECT':trspd}
    
    return basin,dict_out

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

def smth_sig_list(variables,cycnames,time_vect,**kwargs):
    variables_smth = []
    for i in range(0,len(variables)):
        var = np.ma.array(variables[i].copy(),mask=variables[i].copy()*0)
        for event in list(set(cycnames)):
            inds_ev = np.where(cycnames==event)[0]
            var_event = var[cycnames==event]
            t_ev = np.array([(time_vect[kk]-time_vect[0]).total_seconds() for kk in inds_ev])
            if len(np.where(var_event.mask==False)[0])>12:
                var_event_smth = smth_sig_expvar_pct(var_event,t_vect=t_ev,**kwargs)
                var[cycnames==event]=var_event_smth
            else:
                var[cycnames==event]=var_event
        variables_smth.append(var)
    return variables_smth



def grad_sig_list(variables,cycnames,time_vect=[]):
    for i in range(0,len(variables)):
        var = np.ma.array(variables[i].copy(),mask=variables[i].copy()*0)
        for event in list(set(cycnames)):
            var_event = var[cycnames==event]
            if time_vect == []:
                var_event_grd = np.gradient(var_event)
            else:
                tt_event = np.array([(ii-datetime.datetime(1,1,1)).total_seconds() for ii in time_vect[cycnames==event]])
                var_event_grd = np.gradient(var_event)/np.gradient(tt_event)
            var[cycnames==event]=var_event_grd
        variables[i] = var
    return variables
    

def extract_events_from_sig(sig,t_vect):

    sig_smth = smth_sig_expvar_pct(sig,expvar_frac=0.5)
    grad_sig_smth_norm = np.gradient(sig_smth)
    fluct = smth_mean(np.abs(sig-sig_smth),window=6)/np.mean(np.abs(grad_sig_smth_norm))
    flag_vars = sig_smth.copy()*0.
    flag_pk = sig_smth.copy()*0.
    flag_tg = sig_smth.copy()*0.
    flag_fluct = sig_smth.copy()*0.
    grads_inc = []
    inds_inc = []
    grads_dec = []
    inds_dec = []
    inds_flc = []
    for tt in range(0,len(sig_smth)):
        if np.mean(grad_sig_smth_norm[tt-3:tt+3])>0:
            grads_inc.append(grad_sig_smth_norm[tt])
            inds_inc.append(tt)
            if len(inds_dec)>0:
                flag_vars[inds_dec] = np.mean(grads_dec)
                if np.mean(grads_dec)<-1.:
                    flag_pk[inds_dec[0]]=1
                inds_dec = []
                grads_dec = []
        elif np.mean(grad_sig_smth_norm[tt-3:tt+3])<0:
            grads_dec.append(grad_sig_smth_norm[tt])
            inds_dec.append(tt)
            if len(inds_inc)>0:
                flag_vars[inds_inc] = np.mean(grads_inc)
                if np.mean(grads_inc)>1.:
                    flag_tg[inds_inc[0]]=1
                inds_inc = []
                grads_inc = []
        if fluct[tt]>8:
            inds_flc.append(tt)
        else:
            if len(inds_flc)>6:
                flag_fluct[inds_flc]=1.
            inds_flc = []

    flag_fluct[flag_fluct==0.]=np.nan
    flag_vars[flag_vars==0.]=np.nan
    flag_pk[flag_pk==0.]=np.nan
    flag_tg[flag_tg==0.]=np.nan

    return flag_fluct,flag_vars,flag_pk,flag_tg


def extract_long_phases(vector,time_vect,smth=True,t_carac=12,thr_val='default',window=3):

    if smth:
        vector_smth = smth_mean(vector,window=30)
    else:
        vector_smth = vector
    vector_rate_smth = np.gradient(vector_smth)/np.gradient(np.array([(tt-datetime.datetime(1,1,1)).total_seconds() for tt in time_vect]))*3600*24
    if thr_val=='default':
        thr_val = np.median(np.abs(vector_rate_smth))
        print('default threshold = '+'%.4f' %(thr_val))
    if thr_val=='quarter':
        thr_val = np.quantile(np.abs(vector_rate_smth),0.75)
        print('default threshold = '+'%.4f' %(thr_val))
    increases = []
    decreases = []
    flats = []
    inds_int = []
    inds_dec = []
    inds_flt = []
    for tt in range(0,len(vector)):
        if np.mean(np.abs(vector_rate_smth[tt-window:tt+window]))>thr_val:
            if np.mean(vector_rate_smth[tt-window:tt+window])>thr_val:
                inds_int.append(tt)
                if len(inds_dec)>0:
                    if len(inds_dec)>t_carac:
                        decreases.append(inds_dec)
                    inds_dec = []
                if len(inds_flt)>0:
                    if len(inds_flt)>t_carac:
                        flats.append(inds_flt)
                    inds_flt = []            
            elif np.mean(vector_rate_smth[tt-window:tt+window])<thr_val:
                inds_dec.append(tt)
                if len(inds_int)>0:
                    if len(inds_int)>t_carac:
                        increases.append(inds_int)
                    inds_int = []
                if len(inds_flt)>0:
                    if len(inds_flt)>t_carac:
                        flats.append(inds_flt)
                    inds_flt = []            
        else:
            inds_flt.append(tt)
            if len(inds_dec)>0:
                if len(inds_dec)>t_carac:
                    decreases.append(inds_dec)
                inds_dec = []
            if len(inds_int)>0:
                if len(inds_int)>t_carac:
                    increases.append(inds_int)
                inds_int = []
    if len(inds_dec)>t_carac:
        decreases.append(inds_dec)
    elif len(inds_int)>t_carac:
        increases.append(inds_int)
    elif len(inds_flt)>t_carac:
        flats.append(inds_flt)

    return [increases,decreases,flats]


#%%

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

def proc_research_eye(lon,lat,var,lon_eye_ref,lat_eye_ref,rad_research):

    """ This function runs a research procedure to find a stable low wind area inside a given radius around a given position, by \
    iteratively computing a low wind barycenter and searching for a recurring point 
    Inputs : lon,lat,var = 2D fields of longitude, latitude, variable to process. 
    lon_eye_ref,lat_eye_ref =  longitude and latitude of reference center. rad_research = research radius
    Outputs : lon_eye_lwnd_new,lat_eye_lwnd_new=new position of the low wind barycenter;
    i_lwind_new,j_lwind_new=new indices of the low wind barycenter;
    n_iter=number of iterations performed;
    lons_eye,lats_eye=list of consecutive center positions computed"""

    # compute a first low wind barycenter #

    i_close,j_close = np.ma.where(haversine(lon,lat,lon_eye_ref,lat_eye_ref)<=rad_research)
    i_lwind,j_lwind = np.ma.where((var<np.ma.min(var[i_close,j_close])+0.05*(np.ma.max(var[i_close,j_close])-np.ma.min(var[i_close,j_close])))& \
                                  (haversine(lon,lat,lon_eye_ref,lat_eye_ref)<=rad_research))      
    i_eye_l = int(np.floor(np.ma.median(i_lwind)))
    j_eye_l = int(np.floor(np.ma.median(j_lwind)))
    lon_eye_lwnd = lon[i_eye_l,j_eye_l]
    lat_eye_lwnd = lat[i_eye_l,j_eye_l]
#
#    i_close,j_close = np.ma.where(haversine(lon,lat,lon_eye_lwnd,lat_eye_lwnd)<=rad_research)
#    i_lwind_new,j_lwind_new = np.ma.where((var<np.ma.min(var[i_close,j_close])+0.05*(np.ma.max(var[i_close,j_close])-np.ma.min(var[i_close,j_close])))& \
#                          (haversine(lon,lat,lon_eye_lwnd,lat_eye_lwnd)<=rad_research))
#    i_lwind_new,j_lwind_new = i_lwind_new[~np.isnan(tonan_outliers((i_lwind_new*j_lwind_new).astype(float),m=3))],\
#    j_lwind_new[~np.isnan(tonan_outliers((i_lwind_new*j_lwind_new).astype(float),m=3))]
#    i_eye_l = int(np.floor(np.ma.median(i_lwind_new)))
#    j_eye_l = int(np.floor(np.ma.median(j_lwind_new)))
    
    # Iteratively, compute low wind barycenters around the first one, and stock them in an array. #
    # If a value is found 2 times in the array, it is kept as the final position #
    # If more than 10 iterations are necessary, the loop stops #
    
    lon_eye_lwnd_new = lon_eye_lwnd.copy() #lon[i_eye_l,j_eye_l]
    lat_eye_lwnd_new = lat_eye_lwnd.copy() #lat[i_eye_l,j_eye_l]
    n_iter = 0
    lons_eye = []
    lats_eye = []
    while (not [lon_eye_lwnd_new,lat_eye_lwnd_new] in np.column_stack((lons_eye,lats_eye))):
        lons_eye.append(lon_eye_lwnd_new)
        lats_eye.append(lat_eye_lwnd_new)
        if n_iter > 10:
            break
        if n_iter >= 1:
            lon_eye_lwnd,lat_eye_lwnd = lon_eye_lwnd_new,lat_eye_lwnd_new
        i_close,j_close = np.ma.where(haversine(lon,lat,lon_eye_lwnd,lat_eye_lwnd)<=rad_research)
        i_lwind_new,j_lwind_new = np.ma.where((var<np.ma.min(var[i_close,j_close])+0.05*(np.ma.max(var[i_close,j_close])-np.ma.min(var[i_close,j_close]))) & \
                                              (haversine(lon,lat,lon_eye_lwnd,lat_eye_lwnd)<=rad_research))
        i_lwind_new,j_lwind_new = i_lwind_new[~np.isnan(tonan_outliers((i_lwind_new*j_lwind_new).astype(float),m=3))],\
            j_lwind_new[~np.isnan(tonan_outliers((i_lwind_new*j_lwind_new).astype(float),m=3))]
        i_eye_l = int(np.floor(np.ma.median(i_lwind_new)))
        j_eye_l = int(np.floor(np.ma.median(j_lwind_new)))
        lon_eye_lwnd_new = lon[i_eye_l,j_eye_l]
        lat_eye_lwnd_new = lat[i_eye_l,j_eye_l]
        n_iter += 1
        #print n_iter,lon_eye_lwnd,lat_eye_lwnd_new,lon_eye_lwnd_new,lat_eye_lwnd_new
        
    return lon_eye_lwnd_new,lat_eye_lwnd_new,i_lwind_new,j_lwind_new,n_iter,lons_eye,lats_eye

def track_eye_sar(lon,lat,lon_eye_fg,lat_eye_fg,spd,rad,outpath,safe,redo=0,plot=True):
    """ This procedure tracks the eye position applying a recursive method based on the research of a stable low wind area \
    close to the maximum wind area on the wind field.
    Inputs : lon=longitude, lat=latitude, lon_eye_fg=first guess of center longitude, lat_eye_fg=f.g. of center latitude, \
    spd=Wind Speed 2D field, rad=distance reference for reserach radii (km), default=300km"""
    if (not os.path.isfile(outpath+'data/'+safe+'/lon_lat_eye_'+safe+'.txt')) | (os.path.isfile(outpath+'data/'+safe+'/lon_lat_eye_'+safe+'.txt') & (redo==1)):
    
        dist_search_1 = rad
    
        var = spd
        
        # extract indices close to the eye first guess (r<rad) #
        
        i_close,j_close = np.where((haversine(lon,lat,lon_eye_fg,lat_eye_fg)<=dist_search_1))
        
        # set highest values to NaN (arbitrarily, the 200 highest values, to avoid errors in maximum area location #
        var_no_outl = var.copy()
        var_no_outl[var_no_outl.mask==True] = np.nan
        var_no_outl[np.where(var>=np.nanquantile(var_no_outl[i_close,j_close],1.-200./np.size(var_no_outl)))] = np.nan
    
        # extract high wind area in the research radius, as the locations where the wind is above the 90% quantile of #
        # the wind inside this radius #
        
        i_hwind,j_hwind = np.ma.where((var_no_outl >= np.nanquantile(var_no_outl[haversine(lon,lat,lon_eye_fg,lat_eye_fg)<=dist_search_1],0.9)) & \
                                      (haversine(lon,lat,lon_eye_fg,lat_eye_fg)<=dist_search_1))
    
        # define maximum wind position as the barycenter of these high wind points # 
        
        i_eye_h = int(np.floor(np.ma.mean(i_hwind)))
        j_eye_h = int(np.floor(np.ma.mean(j_hwind)))
        lon_eye_hwnd = lon[i_eye_h,j_eye_h]
        lat_eye_hwnd = lat[i_eye_h,j_eye_h]
    
        # define a new and smaller research radius around the maximum wind barycenter #
        
        dist_search_2 = max(rad/2,1.5*haversine(lon_eye_hwnd,lat_eye_hwnd,lon_eye_fg,lat_eye_fg))
        
        # run a research procedure for a low wind area inside this new radius #
    
        lon_eye,lat_eye,i_lwind,j_lwind,n_iter,lons_eye,lats_eye = proc_research_eye(lon,lat,spd,lon_eye_hwnd,lat_eye_hwnd,dist_search_2)
        i_iter = 0
    
        locs_eye_proc = [[lon_eye,lat_eye,lons_eye,lats_eye,dist_search_2]]
        error_flag='Center OK'
        # control on the eye position : if the found barycenter is too far from the high wind area or the eye first guess, \
        # the procedure is reproduced with a smaller research radius (0.8*rad). This step is iterated up to ten times until\
        # a center is found close enough. If no point is found, the position kept is the first guess, i.e. the procedure failed.
        
        while(min(haversine(lon_eye,lat_eye,lon_eye_hwnd,lat_eye_hwnd),haversine(lon_eye,lat_eye,lon_eye_fg,lat_eye_fg))>rad/2):
            i_iter+=1
            if i_iter > 10:
                lon_eye,lat_eye = lon_eye_fg,lat_eye_fg
                error_flag='Too much iterations, pos=default' 
                break
            dist_search_2 = dist_search_2*0.8
            lon_eye,lat_eye,i_lwind,j_lwind,n_iter,lons_eye_sch,lats_eye_sch = proc_research_eye(lon,lat,spd,lon_eye_hwnd,lat_eye_hwnd,dist_search_2)
            locs_eye_proc.append([lon_eye,lat_eye,lons_eye_sch,lats_eye_sch,dist_search_2])
            

        if (haversine(lon_eye,lat_eye,lon_eye_hwnd,lat_eye_hwnd)>10*haversine(lon_eye_hwnd,lat_eye_hwnd,lon_eye_fg,lat_eye_fg)):
            error_flag='center too far from high wind area'
            
        msk_hwind = spd*0
        msk_lwind = spd*0
        msk_hwind[np.ma.where(haversine(lon,lat,lon_eye_fg,lat_eye_fg)<=dist_search_1)]=1
        msk_lwind[np.ma.where(haversine(lon,lat,lon_eye_hwnd,lat_eye_hwnd)<=dist_search_2)]=1

        flout = open(outpath+'data/'+safe+'/lon_lat_eye_'+safe+'.txt','w')
        flout.write(str(lon_eye)+', '+str(lat_eye)+', '+str(error_flag))
        flout.close()

        if plot:
            fig,ax = plt.subplots(figsize=(10,10))
            ax.set_title(outpath.split('/')[-1])
            pcol = ax.pcolormesh(lon,lat,spd,cmap='gray')
            cntl = ax.contour(lon,lat,msk_lwind,levels=1,colors='b',linestyles='dashed',zorder=1)
            cnth = ax.contour(lon,lat,msk_hwind,levels=1,colors='g',linestyles='dashed',zorder=1)
            hw = ax.plot(lon[i_hwind,j_hwind],lat[i_hwind,j_hwind],'o',color='turquoise',markeredgewidth=0.5,markersize=2.5,label='High wind points (>75%)')
            lw = ax.plot(lon[i_lwind,j_lwind],lat[i_lwind,j_lwind],'o',color='darkred',markeredgewidth=0.5,markersize=2.5,label='Low wind points (<10%)')
            bt = ax.plot(lon_eye_fg,lat_eye_fg,'+g',label='Best-track eye')
            blw = ax.plot(lon_eye,lat_eye,'or',label='Estimated eye position')
            bhw = ax.plot(lon_eye_hwnd,lat_eye_hwnd,'xb',label='High wind barycenter')
            h1,_=cntl.legend_elements()
            h2,_=cnth.legend_elements()
            plt.grid(True)
            ax1 = plt.gca()
            ax1.legend([h1[0],h2[0],hw[0],lw[0],bt[0],blw[0],bhw[0]],['Search Radius for Hwind Barycenter','Search Radius for eye estim.','High wind points (>75%)','Low wind points (<10%)','Best-track eye','Estimated eye position','High wind barycenter'],prop={'size': 12})
            divider = make_axes_locatable(ax1)
            cax = divider.append_axes("right", size = "2%", pad=0.02)
            cbar = plt.colorbar(pcol,cax=cax)
            cbar.ax.set_ylabel('Wind Speed (m/s)')
            plt.savefig(outpath+'plots/'+safe+'/eye_pos_algo_'+safe+'.png')
            plt.close(fig)
    else:
        flin = open(outpath+'data/'+safe+'/lon_lat_eye_'+safe+'.txt','r')
        lines = flin.readlines()
        lon_eye = float(lines[0].split(', ')[0])
        lat_eye = float(lines[0].split(', ')[1])
        error_flag = lines[0].split(', ')[2]
    return lon_eye,lat_eye,error_flag

def rmv_outside_field(lon,lat,lon2,lat2,var):
    """ Mask the points of variable var on grid lon2,lat2 that are outside of a second grid lon,lat. Masking is carried out \
    by computing the convex hull polygon of the second grid and masking points that are not contained in this polygon """
    hull = ConvexHull(np.transpose([lon.ravel(),lat.ravel()]))
    poly = shp.Polygon(hull.points[hull.vertices])
    for i in range(0,np.shape(lon2)[0]):
        for j in range(0,np.shape(lon2)[1]):
            if poly.contains(shp.Point(lon2[i,j],lat2[i,j]))==False:
                var.mask[i,j]=True
    return var

def cart2pol(rad,az,x_c,y_c,xx,yy,var,dir_trck,method='nearest'):
    if (type(var) != np.ma.MaskedArray):
        var = np.ma.array(var)
        var.mask = var*0
    if  type(var.mask) == np.bool_:
        var = np.ma.array(var)
        var.mask = var*0
    x_pol = []
    y_pol = []
    var_pol = []
    for r in rad:
        thetar = az*np.pi/180.
        x_pol.append(x_c+r*np.cos(dir_trck+thetar))
        y_pol.append(y_c+r*np.sin(dir_trck+thetar))
    x_pol = np.array(x_pol)
    y_pol = np.array(y_pol)
    var_pol = interp.griddata((xx.ravel(),yy.ravel()),var.ravel(),(x_pol,y_pol),method)
    var_pol = rmv_outside_field(xx,yy,x_pol,y_pol,var_pol)
    var_pol.mask[np.isnan(var_pol)]=True
    return x_pol,y_pol,var_pol

    

def cart2pol_sar(r_vect,theta_vect,x_c,y_c,xx,yy,dir_trck_bt,variables,outpath,safe,method='nearest',redo=0,plot=True):
    if (not os.path.isfile(outpath+'data/'+safe+'/pol_var_'+safe+'.nc')) | (redo==1):

        vars_pol = []
        for var in variables:
            lon_pol,lat_pol,var_pol = cart2pol(r_vect,theta_vect,x_c,y_c,xx,yy,var,dir_trck_bt,method=method)
            vars_pol.append(var_pol)
        if os.path.isfile(outpath+'data/'+safe+'/pol_var_'+safe+'.nc'):
            os.system('rm '+outpath+'data/'+safe+'/pol_var_'+safe+'.nc')
        dataset = nc4.Dataset(outpath+'data/'+safe+'/pol_var_'+safe+'.nc','w',format='NETCDF4')
        dataset.createDimension('radius',len(r_vect))
        dataset.createDimension('azimuth',len(theta_vect))
        lonpol = dataset.createVariable('lon_pol',np.float32,('radius','azimuth'))
        lonpol[:] = lon_pol
        latpol = dataset.createVariable('lat_pol',np.float32,('radius','azimuth'))
        latpol[:] = lat_pol
        for ii in range(0,len(vars_pol)):
            var_ii = dataset.createVariable('var'+str(ii),np.float32,('radius','azimuth'),fill_value=vars_pol[ii].fill_value)
            var_ii[:] = vars_pol[ii]
            var_ii_msk = dataset.createVariable('var_msk_'+str(ii),np.float32,('radius','azimuth'))
            var_ii_msk[:] = vars_pol[ii].mask
        dataset.close()
        
    else:
        nc = nc4.Dataset(outpath+'data/'+safe+'/pol_var_'+safe+'.nc','r',format='NETCDF4')
        lon_pol = nc.variables['lon_pol'][:]
        lat_pol = nc.variables['lat_pol'][:]
        vars_pol = []
        for i in range(0,len(variables)):
            var_i = nc.variables['var'+str(i)][:]
            var_i = np.ma.array(var_i,mask=nc.variables['var_msk_'+str(i)][:])
            vars_pol.append(var_i)
        nc.close()
    
    if plot==True:
        fig,ax = plt.subplots(figsize=(10,10))
        ax.set_title(outpath.split('/')[-1])
        map = def_map(x_c,y_c,np.max(r_vect)/2,np.max(r_vect)/2)
        map.drawmapscale(x_c, y_c-np.max(r_vect)/2+np.max(r_vect)/10, x_c, y_c, 50, \
                         barstyle='fancy', fontsize = 12)
        def_map_objects(map,4,4,tickfontsize=10)
        xx_pol,yy_pol = map(lon_pol,lat_pol)
        xx_eye,yy_eye = map(x_c,y_c)
        map.contourf(xx_pol,yy_pol,vars_pol[0],levels=np.linspace(np.min(vars_pol[0]),np.max(vars_pol[0]),50),cmap='gray')
        map.plot(xx_eye,yy_eye,'o',markersize=10, markerfacecolor='r',markeredgecolor='k')
        plt.savefig(outpath+'plots/'+safe+'/polar_snap_'+safe+'.png')
        plt.close(fig)

    return lon_pol,lat_pol,vars_pol

#V_{Chavas} = \frac{1}{r}*(M_{RMW}*(\frac{2*(\frac{r}{RMW})^{2}}{2-\frac{C_{K}}{C_{D}}+\frac{C_{K}}{C_{D}}}*(\frac{r}{RMW})^{2})^{\frac{1}{2-\frac{C_{K}}{C_{D}}}}-\frac{1}{2}*f*r^{2})*V^{\alpha}, \begin{cases}\alpha=0 & r < RMW\\\alpha= \alpha & r > RMW\end{cases}


def cmp_chavas_profile(rmax,vmax,lat,alpha=0.,ck_cd = 1.):

    ''' inner-core radial model from Chavas et al., 2015 '''

    rmax*=1000.
    rad = np.linspace(0,20*rmax,6000)    
    omega = 2*np.pi/(24*3600)
    f = 2*omega*np.sin(np.abs(lat*np.pi/180))
    Mm = rmax*vmax+1./2*f*rmax**2
    r_rm = rad/rmax
    inds_lower = np.where((r_rm>0.) & (r_rm<1.))
    
    if ck_cd == 'param':
        ck_cd = 0.00055*vmax**2-0.0259*vmax+0.763
        
    V_chav = 1/rad*(Mm*(2*(r_rm)**2/(2-ck_cd+ck_cd*(r_rm)**2))**(1/(2-ck_cd))-1./2*f*rad**2)
    
    V_chav[inds_lower]*=r_rm[inds_lower]**alpha
    
    V_chav[V_chav<0] = np.nan
    V_chav[0] = 0

    return V_chav,rad/1000.

def cmp_ellipse_accuracy(lons_shp,lats_shp,a,b,h,k,tau,az,nan_handle=False,nan_inds=[]):

    # parametric equation of the ellipse

    az_rad = az*np.pi/180.-tau
    lons_el = h+np.cos(tau)*a*np.cos(az_rad)-np.sin(tau)*b*np.sin(az_rad)
    lats_el = k+np.sin(tau)*a*np.cos(az_rad)+np.cos(tau)*b*np.sin(az_rad)
    perimeter = np.sum(np.sqrt(np.diff(lons_shp)**2+np.diff(lats_shp)**2))
    # ellipse accuracy : defined as the sum of differences between ellipse points and closest shape point
    if nan_handle==True:
        mask = np.zeros(np.array(lons_shp).shape,dtype=bool) #np.ones_like(a,dtype=bool)
        mask[nan_inds] = True
        error = np.sum(np.min(scp.spatial.distance.cdist(np.column_stack([np.array(lons_shp)[~mask],np.array(lats_shp)[~mask]]),np.column_stack([np.array(lons_el)[~mask], \
                                                                          np.array(lats_el)[~mask]])),axis=0))/perimeter
    else:
        error = np.sum(np.min(scp.spatial.distance.cdist(np.column_stack([lons_shp,lats_shp]),np.column_stack([lons_el,lats_el])),axis=0))/perimeter

    return lons_el,lats_el,error

def make_param_ranges(param_list,ranges,extents):
    #this function generates ranges of parameters given the parameters, the ranges ([min,max]) and the extent (number of points in the range)
    params_out = []
    for i in range(0,len(param_list)):
        p = param_list[i]
        if extents[i]>1:
            param_out = np.linspace(p+ranges[i][0],p+ranges[i][1],extents[i])
        else:
            param_out = np.array([p])
        params_out.append(param_out)
    return params_out

def fit_ellipse_to_eye(lon_eye,lat_eye,lons_shp,lats_shp,azim,nan_handle=False,nan_inds=[]):

    """ This function fits an ellipse on an azimuthal signal by recursively optimizing the ellipse parameters to minimize the distance \
    between the ellipse and the original signal.\n\nInputs : \nTC eye position (lon_eye and lat_eye); longitudes and latitudes composing 
    the fitted signal (lons_shp,lats_shp); azimuth vector (azim); option for handling NaN values (nan_handle); indices of nan values of the raw signal (array nan_inds if nan_handle=True)\n\n
    Outputs : longitudes and latitudes of ellipse points (lons_el_new,lats_el_new); best accuracy found after optimization, i.e. smallest distance between points and ellipse (acc_best); dictionnary with best 
    set of parameters (semi-major and semi-minor axes a and b, center coordinates h and k, orientation tau) (params_new)
    """

    poly_shp = shp.Polygon(np.column_stack([lons_shp,lats_shp]))
    rect_bounding_shp = poly_shp.minimum_rotated_rectangle
    h = polylabel(rect_bounding_shp).x
    k = polylabel(rect_bounding_shp).y
    sides_length = np.sqrt(np.diff(rect_bounding_shp.exterior.xy[0])**2+np.diff(rect_bounding_shp.exterior.xy[1])**2)
    a = np.max(sides_length)/2
    b = np.min(sides_length)/2
    lon_a_1 = rect_bounding_shp.exterior.xy[0][sides_length.argmax()]
    lon_a_2 = rect_bounding_shp.exterior.xy[0][sides_length.argmax()+1]
    lat_a_1 = rect_bounding_shp.exterior.xy[1][sides_length.argmax()]
    lat_a_2 = rect_bounding_shp.exterior.xy[1][sides_length.argmax()+1]
    lons_side,lats_side = np.array([lon_a_1,lon_a_2]),np.array([lat_a_1,lat_a_2])
    tau = np.arctan((max(lats_side)-min(lats_side))/(max(lons_side)-min(lons_side)))*np.sign(lats_side[lons_side.argmax()]-lats_side[lons_side.argmin()])
    lons_el,lats_el,acc = cmp_ellipse_accuracy(lons_shp,lats_shp,a,b,h,k,tau,azim,nan_handle=nan_handle,nan_inds=nan_inds)
    if nan_handle==False:
        h_r,k_r,a_r,b_r,tau_r = make_param_ranges([h,k,a,b,tau],[[-0.03,0.03],[-0.03,0.03],[-a/10,a/10],[-b/10,b/10],[-20*np.pi/180,20*np.pi/180]],[3,3,7,7,11])
    else:
        h_r,k_r,a_r,b_r,tau_r = make_param_ranges([h,k,a,b,tau],[[-0.3,0.3],[-0.3,0.3],[-a/2,a/2],[-b/2,b/2],[-45*np.pi/180,45*np.pi/180]],[3,3,7,7,11])
    grid = ParameterGrid({'a':a_r,'b':b_r,'h':h_r,'k':k_r,'tau':tau_r})
    acc_coefs = []
    ii=0
    for params in grid:
        lons_el,lats_el,acc = cmp_ellipse_accuracy(lons_shp,lats_shp,params['a'],params['b'],params['h'],params['k'],params['tau'],azim,nan_handle=nan_handle,nan_inds=nan_inds)
        acc_coefs.append(acc)
        ii+=1
    params_new = grid[np.array(acc_coefs).argmin()]
    a,b,h,k,tau = params_new['a'],params_new['b'],params_new['h'],params_new['k'],params_new['tau']
    if nan_handle==False:
        h_r,k_r,a_r,b_r,tau_r = make_param_ranges([h,k,a,b,tau],[[-0.005,0.005],[-0.005,0.005],[-a/50,a/50],[-b/50,b/50],[-2*np.pi/180.,2*np.pi/180.]],[3,3,5,5,5])
    else:
        h_r,k_r,a_r,b_r,tau_r = make_param_ranges([h,k,a,b,tau],[[-0.05,0.05],[-0.05,0.05],[-a/10,a/10],[-b/10,b/10],[-20*np.pi/180.,20*np.pi/180.]],[3,3,5,5,10])
    grid = ParameterGrid({'a':a_r,'b':b_r,'h':h_r,'k':k_r,'tau':tau_r})
    acc_coefs = []
    for params in grid:
        lons_el,lats_el,acc = cmp_ellipse_accuracy(lons_shp,lats_shp,params['a'],params['b'],params['h'],params['k'],params['tau'],azim)
        acc_coefs.append(acc)
    params_new = grid[np.array(acc_coefs).argmin()]
    lons_el_new,lats_el_new,acc_best = cmp_ellipse_accuracy(lons_shp,lats_shp,params_new['a'],params_new['b'],params_new['h'],params_new['k'],params_new['tau'],azim,nan_handle=nan_handle,nan_inds=nan_inds)
    
    return lons_el_new,lats_el_new,acc_best,params_new

def get_avg_azim_wind(wind_pol,i,k):
    """ This funtion averages a radial signal with its azimuth neighbors\
    Inputs : wind_pol (polar projected signal), i (azimuth value), k (half number of neighbors) """
    i = int(i)
    if (i < k):
        wind_avg_azim = np.mean(wind_pol[:,0:2*k+1],axis=1)
    elif (i > len(wind_pol[0])-k-1):
        wind_avg_azim = np.mean(wind_pol[:,-2*k::],axis=1)
    else:
        wind_avg_azim = np.mean(wind_pol[:,i-k:i+k+1],axis=1)
    return wind_avg_azim

def maquantile(array,k):
    array_no_outl = array.copy()
    array_no_outl[array_no_outl.mask==True] = np.nan
    q=np.nanquantile(array_no_outl,k)
    return q

def mask_interp_azim_vect(rad,vect,rad_interp,vect_interp):
    ind_mask = np.where(vect.mask==True)[0]
    vect_interp_out = vect_interp.copy()
    for ii in ind_mask:
        if ii < len(rad)-1:
            vect_interp_out.mask[np.where((rad_interp >= rad[ii-1]) & (rad_interp <= rad[ii+1]))]=True
    return vect_interp_out


def gradient_xlen(data,dx):
    """ This function computes a "smoothed gradient" of a curve : the gradient is computed at each point of data on a window which size is prescribed by data.
    Ex : if dx=5, grad_smooth[i]=data[i+5]-data[i-5]"""
    gradient = np.zeros(np.shape(data))
    for i in range(0,len(data)):
        if (i<dx) | (i>=len(data)-dx):
            gradient[i] = 0.
        else:
            gradient[i] = data[i+dx]-data[i-dx]
    return gradient

def extract_wind_contour(windval,windspd_pol,r_vect,theta_vect,r_vect_refine,az_maxwind):

    """ Extract closed wind contour in the eyewall based on a given wind value (windval) : starting at a given azimuth (az_maxwind), the retrieves radii 
    corresponding to the closest value to windval
    Inputs : winval = reference wind value; windspd_pol = polar projected wind speed; r_vect = radius vector; theta_vect = azimuth vector
    r_vect_refine = refined radius vector with finer definition; az_maxwind = reference azimuth
    Output : rads_shp = distribution of eye shape contour"""
    
    rads_shp = np.ma.zeros(np.shape(theta_vect)[0])
    rads_shp.mask = rads_shp+1
    r_vect_refine = np.linspace(0,3,30000)

    for j in range(0,len(theta_vect)):

        jj = (j+az_maxwind)%361
        windspd_azim = get_avg_azim_wind(windspd_pol,jj,3)
        rmaxwnd = r_vect[np.ma.where(windspd_azim==np.ma.max(windspd_azim))[0][0]]
        q_pts_masked_j = float(len(np.where(windspd_azim[windspd_azim.argmax()::].mask==True)[0]))/float(len(windspd_azim[windspd_azim.argmax()::]))
        if q_pts_masked_j < 0.99:
            if (len(np.where(windspd_azim.mask==False)[0])>0):
                windspd_azim_interp = np.ma.array(interp.griddata(r_vect[~windspd_azim.mask],windspd_azim[~windspd_azim.mask],r_vect_refine,'linear'))
                windspd_azim_interp.mask = r_vect_refine*0
                windspd_azim_interp.mask[np.where(r_vect_refine>=rmaxwnd)]=True
                windspd_azim_interp.mask[r_vect_refine<rmaxwnd/20.]=True
                windspd_azim_interp.mask[np.gradient(windspd_azim_interp)<0.] = True
                windspd_azim_interp = mask_interp_azim_vect(r_vect,windspd_azim,r_vect_refine,windspd_azim_interp)
                if np.size(np.ma.where(np.ma.abs(np.ma.array(windspd_azim_interp-(windval)))<=1.))>1:
                    if not (windspd_azim_interp.mask[np.where(r_vect_refine==np.min(r_vect_refine[(np.ma.where(np.ma.abs(np.ma.array(windspd_azim_interp-(windval)))<=1.))]))][0]):
                        val_rad = np.min(r_vect_refine[(np.ma.where(np.ma.abs(np.ma.array(windspd_azim_interp-(windval)))<=1.))])
                        rads_shp[jj]=val_rad
                else:
                    if np.ma.abs(np.ma.array(windspd_azim_interp-(windval))).argmin() < len(windspd_azim_interp)-1:
                        if not (windspd_azim_interp.mask[np.ma.abs(np.ma.array(windspd_azim_interp-(windval))).argmin()+1]):
                            val_rad = r_vect_refine[np.ma.abs(np.ma.array(windspd_azim_interp-(windval))).argmin()]
                            rads_shp[jj]=val_rad
                        
    rads_shp.mask[rads_shp>4*r_vect[np.mean(windspd_pol,axis=1).argmax()]]=True
    remaining_outliers = np.where(mask_outliers(np.abs(rads_shp-smth_butter(rads_shp,3,0.03)),m=10).mask==True)

    rads_shp.mask[remaining_outliers] = True

    return rads_shp

def shape_eye(r_vect,theta_vect,windspd_pol,method=1):

    """ Compute the eye shape given the polar-projected wind field (windspd_pol) and the radius (r_vect) and 
    azimuth (theta_vect) vectors. Two different methods are available :
        method=1 : custom method based on the definition of several wind contours and selection among these contours based on their variance and number of points
        method=2 : method with a wind contour computed from the pdf of wind values around the eye. From Zheng et al. 2017 (https://link.springer.com/chapter/10.1007/978-981-10-2893-9_9)"""

    if method==0:
        thetas_hwinds = np.array(list(set(np.ma.where((windspd_pol>=maquantile(windspd_pol,0.995)) & (windspd_pol<=maquantile(windspd_pol,0.999)))[1].tolist())))
        az_maxwind = int(np.median(thetas_hwinds))
        contour_values = []
        inds_maxgrd = []
        for theta_vmax in thetas_hwinds :
            windspd_az_vmax = get_avg_azim_wind(windspd_pol.copy(),theta_vmax,3)
            windspd_az_vmax_smth = smth_butter(windspd_az_vmax,3,0.05)
            windspd_azim_grd = gradient_xlen(windspd_az_vmax_smth,5)
            rmaxwnd_vmax = r_vect[np.where(windspd_az_vmax==np.max(windspd_az_vmax))[0][0]]
            i_maxgrd = np.where(windspd_azim_grd == np.max(windspd_azim_grd[(r_vect <= rmaxwnd_vmax) & (r_vect >= rmaxwnd_vmax/10.)]))[0][0]
            inds_maxgrd.append(i_maxgrd)
            wind_value_contour = windspd_az_vmax_smth[i_maxgrd]
            contour_values.append(wind_value_contour)                        
        wind_values_contours = np.linspace(np.quantile(smth_butter(windspd_pol[:,az_maxwind],3,0.02,per_bool=False) \
        [0:np.array(inds_maxgrd)[0]],0.1),np.mean(contour_values),10)
        r_vect_refine = np.linspace(0,3,30000)
        nb_pnts = []
        list_rads_shp = []
        variances = []
        for windval in wind_values_contours:
            rads_shp = extract_wind_contour(windval,windspd_pol,r_vect,theta_vect,r_vect_refine,az_maxwind)
            nb_pnts.append(float(len(np.where(rads_shp.mask==False)[0]))/len(rads_shp))
            variances.append(np.var(sig_proc(rads_shp,expvar_frac=0.99,t_vect=theta_vect,norm='mean_div',per_bool=True,rm_outl_bool=False,m=20,sliding_bool=True,window_size=20)[0]))
            list_rads_shp.append(rads_shp)
    
    #
    #    if len(np.where(np.array(nb_pnts)>0.5)[0])<1:
    #        wind_values_contours = np.linspace(np.quantile(smth_butter(windspd_pol[:,az_maxwind],3,0.02,per_bool=False) \
    #                            [0:np.array(inds_maxgrd)[0]],0.25),np.quantile(smth_butter(windspd_pol[:,az_maxwind],3,0.02,per_bool=False) \
    #                            [0:np.array(inds_maxgrd)[0]],0.5),5)
    #        for windval in wind_values_contours:
    #            rads_shp = extract_wind_contour(windval,windspd_pol,r_vect,theta_vect,r_vect_refine,az_maxwind)
    #            nb_pnts.append(float(len(np.where(rads_shp.mask==False)[0]))/len(rads_shp))
    #            list_rads_shp.append(rads_shp)
        for frac in [0.7,0.5]:
            if any(np.array(nb_pnts)>frac):
                list_rads_shp_frac = [list_rads_shp[ii] for ii in np.where(np.array(nb_pnts)>frac)[0]]
                variances_frac = np.array(variances)[np.array(nb_pnts)>frac]
                #rads_shp = list_rads_shp_frac[np.array(variances_frac).argmin()]
                rads_shp = list_rads_shp[np.where(np.array(nb_pnts)>frac)[0][-1]]
                break

    if method==1:

        """ method with several contour values """
        
        # first, we find wind values that will be used as references for finding the eye shape contour. These values are found #
        # by retrieving the wind value at the radius of maximum radial gradient in the eyewall, and taking ten values of wind  #
        # lower than this value #
        
        # take azimuths of highest wind (0.995<wind<0.999 quantiles) #
        thetas_hwinds = np.array(list(set(np.ma.where((windspd_pol>=maquantile(windspd_pol,0.995)) & (windspd_pol<=maquantile(windspd_pol,0.999)))[1].tolist())))
        az_maxwind = int(np.median(thetas_hwinds))
        contour_values = []
        inds_maxgrd = []
        for theta_vmax in thetas_hwinds:
            
            # for each of these high wind azimuths, retrieve the radial profile, smooth it #
            windspd_az_vmax = get_avg_azim_wind(windspd_pol.copy(),theta_vmax,3)
            windspd_az_vmax_smth = smth_sig_expvar_pct(windspd_az_vmax,expvar_frac=0.6)
            # retrieve the smoothed "sliding" gradient of the profile #
            windspd_azim_grd = gradient_xlen(windspd_az_vmax_smth,5)
            
            # retrieve radius of maximum wind on this profile #
            rmaxwnd_vmax = r_vect[np.where(windspd_az_vmax==np.max(windspd_az_vmax))[0][0]]
            
            # find the position of maximum gradient between 0.1*rmw_az & rmw_az, to avoid large gradient artifacts in the eye and far from the eye (rain signatures for instance). #
            i_maxgrd = np.where(windspd_azim_grd == np.max(windspd_azim_grd[(r_vect <= rmaxwnd_vmax) & (r_vect >= rmaxwnd_vmax/10.)]))[0][0]
            inds_maxgrd.append(i_maxgrd)
            
            # take reference wind value as wind value corresponding to this max. gradient position #
            wind_value_contour = windspd_az_vmax_smth[i_maxgrd]
            contour_values.append(wind_value_contour)
            
        # define 10 reference wind values based on : the mean of all max. gradient matching wind values from previous loop (max. threshold) and the 0.1 quantile of a smoothed high wind profile #
        wind_values_contours = np.linspace(np.quantile(smth_sig_expvar_pct(windspd_pol[:,az_maxwind],expvar_frac=0.3,per_bool=False) \
        [0:np.array(inds_maxgrd)[0]],0.1),np.mean(contour_values),10)
        
        # for each of these values, we stock : the corresponding closed contour; the number of non-masked points in the retrieved contour; 
        # the standard deviation and STD of the gradient of the extracted closed contour #
        r_vect_refine = np.linspace(0,3,30000)
        nb_pnts = []
        list_rads_shp = []
        stds = []
        stds_grad = []
        for windval in wind_values_contours:
            # extract the closed contour with mask where the contour could not be closed with sufficient continuity in the signal #
            rads_shp = extract_wind_contour(windval,windspd_pol,r_vect,theta_vect,r_vect_refine,az_maxwind)
            nb_pnts.append(float(len(np.where(rads_shp.mask==False)[0]))/len(rads_shp))
            stds.append(np.std(sig_proc(rads_shp,expvar_frac=0.99,t_vect=theta_vect,norm='mean_div',per_bool=True,rm_outl_bool=False,m=20,sliding_bool=True,window_size=20)[0]))
            stds_grad.append(np.std(np.gradient(sig_proc(rads_shp,expvar_frac=0.99,t_vect=theta_vect,norm='mean_div',per_bool=True,rm_outl_bool=False,m=20,sliding_bool=True,window_size=20)[0])))
            list_rads_shp.append(rads_shp)

        # defined an empirical score for each contour as the sum of : 
        # - its index i.e. its distance from the center (we favour countours further from the center that estimate larger eye shape)
        # - its score in terms of STD (we favour low STDs to avoid distorted signals)
        # - its score in terms of STD of the gradient (we favour low gradient STD to avoid signals with high variability that often traduce local artifacts)
        
        rks = np.zeros(len(wind_values_contours))
        for i in range(0,len(wind_values_contours)):
            arg_std = np.where(np.argsort(stds)==i)[0]
            arg_std_grad = np.where(np.argsort(stds_grad)==i)[0]
            rks[i] = len(wind_values_contours)-i+arg_std+arg_std_grad
        
        # the final contour is the one with the best rank, taken from the signal being more than 70% complete (50% if none is found)
        for frac in [0.7,0.5]:
            if any(np.array(nb_pnts)>frac):
                list_rads_shp_frac = np.ma.array(list_rads_shp)[np.array(nb_pnts)>frac]
                #stds_frac = np.array(stds)[np.array(nb_pnts)>frac]
                rads_shp = list_rads_shp_frac[np.max(np.where(rks[np.array(nb_pnts)>frac]==rks[np.array(nb_pnts)>frac].min())[0])]
                break

    elif method==2:
        """ method with one contour from pdf """
        rmax_avg = np.mean(windspd_pol,axis=1).argmax()
        if rmax_avg<10:
            rmax_avg = np.where((np.gradient((smth_sig_expvar_pct(np.mean(windspd_pol,axis=1),expvar_frac=0.4,per_bool=0)))[1::]<0.)&\
                                (np.gradient((smth_sig_expvar_pct(np.mean(windspd_pol,axis=1),expvar_frac=0.4,per_bool=0)))[0:-1]>=0.))[0][0]
        windspd_around_eye = np.ravel(windspd_pol[0:rmax_avg])
        windspd_around_eye = windspd_around_eye[windspd_around_eye.mask==False].data
        windspd_in_eye = np.ravel(windspd_pol[0:max(1,rmax_avg/5)])
        windspd_in_eye = windspd_in_eye[windspd_in_eye.mask==False].data
        windspd_far_eye = np.ravel(windspd_pol[0:3*rmax_avg])
        windspd_far_eye = windspd_far_eye[windspd_far_eye.mask==False].data
        x_d_around_eye = np.linspace(np.min(windspd_around_eye), np.max(windspd_around_eye), 50)
        density_around_eye = sum(norm(xi).pdf(x_d_around_eye) for xi in windspd_around_eye)
        #x_d_in_eye = np.linspace(np.min(windspd_in_eye), np.max(windspd_in_eye), 50)
        #density_in_eye = sum(norm(xi).pdf(x_d_in_eye) for xi in windspd_in_eye)
        #x_d_far_eye = np.linspace(np.min(windspd_far_eye), np.max(windspd_far_eye), 50)
        #density_far_eye = sum(norm(xi).pdf(x_d_far_eye) for xi in windspd_far_eye)
        ind_peaks = np.where((np.gradient(density_around_eye)[0:-1]>=0.)&(np.gradient(density_around_eye)[1::]<0.))[0]
        if len(ind_peaks)>=2:
            dtype = [('peak_ind', int), ('value', float)]
            values = zip(ind_peaks,[density_around_eye[ii] for ii in ind_peaks])
            values_peaks = np.array(values,dtype=dtype)
            ind_peaks = np.sort(values_peaks,order='value')['peak_ind'][::-1][0:2]
            #            fig,ax = plt.subplots()
            #            ax.fill_between(x_d_far_eye, density_far_eye, alpha=0.5,label='far eye')
            #            ax.fill_between(x_d_around_eye, density_around_eye, alpha=0.5,label='around eye')
            #            ax.fill_between(x_d_in_eye, density_in_eye, alpha=0.5,label='in eye')
            #            ax.fill_between(x_d_around_eye[ind_peaks[0]:ind_peaks[1]],density_around_eye[ind_peaks[0]:ind_peaks[1]],color='gray',alpha=0.7)
            #            ax.vlines(x=x_d_around_eye[ind_peaks.min():ind_peaks.max()][density_around_eye[ind_peaks.min():ind_peaks.max()].argmin()],ymin=0,ymax=np.min(density_around_eye[ind_peaks.min():ind_peaks.max()]))
            #            plt.legend()
            #            plt.savefig(outpath+'plots/'+safe+'/pdf_distrib_eye_'+safe+'.png')
            #            plt.close(fig)
            windval = x_d_around_eye[ind_peaks.min():ind_peaks.max()][density_around_eye[ind_peaks.min():ind_peaks.max()].argmin()]
            r_vect_refine = np.linspace(0,3,30000)
            rads_shp = extract_wind_contour(windval,windspd_pol,r_vect,theta_vect,r_vect_refine,0)
            nb_pnts = float(len(np.where(rads_shp.mask==False)[0]))/len(rads_shp)
            print(windval)
        else:
            print('eye shape algo failed')
#            fig,ax = plt.subplots()
#            ax.fill_between(x_d_far_eye, density_far_eye, alpha=0.5,label='far eye')
#            ax.fill_between(x_d_around_eye, density_around_eye, alpha=0.5,label='around eye')
#            ax.fill_between(x_d_in_eye, density_in_eye, alpha=0.5,label='in eye')
#            plt.savefig(outpath+'plots/'+safe+'/pdf_distrib_eye_'+safe+'.png')
#            plt.close(fig)
            windval = np.mean(x_d_around_eye)
            r_vect_refine = np.linspace(0,3,30000)
            rads_shp = extract_wind_contour(windval,windspd_pol,r_vect,theta_vect,r_vect_refine,0)
            nb_pnts = float(len(np.where(rads_shp.mask==False)[0]))/len(rads_shp)
        
    elif method==3:
        rads_shp = []
        for theta in theta_vect:
            windspd_az = get_avg_azim_wind(windspd_pol.copy(),theta,3)
            if len(np.where(~windspd_az.mask)[0])>2:
                windspd_az_smth = smth_sig_expvar_pct(windspd_az,expvar_frac=0.4)
                windspd_azim_grd = gradient_xlen(windspd_az_smth,5)
                rmaxwnd = r_vect[np.where(windspd_az==np.max(windspd_az))[0][0]]
                i_maxgrd = np.where(windspd_azim_grd == np.max(windspd_azim_grd[(r_vect <= rmaxwnd) & (r_vect >= rmaxwnd/10.)]))[0][0]
                rads_shp.append(r_vect[i_maxgrd])
            else:
                rads_shp.append(np.nan)
        rads_shp = np.ma.array(rads_shp,mask = np.isnan(np.array(rads_shp)))

    return rads_shp

def comp_methods_eye_shape(lon_eye,lat_eye,lon_pol,lat_pol,r_vect,theta_vect,dir_trck,windspd_pol,outpath,safe):

    rshps = []
    for i in range(0,3):
        rshps.append(shape_eye(r_vect,theta_vect,windspd_pol,method=i+1))

    rmw_avg = np.mean(windspd_pol,axis=1).argmax()

    fig,ax = plt.subplots()
    map = def_map(lon_pol[0:2*rmw_avg],lat_pol[0:2*rmw_avg],0,0)
    def_map_objects(map,4,4)
    xx,yy = map(lon_pol,lat_pol)
    xx_eye,yy_eye = map(lon_eye,lat_eye)
    windfield = map.contourf(xx,yy,windspd_pol,levels = np.linspace(np.min(windspd_pol),np.max(windspd_pol),30),cmap=cm_cyc)
    map.plot(xx_eye,yy_eye,'o',mec='k',mfc='w',ms=12)
    colors = ['darkred','darkgreen','darkblue']
    labels = ['wind contour range method','PDF contour method','maximum gradient method']
    for i in range(0,3):
        rshp = rshps[i]
        lons_shp = [lon_eye+rshp[ii]*np.cos(dir_trck+theta_vect[ii]*np.pi/180) for ii in range(0,len(theta_vect))]
        lats_shp = [lat_eye+rshp[ii]*np.sin(dir_trck+theta_vect[ii]*np.pi/180) for ii in range(0,len(theta_vect))]
        xx_shp,yy_shp = map(lons_shp,lats_shp)
        map.plot(xx_shp,yy_shp,color=colors[i],label=labels[i])
    plt.legend()
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size = "2%", pad=0.02)
    cbar = plt.colorbar(windfield,cax=cax)
    cbar.ax.set_ylabel('Wind Speed (m/s)')

    plt.title('Comparison of eye shape extraction methods')
    plt.savefig(outpath+'plots/'+safe+'/comp_eye_shape_methods_'+safe+'.png')
    plt.close(fig)

def rmv_npts(array,n_pts,high_low = 'high'):
    """ This function removes the n_pts highest or lowest (high_low='high' or 'low') values from an array """
    array_no_outl = array.copy()
    array_no_outl[array_no_outl.mask==True] = np.nan
    if high_low == 'high':
        array_no_outl[np.where(array>=np.nanquantile(array_no_outl,1.-n_pts/np.size(array)))] = np.nan
    elif high_low == 'low':
        array_no_outl[np.where(array<=np.nanquantile(array_no_outl,n_pts/np.size(array)))] = np.nan
    array = array_no_outl.copy()
    array.mask[np.isnan(array)]=True
    return array

def center_eye(lon,lat,lon_eye,lat_eye,windspd,outpath,safe,land='default',method_shape_eye=1,redo=0,plot=True):
    """ This function allows to fix the TC eye location in the middle of the low wind area, so that all azimuthal signals estimated 
    after polar projection are centered. For example, a circular eye should yield a constant value of radius, thus the eye should be the 
    center of the circle.
    Firstly, the eye shape is estimated after a first polar projection around the first estimation of the eye position. Then, the eye 
    location is estimated as the centroid of this shape, or as its "pole of inaccesibility" if centroid is outside the shape. The 
    pole of inaccessibility is computed using the polylabel function from https://github.com/mapbox/polylabel
    Inputs : lon,lat=longitude,latitude; lon_eye,lat_eye=original eye position; windspd=2D winf field; method_eye_shape=choice of
    eye shaping algorithm (cf. shape_eye() function)
    Outputs : lon_eye_new,lat_eye_new=new eye position after re-centering; r_vect,theta_vect = radius and azimuth vectors used for
    polar grid definition; rads_shp_flt=radius (degrees) of the computed eye shape"""

    if (not os.path.isfile(outpath+'data/'+safe+'/lon_lat_eye_centered_'+safe+'.txt')) | (os.path.isfile(outpath+'data/'+safe+'/lon_lat_eye_centered_'+safe+'.txt') & (redo==1)):
        try:

            # remove the 300 highest values to avoid wrong estimations of eye shape #
            
            if land=='default':
                land=windspd.mask
            
            windspd_flt = rmv_npts(windspd,300,'high')
            
            # create an arbitrary polar grid and project the wind field on it #
            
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
            windspd_pol = interp.griddata((lon.ravel(),lat.ravel()),windspd_flt.ravel(),(lon_pol,lat_pol),'nearest')
            
            # mask points outside the SAR field from the polar grid #
            
            windspd_pol = rmv_outside_field(lon,lat,lon_pol,lat_pol,windspd_pol)
            windspd_pol.mask[np.isnan(windspd_pol)]=True
            
            # compute the eye shape azimuthal distribution #
            
            rads_shp = shape_eye(r_vect,theta_vect,windspd_pol,method=method_shape_eye)
            rads_shp[rads_shp.mask==True]=np.nan
            
            # smooth the eye shape with a Butterworth filter
            rads_shp_flt = smth_sig_expvar_pct(rads_shp,expvar_frac=0.4,per_bool=True)
            
            # compute longitudes and latitudes of the eye shape distribution #
            lons_shp = [lon_eye+rads_shp_flt[i]*np.cos(theta_vect[i]*np.pi/180) for i in range(0,len(theta_vect))]
            lats_shp = [lat_eye+rads_shp_flt[i]*np.sin(theta_vect[i]*np.pi/180) for i in range(0,len(theta_vect))]
            
            #redefine the center as the centroid of the eye shape polygon #
            poly_shp = shp.Polygon(np.column_stack([lons_shp,lats_shp]))
            lon_eye_new = poly_shp.centroid.x
            lat_eye_new = poly_shp.centroid.y
            
            #if centered position is outside the eye shape (i.e. distorted eye shape), define the re-centered eye as the pole of inaccessibility
            if not poly_shp.contains(poly_shp.centroid):
                lon_eye_new = polylabel(poly_shp).x
                lat_eye_new = polylabel(poly_shp).y
            
            [xx_new,yy_new]=np.array(np.where(np.sqrt((lon-lon_eye_new)**2+(lat-lat_eye_new)**2)==np.min(np.sqrt((lon-lon_eye_new)**2+(lat-lat_eye_new)**2))))[:,0]
            if np.sum(land[xx_new-1:xx_new+2,yy_new-1:yy_new+2])>8:
                [lon_eye_new,lat_eye_new]=[lon_eye,lat_eye]
                
            if plot==True:
                fig = plt.figure()
                xmin,xmax = np.min(lons_shp)-0.5,np.max(lons_shp)+0.5
                ymin,ymax = np.min(lats_shp)-0.5,np.max(lats_shp)+0.5
                plt.xlim((xmin,xmax))
                plt.ylim((ymin,ymax))
                levels = np.linspace(np.min(windspd_pol[(lon_pol<xmax)&(lon_pol>xmin)&(lat_pol<ymax)&(lat_pol>ymin)]),\
                                     np.max(windspd_pol[(lon_pol<xmax)&(lon_pol>xmin)&(lat_pol<ymax)&(lat_pol>ymin)]),20)
                
                plt.contourf(lon_pol,lat_pol,windspd_pol,levels = levels,cmap='gray')
                plt.plot(lon_eye,lat_eye,'o',markersize=10, markerfacecolor='r',markeredgecolor='k',label='before centering')
                plt.plot(lon_eye_new,lat_eye_new,'o',markersize=10, markerfacecolor='y',markeredgecolor='k',label='centered')
                plt.plot(lons_shp,lats_shp,'m',linewidth=2.,label='shape estimation for re-centering')
                plt.legend(loc='upper left')
                plt.grid(True)
                plt.title(safe)
                plt.savefig(outpath+'plots/'+safe+'/lon_lat_eye_centered_'+safe+'.png')
                plt.close(fig)
            
            if windspd_flt.mask[np.where(haversine(lon,lat,lon_eye_new,lat_eye_new)==np.min(haversine(lon,lat,lon_eye_new,lat_eye_new)))][0]:
                lon_eye_new = lon[~windspd.mask][np.where(haversine(lon[~windspd.mask],lat[~windspd.mask],lon_eye_new,lat_eye_new)== \
                        np.min(haversine(lon[~windspd.mask],lat[~windspd.mask],lon_eye_new,lat_eye_new)))][0]
                lat_eye_new = lat[~windspd.mask][np.where(haversine(lon[~windspd.mask],lat[~windspd.mask],lon_eye_new,lat_eye_new)== \
                        np.min(haversine(lon[~windspd.mask],lat[~windspd.mask],lon_eye_new,lat_eye_new)))][0]
            rmw_raw = r_vect[windspd_pol.mean(axis=1).argmax()]
            flout = open(outpath+'data/'+safe+'/lon_lat_eye_centered_'+safe+'.txt','w')
            flout.write(str(lon_eye_new)+', '+str(lat_eye_new)+', '+str(rmw_raw))
            flout.close()
        except:
            inds_maxwind = np.array(np.where(windspd==np.max(windspd)))[:,0].tolist()
            lon_eye_new,lat_eye_new,rmw_raw = lon_eye,lat_eye,haversine(lon_eye,lat_eye,lon[inds_maxwind[0],inds_maxwind[1]],lat[inds_maxwind[0],inds_maxwind[1]])
    else:
        flin = open(outpath+'data/'+safe+'/lon_lat_eye_centered_'+safe+'.txt','r')
        lines = flin.readlines()
        lon_eye_new = float(lines[0].split(', ')[0])
        lat_eye_new = float(lines[0].split(', ')[1])
        rmw_raw = float(lines[0].split(', ')[2])
    
    return lon_eye_new,lat_eye_new,rmw_raw
    
                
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
        vort = mask_outliers(vort,m=fac)
        div = mask_outliers(div,m=fac)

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

def sliding_outlier_detection(data, stepSize, ni=1, nj=1):
	# slide a window across the image
    data_window = 0.0
    for i in range(ni, data.shape[0]-ni, stepSize):
        for j in range(nj, data.shape[1]-nj, stepSize):
            data_window = data[i-ni:i+ni+1, j-nj:j+nj+1]
			# yield the current window
            yield(i, j, data_window)

def mask_outlier_points(lon,lat,windspd,variables,outpath,safe,redo=0,plot=True):

    """ This function processes the SAR wind field to mask isolated outliers and subswath column signatures. 
    Inputs : lon=longitude (2D MaskedArray),lat=latitude (2D MaskedArray),windspd=Wind Speed (2D MaskedArray),variables=list of additional 2D fields to be processed 
    Outputs : vars_out=list of masked variables,i.e. [windspd+additional variables], wspdcop.mask=computed mask """

    if (not os.path.isfile(outpath+'data/'+safe+'/outliers_detected_'+safe+'.nc')) | (redo==1):

        wspdcop = windspd.copy()
        grad = np.sqrt((np.gradient(wspdcop)[0]**2+np.gradient(wspdcop)[1]**2))
        wspdcop.mask = grad.mask
        
        # slide a 3x3 window through the image, computing the difference between each pixel and its closest neighbours (diffs) #
        
        diffs = np.ma.zeros(np.shape(wspdcop))
        diffs.mask = wspdcop.mask.copy()
        for (i,j,window) in sliding_outlier_detection(wspdcop,1,ni=1,nj=1):
            center = window[1,1]
            window_nocenter = window.copy()
            #window_nocenter.mask[np.array([1,0,0,2,2]),np.array([1,0,2,0,2])]=True
            window_nocenter.mask[1,1]=True
            if ((window.tolist() != 0) & (np.ma.mean(window.mask)<1.)):
                diffs[i,j]=np.ma.abs(center-np.ma.mean(window_nocenter))
        
        # mask outliers of the distribution of differences, with a large threshold value of 50 for Median Absolute Deviation #
        
        diffs_msk = mask_outliers(diffs,m=50)
        wspdcop.mask = diffs_msk.mask
        
        # compute median values by column, and then filter columns based on the value of line-wise difference #
        
        mean_col = np.ma.mean(wspdcop,axis=0)
        median_col = np.ma.median(wspdcop,axis=0)
    #    diff_col = np.ma.diff(wspdcop,axis=1)
    #    diff_col = np.column_stack((diff_col,diff_col[:,-1]))
    #    diff_col.mask = wspdcop.mask
    #    columns_out = tonan_outliers(np.ma.mean(diff_col,axis=0),m=10)
    #    columns_out_mean = tonan_outliers(np.diff(mean_col),m=10)
    #    columns_out_median = tonan_outliers(np.diff(median_col),m=10)
        columns_out_mean_median = tonan_outliers(np.diff(median_col+mean_col),m=10)
        
        # mask the data #
        
        msk_test_2 = wspdcop.mask.copy()*0
        msk_test_2[:,np.where(np.isnan(columns_out_mean_median))] = True
        wspdcop.mask[:,np.where(np.isnan(columns_out_mean_median))] = True
        vars_out = [wspdcop]
        for var in variables:
            varcop = var.copy()
            varcop.mask = wspdcop.mask
            vars_out.append(varcop)

        if plot == True:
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
            pcol = ax2.pcolormesh(windspd,cmap=cmocean.cm.delta)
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
            ax3.plot(np.arange(0,len(columns_out_mean_median)),np.log(np.diff(median_col+mean_col)),'gray')
            ax3.set_xlim([0,len(columns_out_mean_median)])
            ax3.set_ylabel('Log(Column means of line-wise wind gradients)',fontsize='xx-small')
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

    """This function  applies a modified heterogeneity mask to the wind field, removing the mask around the center raw first guess
    Inputs : lon=longitude, lat=latitude, windspd=wind speed, variables=list of other variables to be masked,\
    FB=Binary Heterogeneity Filter, lon_eye=center longitude first guess, lat_eye=center latitude first guess, \
    rad=minimum radius at which the mask is applied
    Outputs : vars_out=list of variables (first variable=wind speed) with modified mask applied, wspdcop.mask=modified mask"""
    
    # compute indices close to the eye first guess #
    
    i_near_eye,j_near_eye = np.where(haversine(lon,lat,lon_eye,lat_eye)<=rad)
    wspdcop = windspd.copy()
    msk = wspdcop.mask
    msk_hetero = FB.copy()
    
    # remove mask near the eye #
    
    msk_hetero[i_near_eye,j_near_eye]=0
    msk[msk_hetero==1]=1
    
    # apply the mask #
    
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


def RiMW_SAR(lon_eye,lat_eye,radius,azim,windspd_pol):
    rimw = 0.0
    spd_r = []
    for i in range(0,len(radius)):
        if len(np.where(windspd_pol.mask[i,:]!=True)[0])>0:
            spd_r.append(np.nanmean(windspd_pol[i,:]))
        else:
            spd_r.append(np.nan)
    maxring = np.nanmax(np.array(spd_r)[radius>radius[5]])
    rimw = radius[np.where(spd_r==maxring)[0][0]]
    rimw = haversine(lon_eye,lat_eye,lon_eye+rimw,lat_eye)
    return float(rimw)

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
    
def comp_dist_pnt_border(lon,lat,windspd,lon_0,lat_0):
    hull = ConvexHull(np.transpose([lon[windspd.mask==False].ravel(),lat[windspd.mask==False].ravel()]))
    poly = shp.Polygon(hull.points[hull.vertices])
#    dist_eye_vertices = []
#    for ii in range(0,len(poly.exterior.xy[0])-1):
#        dist_eye_vertices.append(dist_pnt_line(lon_0,lat_0,(poly.exterior.xy[0][ii],poly.exterior.xy[1][ii]),(poly.exterior.xy[0][ii+1],poly.exterior.xy[1][ii+1])))
#    dist_pnt_border = np.min(dist_eye_vertices)
    return poly.exterior.distance(shp.Point((lon_0,lat_0)))

def check_pnt_in_field(lon,lat,windspd,lon_eye_bt,lat_eye_bt):
    
    map = def_map(lon,lat,4,4)
    xx,yy = map(lon,lat)
    xx_eye,yy_eye = map(lon_eye_bt,lat_eye_bt)
    hull = ConvexHull(np.transpose([xx[windspd.mask==False].ravel(),yy[windspd.mask==False].ravel()]))
    poly = shp.Polygon(hull.points[hull.vertices])
    if not poly.contains(shp.Point((lon_eye_bt,lat_eye_bt))):
        dist_pnt_border = poly.distance(shp.Point((xx_eye,yy_eye)))*0.001
        return dist_pnt_border
    else:
        return 0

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
            r_maxwnd_deg.append(dist_deg(lon_eye,lat_eye,lon_pol[i_close[i_maxwnd],j],lat_pol[i_close[i_maxwnd],j])[0])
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
            r34_azim_deg = dist_deg(lon_eye,lat_eye,lon_pol[i_34[i_rad34],j],lat_pol[i_34[i_rad34],j])[0]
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

def sig_proc(sig,**kwargs):
    
    sig_flt = smth_sig_expvar_pct(sig,**kwargs)
    norm = kwargs.get('norm','std_div')
    if norm == 'std_div':
        if np.nanstd(sig)==0:
            sig_std_flt = sig_flt
        else:
            sig_std_flt = (sig_flt - np.nanmean(sig_flt))/np.nanstd(sig_flt)
    elif norm == 'mean_div':
        if np.nanstd(sig_flt)==0:
            sig_std_flt = sig_flt
        else:
            sig_std_flt = (sig_flt - np.nanmean(sig_flt))/np.nanmean(sig_flt)
    elif norm == 'mean_norm':
        if np.nanstd(sig_flt)==0:
            sig_std_flt = sig_flt
        else:
            sig_std_flt = sig_flt - np.nanmean(sig_flt)
    else:
        raise ValueError('wrong norm name. Accepted names : std_div, mean_div, mean_norm')

    return [sig_std_flt,sig_flt]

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

def get_dVdR(lon_eye,lat_eye,lon_pol,lat_pol,j,radius,radwind,rmw_contour):

    lon_azim,lat_azim = lon_pol[:,j],lat_pol[:,j]
    rmw_val = rmw_contour
    radwind.mask[radius>rmw_val] = True
    radwind.mask[radius<radius[radwind.argmin()]] = True
    if (len(np.where(radwind.mask==False)[0])>=2) & (np.max(radwind)!=np.min(radwind)):
        radius_interp = np.linspace(np.min(radius[~radwind.mask]), np.max(radius[~radwind.mask]),100)
        radius_inds = np.arange(0,len(radius_interp))
        radwind_interp = interp.griddata(radius[~radwind.mask],radwind[~radwind.mask],radius_interp)
        lon_interp = interp.griddata(radius[~radwind.mask],lon_azim[~radwind.mask],radius_interp)
        lat_interp = interp.griddata(radius[~radwind.mask],lat_azim[~radwind.mask],radius_interp)
        #radwind_smth = np.ma.array(smth_sig_expvar_pct(radwind_interp,expvar_frac=0.4,per_bool=False),mask=radwind_interp*0)
        #radwind_smth_soft = np.ma.array(smth_sig_expvar_pct(radwind_interp,expvar_frac=0.5,per_bool=False),mask=radwind_interp*0)
        #plt.figure()
        #plt.plot(radius,radwind)
        #plt.plot(radius,radwind_smth)
    
        #radwind_smth.mask[radius_inds>radwind_smth.argmax()] = True
        inds_low,inds_high = np.where(radwind_interp<np.min(radwind_interp)+0.1*np.ptp(radwind_interp))[0],\
                             np.where(radwind_interp>np.min(radwind_interp)+0.8*np.ptp(radwind_interp))[0]
        [min_der_sec,max_der_sec] = [np.argmin(np.gradient(np.gradient(radwind_interp))[inds_high]),np.argmax(np.gradient(np.gradient(radwind_interp))[inds_low])]
        radwind_interp = np.ma.array(radwind_interp,mask=radwind_interp*0)
        radwind_interp.mask[(radius_inds<radius_inds[inds_low][max_der_sec]) | (radius_inds>radius_inds[inds_high][min_der_sec])] = True
    #    radwind_interp[radwind_interp.mask] = np.nan
    #    radwind_interp[(radwind_interp<np.nanquantile(radwind_interp,0.05)) | (radwind_interp>np.nanquantile(radwind_interp,0.95))] = np.nan
    #    radwind_interp.mask[np.isnan(radwind_interp)] = True
        """ method #1 """
        dVdR1 = np.ma.mean(np.gradient(radwind_interp)/np.gradient(haversine(lon_eye,lat_eye,lon_interp,lat_interp)))
    
        """ method #2 """
    
        inds_msk = np.where(radwind_interp.mask==False)[0]
        if len(inds_msk)>0:
            linreg = linregress(haversine(lon_eye,lat_eye,lon_interp,lat_interp)[inds_msk],radwind_interp[inds_msk])
            dVdR2 = linreg.slope
        else:
            dVdR2 = np.nan
        if len(np.where(radwind_interp.mask==False)[0])>0:
            radwind_reinterp = interp.griddata(radius_interp[~radwind_interp.mask],radwind_interp[~radwind_interp.mask],radius)
        else:
            dVdR1,dVdR2,radwind_reinterp = np.nan,np.nan,radius*np.nan
    else:
        dVdR1,dVdR2,radwind_reinterp = np.nan,np.nan,radius*np.nan

    #plt.plot(radius[max_der_sec:min_der_sec],radwind_smth_soft[max_der_sec:min_der_sec])
    return dVdR1,dVdR2,radwind_reinterp

def comp_rmw_mw(radius,azim,lon_pol,lat_pol,windspd_pol,lon_eye,lat_eye,rshp_interp,m=10):

    rmaxwnd_new = np.ma.zeros(np.shape(azim))
    rmaxwnd_new.mask = rmaxwnd_new*0+1
    maxwnd_new = rmaxwnd_new.copy()
    rmaxwnd_new_m = rmaxwnd_new.copy()
    rmaxwnd = np.ma.ones(np.shape(azim))*radius[np.argmax(np.mean(windspd_pol,1))]
    mask_diff_smth = rmaxwnd*0
    range_ref_rad = 10
    for cnt in [0,1]:
        rmaxwnd_new.mask[rmaxwnd_new==0] = True
        if cnt>=1:
            range_ref_rad = 1.05
            rmaxwnd_new.mask = mask_diff_smth.mask
            rmaxwnd = smth_sig_expvar_pct(rmaxwnd_new,expvar_frac=0.3)
        for j in range(0,len(azim)):
            windspd_azim = get_avg_azim_wind(windspd_pol,j,3)
            if len(np.where(windspd_azim.mask==False)[0])>2:
                maxwnd_j = np.max(windspd_azim)
                try:
                    windspd_azim_nomsk = interp.griddata(radius[~windspd_azim.mask],windspd_azim[~windspd_azim.mask],radius,'cubic')
                except:
                    windspd_azim_nomsk = interp.griddata(radius[~windspd_azim.mask],windspd_azim[~windspd_azim.mask],radius,'linear')            
                windspd_azim = np.ma.array(windspd_azim_nomsk)
                windspd_azim.mask = windspd_azim*0
                windspd_azim.mask[np.isnan(windspd_azim)] = True
                q_pts_masked_j = float(len(np.where(windspd_azim[windspd_azim.argmax()::].mask==True)[0]))/float(len(windspd_azim[windspd_azim.argmax()::]))
                if (q_pts_masked_j < 0.99):
                    i_under_shp = np.where(radius <= rshp_interp[j])
                    windspd_azim.mask[i_under_shp] = True
                    if len(np.where(windspd_azim.mask==False)[0])>0:
                        if rshp_interp[j] < range_ref_rad*rmaxwnd[j]:
                            i_above_ref_rad = np.where(radius >= range_ref_rad*rmaxwnd[j])
                            windspd_azim.mask[i_above_ref_rad] = True
                        rmaxwnd_new_j = radius[windspd_azim.argmax()]
                        rmaxwnd_new_m_j = haversine(lon_eye,lat_eye,lon_pol[windspd_azim.argmax(),j],lat_pol[windspd_azim.argmax(),j])
                        maxwnd_j = windspd_azim[radius==rmaxwnd_new_j]
                        rmaxwnd_new[j] = rmaxwnd_new_j
                        rmaxwnd_new_m[j] = rmaxwnd_new_m_j
                        maxwnd_new[j] = maxwnd_j
        rmaxwnd = smth_sig_expvar_pct(rmaxwnd_new,expvar_frac=0.3)
        mask_diff_smth = mask_outliers(np.abs(rmaxwnd_new-rmaxwnd),m=m)
    remaining_outliers = np.where(mask_diff_smth.mask != rmaxwnd_new.mask)[0]
    
    
    rmaxwnd_new.mask[remaining_outliers] = True
    rmaxwnd_new_m.mask = rmaxwnd_new.mask
    maxwnd_new.mask = rmaxwnd_new.mask

    return rmaxwnd_new,rmaxwnd_new_m,maxwnd_new



def shape_extractions(radius,azim,lon_eye,lat_eye,dir_trck,lon_pol,lat_pol,windspd_pol,outpath,safe,redo=0,plot=True):

    """ This is the main function for extraction of azimuthal signals from the Tropical cyclone SAR wind field and study of their asymmetry.\n 4 signals are retrieved for each
    value of azimuth : the eye shape, the radius of maximum wind, the maximum wind value, the 34-knots minimum wind radius and the inner-core wind gradient dV/dR between the eye
    and the max. wind area. A Fourier transform is then applied to each of these normed signals to retrieve main wavenumbers composing the signals and estimate the asymmetry of the shape
    by quantifying the signal's spectrum integral, or the sum of all wavenumbers. \n\nInputs : \nradius vector (radius); azimuth vector (azim), eye position (lon_eye,lat_eye), 
    polar coordinates (lon_pol,lat_pol); polar wind projection (windspd_pol); TC propagation direction (theta); image ID (safe); option for recomputing (redo); option for plotting 
    results (plot)\n\nOutputs : \nAzimuthal distribution of RMW in degrees (rmaxwnd); Azimuthal distribution of RMW in kilometers (rmaxwnd_m); Azimuthal distribution of max. wind radial
    gradient, i.e. eye shape (rshp); Azimuthal distribution of 34-knots wind radius (r34); Azimuthal distribution of Maximum wind values (maxwnd); same with smoothing filter 
    (Butterworth) applied (maxwnd_flt); Inner-core wind gradient dV/dR (yslp); same with Butterworth applied (yslp_flt); geographical coordinates for each of the spatial signals (i.e. 
    RMW, R34, eye shape) (locs); locs_smth,[freqs,ffts],[integral,int_main,int_sec,f90,e90]"""

    if (not os.path.isfile(outpath+'data/'+safe+'/azim_signals_'+safe+'.nc')) | (redo==1):

        try:
            rshp = shape_eye(radius,azim,windspd_pol,method=0)
        except :
            rshp = azim*np.nan

        lons_shp = [lon_eye+rshp[i]*np.cos(dir_trck+azim[i]*np.pi/180) for i in range(0,len(azim))]
        lats_shp = [lat_eye+rshp[i]*np.sin(dir_trck+azim[i]*np.pi/180) for i in range(0,len(azim))]

        locs_shp = np.array([lons_shp,lats_shp])
        rshp_interp = interp.griddata(azim[np.where(np.isnan(rshp)==False)],rshp[np.where(np.isnan(rshp)==False)],azim,'linear')

        rmaxwnd,rmaxwnd_m,maxwnd = comp_rmw_mw(radius,azim,lon_pol,lat_pol,windspd_pol,lon_eye,lat_eye,rshp_interp,m=10)

        r34 = []
        yslp_1 = []
        yslp_2 = []
        radius_refine = np.linspace(np.min(radius),np.max(radius),30000)
        area_comp_dvdr = []
        for j in range(0,len(azim)):
            windspd_azim = get_avg_azim_wind(windspd_pol,j,3)
            if len(np.where(windspd_azim.mask==False)[0])>2:
                wind_value = 34*0.574
                try:
                    windspd_azim_nomsk = interp.griddata(radius[~windspd_azim.mask],windspd_azim[~windspd_azim.mask],radius,'cubic')
                except:
                    windspd_azim_nomsk = interp.griddata(radius[~windspd_azim.mask],windspd_azim[~windspd_azim.mask],radius,'linear')
                windspd_azim_nomsk = interp.griddata(radius[~np.isnan(windspd_azim_nomsk)],windspd_azim[~np.isnan(windspd_azim_nomsk)],radius,'nearest')
                windspd_azim_interp = np.ma.array(interp.griddata(radius,windspd_azim_nomsk,radius_refine,'cubic'))
                windspd_azim_interp.mask = radius_refine*0
                windspd_azim_interp = mask_interp_azim_vect(radius,windspd_azim,radius_refine,windspd_azim_interp)
                q_pts_masked_j = float(len(np.where(windspd_azim_interp[windspd_azim_interp.argmax()::].mask==True)[0]))/float(len(windspd_azim_interp[windspd_azim_interp.argmax()::]))
                if (q_pts_masked_j < 0.9) & (not np.isnan(rshp_interp[j])):
                    rmaxwnd_j = rmaxwnd[j]
                    if not rmaxwnd.mask[j]:
                        slp_eyewall_j_1,slp_eyewall_j_2,masked_windrad = get_dVdR(lon_eye,lat_eye,lon_pol,lat_pol,j,radius,windspd_azim,rmaxwnd_j)
                    else:
                        slp_eyewall_j_1,slp_eyewall_j_2,masked_windrad = np.nan,np.nan,radius*np.nan
                    windspd_azim_interp.mask[np.where(radius_refine<rmaxwnd_j)]=True
                    i_above_rmaxwnd = np.where(radius_refine > rmaxwnd_j)
                    if np.size(np.ma.where(np.ma.abs(np.ma.array(windspd_azim_interp[i_above_rmaxwnd]-(wind_value)))<=1.))>1:
                        if windspd_azim_interp[i_above_rmaxwnd].mask[np.where(radius_refine[i_above_rmaxwnd]==np.min(radius_refine[i_above_rmaxwnd][np.ma.where(np.ma.abs(np.ma.array( \
                                               windspd_azim_interp[i_above_rmaxwnd]-(wind_value)))<=1.)]))[0]+1]==False:
                            r34.append(np.min(radius_refine[i_above_rmaxwnd][np.ma.where(np.ma.abs(np.ma.array(windspd_azim_interp[i_above_rmaxwnd]-(wind_value)))<=1.)]))
                        else:
                            r34.append(np.nan)
                    else:
                        if len(np.where(windspd_azim_interp[i_above_rmaxwnd].mask==False)[0])==0:
                            r34.append(np.nan)
                        else:
                            if ((np.ma.min(np.abs(np.ma.array(windspd_azim_interp[i_above_rmaxwnd]-(wind_value))))<=1.) & (np.abs(np.ma.array(windspd_azim_interp[i_above_rmaxwnd]- \
                               (wind_value))).argmin()!=len(radius_refine[i_above_rmaxwnd])-1)):
                                if windspd_azim_interp[i_above_rmaxwnd].mask[np.abs(np.ma.array(windspd_azim_interp[i_above_rmaxwnd]-(wind_value))).argmin()+1]==False:
                                    r34.append(radius_refine[i_above_rmaxwnd][np.abs(np.ma.array(windspd_azim_interp[i_above_rmaxwnd]-(wind_value))).argmin()])
                                else:
                                    r34.append(np.nan)
                            else:
                                r34.append(np.nan)
                    area_comp_dvdr.append(masked_windrad)
                    yslp_1.append(slp_eyewall_j_1)
                    yslp_2.append(slp_eyewall_j_2)
                else:
                    area_comp_dvdr.append(radius*np.nan)
                    yslp_1.append(np.nan)
                    yslp_2.append(np.nan)
                    r34.append(np.nan)
            else:
                area_comp_dvdr.append(radius*np.nan)
                yslp_1.append(np.nan)
                yslp_2.append(np.nan)
                r34.append(np.nan)
        
        area_comp_dvdr = np.ma.transpose(np.ma.array(area_comp_dvdr,mask=np.array(area_comp_dvdr)*0))
        area_comp_dvdr.mask[np.isnan(area_comp_dvdr)]=True
        yslp_1 = np.array(yslp_1)
        yslp_2 = np.array(yslp_2)
        r34 = tonan_outliers(np.array(r34),m=10)

        if (len(np.where(np.isnan(r34)==0)[0])==0)|(len(np.where(r34.mask==False)[0])==0):
            r34.mask=False
            r34=np.ones_like(r34)
        expvar_frac_smth = 0.4
        vars_flt = []
        vars_ffts = []
        lonlat_smth = []
        for var in [rshp,rmaxwnd,r34,maxwnd,yslp_1,yslp_2]:
            [var_norm_flt,var_flt] = sig_proc(var,expvar_frac=expvar_frac_smth,t_vect=azim,norm='std_div',per_bool=True,rm_outl_bool=True,m=20,sliding_bool=True,window_size=20)
            freq,fftransform,azim_pks,azim_pks_energy,integral,f90,e90,i_sec,int_main,int_sec = fft_spec(azim,var_norm_flt)
            lons_smth = [lon_eye+var_flt[i]*np.cos(dir_trck+azim[i]*np.pi/180) for i in range(0,len(azim))]
            lats_smth = [lat_eye+var_flt[i]*np.sin(dir_trck+azim[i]*np.pi/180) for i in range(0,len(azim))]
            variance = np.var(var_norm_flt)
            vars_flt.append([var_norm_flt,var_flt])
            vars_ffts.append([freq,fftransform,azim_pks,azim_pks_energy,integral,variance])
            lonlat_smth.append([lons_smth,lats_smth])

        [[rshp_norm_flt,rshp_flt],[rmaxwnd_norm_flt,rmaxwnd_flt],[r34_norm_flt,r34_flt],[maxwnd_norm_flt,maxwnd_flt],[yslp_norm_flt_1,yslp_flt_1],\
         [yslp_norm_flt_2,yslp_flt_2]] = vars_flt
        [[freq,fft_shp,azim_pks_shp,azim_pks_energy_shp,integral_shp,variance_shp],\
         [freq,fft_rmw,azim_pks_rmw,azim_pks_energy_rmw,integral_rmw,variance_rmw],\
         [freq,fft_r34,azim_pks_r34,azim_pks_energy_r34,integral_r34,variance_r34],\
         [freq,fft_mwnd,azim_pks_mwnd,azim_pks_energy_mwnd,integral_mwnd,variance_mwnd],\
         [freq,fft_yslp_1,azim_pks_yslp_1,azim_pks_energy_yslp_1,integral_yslp_1,variance_yslp_1],\
         [freq,fft_yslp_2,azim_pks_yslp_2,azim_pks_energy_yslp_2,integral_yslp_2,variance_yslp_2]] = vars_ffts
        [[lons_shp_smth,lats_shp_smth],[lons_rmw_smth,lats_rmw_smth],[lons_r34_smth,lats_r34_smth],[lons_mw_smth,lats_mw_smth],\
         [lons_yslp_1_smth,lats_yslp_smth_1],[lons_yslp_2_smth,lats_yslp_smth_2]] = lonlat_smth

        if len(np.where(r34!=1.)[0])==0:
            r34 = r34*np.nan
            r34_norm_flt = r34_norm_flt*np.nan
            r34_flt = r34.copy()
            fft_r34 = fft_r34*np.nan
            azim_pks_r34 = azim_pks_r34*np.nan
            azim_pks_energy_r34 = azim_pks_energy*np.nan
            integral_r34 = integral_r34*np.nan
            variance_r34 = variance_r34*np.nan
            lons_r34_smth = (np.array(lons_r34_smth)*np.nan).tolist()
            lats_r34_smth = (np.array(lats_r34_smth)*np.nan).tolist()

        locs_shp_smth = np.array([lons_shp_smth,lats_shp_smth])
        lons_rmw = [lon_eye+rmaxwnd[i]*np.cos(dir_trck+azim[i]*np.pi/180) for i in range(0,len(azim))]
        lats_rmw = [lat_eye+rmaxwnd[i]*np.sin(dir_trck+azim[i]*np.pi/180) for i in range(0,len(azim))]
        locs_rmw = np.array([lons_rmw,lats_rmw])
        locs_rmw_smth = np.array([lons_rmw_smth,lats_rmw_smth])
        lons_r34 = [lon_eye+r34[i]*np.cos(dir_trck+azim[i]*np.pi/180) for i in range(0,len(azim))]
        lats_r34 = [lat_eye+r34[i]*np.sin(dir_trck+azim[i]*np.pi/180) for i in range(0,len(azim))]
        locs_r34 = np.array([lons_r34,lats_r34])
        locs_r34_smth = np.array([lons_r34_smth,lats_r34_smth])

        freqs = [freq,freq,freq,freq,freq,freq]
        ffts = [fft_shp,fft_rmw,fft_r34,fft_mwnd,fft_yslp_1,fft_yslp_2]
        azim_pks = [azim_pks_shp,azim_pks_rmw,azim_pks_r34,azim_pks_mwnd,azim_pks_yslp_1,azim_pks_yslp_2]
        azim_pks_energy = [azim_pks_energy_shp,azim_pks_energy_rmw,azim_pks_energy_r34,azim_pks_energy_mwnd,azim_pks_energy_yslp_1,azim_pks_energy_yslp_2]
        integral = [integral_shp,integral_rmw,integral_r34,integral_mwnd,integral_yslp_1,integral_yslp_2]
        variance = [variance_shp,variance_rmw,variance_r34,variance_mwnd,variance_yslp_1,variance_yslp_2]
        locs = [locs_shp,locs_rmw,locs_r34]
        locs_smth = [locs_shp_smth,locs_rmw_smth,locs_r34_smth]


        if os.path.isfile(outpath+'data/'+safe+'/azim_signals_'+safe+'.nc'):
            os.system('rm '+outpath+'data/'+safe+'/azim_signals_'+safe+'.nc')
        dataset = nc4.Dataset(outpath+'data/'+safe+'/azim_signals_'+safe+'.nc','w',format='NETCDF4')
        dataset.createDimension('azimuth',np.shape(azim)[0])
        dataset.createDimension('freq',np.shape(freq)[0])
        dataset.createDimension('single_value',1)
        labels = ['shp','rmw','r34','maxwnd','eye_slope_1','eye_slope_2']
        frequencies = dataset.createVariable('frequency',np.float32,('freq'))
        RMW = dataset.createVariable('RMW',np.float32,('azimuth'))
        RMW_m = dataset.createVariable('RMW_m',np.float32,('azimuth'))
        MAXWIND = dataset.createVariable('MAXWIND',np.float32,('azimuth'))
        MAXWIND_FLT = dataset.createVariable('MAXWIND_FLT',np.float32,('azimuth'))
        EYE_SHAPE = dataset.createVariable('EYE_SHAPE',np.float32,('azimuth'))
        R34 = dataset.createVariable('R34',np.float32,('azimuth'))
        YSLP_1 = dataset.createVariable('EYE_SLOPE_AVG',np.float32,('azimuth'))
        YSLP_2 = dataset.createVariable('EYE_SLOPE_REG',np.float32,('azimuth'))
        YSLP_FLT_1 = dataset.createVariable('EYE_SLOPE_FLT_AVG',np.float32,('azimuth'))
        YSLP_FLT_2 = dataset.createVariable('EYE_SLOPE_FLT_REG',np.float32,('azimuth'))
        RMW[:]=rmaxwnd
        RMW_m[:] = rmaxwnd_m
        MAXWIND[:] = maxwnd
        MAXWIND_FLT[:] = maxwnd_flt
        EYE_SHAPE[:] = rshp
        R34[:] = r34
        YSLP_1[:] = yslp_1
        YSLP_2[:] = yslp_2
        YSLP_FLT_1[:] = yslp_flt_1
        YSLP_FLT_2[:] = yslp_flt_2
        frequencies[:] = freq
        for i in range(0,len(freqs)):
            if i < 3:
                lons = dataset.createVariable('lons_'+labels[i],np.float32,('azimuth'))
                lats = dataset.createVariable('lats_'+labels[i],np.float32,('azimuth'))
                lons_s = dataset.createVariable('lons_smth_'+labels[i],np.float32,('azimuth'))
                lats_s = dataset.createVariable('lats_smth_'+labels[i],np.float32,('azimuth'))        
                lons[:] = locs[i][0]
                lats[:] = locs[i][1]
                lons_s[:] = locs_smth[i][0]
                lats_s[:] = locs_smth[i][1]
            fft = dataset.createVariable('fft_'+labels[i],np.float32,('freq'))
            integrals = dataset.createVariable('integral_'+labels[i],np.float32,('single_value'))
            variances = dataset.createVariable('variance_'+labels[i],np.float32,('single_value'))
            fft[:] = ffts[i]
            integrals[:] = integral[i]
            variances[:] = variance[i]
        dataset.close()

        if plot == True :
            fig = plt.figure(figsize=(30,30)) #constrained_layout=True,
            gs = mpl.gridspec.GridSpec(nrows=7, ncols=8)
            ax1 = fig.add_subplot(gs[0:4,0:4])
            ax1.set_title(outpath.split('/')[-2])
            map = def_map(lon_eye,lat_eye,3*rmaxwnd_flt[maxwnd_flt.argmax()],3*rmaxwnd_flt[maxwnd_flt.argmax()])
            def_map_objects(map,4,4)
            xx_pol,yy_pol = map(lon_pol,lat_pol)
            xx_eye,yy_eye = map(lon_eye,lat_eye)
            xx_shp,yy_shp = map(lons_shp,lats_shp)
            xx_shp_smth,yy_shp_smth = map(lons_shp_smth,lats_shp_smth)
            xx_rmw,yy_rmw = map(lons_rmw,lats_rmw)
            xx_rmw_smth,yy_rmw_smth = map(lons_rmw_smth,lats_rmw_smth)
            xx_r34,yy_r34 = map(lons_r34,lats_r34)
            xx_r34_smth,yy_r34_smth = map(lons_r34_smth,lats_r34_smth)
            pcol = ax1.pcolormesh(xx_pol,yy_pol,windspd_pol,cmap=mangacm)
            ax1.plot(xx_eye,yy_eye,'+',color='m',linewidth=2.)
            ax1.plot(xx_shp,yy_shp,color='darkgrey')
            ax1.plot(xx_shp_smth,yy_shp_smth,linewidth=2.,color='k',label='Eye shape estimation')
            ax1.plot(xx_rmw,yy_rmw,color='firebrick')
            plot_colourline(xx_shp_smth,yy_shp_smth,yslp_flt_1,ismap=map,cmap='gnuplot2',zorder=2,linewidth=3.,label='RMW (colour = dV/dR)')
            plot_colourline(xx_rmw_smth,yy_rmw_smth,maxwnd_flt,ismap=map,cmap='RdPu_r',zorder=2,linewidth=3.,label='RMW (colour = wind value)')
            ax1.plot(xx_r34,yy_r34,color='navy',label='34 knots wind radii')
            ax1.plot(xx_r34_smth,yy_r34_smth,linewidth=3.,color='skyblue')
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
                ax6.legend(),
                ax6.set_title('Radial gradient : integral='+'%.3f' %(integral_shp)+', variance='+'%.3f' %(variance_shp),fontsize=8),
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
                ax8.set_title('RMW : integral='+'%.3f' %(integral_rmw)+', variance='+'%.3f' %(variance_rmw),fontsize=8),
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
                ax10.set_title('R34 : integral='+'%.3f' %(integral_r34)+', variance='+'%.3f' %(variance_r34),fontsize=8),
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
                ax12.set_title('MWS : integral='+'%.3f' %(integral_mwnd)+', variance='+'%.3f' %(variance_mwnd),fontsize=8),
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
    else:
        nc = nc4.Dataset(outpath+'data/'+safe+'/azim_signals_'+safe+'.nc','r',format='NETCDF4')
        labels = ['shp','rmw','r34','maxwnd','eye_slope_1','eye_slope_2']
        freq = nc.variables['frequency'][:]
        rmaxwnd = nc.variables['RMW'][:]
        rmaxwnd_m = nc.variables['RMW_m'][:]
        maxwnd = nc.variables['MAXWIND'][:]
        maxwnd_flt = nc.variables['MAXWIND_FLT'][:]
        rshp = nc.variables['EYE_SHAPE'][:]
        r34 = nc.variables['R34'][:]
        yslp_1 = nc.variables['EYE_SLOPE_AVG'][:]
        yslp_2 = nc.variables['EYE_SLOPE_REG'][:]
        yslp_flt_1 = nc.variables['EYE_SLOPE_FLT_AVG'][:]
        yslp_flt_2 = nc.variables['EYE_SLOPE_FLT_REG'][:]
        locs = []
        locs_smth = []
        ffts = []
        integral = []
        variance = []
        freqs = np.array([freq,freq,freq,freq,freq,freq])
        for i in range(0,len(freqs)):
            if i<3:
                lons = nc.variables['lons_'+labels[i]][:]
                lats = nc.variables['lats_'+labels[i]][:]
                lons_smth = nc.variables['lons_smth_'+labels[i]][:]
                lats_smth = nc.variables['lats_smth_'+labels[i]][:]
                locs.append(np.array([lons,lats]))
                locs_smth.append(np.array([lons_smth,lats_smth]))
            ffts.append(nc.variables['fft_'+labels[i]][:])
            integral.append(nc.variables['integral_'+labels[i]][:])
            variance.append(nc.variables['variance_'+labels[i]][:])
        nc.close()

    return rmaxwnd,rmaxwnd_m,rshp,r34,maxwnd,maxwnd_flt,yslp_1,yslp_2,yslp_flt_1,yslp_flt_2,locs,locs_smth,[freqs,ffts],[integral,variance]

def cmp_eye_props(lon_eye,lat_eye,radius,azim,lon_pol,lat_pol,windspd_pol,lon,lat,windspd,rshp,coords_shp):

    RAD,AZ = np.meshgrid(radius,azim)
    windspd_in_eye = []
    [windspd_in_eye.extend(windspd_pol[np.where(radius<rshp[ii])[0],ii])  for ii in range(0,len(rshp))]
    windspd_in_eye = np.array(windspd_in_eye)
    lons_in_eye = []
    [lons_in_eye.extend(lon_pol[np.where(radius<rshp[ii])[0],ii])  for ii in range(0,len(rshp))]
    lons_in_eye = np.array(lons_in_eye)
    lats_in_eye = []
    [lats_in_eye.extend(lat_pol[np.where(radius<rshp[ii])[0],ii])  for ii in range(0,len(rshp))]
    lats_in_eye = np.array(lats_in_eye)
    
    "manipulate cartesian grid instead or polar grid for statistical purpose (equal representation of center and periphery points)"
    poly = shp.Polygon(np.column_stack([coords_shp[0],coords_shp[1]]))
    pts_in_rshp = lon[haversine(lon_eye,lat_eye,lon,lat)<np.max(haversine(lon_eye,lat_eye,coords_shp[0],coords_shp[1]))],\
    lat[haversine(lon_eye,lat_eye,lon,lat)<np.max(haversine(lon_eye,lat_eye,coords_shp[0],coords_shp[1]))],\
    windspd[haversine(lon_eye,lat_eye,lon,lat)<np.max(haversine(lon_eye,lat_eye,coords_shp[0],coords_shp[1]))]
    
    lons_eye = []
    lats_eye = []
    winds_eye = []
    for pt in np.ma.transpose(pts_in_rshp)[pts_in_rshp[2].mask==False] :
        if poly.contains(shp.Point((pt[0],pt[1]))):
            lons_eye.append(pt[0])
            lats_eye.append(pt[1])
            winds_eye.append(pt[2])

    winds_eye = tonan_outliers(np.array(winds_eye),m=4)
    winds_eye[winds_eye>np.nanquantile(winds_eye,0.8)] = np.nan
    windval_eye = windspd_pol[0,0]
    avg_wind_eye = np.nanmean(winds_eye)
    winds_normed = (winds_eye - np.nanmean(winds_eye))/np.nanmean(winds_eye)
    var_wind_eye = np.nanvar(winds_normed)
    
    return windval_eye,avg_wind_eye,var_wind_eye
    


def extract_ellipses(radius,azim,lon_eye,lat_eye,lon_pol,lat_pol,windspd_pol,lonlat_shp,lonlat_maxwnd,outpath,safe,redo=0,plot=True):
    """ This function fits ellipses on several azimuthal signals : RMW, eye shape, and a range of 10 wind values linearly distributed.\n\n\
    The purposes of these ellipse fittings are to : \n1) estimate the TC asymmetry thanks to the error coefficient and the ellipse \
    parameters which quantify the elliptic degree of a given azimuthal signal\n2) estimate the eye rotation by studying the ellipse \
    orientation and its evolution for ten different wind values ranging from the core to the periphery of the TC.\n\n
    inputs : \nradius vector (radius), azimuth vector (azim), eye position (lon_eye,lat_eye), polar coordinates (lon_pol,lat_pol),\
    polar wind projection (windspd_pol), coordinates of eye shape (lonlat_shp), coordinates of maximum wind (lonlat_maxwnd),\
    output path for saving figures (outpath), image ID (safe), option for recomputing (redo) \n\n \
    outputs : \nel_shp = array with eye shape ellipse information [original longitudes, original latitudes, ellipse longitudes, \
    ellipse latitudes, mean error (distance between original and ellipse), ellipse parameters (major axis, minor axis, center lon, \
    center lat, orientation)],\nel_maxwnd = idem with maximum wind values (i.e. RMW),\nel_wr = similar array but for ten wind values\
    + fraction of masked points on the original azimuthal signal and value of the wind for a given ellipse,\noutl = indices of wind \
    ranges (i.e. lines of el_wr) for which the ellipse should be ignored for study of the eye rotation (too much \
    masked points or too high error)"""

    if (not os.path.isfile(outpath+'data/'+safe+'/ellipses_parameters_'+safe+'.nc')) | (redo==1):

        lons_shp = lonlat_shp[0]
        lats_shp = lonlat_shp[1]
        radius_refine = np.linspace(0,3,30000)
#        rads_maxwnd = []
        rads_windrange = []
        minwnds = []
        " Make the wind range for ellipse fitting "
        " Get minimum wind value for each azimuth above RMW "
        for j in range(0,len(azim)):
            windspd_azim = get_avg_azim_wind(windspd_pol,j,3)
            rmaxwnd = radius[np.ma.where(windspd_azim==np.ma.max(windspd_azim))[0][0]]
#            rads_maxwnd.append(rmaxwnd)
            if len(np.where(radius>rmaxwnd)[0])>0:
                minwnd_j = np.min(windspd_azim[radius>rmaxwnd])
            else:
                minwnd_j = np.nan
            minwnds.append(minwnd_j)
        " Create wind range with ten values "
        wind_range = np.linspace(np.nanmedian(minwnds)+2,np.nanmedian(np.nanmax(windspd_pol,axis=0)),10)
        " For each wind value, compute the corresponding azimuthal signal "
        for j in range(0,len(azim)):
            windspd_azim = get_avg_azim_wind(windspd_pol,j,3)
            if len(np.where(windspd_azim.mask==False)[0])<=2:
                windspd_azim[1] = windspd_azim[0]
                windspd_azim.mask[1] = False
            " For each azimuth, average, interpolate on masked values and refine the radial resolution "
            rmaxwnd = radius[np.ma.where(windspd_azim==np.ma.max(windspd_azim))[0][0]]
            try:
                windspd_azim_nomsk = interp.griddata(radius[~windspd_azim.mask],windspd_azim[~windspd_azim.mask],radius,'cubic')
            except:
                windspd_azim_nomsk = interp.griddata(radius[~windspd_azim.mask],windspd_azim[~windspd_azim.mask],radius,'linear')
            windspd_azim_nomsk = interp.griddata(radius[~np.isnan(windspd_azim_nomsk)],windspd_azim[~np.isnan(windspd_azim_nomsk)],radius,'nearest')
            if (len(np.where(windspd_azim.mask==False)[0])>0):
                if len(np.where(radius<rmaxwnd)[0])==0:
                    rads_windr_j = wind_range*np.nan
                else:
                    minazimwnd_rmw = np.min(windspd_azim[np.where(radius<rmaxwnd)])
                    if not np.ma.is_masked(minazimwnd_rmw):
                        windspd_azim_interp = np.ma.array(interp.griddata(radius,windspd_azim_nomsk,radius_refine,'cubic'))
                        windspd_azim_interp.mask = radius_refine*0
                        windspd_azim_interp = mask_interp_azim_vect(radius,windspd_azim,radius_refine,windspd_azim_interp)
                        windspd_azim_interp.mask[np.where(radius_refine<rmaxwnd)]=True
                        rads_windr_j = []
                        " For each azimuth, get the closest point to given wind value. If no point closer than 1m/s, ignore point "
                        for wind_value in wind_range:
                            if np.size(np.ma.where(np.ma.abs(np.ma.array(windspd_azim_interp-(wind_value)))<=1.))>1:
                                rads_windr_j.append(np.min(radius_refine[np.ma.where(np.ma.abs(np.ma.array(windspd_azim_interp-(wind_value)))<=1.)]))
                            else:
                                if np.ma.min(np.abs(np.ma.array(windspd_azim_interp-(wind_value))))<=1.:
                                    rads_windr_j.append(radius_refine[np.abs(np.ma.array(windspd_azim_interp-(wind_value))).argmin()])
                                else:
                                    rads_windr_j.append(np.nan)
                rads_windrange.append(rads_windr_j)

        rads_windrange = np.transpose(np.array(rads_windrange))
        lons_maxwnd = lonlat_maxwnd[0]
        lats_maxwnd = lonlat_maxwnd[1]
        
        " for each signal, fit ellipse to the azimuthal signal and extract its parameters and error estimators "
        lon_el_shp,lat_el_shp,err_shp,params_shp = fit_ellipse_to_eye(lon_eye,lat_eye,lons_shp,lats_shp,azim)
        lon_el_maxwnd,lat_el_maxwnd,err_maxwnd,params_maxwnd = fit_ellipse_to_eye(lon_eye,lat_eye,lons_maxwnd,lats_maxwnd,azim)
        lons_wr_raw,lats_wr_raw,lons_wr,lats_wr,lons_el_wr,lats_el_wr,err_wr,params_wr,frac_pts_wr = [],[],[],[],[],[],[],[],[]
        for ii in range(0,len(rads_windrange)):
            lons_raw = [lon_eye+rads_windrange[ii][i]*np.cos(azim[i]*np.pi/180) for i in range(0,len(azim))]
            lats_raw = [lat_eye+rads_windrange[ii][i]*np.sin(azim[i]*np.pi/180) for i in range(0,len(azim))]
            frac_pts = 1-float(len(np.where(np.isnan(lons_raw))[0]))/float(len(lons_raw))
            lons_wr_raw.append(lons_raw)
            lats_wr_raw.append(lats_raw)
            radsig = smth_sig_expvar_pct(rads_windrange[ii],expvar_frac=0.4)
            lons = [lon_eye+radsig[i]*np.cos(azim[i]*np.pi/180) for i in range(0,len(azim))]
            lats = [lat_eye+radsig[i]*np.sin(azim[i]*np.pi/180) for i in range(0,len(azim))]
            lons_wr.append(lons)
            lats_wr.append(lats)
            if len(np.where(np.isnan(rads_windrange[ii]))[0])>0:
                lons_el,lats_el,error,params = fit_ellipse_to_eye(lon_eye,lat_eye,lons,lats,azim,nan_handle=False,nan_inds=np.where(np.isnan(rads_windrange[ii]))[0])
            else:
                lons_el,lats_el,error,params = fit_ellipse_to_eye(lon_eye,lat_eye,lons,lats,azim)
            lons_el_wr.append(lons_el)
            lats_el_wr.append(lats_el)
            frac_pts_wr.append(frac_pts)
            err_wr.append(error)
            params_wr.append(params)

        " filter ellipses that have a high number of missing points (i.e original signal is incomplete) or a high error rate "
        err_wr_std = 1-scale(err_wr,0,0.7)
        tau_wr = np.array([p['tau']*180/np.pi for p in params_wr])
        tau_wr = harmonize_orientation(tau_wr)
        frac_pts_wr = np.array(frac_pts_wr)
        error_cumul_ell = (1-err_wr_std)*(1-frac_pts_wr)
        outl = np.where(np.isnan(tonan_outliers(error_cumul_ell,m=10))==True)[0]

        if plot == True:
            "make plots"
            fig,axes = plt.subplots(figsize=(15,10))
            gs = mpl.gridspec.GridSpec(nrows=4, ncols=7)
            plt.axis('off')
            ax1 = fig.add_subplot(gs[0:4,0:4])
            map = def_map([np.nanmin(lons_el_wr[0]),np.nanmax(lons_el_wr[0])],[np.nanmin(lats_el_wr[0]),np.nanmax(lats_el_wr[0])],1,1)
            def_map_objects(map,4,4,tickfontsize=10)
            xx_pol,yy_pol = map(lon_pol,lat_pol)
            xx_eye,yy_eye = map(lon_eye,lat_eye)
            xx_shp,yy_shp = map(lons_shp,lats_shp)
            xx_el_shp,yy_el_shp = map(lon_el_shp,lat_el_shp)
            xx_maxwnd,yy_maxwnd = map(lons_maxwnd,lats_maxwnd)
            xx_el_maxwnd,yy_el_maxwnd = map(lon_el_maxwnd,lat_el_maxwnd)
            map.pcolormesh(xx_pol,yy_pol,windspd_pol,cmap='gray')
            map.plot(xx_eye,yy_eye,'w')
            map.plot(xx_shp,yy_shp,'--m',label='eye shape (error: '+'%.2f' %(err_shp)+')')
            map.plot(xx_el_shp,yy_el_shp,'m')
            map.plot(xx_maxwnd,yy_maxwnd,'--r',label='max. wind by azimuth (error: '+'%.2f' %(err_maxwnd)+')')
            map.plot(xx_el_maxwnd,yy_el_maxwnd,'red')
            wind_labels = [str(np.floor(i)) for i in wind_range]
            cmap = mpl.cm.get_cmap('Spectral')
            colors = [cmap(q) for q in np.linspace(0,1,len(wind_range))]
            for ii in range(0,len(rads_windrange)):
                xx_wr_raw,yy_wr_raw = map(lons_wr_raw[ii],lats_wr_raw[ii])
                xx_wr,yy_wr = map(lons_wr[ii],lats_wr[ii])
                xx_el_wr,yy_el_wr = map(lons_el_wr[ii],lats_el_wr[ii])
                map.plot(xx_wr_raw,yy_wr_raw,'-.o',c=colors[ii],lw=1.,markersize=3.)
                map.plot(xx_wr,yy_wr,'--',c=colors[ii],label='wind speed = '+wind_labels[ii]+'(error: '+'%.2f' %(err_wr[ii])+')',lw=0.8)
                map.plot(xx_el_wr,yy_el_wr,c=colors[ii],lw=0.8)
            map.plot(xx_eye,yy_eye,'+w',markersize=10.,markeredgewidth=3.)
            ax1.legend(fontsize=8.)
            ax1.set_title(safe,fontsize=8.)
            ax2 = fig.add_subplot(gs[0:1,4:7])
            ax2.plot(wind_range,1-err_wr_std,'--',c='gray')
            ax2.scatter(wind_range,1-err_wr_std,c=np.arange(0,len(wind_range)),cmap='Spectral')
            ax2.set_title('Mean error of the ellipses for 10 successive wind values',fontsize=8.)
            ax2.set_xlabel('wind value of the ellipse (m/s)',fontsize=6.)
            ax2.set_ylabel('standardized ellipse mean\nerror (mean distance in degrees\nbetween ellipse and points)',fontsize=6.)
            ax3 = fig.add_subplot(gs[1:2,4:7])
            ax3.plot(wind_range,1-frac_pts_wr,'--',c='gray')
            ax3.scatter(wind_range,1-frac_pts_wr,c=np.arange(0,len(wind_range)),cmap='Spectral')
            ax3.set_title('Fraction of missing points on each wind ring',fontsize=8.)
            ax3.set_xlabel('wind value of the ellipse (m/s)',fontsize=6.)
            ax3.set_ylabel('fraction of missing \npoints in the ring for\n each wind value',fontsize=6.)
            ax4 = fig.add_subplot(gs[2:3,4:7])
            ax4.plot(wind_range,tau_wr,'--',c='gray')
            ax4.scatter(wind_range,tau_wr,c=np.arange(0,len(wind_range)),cmap='Spectral')
            ax4.scatter(wind_range[outl],tau_wr[outl],color='r')
            ax4.set_title('Orientation of the ellipses for 10 successive wind values',fontsize=8.)
            ax4.set_xlabel('wind value of the ellipse (m/s)',fontsize=6.)
            ax4.set_ylabel('ellipse orientation \n(degrees north from east)',fontsize=6.)
            ax5 = fig.add_subplot(gs[3:4,4:7])
            ax5.plot(wind_range,diff_interp(tau_wr),'--',c='gray')
            ax5.scatter(wind_range,diff_interp(tau_wr),c=np.arange(0,len(wind_range)),cmap='Spectral')
            ax5.scatter(wind_range[outl],diff_interp(tau_wr)[outl],color='r')
            ax5.set_title('gradient of ellipse orientation',fontsize=8.)
            ax5.set_xlabel('wind value of the ellipse (m/s)',fontsize=6.)
            ax5.set_ylabel('gradient of ellipse \norientation between\n each wind value',fontsize=6.)
            plt.subplots_adjust(hspace=0.4,wspace=1.2)
            plt.savefig(outpath+'plots/'+safe+'/ellipses_'+safe+'.png')
            plt.close(fig)

        " create output files to store variables "
        el_shp = [lons_shp,lats_shp,lon_el_shp,lat_el_shp,err_shp,params_shp]
        el_maxwnd = [lons_maxwnd,lats_maxwnd,lon_el_maxwnd,lat_el_maxwnd,err_maxwnd,params_maxwnd]
        el_wr = np.array([lons_wr,lats_wr,lons_el_wr,lats_el_wr,err_wr,params_wr,frac_pts_wr,wind_range]).transpose()
        if os.path.isfile(outpath+'data/'+safe+'/ellipse_parameters_'+safe+'.nc'):
            os.system('rm '+outpath+'data/'+safe+'/ellipses_parameters_'+safe+'.nc')
        dataset = nc4.Dataset(outpath+'data/'+safe+'/ellipses_parameters_'+safe+'.nc','w',format='NETCDF4')
        dataset.createDimension('azimuth',np.shape(azim)[0])
        dataset.createDimension('value',1)
        dataset.createDimension('params',5)
        labels = ['shp','maxwnd']
        els = [el_shp,el_maxwnd]
        for i in range(0,len(el_wr)+2):
            if i>1:
                labels.append('wr'+str(int(i-2)))
                els.append(el_wr[i-2])
            lons = dataset.createVariable('lons_'+labels[i],np.float32,('azimuth'))
            lats = dataset.createVariable('lats_'+labels[i],np.float32,('azimuth'))
            lons_el = dataset.createVariable('lons_el_'+labels[i],np.float32,('azimuth'))
            lats_el = dataset.createVariable('lats_el_'+labels[i],np.float32,('azimuth'))
            err = dataset.createVariable('error_'+labels[i],np.float32,('value'))
            [a,b,h,k,tau] = els[i][5]['a'],els[i][5]['b'],els[i][5]['h'],els[i][5]['k'],els[i][5]['tau']
            params_el = dataset.createVariable('params_el_'+labels[i],np.float32,('params'))
            lons[:] = els[i][0]
            lats[:] = els[i][1]
            lons_el[:] = els[i][2]
            lats_el[:] = els[i][3]
            err[:] = els[i][4]
            params_el[:] = [a,b,h,k,tau]
            if i>1:
                windval = dataset.createVariable('wind_value_'+labels[i],np.float32,('value'))
                frac_out_pts = dataset.createVariable('frac_pts_out_'+labels[i],np.float32,('value'))
                windval[:] = els[i][7]
                frac_out_pts[:] = els[i][6]
        dataset.close()
    else:
        nc = nc4.Dataset(outpath+'data/'+safe+'/ellipses_parameters_'+safe+'.nc','r',format='NETCDF4')
        els = []
        labels = ['shp','maxwnd','wr0','wr1','wr2','wr3','wr4','wr5','wr6','wr7','wr8','wr9']
        for i in range(0,12):
            lons = nc.variables['lons_'+labels[i]][:]
            lats = nc.variables['lats_'+labels[i]][:]
            lons_el = nc.variables['lons_el_'+labels[i]][:]
            lats_el = nc.variables['lats_el_'+labels[i]][:]
            err = nc.variables['error_'+labels[i]][:]
            params_el = nc.variables['params_el_'+labels[i]][:]
            if i>1:
                windval = nc.variables['wind_value_'+labels[i]][:]
                frac_out_pts = nc.variables['frac_pts_out_'+labels[i]][:]
                els.append([lons,lats,lons_el,lats_el,err,params_el,frac_out_pts,windval])
            else:
                els.append([lons,lats,lons_el,lats_el,err,params_el])
        nc.close()
        el_shp = els[0]
        el_maxwnd = els[1]
        el_wr = np.array([els[2],els[3],els[4],els[5],els[6],els[7],els[8],els[9],els[10],els[11]])
        err_wr = np.array([el_wr[ii,4][0] for ii in range(0,len(el_wr))])
        params_wr = np.array([el_wr[ii,5] for ii in range(0,len(el_wr))])
        frac_pts_wr = np.array([el_wr[ii,6][0] for ii in range(0,len(el_wr))])
        err_wr_std = 1-scale(err_wr,0,0.7)
        tau_wr = np.array([p[-1]*180/np.pi for p in params_wr])
        tau_wr = harmonize_orientation(tau_wr)
        error_cumul_ell = (1-err_wr_std)*(1-frac_pts_wr)
        outl = np.where(np.isnan(tonan_outliers(error_cumul_ell,m=10))==True)[0]

    return el_shp,el_maxwnd,el_wr,frac_pts_wr,err_wr_std,tau_wr

def secondary_eyewalls(radius,azim,lon_pol,lat_pol,windspd_pol,lon_eye,lat_eye,outpath,ncfl,safe,redo=1):

    """ This function aims at localizing secondary eyewalls on an image """

    rad_vect = np.arange(0,len(radius))

    double_eyewalls = []    
    for j in range(0,len(azim)/10):
        windspd_az_mean = smth_sig_expvar_pct(np.mean(windspd_pol[:,10*j:10*(j+1)],axis=1),expvar_frac=0.4,per_bool=False)
        windspd_az_mean = np.ma.array(windspd_az_mean)
        windspd_az_mean.mask = np.sum(windspd_pol.mask[:,10*j:10*(j+1)],axis=1)/10
        rmaxwnd_az_mean = windspd_az_mean.argmax()
        if rmaxwnd_az_mean > 2:
            double_eyewalls.append(bool(len(np.where((np.gradient(np.sign(np.gradient(windspd_az_mean[rad_vect<rmaxwnd_az_mean])))!=0) & \
                                                     (np.gradient(np.gradient(windspd_az_mean[rad_vect<rmaxwnd_az_mean]))<0))[0])>0))
        else:
            double_eyewalls.append(False)

    frac_double_eyewall = float(len(np.where(np.array(double_eyewalls)==True)[0]))/(len(azim)/10)

    bool_double_eyewall = bool(frac_double_eyewall>0.5)

    return bool_double_eyewall


def extract_waveN_fields(radius,azim,lon_pol,lat_pol,windspd_pol,lon_eye,lat_eye,rimw,dir_trck,outpath,outname,nb_comps_rq=181,redo=1,plot=True):

    """ This function performs Bessel decomposition (i.e. cylindrical Fourier decomposition) of TC wind field and extracts the different wavenumber components and the
    associated explained variance. \n\nINPUTS : \nradius vector (radius), azimuth vector (azim), polar coordinates (lon_pol,lat_pol),
    polar wind projection (windspd_pol), eye position (lon_eye,lat_eye), TC propaction direction (dir_trck),
    output path for saving figures (outpath), image ID (safe), option for recomputing (redo)\n\nOUTPUTS : \nspectral amplitude distribution for each radius  value 
    (powers_rad : array of shape [len(radius),len(azim)/2]),spectral phase distribution for each radius value (angles_rad : array of shape=shape(powers_rad) """

    if (not os.path.isfile(outpath+'data/'+outname+'/2D_asym_fields_'+outname+'.nc')) | (redo==1):
        dist_eye_border = comp_dist_pnt_border(lon_pol,lat_pol,windspd_pol,lon_eye,lat_eye)
        len_add_dim = len(np.where(radius>=dist_eye_border)[0])
        windspd_pol = windspd_pol[radius<dist_eye_border]
        lon_pol = lon_pol[radius<dist_eye_border]
        lat_pol = lat_pol[radius<dist_eye_border]
        radius = radius[radius<dist_eye_border]
        windspd_pol_cmpnts = []
        means_by_radii = []
        windspd_pol_smth_nonan = []
        powers_rad = []
        angles_rad = []
        i_rmaxwnd = np.mean(windspd_pol,axis=1).argmax()
        for r in range(0,len(radius)):
            windspd_r = windspd_pol[r].data
            windspd_r[windspd_pol[r].mask==True]=np.nan
            mean_r = np.nanmean(windspd_r)
            
            if ((not np.isnan(mean_r))&(len(np.where(np.isnan(windspd_r)==0)[0])>2)):
                windspd_r = interp_nan(windspd_r)
            else:
                windspd_r = np.zeros(windspd_r.shape)
            windspd_r_flt = windspd_r
            windspd_r_norm_flt = windspd_r - mean_r

            windspd_pol_smth_nonan.append(windspd_r_flt)
            freq = scp.fftpack.fftfreq(windspd_r_flt.size, d=(azim[1]-azim[0])/len(azim))
            ii = freq >= 0
            freq = freq[ii]
            fft = np.fft.fft(windspd_r_flt)
            fft_nomean = np.fft.fft(windspd_r_norm_flt)
            powers_rad.append(np.abs(fft_nomean[0:len(fft_nomean)/2+1])**2./len(fft_nomean[0:len(fft_nomean)/2+1])**2)
            angles_rad.append(np.angle(fft[0:len(fft)/2+1],deg=True))
            windspd_r_components = np.array([fft[j]*np.exp(2*np.pi*1j*j*np.arange(len(fft))/len(windspd_r_flt))/len(windspd_r_flt) for j in range(0,len(fft))])
            windspd_pol_cmpnts.append(windspd_r_components.transpose())
            means_by_radii.append(mean_r)
        powers_rad = np.ma.array(powers_rad)[:,0:nb_comps_rq+1]
        powers_rad.mask = powers_rad*0
        powers_rad_maskedin = powers_rad.copy()
        powers_rad_maskedin.mask[radius<radius[i_rmaxwnd]] = 1
        angles_rad = np.array(angles_rad)[:,0:nb_comps_rq+1]
        windspd_pol_cmpnts = np.transpose(np.array(windspd_pol_cmpnts),(2,0,1))
        windspd_pol_cmpnts_nomsk = []
        windspd_pol_cmpnts_nomsk_sclrads = []
        windspd_pol_cmpnts_msk = []

        for ii in range(0,len(windspd_pol_cmpnts)):
            windspd_pol_cmpnts_ii = np.ma.array(windspd_pol_cmpnts[ii].copy())
            windspd_pol_cmpnts_msk_ii = np.ma.array(windspd_pol_cmpnts[ii].copy())
            windspd_pol_cmpnts_msk_ii.mask = windspd_pol.mask
            windspd_pol_cmpnts_nomsk.append(np.real(windspd_pol_cmpnts_ii))
            windspd_pol_cmpnts_nomsk_sclrads.append([skprepro.minmax_scale(np.real(windspd_pol_cmpnts_ii)[jj],feature_range=(-1,1)) for jj in range(0,len(windspd_pol_cmpnts_ii))])
            windspd_pol_cmpnts_msk.append(np.real(windspd_pol_cmpnts_msk_ii))

        windspd_pol_cmpnts = 2*np.ma.array(windspd_pol_cmpnts_nomsk)[0:nb_comps_rq+1]
        mpl.rc('xtick', labelsize=10)
        mpl.rc('ytick', labelsize=10)
        RAD = haversine(lon_eye,lat_eye,lon_pol,lat_pol)
        AZ = np.tile(azim,(len(radius),1))
        rimw = RAD[int(np.mean(np.argmax(windspd_pol_cmpnts_nomsk[0],axis=0)))]
        x_ct = RAD/rimw*np.cos(dir_trck+AZ*np.pi/180.)
        y_ct = RAD/rimw*np.sin(dir_trck+AZ*np.pi/180.)

        windmax_r = np.max(windspd_pol[:,90])
        windmax_l = np.max(windspd_pol[:,-90])
        diff_windmax_rl = windmax_r-windmax_l

        if (plot == True) & (len(np.where(rimw>0)[0])>0):

            lim_rad = 4
            if len(np.where((x_ct > lim_rad) & (y_ct > lim_rad))[0])>0:
                r_ext,a_ext = np.where((x_ct > lim_rad) & (y_ct > lim_rad))
                windspd_pol.mask[r_ext,a_ext]=True
                windspd_pol_cmpnts[:,r_ext,a_ext]=True
            fig, ax = plt.subplots(figsize=(20,10),sharex=True,sharey=True)
            plt.axis('off')
            gs = mpl.gridspec.GridSpec(nrows=2, ncols=4)
            ax0 = fig.add_subplot(gs[0:1,0:1])
            ax0.set_title('Original Wind Field')
            wndfield = ax0.contourf(x_ct,y_ct,windspd_pol,int(np.floor((np.max(windspd_pol)-np.min(windspd_pol)))),cmap=cm_cyc,zorder=1)
            ax0.contour(x_ct,y_ct,windspd_pol,10,colors='dimgrey',linewidths=0.2,zorder=2)
            ax0.arrow(0,0,2*np.cos(dir_trck),2*np.sin(dir_trck),head_width=0.4,head_length=1.,facecolor='k')
            circle = mpl.patches.Circle((0,0),1,ls='--',lw=2,color='k',fill=False)
            ax0.add_patch(circle)
            for i in range(1,lim_rad):
                circle = mpl.patches.Circle((0,0),i+1,ls='--',lw=1,color='k',fill=False)
                ax0.add_patch(circle)
            
            ax0.set_xlabel('Radius/RMW')
            ax0.set_ylabel('Radius/RMW')
            plt.axis('equal')
            divider = make_axes_locatable(ax0)
            cax = divider.append_axes("right", size = "2%", pad=0.1)
            ticks_cbar = np.linspace(np.min(windspd_pol),np.max(windspd_pol),5)
            cbar = mpl.colorbar.Colorbar(cax,wndfield,ticks=ticks_cbar)
            #cbar.set_ticklabels(['%.2f' %(ii) for ii in windvals])
            cbar.ax.set_ylabel('Wind Speed (m/s)')
            ax0.set_xlim(left=-lim_rad,right=lim_rad)
            ax0.set_ylim(bottom=-lim_rad,top=lim_rad)
            
            inds_plots = [1,2,3,4,5,6,7]
            for ii in [0,1,2,3,4,5,6]:
                ax = fig.add_subplot(gs[inds_plots[ii]])
                ax.set_title('Wave Number '+'%1d' %(ii))
                pcol = ax.pcolormesh(x_ct,y_ct,windspd_pol_cmpnts_nomsk[ii],cmap=cm_cyc,zorder=0)
                ax.contour(x_ct,y_ct,windspd_pol_cmpnts_nomsk[ii],10,colors='k',linewidths=0.2,zorder=2)
                if ii>0:
                    ax.contour(x_ct,y_ct,windspd_pol_cmpnts_nomsk_sclrads[ii],levels=[0.],colors='k',linewidths=1,zorder=3)
                ax.annotate('Mean percentage of \nexplained variance \nfor r>RMW : '+'%.2f' \
                            %(np.ma.mean([powers_rad_maskedin[jj,ii]/np.ma.sum(powers_rad_maskedin[jj])*100 for jj in range(0,len(powers_rad_maskedin))])),xy=(0.96, 0.96), \
                            xycoords='axes fraction',ha='right',va='top',bbox=dict(fc='white',alpha=0.8))
                ax.arrow(0,0,2*np.cos(dir_trck),2*np.sin(dir_trck),head_width=0.4,head_length=1.,facecolor='k')
                circle = mpl.patches.Circle((0,0),1,ls='--',lw=2,color='k',fill=False)
                ax.add_patch(circle)
                for i in range(1,lim_rad):
                    circle = mpl.patches.Circle((0,0),i+1,ls='--',lw=1,color='k',fill=False)
                    ax.add_patch(circle)
                ax.set_xlabel('Radius/RMW')
                ax.set_ylabel('Radius/RMW')
                plt.axis('equal')
                divider = make_axes_locatable(ax)
                cax = divider.append_axes("right", size = "2%", pad=0.1)
                ticks_cbar = np.linspace(np.min(windspd_pol_cmpnts_nomsk[ii]),np.max(windspd_pol_cmpnts_nomsk[ii]),5)
                cbar = mpl.colorbar.Colorbar(cax, pcol, ticks = ticks_cbar)
                #cbar.set_ticklabels(['%.2f' %(ii) for ii in windvals])
                cbar.ax.set_ylabel('Amplitude (m/s)')
                ax.set_xlim(left=-lim_rad,right=lim_rad)
                ax.set_ylim(bottom=-lim_rad,top=lim_rad)
                        
            plt.tight_layout()
            plt.savefig(outpath+'plots/'+outname+'/2D_field_decomp_wn_percent_'+outname+'.png')
            plt.close(fig)
            fig,ax = plt.subplots(figsize=(10,4))
            nb_cmp = 6
            for ii in range(0,nb_cmp):
                #ax = fig.add_subplot(gs[ii])                
                ax.plot(radius/radius[i_rmaxwnd],harmonize_orientation(angles_rad[:,ii+1],mode='previous'),lw = 3,c='k')#,alpha=1/float(ii+1),zorder=nb_cmp-i)
                ax.plot(radius/radius[i_rmaxwnd],harmonize_orientation(angles_rad[:,ii+1],mode='previous'),lw = 2.25, label = 'WN '+str(ii+1))#,alpha=1/float(ii+1),zorder=nb_cmp-i)
        #                ax.plot(radius/radius[i_rmaxwnd],harmonize_orientation(angles_rad[:,ii+1],mode='previous'),lw = 1.,c='w',ls='--')
            ax.set_title('Phase radial evolution for WNs 1-5')
            ax.set_xlabel('R/RMW')
            ax.set_ylabel('Phase (degrees)')
            ax.set_xlim(left=0,right=4)
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(outpath+'plots/'+outname+'/2D_field_decomp_wn_angle_'+outname+'.png')
            plt.close(fig)
            
            fig,ax = plt.subplots(figsize=(10,4))
            for ii in range(0,nb_cmp):
                #ax = fig.add_subplot(gs[ii])                
                ax.plot(radius/radius[i_rmaxwnd],powers_rad[:,ii+1],lw = 3,c='k')
                ax.plot(radius/radius[i_rmaxwnd],powers_rad[:,ii+1],lw = 2.25, label = 'WN '+str(ii+1))
        #                ax.plot(radius/radius[i_rmaxwnd],harmonize_orientation(angles_rad[:,ii+1],mode='previous'),lw = 1.,c='w',ls='--')
            ax.set_title('Energy radial evolution for WNs 1-5')
            ax.set_xlabel('R/RMW')
            ax.set_ylabel('Energy ((m/s)^2)')
            ax.set_xlim(left=0,right=4)
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(outpath+'plots/'+outname+'/2D_field_decomp_wn_energy_'+outname+'.png')
            plt.close(fig)
            
        if os.path.isfile(outpath+'data/'+outname+'/2D_asym_fields_'+outname+'.nc'):
            os.system('rm '+outpath+'data/'+outname+'/2D_asym_fields_'+outname+'.nc')
        dataset = nc4.Dataset(outpath+'data/'+outname+'/2D_asym_fields_'+outname+'.nc','w',format='NETCDF4')
        dataset.createDimension('rad',np.shape(radius)[0])
        dataset.createDimension('az',np.shape(azim)[0])
        dataset.createDimension('freq_comp',np.shape(windspd_pol_cmpnts)[2])
        dataset.createDimension('freq_real',np.shape(powers_rad)[1])
        dataset.createDimension('val',1)

        radius_nc = dataset.createVariable('radius',np.float32,('rad'))
        azim_nc = dataset.createVariable('azimuth',np.float32,('az'))
        lon_pol_nc = dataset.createVariable('lon_pol',np.float32,('rad','az'))
        lat_pol_nc = dataset.createVariable('lat_pol',np.float32,('rad','az'))
        windspd_pol_nc = dataset.createVariable('windspd_pol',np.float32,('rad','az'))
        windspd_pol_cmpnts_nc = dataset.createVariable('windspd_pol_cmpnts',np.float32,('freq_comp','rad','az'))
        powers_rad_nc = dataset.createVariable('powers_rad',np.float32,('rad','freq_real'))
        angles_rad_nc = dataset.createVariable('angles_rad',np.float32,('rad','freq_real'))
        diff_maxwind_rl_nc = dataset.createVariable('diff_maxwind_dirtrck',np.float32,('val'))
        radius_nc[:] = radius
        azim_nc[:] = azim
        lon_pol_nc[:] = lon_pol
        lat_pol_nc[:] = lat_pol
        windspd_pol_nc[:] = windspd_pol
        windspd_pol_cmpnts_nc[:] = windspd_pol_cmpnts_msk
        powers_rad_nc[:] = powers_rad
        angles_rad_nc[:] = angles_rad
        diff_maxwind_rl_nc[:] = diff_windmax_rl
        dataset.close()
        del windspd_pol_cmpnts_msk,windspd_pol_cmpnts_nomsk,windspd_pol_cmpnts_nomsk_sclrads

    else:
        nc = nc4.Dataset(outpath+'data/'+outname+'/2D_asym_fields_'+outname+'.nc','r',format='NETCDF4')
        powers_rad = nc.variables['powers_rad'][:][:,0:nb_comps_rq]
        angles_rad = nc.variables['angles_rad'][:][:,0:nb_comps_rq]
        windspd_pol_cmpnts = nc.variables['windspd_pol_cmpnts'][:][0:nb_comps_rq]
        windspd_pol = nc.variables['windspd_pol'][:]
        radius = nc.variables['radius'][:]
        diff_windmax_rl = nc.variables['diff_maxwind_dirtrck'][:]
        nc.close()
        i_rmaxwnd = np.mean(windspd_pol,axis=1).argmax()
        len_add_dim = len(lon_pol)-len(windspd_pol_cmpnts[0])

    radius = np.ma.array(np.concatenate((radius,np.repeat(radius[-1],len_add_dim))),mask=np.concatenate((radius*0,np.repeat(1,len_add_dim))))
    powers_rad = np.ma.array(np.concatenate((powers_rad,np.repeat([powers_rad[-1]],len_add_dim,axis=0))),mask=np.concatenate((powers_rad*0,np.repeat(np.array([powers_rad[-1]])*0+1,len_add_dim,axis=0))))
    angles_rad = np.ma.array(np.concatenate((angles_rad,np.repeat([angles_rad[-1]],len_add_dim,axis=0))),mask=np.concatenate((angles_rad*0,np.repeat(np.array([angles_rad[-1]])*0+1,len_add_dim,axis=0))))
    windspd_pol_cmpnts = np.transpose(np.ma.array(np.concatenate((np.transpose(windspd_pol_cmpnts,(1,0,2)),np.repeat([np.transpose(windspd_pol_cmpnts,(1,0,2))[-1]],len_add_dim,axis=0))),\
                 mask=np.concatenate((np.transpose(windspd_pol_cmpnts,(1,0,2))*0,np.repeat(np.array([np.transpose(windspd_pol_cmpnts,(1,0,2))[-1]])*0+1,len_add_dim,axis=0)))),(1,0,2))

    return radius/radius[i_rmaxwnd],powers_rad,angles_rad,windspd_pol_cmpnts,diff_windmax_rl

def pol2norm(rad,az,x_pol,y_pol,vars_pol,names_vars_pol,method='nearest'):
    [lon_eye,lat_eye] = [x_pol[0,0],y_pol[0,0]]
    RAD = haversine(lon_eye,lat_eye,x_pol,y_pol)
    AZ = np.tile(az,(len(rad),1))
    rimw = RAD[int(np.mean(np.argmax(vars_pol[names_vars_pol=='WN0'][0],axis=0)))]
    x_ct = np.array(RAD/rimw*np.cos(AZ*np.pi/180+np.pi/2))
    y_ct = np.array(RAD/rimw*np.sin(AZ*np.pi/180+np.pi/2))
    X,Y = np.meshgrid(np.arange(-5,5,0.02),np.arange(-5,5,0.02))
    vars_norm = []
    for ii in range(0,len(vars_pol)):
        var_norm = np.ma.array(interp.griddata((x_ct.ravel(),y_ct.ravel()),vars_pol[ii].ravel(),(X,Y),method),mask=X*0)
        var_norm.mask[np.sqrt((X-x_ct[0,0])**2+(Y-y_ct[0,0])**2)>min(min(np.max(x_ct),-np.min(x_ct)),min(np.max(y_ct),-np.min(y_ct)))]=True
        if 'WN' in names_vars_pol[ii]:
            var_norm.mask[np.sqrt((X-x_ct[0,0])**2+(Y-y_ct[0,0])**2)<=0.8]=True
        vars_norm.append(var_norm)
    return X,Y,vars_norm
        
def pol2cart(rad,az,x,y,x_pol,y_pol,vars_pol,names_vars_pol,method='nearest'):
    vars_norm = []
    rmw_km = np.mean(haversine(x_pol[int(np.mean(np.argmax(vars_pol[names_vars_pol=='WN0'][0],axis=0)))],
                               y_pol[int(np.mean(np.argmax(vars_pol[names_vars_pol=='WN0'][0],axis=0)))],
                               x_pol[0,0],y_pol[0,0]))
    msk_norm = []
    for ii in range(0,len(vars_pol)):
        var_norm = np.ma.array(interp.griddata((x_pol.ravel(),y_pol.ravel()),vars_pol[ii].ravel(),(x,y),method),mask=x*0)
        if (ii==0) | (ii==7):
            msk = rmv_outside_field(x_pol,y_pol,x,y,var_norm).mask
            msk_norm.append(msk)
            var_norm.mask = msk
        else:
            var_norm.mask = msk_norm[-1]
        if 'WN' in names_vars_pol[ii]:
            var_norm.mask[haversine(x,y,x_pol[0,0],y_pol[0,0])<=0.8*rmw_km]=True
        vars_norm.append(var_norm)
    return vars_norm    

def open_SAR_image(slice_SAR, extra_vars = [], ftype='new'):
    
    print('extracting SAR image info for file '+slice_SAR.split('/')[-2]+'...')
    
    if ftype=='old':
        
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
        filt=FB_2
        
    elif ftype=='new':

        nc = nc4.Dataset(slice_SAR,'r')
        lon = nc.variables['owiLon'][:]
        lat = nc.variables['owiLat'][:]
        nrcs = nc.variables['owiNrcs'][:]
        prepro = nc.groups['owiPreProcessing']
        FB = nc.variables['owiWindFilter'][:]
        nd = prepro.variables['ND_2'][:]
        winddir = nc.variables['owiWindDirection'][:]
        winddir[winddir<0] = winddir[winddir<0]+360   
        windspd = nc.variables['owiWindSpeed'][:]
        FB[FB>0]=1
        if len(np.shape(windspd.mask))==0:
            windspd.mask = np.zeros(np.shape(windspd))
        nrcs.mask = windspd.mask
        nd.mask = windspd.mask
        if len(np.where(np.isnan(lon))[0])>0:
            windspd.mask[np.where(np.isnan(lon))]=True
            lon[np.where(np.isnan(lon))] = np.nanmin(lon)
            lat[np.where(np.isnan(lat))] = np.nanmin(lat)
        vars_extra = []
        if extra_vars!=[]:
            for varname in extra_vars:
                try:
                    var_extra = nc.variables[varname][:]
                    var_extra.mask = windspd.mask
                    vars_extra.append(var_extra)
                except:
                    print('Variable name does not exist in file '+slice_SAR)
        nc.close()
        nanlon = tonan_outliers(np.gradient(lon,axis=0)**2+np.gradient(lon,axis=1)**2,m=10)
        if len(np.where(np.isnan(nanlon)==1)[0])>0:
            lon = interp.griddata((np.indices(np.shape(lon))[0][~np.isnan(nanlon)].ravel(),np.indices(np.shape(lon))[1][~np.isnan(nanlon)].ravel()),lon[~np.isnan(nanlon)].ravel(), \
                                              (np.indices(np.shape(lon))[0],np.indices(np.shape(lon))[1]),'nearest')
            lat = interp.griddata((np.indices(np.shape(lat))[0][~np.isnan(nanlon)].ravel(),np.indices(np.shape(lat))[1][~np.isnan(nanlon)].ravel()),lat[~np.isnan(nanlon)].ravel(), \
                                              (np.indices(np.shape(lat))[0],np.indices(np.shape(lat))[1]),'nearest')
        filt = FB
        
    elif ftype=='cyclobs':
            
        print('extracting SAR image info for file '+slice_SAR.split('/')[-2]+'...')
        # open file  and extract variables #
        nc = nc4.Dataset(slice_SAR,'r')
        lon = nc.variables['lon']
        lat = nc.variables['lat']
        nrcs = nc.variables['nrcs_co'][0]
        FB = nc.variables['mask_flag'][0]
        nd = nc.variables['nrcs_detrend_co'][0]
        winddir = nc.variables['wind_streaks_orientation'][0]
        # standardize directions between 0 and 360 degrees #
        winddir[winddir<0] = winddir[winddir<0]+360   
        windspd = nc.variables['wind_speed'][0]
        lon,lat=np.meshgrid(lon,lat)
        # set all values of the Binary filter to 0 or 1 (fix for eventual anomalous values)
        FB[FB>0]=1
        # handle masks of 2D arrays
        if len(np.shape(windspd.mask))==0:
            windspd.mask = np.zeros(np.shape(windspd))
        nrcs.mask = windspd.mask
        nd.mask = windspd.mask
        # handle eventual NaN values in the lon/lat grid
        if len(np.where(np.isnan(lon))[0])>0:
            windspd.mask[np.where(np.isnan(lon))]=True
            lon[np.where(np.isnan(lon))] = np.nanmin(lon)
            lat[np.where(np.isnan(lat))] = np.nanmin(lat)
        # extract additional variables if existing
        vars_extra = []
        if extra_vars!=[]:
            for varname in extra_vars:
                try:
                    var_extra = nc.variables[varname][0]
                    var_extra.mask = windspd.mask
                    vars_extra.append(var_extra)
                except:
                    print('Variable name does not exist in file '+slice_SAR)
        nc.close()
        # handle outliers in the lon/lat grid, i.e. anomalous values of lon/lat : if outliers are spotted, \
        # the longitudes and latitudes are redefined on a regular grid of same dimensions as the original
        nanlon = tonan_outliers(np.gradient(lon,axis=0)**2+np.gradient(lon,axis=1)**2,m=10)
        if len(np.where(np.isnan(nanlon)==1)[0])>0:
            lon = interp.griddata((np.indices(np.shape(lon))[0][~np.isnan(nanlon)].ravel(),np.indices(np.shape(lon))[1][~np.isnan(nanlon)].ravel()),lon[~np.isnan(nanlon)].ravel(), \
                                              (np.indices(np.shape(lon))[0],np.indices(np.shape(lon))[1]),'nearest')
            lat = interp.griddata((np.indices(np.shape(lat))[0][~np.isnan(nanlon)].ravel(),np.indices(np.shape(lat))[1][~np.isnan(nanlon)].ravel()),lat[~np.isnan(nanlon)].ravel(), \
                                              (np.indices(np.shape(lat))[0],np.indices(np.shape(lat))[1]),'nearest')
        filt = FB
        
    if vars_extra!=[]:
        return lon,lat,windspd,winddir,nrcs,nd,filt,vars_extra
    else:
        return lon,lat,windspd,winddir,nrcs,nd,filt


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


def cmp_WRF_evolution(ncfile,date=[]):
    nc = nc4.Dataset(ncfile,'r')
    t_vect = np.array([datetime.datetime.strptime(''.join(ii),'%Y-%m-%d_%H:%M:%S') for ii in nc.variables['Times'][:]])
    if len(date)==1:
        i_dates = np.where(np.abs(t_vect-date)<datetime.timedelta(hours=12))[0]
    elif len(date)==2:
        i_dates = np.where((t_vect>=date[0])&(t_vect<date[1]))[0]
    else:
        i_dates = np.arange(0,len(t_vect))
    [times,lons_p,lats_p,lons_v,lats_v,spds,psfcs] = [[],[],[],[],[],[],[]]
    for i_date in i_dates:
        lon = nc.variables['XLONG'][i_date].squeeze()
        lat = nc.variables['XLAT'][i_date].squeeze()
        U10 = nc.variables['U10'][i_date].squeeze()
        V10 = nc.variables['V10'][i_date].squeeze()
        psfc = nc.variables['PSFC'][i_date].squeeze()
        mask = nc.variables['LANDMASK'][i_date].squeeze()
        psfc.mask = mask
        U10.mask = mask
        V10.mask = mask
        U = np.sqrt(U10**2+V10**2)
        U_dir = np.arctan(V10/U10)
        vort,div = vort_div_wrf(lon,lat,U10,V10)
        times.append(t_vect[i_date])
        lons_p.append(lon[np.ma.where(psfc==np.ma.min(psfc))[0][0],np.where(psfc==np.ma.min(psfc))[1][0]])
        lats_p.append(lat[np.ma.where(psfc==np.ma.min(psfc))[0][0],np.where(psfc==np.ma.min(psfc))[1][0]])
        lons_v.append(lon[np.ma.where(vort==np.ma.max(vort))[0][0],np.where(vort==np.ma.max(vort))[1][0]])
        lats_v.append(lat[np.ma.where(vort==np.ma.max(vort))[0][0],np.where(vort==np.ma.max(vort))[1][0]])
        spds.append(np.ma.max(U))
        psfcs.append(np.ma.min(psfc))    
        
    return np.array(times),np.array(lons_p),np.array(lats_p),np.array(lons_v),np.array(lats_v),np.array(spds),np.array(psfcs)
    
def cmp_trspd(lons,lats,times):
    track = [lons,lats]
    trspd = haversine(track[0][0:-2],track[1][0:-2],track[0][2::],track[1][2::])/2*1000
    trspd = np.hstack((haversine(track[0][0],track[1][0],track[0][1],track[1][1]),trspd,haversine(track[0][-2], \
                           track[1][-2],track[0][-1],track[1][-1])))
    trspd = ((trspd/np.gradient([i.total_seconds() for i in (times-times[0])]))).tolist()
    return trspd            

def cmp_props_temp(times,lons,lats,spds,date):
    i_tb = np.abs(times-(date-datetime.timedelta(hours=3))).argmin()
    i_ta = np.abs(times-(date+datetime.timedelta(hours=3))).argmin()
    int_rate = (spds[i_ta]-spds[i_tb])/(times[i_ta]-times[i_tb]).total_seconds()*3600*24
    track = [lons,lats]
    trspd = cmp_trspd(lons,lats,times)
    trspd = np.mean(trspd[i_tb:i_ta])
    storm_dir = np.array([comp_dir_storm(date_ii,times,np.array(track[0]),np.array(track[1])) for date_ii in times])
    storm_dir = np.mean(storm_dir[i_tb:i_ta])
    return trspd,int_rate,storm_dir
        

def generate_MP4(ncfile,file_output):
    nc = nc4.Dataset(ncfile,'r')
    t_vect = np.array([datetime.datetime.strptime(''.join(ii),'%Y-%m-%d_%H:%M:%S') for ii in nc.variables['Times'][:]])
    lon = nc.variables['XLONG'][:]
    lat = nc.variables['XLAT'][:]
    U10 = nc.variables['U10'][:]
    V10 = nc.variables['V10'][:]
    psfc = nc.variables['PSFC'][:]
    U = np.sqrt(U10**2+V10**2)
    U_dir = np.arctan(V10/U10)
    cycname = file_output.split('/')[-1].split('_')[0]
    output_dir_images = '/'.join(file_output.split('/')[0:-1])+'/'+'images_gif'+'/'+cycname
    os.system('mkdir -p '+output_dir_images)
    
    fig,ax = plt.subplots()
    for tt in range(0,len(t_vect)):
        plt.title(file_output.split('/')[-1].split('_')[0]+', '+datetime.datetime.strftime(t_vect[tt],format='%Y/%m/%d-%H:%M:%S'))
        map = def_map(lon[tt],lat[tt],0,0)
        def_map_objects(map,5,5)
        xx,yy = map(lon[tt],lat[tt])
        cnt = map.contourf(xx,yy,U[tt],levels=np.linspace(np.min(U),np.max(U),30),cmap=cm_cyc)
        map.plot(xx[np.where(psfc[tt]==np.min(psfc[tt]))[0][0],np.where(psfc[tt]==np.min(psfc[tt]))[1][0]],\
                    yy[np.where(psfc[tt]==np.min(psfc[tt]))[0][0],np.where(psfc[tt]==np.min(psfc[tt]))[1][0]],'8',mec='k',mfc='fuchsia',ms=6)
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size = "2%", pad=0.2)
        plt.colorbar(cnt,cax=cax,extend='both')
        plt.savefig(output_dir_images+'/'+cycname+'_'+datetime.datetime.strftime(t_vect[tt],format='%Y%m%d_%H%M%S')+'.png')
        plt.clf()
    plt.close(fig)

    filenames = subprocess.check_output('ls '+output_dir_images+'/*.png',shell=True).split('\n')[0:-1]


    img_array = []
    for filename in filenames:
        img = cv2.imread(filename)
        height, width, layers = img.shape
        size = (width,height)
        img_array.append(img)
    out = cv2.VideoWriter(file_output,cv2.VideoWriter_fourcc(*'DIVX'), 15, size)
     
    for i in range(len(img_array)):
        out.write(img_array[i])
    out.release()
    
def comp_wrf_to_bt(file_wrf,file_bt_ibtracs,path_bt_atcf,time_limits,path_save_fig,plot=True):
    
    cycname = file_wrf.split('/')[-3]
    if plot:
        t_vect,lon_vect_p,lat_vect_p,lon_vect_v,lat_vect_v,spd_vect,psfc_vect = cmp_WRF_evolution(file_wrf,time_limits)
    else:
        nc = nc4.Dataset(file_wrf,'r','NETCDF4')
        time = nc.variables['Times'][:]
        nc.close()
        t_vect,lon_vect_p,lat_vect_p,lon_vect_v,lat_vect_v,spd_vect,psfc_vect = cmp_WRF_evolution(file_wrf,[datetime.datetime.strptime(''.join(time[0]),'%Y-%m-%d_%H:%M:%S')])
    
    nc = nc4.Dataset(file_bt_ibtracs,'r','NETCDF4')
    names = np.array([''.join(line[line.mask==False].data) for line in nc.variables['name'][:]])
    iso_time = nc.variables['iso_time'][:].data
    years = np.array([int(np.array([''.join(iso_time[iii][0])])[0][0:4]) for iii in range(0,len(iso_time))])
    #years = nc.variables['season'][:].data
    IDs = np.array([''.join(line[0][line[0].mask==False].data) for line in nc.variables['usa_atcf_id'][:]])
    IDs = np.array(['b'+ID.lower() for ID in IDs])
    
    if cycname[0]=='b':
        i_cyc = np.where(cycname==IDs)[0]
    else:
        i_cyc = np.where((cycname==names) & (t_vect[0].year==years))[0]
    if (len(i_cyc)==0) & (t_vect[0].month==12):
        i_cyc = np.where((cycname==names) & (t_vect[0].year+1==years))[0]
    if len(i_cyc)==0:
        i_cyc = np.where([cycname in ii for ii in names] & (t_vect[0].year==years))[0]
    
    basin,bt_infos = extract_infos_bt(cycname,t_vect[0],file_bt_ibtracs,nc,i_cyc,path_bt_atcf,type_bt='ibtracs')
    
    t_bt = bt_infos['TIME_VECT']
    spd_vect = np.interp([(ii-t_bt[0]).total_seconds() for ii in t_bt],[(ii-t_bt[0]).total_seconds() for ii in t_vect],spd_vect)
    lon_vect = np.interp([(ii-t_bt[0]).total_seconds() for ii in t_bt],[(ii-t_bt[0]).total_seconds() for ii in t_vect],lon_vect_p)
    lat_vect = np.interp([(ii-t_bt[0]).total_seconds() for ii in t_bt],[(ii-t_bt[0]).total_seconds() for ii in t_vect],lat_vect_p)
    t_vect_interp = np.array([t_vect[np.abs(t_vect-ii).argmin()] for ii in t_bt])
    
    cat = cat_saff_simp(np.max(bt_infos['INTENS_VECT']))

    if plot:
        fig,ax = plt.subplots(figsize=(12,4))
        plt.axis('off')
        gs = mpl.gridspec.GridSpec(nrows=2, ncols=6)
        ax1 = fig.add_subplot(gs[0:2,0:4])
        map = def_map(lon_vect,lat_vect,2,2)
        def_map_objects(map,5,5)
        xx_wrf,yy_wrf = map(lon_vect,lat_vect)
        xx_bt,yy_bt = map(bt_infos['XEYE_VECT'],bt_infos['YEYE_VECT'])
        track = plot_track(xx_wrf,yy_wrf,spd_vect,map,kwargs_for_plot={'label':'WRF','color':'red'})
        plot_track(xx_bt,yy_bt,bt_infos['INTENS_VECT'],map,kwargs_for_plot={'label':'best-track','color':'green'})
        for i in range(0,len(spd_vect)):
            map.plot([xx_wrf[i],xx_bt[i]],[yy_wrf[i],yy_bt[i]],'-',c='gray',lw=1)
        cmap_trck(ax1,track[0])
        ax1.legend()
        ax2 = fig.add_subplot(gs[0:1,4:6])
        ax2.plot(t_vect_interp,spd_vect,'-o',color='red',ms=2,label='WRF')
        ax2.plot(t_bt,bt_infos['INTENS_VECT'],'-o',color='green',ms=2,label='Best-track')
        ax2.set_ylabel('$V_{MAX} (m.s^{-1})$')
        plt.setp(ax2.get_xticklabels(), rotation=30, ha="right",
                 rotation_mode="anchor")
        ax2.legend()
        ax3 = fig.add_subplot(gs[1:2,4:6])
        ax3.plot(t_vect_interp,cmp_trspd(lon_vect,lat_vect,t_vect_interp),'-o',color='red',label='WRF',ms=2)
        ax3.plot(t_bt,cmp_trspd(bt_infos['XEYE_VECT'],bt_infos['YEYE_VECT'],\
                 t_bt),'-o',color='green',label='Best-track',ms=2)
        ax3.set_ylabel('$V_{T} (m.s^{-1})$')
        plt.setp(ax3.get_xticklabels(), rotation=30, ha="right",
                 rotation_mode="anchor")
        ax3.legend()
        plt.suptitle(cycname+' ('+basin+') , '+t_vect[0].strftime('%d/%m/%y'),fontsize=20)
        plt.tight_layout()
        plt.savefig(path_save_fig+cycname+'_comp_best_track.png',dpi=200)
        plt.close(fig)

    return basin,cat
    
    
    
    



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
    ssts = []
    i_nears = []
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
        ssts.append(sst)
        i_nears.append(np.where(haversine(lons,lats,lon_eye,lat_eye) <= radius))
    ssts_i_near = [ssts[i][i_nears[i]] for i in range(0,len(files))]
    mean_SST = np.ma.mean(ssts_i_near)-273.15
    return mean_SST
    
