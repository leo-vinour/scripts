#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Tue Jul  7 11:25:59 2020

@author: lvinour
"""
import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
import numpy as np
import netCDF4 as nc4
import shapely.geometry as shp
import scipy.interpolate as interp
import os
from polylabel import polylabel
import cv2
import datetime
from scipy.interpolate import interpn

from fcts_sig_proc import tonan_outliers,mask_outliers,sliding_outlier_detection,haversine,maquantile,\
get_avg_azim_wind,smth_sig_expvar_pct,gradient_xlen,sig_proc,rmv_npts
from fcts_image_proc import rmv_outside_field,extract_wind_contour,interp_field_list
from fcts_file_proc import generate_output_file_netcdf


def open_WRF_file(ncfile,date=[],addvars = [],get_uv = False):

    """ open WRF file and extract 2D variables """
    """ ncfile : path to netCDF WRF output file """
    """ date : either date of desired output (in datetime.datetime format), or integer index of desired output, or [] (default) = all outputs"""
    """ addvars = optional set of additional variables : VORTICITY, DIVERGENCE, or PRECIP_SURF (surface precipitation) can be computed"""
    """ get_uv = option for adding U10 and V10 to the outputs in addition to U and U_dir """
    
    nc = nc4.Dataset(ncfile,'r')
    t_vect = np.array([datetime.datetime.strptime(''.join(ii.astype('U16')),'%Y-%m-%d_%H:%M:%S') for ii in nc.variables['Times'][:]])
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
            if addvar=='PRECIP_SURF':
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
    
    dict_out = {'Times':t_vect, 'LON':lon,'LAT':lat,'U':U,'U_dir':U_dir,'PSFC':psfc}
    
    if addvars != []:
        for vv in range(0,len(addvars)):
            dict_out[addvars[vv]]=vars_added[vv]
    if get_uv:
        dict_out['u']=U10
        dict_out['v']=V10
    return dict_out

def open_WRF_file_3D(ncfile,ncfile_p,k,var_names,inds_xy=[],alt=10.,interp_vertical=False):
    
    i_date = k
    
    nc = nc4.Dataset(ncfile_p,'r')
    lon = nc.variables['XLONG'][i_date].squeeze()
    lat = nc.variables['XLAT'][i_date].squeeze()
    PH = nc.variables['PH'][i_date].squeeze()
    PHB = nc.variables['PHB'][i_date].squeeze()
    g=9.81
    Z = (PH+PHB)/g
    
    x=lon.mean(axis=0)
    y=lat.mean(axis=1)
    z=Z.mean(axis=1).mean(axis=1)
    
    Zm,Xm,Ym = np.meshgrid([alt],x,y)
    
    
    nc = nc4.Dataset(ncfile,'r')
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
            lon = lon[inds_xy[0],inds_xy[1]]
            lat = lat[inds_xy[0],inds_xy[1]]
        if interp_vertical:
            var_i = interpn((z[np.where(z<=alt)[0][-1]:np.where(z>alt)[0][0]+1],y,x),var[np.where(z<=alt)[0][-1]:np.where(z>alt)[0][0]+1],(Zm,Ym,Xm)).squeeze().transpose()
            var = np.ma.array(var_i,mask=var[0].mask)
        vars_list.append(var)
    nc.close()
    
    return lon,lat,vars_list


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

def mask_outlier_points(lon,lat,windspd,variables,outpath,safe,redo=0):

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
            window_nocenter.mask[1,1]=True
            if ((window.tolist() != 0) & (np.ma.mean(window.mask)<1.)):
                diffs[i,j]=np.ma.abs(center-np.ma.mean(window_nocenter))
        
        # mask outliers of the distribution of differences, with a large threshold value of 50 for Median Absolute Deviation #
        
        diffs_msk = mask_outliers(diffs,m=50)
        wspdcop.mask = diffs_msk.mask
        
        # compute median values by column, and then filter columns based on the value of line-wise difference #
        
        mean_col = np.ma.mean(wspdcop,axis=0)
        median_col = np.ma.median(wspdcop,axis=0)
        columns_out_mean_median = tonan_outliers(np.diff(median_col+mean_col),m=10)
        
        msk_test_2 = wspdcop.mask.copy()*0
        msk_test_2[:,np.where(np.isnan(columns_out_mean_median))] = True
        wspdcop.mask[:,np.where(np.isnan(columns_out_mean_median))] = True
        vars_out = [wspdcop]
        for var in variables:
            varcop = var.copy()
            varcop.mask = wspdcop.mask
            vars_out.append(varcop)
        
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
        
    return lon_eye_lwnd_new,lat_eye_lwnd_new,i_lwind_new,j_lwind_new,n_iter,lons_eye,lats_eye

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
    var_pol_msk = interp.griddata((xx.ravel(),yy.ravel()),var.mask.ravel(),(x_pol,y_pol),method)
    var_pol = np.ma.array(var_pol,mask = var_pol_msk)
    var_pol = rmv_outside_field(xx,yy,x_pol,y_pol,[var_pol])[0]
    var_pol.mask[np.isnan(var_pol)]=True
    return x_pol,y_pol,var_pol

def dist_deg(lon1,lat1,lon2,lat2):

    if len(np.shape(lon1)) == 0:
        lon1 = [lon1]
        lat1 = [lat1]
        dist = [np.sqrt((lon1[i]-lon2)**2+(lat1[i]-lat2)**2) for i in range(0,len(lon1))][0]
    else:
        dist = [np.sqrt((lon1[i]-lon2)**2+(lat1[i]-lat2)**2) for i in range(0,len(lon1))]

    return dist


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

    return lon_pol,lat_pol,vars_pol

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

def cmp_WRF_evolution(ncfile,date=[]):
    nc = nc4.Dataset(ncfile,'r')
    t_vect = np.array([datetime.datetime.strptime(''.join(ii.astype('U16')),'%Y-%m-%d_%H:%M:%S') for ii in nc.variables['Times'][:]])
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

def dist_deg(lon1,lat1,lon2,lat2):

    if len(np.shape(lon1)) == 0:
        lon1 = [lon1]
        lat1 = [lat1]
        dist = [np.sqrt((lon1[i]-lon2)**2+(lat1[i]-lat2)**2) for i in range(0,len(lon1))][0]
    else:
        dist = [np.sqrt((lon1[i]-lon2)**2+(lat1[i]-lat2)**2) for i in range(0,len(lon1))]

    return dist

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

        if not os.path.isdir(outpath+'data/'+safe):
            os.system('mkdir -p '+outpath+'data/'+safe)
        flout = open(outpath+'data/'+safe+'/lon_lat_eye_'+safe+'.txt','w')
        flout.write(str(lon_eye)+', '+str(lat_eye)+', '+str(error_flag))
        flout.close()

    else:
        flin = open(outpath+'data/'+safe+'/lon_lat_eye_'+safe+'.txt','r')
        lines = flin.readlines()
        lon_eye = float(lines[0].split(', ')[0])
        lat_eye = float(lines[0].split(', ')[1])
        error_flag = lines[0].split(', ')[2]
    return lon_eye,lat_eye,error_flag

def shape_eye(r_vect,theta_vect,windspd_pol):

    """ Compute the eye shape given the polar-projected wind field (windspd_pol) and the radius (r_vect) and 
    azimuth (theta_vect) vectors. Two different methods are available :
        method=1 : custom method based on the definition of several wind contours and selection among these contours based on their variance and number of points
        method=2 : method with a wind contour computed from the pdf of wind values around the eye. From Zheng et al. 2017 (https://link.springer.com/chapter/10.1007/978-981-10-2893-9_9)"""
    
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
    [0:np.array(inds_maxgrd)[0]],0.1),1.5*np.mean(contour_values),10)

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
        arg_std = np.where(np.argsort(stds)==i)[0][0]
        arg_std_grad = np.where(np.argsort(stds_grad)==i)[0][0]
        rks[i] = 2*(len(wind_values_contours)-i)+0.5*arg_std+0.5*arg_std_grad
    
    # the final contour is the one with the best rank, taken from the signal being more than 70% complete (50% if none is found)
    for frac in [0.99,0.7,0.5]:
        if len(np.where(np.array(nb_pnts)>frac)[0])>7:
            list_rads_shp_frac = np.ma.array(list_rads_shp)[np.array(nb_pnts)>frac]
            #stds_frac = np.array(stds)[np.array(nb_pnts)>frac]
            rads_shp = list_rads_shp_frac[np.max(np.where(rks[np.array(nb_pnts)>frac]==rks[np.array(nb_pnts)>frac].min())[0])]
            break

    return rads_shp

def center_eye(lon,lat,lon_eye,lat_eye,windspd,outpath,safe,land='default',redo=0,plot=True):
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
            windspd_pol_msk = interp.griddata((lon.ravel(),lat.ravel()),windspd_flt.mask.ravel(),(lon_pol,lat_pol),'nearest')
            windspd_pol = np.ma.array(windspd_pol,mask=windspd_pol_msk)
            # mask points outside the SAR field from the polar grid #
            
            [windspd_pol] = rmv_outside_field(lon,lat,lon_pol,lat_pol,[windspd_pol])
            windspd_pol.mask[np.isnan(windspd_pol)]=True
            
            # compute the eye shape azimuthal distribution #
            
            rads_shp = shape_eye(r_vect,theta_vect,windspd_pol)
            rads_shp[rads_shp.mask==True]=np.nan
            
            # smooth the eye shape with a Butterworth filter
            rads_shp_flt = smth_sig_expvar_pct(rads_shp,expvar_frac=0.9,per_bool=True)
            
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
            
            if windspd_flt.mask[np.where(haversine(lon,lat,lon_eye_new,lat_eye_new)==\
                                         np.min(haversine(lon,lat,lon_eye_new,lat_eye_new)))][0]:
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

def get_dirs_from_wns(img,LON,LAT,RAD,AZ,windspd_pol,windspd_pol_cmpnts,rads_shp,uu,vv,path_store_output_files,WN_a=5,WN_b=20,frac_smth=0.5):

    wns = np.arange(WN_a,WN_b)
    RAD_SHP = RAD-rads_shp    
    var_plt = np.ma.mean(windspd_pol_cmpnts[wns],axis=0)
    
    var_binary = var_plt.copy()
    var_binary[var_binary>0] = 1
    var_binary[var_binary<=0] = 0
    
    var_binary[RAD<=rads_shp] = 1
    var_binary[RAD<rads_shp-1] = 0
    img_binary = np.array([var_binary,var_binary,var_binary])*255
    img_binary = np.transpose(img_binary,(1,2,0))
    
    img_binary = cv2.cvtColor(img_binary.astype(np.uint8),cv2.COLOR_BGR2GRAY)
    
    th,im_gray = cv2.threshold(img_binary,100,256,cv2.THRESH_OTSU)
    
    cnts,hierarchy = cv2.findContours(im_gray,mode=cv2.RETR_LIST,method=cv2.CHAIN_APPROX_NONE)
    
    cnts = [cnt.squeeze() for cnt in cnts]
    
    cnts = [cnt for cnt in cnts if len(cnt)>30]
    
    polygons = map(shp.Polygon, cnts)  # converting to Polygons
    multipolygon = shp.MultiPolygon(polygons)
    
    rs_clmp,azs_clmp = [],[]
    len_cnt_min = 10
    for popol in multipolygon:
        [az_pol,r_pol] = np.array(popol.exterior.xy)
        r_pol_var = np.gradient(r_pol)
        r_pol_pos = np.copy(r_pol)
        az_pol_pos = np.copy(az_pol)
        r_pol_neg = np.copy(r_pol)
        az_pol_neg = np.copy(az_pol)
        dist_rshp = np.array([np.nanmin((np.abs(r_pol_pos[k]-rads_shp)+np.abs(az_pol_pos[k]-np.indices(rads_shp.shape)))) for k in range(0,len(r_pol_pos))])
        r_pol_pos[(r_pol_var<0)|(dist_rshp==0.)] = np.nan
        az_pol_pos[(r_pol_var<0)|(dist_rshp==0.)] = np.nan
        r_pol_neg[(r_pol_var>0)|(dist_rshp==0.)] = np.nan
        az_pol_neg[(r_pol_var>0)|(dist_rshp==0.)] = np.nan
        clmps_pos = np.ma.clump_unmasked(np.ma.masked_invalid(r_pol_pos))
        clmps_neg = np.ma.clump_unmasked(np.ma.masked_invalid(r_pol_neg))
        rs_clmp.extend([r_pol[clmp] for clmp in clmps_pos if len(r_pol[clmp])>len_cnt_min])
        azs_clmp.extend([az_pol[clmp] for clmp in clmps_pos if len(r_pol[clmp])>len_cnt_min])
        rs_clmp.extend([r_pol[clmp] for clmp in clmps_neg if len(r_pol[clmp])>len_cnt_min])
        azs_clmp.extend([az_pol[clmp] for clmp in clmps_neg if len(r_pol[clmp])>len_cnt_min]) 
    dirs_sparse = np.empty(np.shape(windspd_pol))*np.nan
    dirs_theta_sign = np.empty(np.shape(windspd_pol))*np.nan
    clmps_sparse = np.empty(np.shape(windspd_pol))*np.nan
    rs_clmp_flt,azs_clmp_flt = [],[]
    for cl in range(0,len(rs_clmp)):
        rs,azs = rs_clmp[cl].astype(np.int),azs_clmp[cl].astype(np.int)
        dist_rshp = np.array([np.nanmin((np.abs(rs[k]-rads_shp)+np.abs(azs[k]-np.indices(rads_shp.shape)))) for k in range(0,len(rs))])
        rs_d,azs_d = rs[(dist_rshp==1)|(np.gradient(rs)!=0)],azs[(dist_rshp==1)|(np.gradient(rs)!=0)]
        if len(rs_d)>10:
            dirs = np.arctan
            dirs = np.arctan(np.gradient(smth_sig_expvar_pct(rs_d,per_bool=False,expvar_frac=frac_smth))\
            /np.gradient(smth_sig_expvar_pct(azs_d,per_bool=False,expvar_frac=frac_smth)))
            signs = -np.sign(np.gradient(smth_sig_expvar_pct(azs_d,per_bool=False,expvar_frac=frac_smth)))\
            *np.sign(np.gradient(smth_sig_expvar_pct(rs_d,per_bool=False,expvar_frac=frac_smth)))
            rs_clmp_flt.append(rs_d)
            azs_clmp_flt.append(azs_d)
            for k in range(0,len(rs_d)):
                dirs_sparse[rs_d[k],azs_d[k]] = dirs[k]
                dirs_theta_sign[rs_d[k],azs_d[k]] = signs[k]
                clmps_sparse[rs_d[k],azs_d[k]] = cl
    
    R1 = np.abs(haversine(LON,LAT,np.roll(LON,1,axis=1),np.roll(LAT,1,axis=1))[:,0]-1.).argmin()
    dirs_corr_sp = np.arctan(float(R1)/RAD*np.tan(dirs_sparse))
    
    clmps_sparse[((np.abs(dirs_corr_sp)*180./np.pi>50.)|(-np.sign(np.mean(LAT))*dirs_corr_sp<0.))&(RAD_SHP!=0)] = np.nan
    dirs_corr_sp[((np.abs(dirs_corr_sp)*180./np.pi>50.)|(-np.sign(np.mean(LAT))*dirs_corr_sp<0.))&(RAD_SHP!=0)] = np.nan
    dirs_sparse = np.abs(dirs_corr_sp)
    u_theta_sp,u_r_sp = dirs_theta_sign*np.cos(np.abs(dirs_sparse)),-np.sin(np.abs(dirs_sparse))
    
    dirs = interp.griddata((AZ[~np.isnan(dirs_sparse)],RAD[~np.isnan(dirs_sparse)]),dirs_sparse[~np.isnan(dirs_sparse)],(AZ,RAD),method='linear')
    signs = dirs*0+np.sign(LAT.mean())
    u_theta = interp.griddata((AZ[~np.isnan(u_theta_sp)],RAD[~np.isnan(u_theta_sp)]),u_theta_sp[~np.isnan(u_theta_sp)],(AZ,RAD),method='linear')
    u_r = interp.griddata((AZ[~np.isnan(u_r_sp)],RAD[~np.isnan(u_r_sp)]),u_r_sp[~np.isnan(u_r_sp)],(AZ,RAD),method='linear')
    alpha = 360.-LON.argmax(axis=1).max()
    U,V = -signs*np.sin((AZ+alpha)*np.pi/180.+signs*dirs),signs*np.cos((AZ+alpha)*np.pi/180.+signs*dirs)
    
    x = np.linspace(LON.min(),LON.max(),int(haversine(LON.min(),LAT.ravel()[LON.argmin()],LON.max(),LAT.ravel()[LON.argmax()])))
    y = np.linspace(LAT.min(),LAT.max(),int(haversine(LON.ravel()[LAT.argmin()],LAT.min(),LON.ravel()[LAT.argmax()],LAT.max())))
    X,Y = np.meshgrid(x,y)
    [windspd_crt,var_plt_crt,U_crt,V_crt,U_str_crt,V_str_crt,dirs_crt] = interp_field_list(LON,LAT,[windspd_pol,var_plt,U,V,uu,vv,dirs],X,Y)
    [U_int,V_int] = interp_field_list(X[U_crt.mask==False],Y[U_crt.mask==False],[U_crt[U_crt.mask==False],V_crt[U_crt.mask==False]],X,Y)
    U_int = np.ma.array(U_int,mask=windspd_crt.mask)
    V_int = np.ma.array(V_int,mask=windspd_crt.mask)
    
    dict_data = {'LON_CRT':X,'LAT_CRT':Y,'U_CRT':U_int,'V_CRT':V_int,'WINDSPD_CRT':windspd_crt,'WNS_CRT':var_plt_crt,\
                 'U_CRT_from_streaks':U_str_crt,'V_CRT_from_streaks':V_str_crt,\
                 'INFLOW_ANGLE_CRT':dirs_crt*180./np.pi,\
                 'RADIUS':RAD,'AZIMUTH':AZ,\
                 'U_RADIAL':u_r,'U_TANGENTIAL':u_theta,
                 'LON_POL':LON,'LAT_POL':LAT,'U_POL':U,'V_POL':V,\
                 'U_POL_from_streaks':uu,'V_POL_from_streaks':vv,\
                 'INFLOW_ANGLE_POL':dirs*180./np.pi,\
                 'WNS_EDGES':clmps_sparse}
    
    #dict_data = pd.DataFrame(data=[dict_data])
    
    generate_output_file_netcdf(dict_data,path_store_output_files,img.split('/')[-1].split('.nc')[0],'directions_from_wns')
    
    return dict_data