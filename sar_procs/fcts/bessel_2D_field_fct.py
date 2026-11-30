# -*- coding: utf-8 -*-
"""
Created on Tue Feb 28 11:28:17 2023

@author: leo.vinour
"""
import numpy as np
import shapely.geometry as shp
import scipy as scp
from scipy.spatial import ConvexHull
import scipy.interpolate as interp

def comp_dist_pnt_border(lon,lat,windspd,lon_0,lat_0):
    hull = ConvexHull(np.transpose([lon[windspd.mask==False].ravel(),lat[windspd.mask==False].ravel()]))
    poly = shp.Polygon(hull.points[hull.vertices])
#    dist_eye_vertices = []
#    for ii in range(0,len(poly.exterior.xy[0])-1):
#        dist_eye_vertices.append(dist_pnt_line(lon_0,lat_0,(poly.exterior.xy[0][ii],poly.exterior.xy[1][ii]),(poly.exterior.xy[0][ii+1],poly.exterior.xy[1][ii+1])))
#    dist_pnt_border = np.min(dist_eye_vertices)
    return poly.exterior.distance(shp.Point((lon_0,lat_0)))

def interp_nan(sig,**kwargs):
    method = kwargs.get('method','linear')
    if isinstance(sig,np.ma.MaskedArray):
        sig_nomask = sig.data
        if len(np.where(sig.mask==True)[0])>0:
            sig_nomask[sig.mask==True] = np.nan
        sig = sig_nomask
    inds_nan = np.arange(0,len(sig))
    sig_int = interp.griddata(inds_nan[~np.isnan(sig)],sig[~np.isnan(sig)],inds_nan,method)
    sig = interp.griddata(inds_nan[~np.isnan(sig_int)],sig_int[~np.isnan(sig_int)],inds_nan,'nearest')
    return sig

nb_comps_rq = 181 # number of required components (181=all)
azim = np.arange(0,361) # azimuth vector from polar grid
radius = np.arange(0,500) # radius vector from polar grid
lon_pol,lat_pol,windspd_pol,lon_eye,lat_eye = [],[],[],[],[],[]
# compute distance between center and image border and remove all points which distance from center is larger (processed field has to be a complete circle)

dist_eye_border = comp_dist_pnt_border(lon_pol,lat_pol,windspd_pol,lon_eye,lat_eye)
len_add_dim = len(np.where(radius>=dist_eye_border)[0])
windspd_pol = windspd_pol[radius<dist_eye_border]
lon_pol = lon_pol[radius<dist_eye_border]
lat_pol = lat_pol[radius<dist_eye_border]
radius = radius[radius<dist_eye_border]

windspd_pol_cmpnts = []
for r in range(0,len(radius)):
    windspd_r = windspd_pol[r].data
    windspd_r[windspd_pol[r].mask==True]=np.nan
    
    # interpolate NaN values to get a full circle
    
    windspd_r = interp_nan(windspd_r)
    windspd_r_flt = windspd_r

    # compute freqs and FFT components from the azimuthal distribution at radius r
    
    freq = scp.fftpack.fftfreq(windspd_r_flt.size, d=(azim[1]-azim[0])/len(azim))
    ii = freq >= 0
    freq = freq[ii]
    fft = np.fft.fft(windspd_r_flt)
    windspd_r_components = np.array([fft[j]*np.exp(2*np.pi*1j*j*np.arange(len(fft))/len(windspd_r_flt))/len(windspd_r_flt) for j in range(0,len(fft))])
    windspd_pol_cmpnts.append(windspd_r_components.transpose())

# get decomposed wind field : ncomponents x rsize x thetasize
windspd_pol_cmpnts = np.transpose(np.array(windspd_pol_cmpnts),(2,0,1))