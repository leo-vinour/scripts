#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Wed Aug  5 16:25:11 2020

@author: lvinour
"""

import numpy as np
import netCDF4 as nc4
import scipy as scp
import scipy.interpolate as interp
import shapely.geometry as shp
from polylabel import polylabel
import scipy.signal as signal
from scipy.spatial import ConvexHull
from scipy.stats import norm
import matplotlib as mpl
import colormap

def open_SAR_image(slice_SAR, extra_vars = []):
    """ Open a SAR netCDF file and extract 2D fields for level-2 image processing
    Input : slice_SAR = string of NetCDF file path, extra_vars (opt) = string of additional variable to extract (ex : 'nrcs_cross')
    Outputs : 2D masked arrays. lon=Longitude in degrees, lat=Latitude in degrees, windspd=Wind Speed (m/s),\
    winddir=wind streaks directions (degrees from north), nrcs=Normalized Radar Corss Section, nd=Nice Display, filt=Homogeneity filter (i.e. mask for rain signatures)"""
    
    print 'extracting SAR image info for file '+slice_SAR.split('/')[-2]+'...'
    # open file  and extract variables #
    nc = nc4.Dataset(slice_SAR,'r')
    lon = nc.variables['lon'][0]
    lat = nc.variables['lat'][0]
    nrcs = nc.variables['nrcs_co'][0]
    FB = nc.variables['mask_flag'][0]
    nd = nc.variables['nrcs_detrend_co'][0]
    winddir = nc.variables['wind_streaks_orientation'][0]
    # standardize directions between 0 and 360 degrees #
    winddir[winddir<0] = winddir[winddir<0]+360   
    windspd = nc.variables['wind_speed'][0]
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

def mask_outliers(data,**kwargs):
    """ This function masks the outliers of an array or vector, using the Median of Absolute Deviations \
    (MAD: https://www.influxdata.com/blog/anomaly-detection-with-median-absolute-deviation/). 
    Inputs : data=2D input array. kwargs : m=threshold for outlier detection, sliding_bool=boolean, True if outlier detection should be done on a sliding window. If True, \
    optionally add "window_size" to kwargs to set the sliding window size (default value is 10).
    Output : data = the masked 2D or 1D array """
    
    m = kwargs.get('m',2)
    
    data = data.copy()
    if not isinstance(data,np.ma.MaskedArray):
        data = np.ma.array(data)
        data.mask = data*0
    sliding = kwargs.get('sliding_bool',False)
    if sliding==False:
        data.mask[np.isnan(data)]=1
        difference = np.abs(data - np.ma.median(data))
        median_difference = np.ma.median(difference)
        if median_difference == 0:
            s = 0
        else:
            s = difference / float(median_difference)
        mask = s > m
        data.mask[mask] = 1
    else:
        data.mask[np.isnan(data)]=1
        for inds in sliding_window(data,**kwargs):
            
            data_inds = data[inds]
            difference = np.abs(data_inds - np.ma.median(data_inds))
            median_difference = np.ma.median(difference)
            if median_difference == 0:
                s = 0
            else:
                s = difference / float(median_difference)
            mask = s > m
            data.mask[inds[mask]] = 1

    return data

def tonan_outliers(data,**kwargs):
    m = kwargs.get('m',2)
    sliding = kwargs.get('sliding_bool',False)
    if not isinstance(data,np.ma.MaskedArray) :
        data = np.ma.array(data,mask=data*0)
        data.mask = data*0
    if (data.mask.dtype==np.bool):
        data = np.ma.array(data,mask=data*0)
        data.mask = data*0        
    data.mask[np.isnan(data)] = True
    if sliding==False:
        data = data.copy()
        difference = np.abs(data - np.ma.median(data))
        median_difference = np.ma.median(difference)
        if median_difference == 0:
            s = difference / float(np.ma.mean(difference))
            mask = s > 1
        else:
            median_difference = np.ma.median(difference)
            s = difference / float(median_difference)
            mask = s > m
        data[mask] = np.nan
    else:
        data = data.copy()
        for inds in sliding_window(data,**kwargs):
            data_inds = data[inds].copy()
            difference = np.abs(data_inds - np.ma.median(data_inds))
            median_difference = np.ma.median(difference)
            if median_difference == 0:
                s = 0
            else:
                s = difference / float(median_difference)
            mask = s > m
            data[inds[mask]] = np.nan
    return data

def sliding_window(x,**kwargs):
    window_size = kwargs.get('window_size',10)
    inds = []
    for i in range(0,len(x)):
        inds.append((np.arange(max(0,i-np.floor(window_size/2)),min(len(x),i+np.floor(window_size/2)))).astype(int))
    return inds

def sliding_outlier_detection(data, stepSize, ni=1, nj=1):
	# slide a window across the image
    data_window = 0.0
    for i in range(ni, data.shape[0]-ni, stepSize):
        for j in range(nj, data.shape[1]-nj, stepSize):
            data_window = data[i-ni:i+ni+1, j-nj:j+nj+1]
			# yield the current window
            yield(i, j, data_window)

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
    
    lon_eye_lwnd_new = [] #lon[i_eye_l,j_eye_l]
    lat_eye_lwnd_new = [] #lat[i_eye_l,j_eye_l]
    n_iter = 0
    lons_eye = []
    lats_eye = []
    while (not [lon_eye_lwnd_new,lat_eye_lwnd_new] in np.column_stack((lons_eye,lats_eye))):
        lons_eye.append(lon_eye_lwnd)
        lats_eye.append(lat_eye_lwnd)
        n_iter += 1
        if n_iter > 10:
            break
        if n_iter >= 2:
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
        #print n_iter,lon_eye_lwnd,lat_eye_lwnd_new,lon_eye_lwnd_new,lat_eye_lwnd_new
        
    return lon_eye_lwnd_new,lat_eye_lwnd_new,i_lwind_new,j_lwind_new,n_iter,lons_eye,lats_eye

def mask2nan(A):
    B = np.ma.copy(A)
    B = B.data.astype(float)
    B[A.mask]=np.nan
    return B

def interp_nan(sig,**kwargs):
    method = kwargs.get('method','linear')
    if isinstance(sig,np.ma.MaskedArray):
        sig_nomask = sig.data
        sig_nomask[sig.mask==True] = np.nan
        sig = sig_nomask
    inds_nan = np.arange(0,len(sig))
    sig_int = interp.griddata(inds_nan[~np.isnan(sig)],sig[~np.isnan(sig)],inds_nan,method)
    sig = interp.griddata(inds_nan[~np.isnan(sig_int)],sig_int[~np.isnan(sig_int)],inds_nan,'nearest')
    return sig

def smth_butter(sig,N,Wn,**kwargs):
    
    """ Apply a Butterworth filter to a signal (sig), given its order N and cutoff frequency Wn with options depending on signal type :
        set per_bool to True if the signal is periodic (i.e. azimuthal distribution for instance).
        set rm_outl_bool to True if an additional removal of outliers is required previous to smoothing 
        (often necessary to impede smoothing artifacts)"""
    
    if isinstance(sig,np.ma.MaskedArray):
        sig = mask2nan(sig)
    per = kwargs.get('per_bool',True)
    rm_outl = kwargs.get('rm_outl_bool',False)
    if rm_outl==True:
        sig = tonan_outliers(sig,**kwargs)
    if per==True:
        #make periodic signal
        sig_per = np.hstack((sig,sig,sig))
        #if nan in array, cubic interpolation
        if len(np.where(np.isnan(sig)==True))>0:
            sig_per = interp_nan(sig_per)
        #Apply Butterworth filter
        bflt,aflt = signal.butter(N,Wn)
        sig_flt = signal.filtfilt(bflt,aflt,sig_per)
        #Extract 1 period to get back the original shape
        sig_flt = sig_flt[len(sig):2*len(sig)]
    else:
        if len(np.where(np.isnan(sig)==True))>0:
            sig = interp_nan(sig)

    #Apply Butterworth filter
        bflt,aflt = signal.butter(N,Wn)
        sig_flt = signal.filtfilt(bflt,aflt,sig)
    return sig_flt

def butter_lowpass_filter(data, cutoff, fs, **kwargs):
    
    """ Apply a Butterworth low-pass filter to a signal (data), given the cutoff frequency (cutoff) and the sampling frequency (fs) """
    
    order = kwargs.get('order',2)
    #print("Cutoff freq " + str(cutoff))
    nyq = 0.5 * fs # Nyquist Frequency
    normal_cutoff = cutoff / nyq
    if normal_cutoff>=1:
        normal_cutoff = 0.99
    # Get the filter coefficients
    y = smth_butter(data,order,normal_cutoff,**kwargs)
    
    return y

def smth_sig_expvar_pct(sig,**kwargs):
    
    """Advanced smoothing function to smooth a signal (sig) with empirical parameters.
    Smoothing can be based on a percentage of explained variance (argument expvar_pct=0.4 by default) : the smoothing will have 
    a cutoff frequency equal to the spectral frequency above which the cumulated explained variance exceeds the threshold value 
    expvar_pct
    Smoothing can also be applied to temporal signals, provided a time vector t_vect in seconds. In this case, the cutoff 
    frequency in hours can be prescribed by cutoff_period : the curoff frequency is then 1/cutoff_period"""

    t_vect = kwargs.get('t_vect',np.arange(0,len(sig)))
    expvar_pct = kwargs.get('expvar_frac',0.4)
    cutoff_period = kwargs.get('cutoff_period',0.0)
    if len(np.where(np.isnan(np.array(sig)))[0])<max(5,len(sig)-3):
        
        # Interpolate NaN values linearly and detrend the signal #
        sig_nonan = interp_nan(sig,method='linear')
        sig_n = sig_nonan-np.mean(sig_nonan)
        # compute the fft and the sampling frequency #
        timestep = np.diff(t_vect)[0]
        fft = scp.fftpack.fft(sig_n)
        amp = 2. / t_vect.size * np.abs(fft)
        freq = np.abs(scp.fftpack.fftfreq(t_vect.size, d=timestep))
        amp = amp[0:len(amp)/2]
        freq = freq[0:len(freq)/2]
        fs = 1/np.diff(t_vect)[0]
        if len(np.where(amp>0.)[0])>0:
        
            if cutoff_period==0.:
                # definition of cutoff period of the filter if the signal is not time-dependent #
                freq_co = np.where(np.cumsum(amp)/np.sum(amp)>expvar_pct)[0].min()
                cutoff = freq[max(freq_co,5)]
            else:
                # definition of cutoff period of the filter if the signal is time-dependent #
                cutoff = 1./(3600.*cutoff_period)
            # apply the Butterworth filter #
            sig_flt = butter_lowpass_filter(sig,cutoff,fs,**kwargs)
        else:
            sig_flt = 0,sig
    else:
        sig_flt = 0,sig
    
    return sig_flt

def maquantile(array,k):
    array_no_outl = array.copy()
    array_no_outl[array_no_outl.mask==True] = np.nan
    q=np.nanquantile(array_no_outl,k)
    return q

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

def mask_interp_azim_vect(rad,vect,rad_interp,vect_interp):
    ind_mask = np.where(vect.mask==True)[0]
    vect_interp_out = vect_interp.copy()
    for ii in ind_mask:
        if ii < len(rad)-1:
            vect_interp_out.mask[np.where((rad_interp >= rad[ii-1]) & (rad_interp <= rad[ii+1]))]=True
    return vect_interp_out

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

def shape_eye(r_vect,theta_vect,windspd_pol,method=1):
    
    """ Compute the eye shape given the polar-projected wind field (windspd_pol) and the radius (r_vect) and 
    azimuth (theta_vect) vectors. Two different methods are available :
        method=1 : custom method based on the definition of several wind contours and selection among these contours based on their variance and number of points
        method=2 : method with a wind contour computed from the pdf of wind values around the eye. From Zheng et al. 2017 (https://link.springer.com/chapter/10.1007/978-981-10-2893-9_9)"""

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
            rmax_avg = np.where((np.gradient((smth_butter(np.mean(windspd_pol,axis=1),3,0.05,per_bool=0)))[1::]<0.)&\
                                (np.gradient((smth_butter(np.mean(windspd_pol,axis=1),3,0.05,per_bool=0)))[0:-1]>=0.))[0][0]
        windspd_around_eye = np.ravel(windspd_pol[0:rmax_avg])
        windspd_around_eye = windspd_around_eye[windspd_around_eye.mask==False].data
        windspd_in_eye = np.ravel(windspd_pol[0:max(1,rmax_avg/5)])
        windspd_in_eye = windspd_in_eye[windspd_in_eye.mask==False].data
        windspd_far_eye = np.ravel(windspd_pol[0:3*rmax_avg])
        windspd_far_eye = windspd_far_eye[windspd_far_eye.mask==False].data
        x_d_around_eye = np.linspace(np.min(windspd_around_eye), np.max(windspd_around_eye), 50)
        density_around_eye = sum(norm(xi).pdf(x_d_around_eye) for xi in windspd_around_eye)
        ind_peaks = np.where((np.gradient(density_around_eye)[0:-1]>=0.)&(np.gradient(density_around_eye)[1::]<0.))[0]
        if len(ind_peaks)>=2:
            dtype = [('peak_ind', int), ('value', float)]
            values = zip(ind_peaks,[density_around_eye[ii] for ii in ind_peaks])
            values_peaks = np.array(values,dtype=dtype)
            ind_peaks = np.sort(values_peaks,order='value')['peak_ind'][::-1][0:2]
            windval = x_d_around_eye[ind_peaks.min():ind_peaks.max()][density_around_eye[ind_peaks.min():ind_peaks.max()].argmin()]
            r_vect_refine = np.linspace(0,3,30000)
            rads_shp = extract_wind_contour(windval,windspd_pol,r_vect,theta_vect,r_vect_refine,0)
            nb_pnts = float(len(np.where(rads_shp.mask==False)[0]))/len(rads_shp)
            print windval
        else:
            print('eye shape algo failed')
            windval = np.mean(x_d_around_eye)
            r_vect_refine = np.linspace(0,3,30000)
            rads_shp = extract_wind_contour(windval,windspd_pol,r_vect,theta_vect,r_vect_refine,0)
            nb_pnts = float(len(np.where(rads_shp.mask==False)[0]))/len(rads_shp)

    return rads_shp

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

def mask_outlier_points(lon,lat,windspd,variables):
    """ This function processes the SAR wind field to mask isolated outliers and subswath column signatures. 
    Inputs : lon=longitude (2D MaskedArray),lat=latitude (2D MaskedArray),windspd=Wind Speed (2D MaskedArray),variables=list of additional 2D fields to be processed 
    Outputs : vars_out=list of masked variables,i.e. [windspd+additional variables], wspdcop.mask=computed mask """
    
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

    return vars_out,wspdcop.mask


def mask_hetero(lon,lat,windspd,variables,FB,lon_eye,lat_eye,rad):
    
    """This function  applies a modified heterogeneity mask to the wind field, removing the mask arounf the center raw first guess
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

    return vars_out,wspdcop.mask

def track_eye_sar(lon,lat,lon_eye_fg,lat_eye_fg,spd,rad=300.):
    
    """ This procedure tracks the eye position applying a recursive method based on the research of a stable low wind area \
    close to the maximum wind area on the wind field.
    Inputs : lon=longitude, lat=latitude, lon_eye_fg=first guess of center longitude, lat_eye_fg=f.g. of center latitude, \
    spd=Wind Speed 2D field, rad=distance reference for reserach radii (km), default=300km"""
    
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
        
    flout = open('error_center.txt','w')
    flout.write(str(lon_eye)+', '+str(lat_eye)+', '+str(error_flag))
    flout.close()
    
    msk_hwind = spd*0
    msk_lwind = spd*0
    msk_hwind[np.ma.where(haversine(lon,lat,lon_eye_fg,lat_eye_fg)<=dist_search_1)]=1
    msk_lwind[np.ma.where(haversine(lon,lat,lon_eye_hwnd,lat_eye_hwnd)<=dist_search_2)]=1

    return lon_eye,lat_eye,error_flag

def center_eye(lon,lat,lon_eye,lat_eye,windspd,method_shape_eye=1):
    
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

    # remove the 300 highest values to avoid wrong estimations of eye shape #
    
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
    
    return lon_eye_new,lat_eye_new,r_vect,theta_vect,rads_shp_flt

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
