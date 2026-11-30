#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Thu May  2 10:23:57 2019

@author: lvinour
"""
import numpy as np
import scipy.interpolate as interp
import math
import scipy as scp
import shapely.geometry as shp
import scipy.signal as signal
from scipy.spatial import Delaunay
from sklearn.metrics import mean_squared_error as mse
from shapely.ops import cascaded_union, polygonize
import datetime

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

def mask2nan(A):
    B = np.ma.copy(A)
    B = B.data.astype(float)
    B[A.mask]=np.nan
    return B

def list_of_sigs_2_array(list_of_sigs):
    lens = np.array([len(np.array([k]).flatten()) for k in list_of_sigs])
    for k in range(0,len(lens)):
        list_of_sigs[k] = np.concatenate((list_of_sigs[k],np.zeros(lens.max()-len(list_of_sigs[k]))*np.nan))
    return np.array(list_of_sigs)

def list_of_sigs_2_array_interp(range_list,sig_list):
    
    maxs = np.array([np.nanmax(np.real(np.array([k]).flatten())) for k in range_list if ((len(k)>0)&(len(np.where(k==np.inf)[0])==0))])
    mins = np.array([np.nanmin(np.real(np.array([k]).flatten())) for k in range_list if ((len(k)>0)&(len(np.where(k==np.inf)[0])==0))])
    diffs = np.array([np.nanmean(np.diff(np.array([k]).flatten())) for k in range_list if ((len(k)>0)&(len(np.where(k==np.inf)[0])==0))])
    range_list_new = np.array([np.array([k]).flatten() for k in range_list if ((len(k)>0)&(len(np.where(k==np.inf)[0])==0))])
    sig_list_new = [sig_list[kk] for kk in range(0,len(range_list)) if ((len(range_list[kk])>0)&(len(np.where(range_list[kk]==np.inf)[0])==0))]
    common_range = np.arange(np.nanmin(mins),np.nanmax(maxs),np.nanmedian(diffs))
    #sig_list_new=np.zeros((len(sig_list),len(common_range)))
    for k in range(0,len(maxs)):
        sig_list_new[k] = np.interp(common_range,range_list_new[k],sig_list_new[k])
        sig_list_new[k][common_range>np.nanmax(range_list_new[k])] = np.nan
    return common_range,np.array(sig_list_new)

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

    if len(np.shape(lon1)) == 0:
        lon1 = [lon1]
        lat1 = [lat1]
        dist = [np.sqrt((lon1[i]-lon2)**2+(lat1[i]-lat2)**2) for i in range(0,len(lon1))][0]
    else:
        dist = [np.sqrt((lon1[i]-lon2)**2+(lat1[i]-lat2)**2) for i in range(0,len(lon1))]

    return dist

def dist_km2deg(lon_ref,lat_ref,dkm):

    """
    Approximate conversion km distance to degrees distance by finding the closest point at the same latitude as a reference point with a
    precision of 0.0001 degree
    """
    dist_degs = np.arange(0,float(3*dkm)/100,0.0001)
    dists_degrees = []
    for azim in range(0,361):
        dists_degrees.append(dist_degs[np.abs(dkm-haversine(lon_ref,lat_ref,lon_ref+np.cos(azim)*dist_degs,lat_ref+np.sin(azim)*dist_degs)).argmin()])
    
    dist_degrees = np.array(dists_degrees).mean()
    return dist_degrees

def dist_pnt_line(x0,y0,P1,P2,unit='deg'):

    x1,y1=P1
    x2,y2=P2
    if unit=='km' :
        map = def_map([x0,x1,x2],[y0,y1,y2],1,1)
        xx0,yy0 = map(x0,y0)
        xx1,yy1 = map(x1,y1)
        xx2,yy2 = map(x2,y2)
        dist = np.abs((xx2-xx1)*(yy1-yy0) - (xx1-xx0)*(yy2-yy1)) / np.sqrt(np.square(xx2-xx1) + np.square(yy2-yy1))
    elif unit=='deg':
        dist = np.abs((x2-x1)*(y1-y0) - (x1-x0)*(y2-y1)) / np.sqrt(np.square(x2-x1) + np.square(y2-y1))

    return dist

def sliding_window(x,**kwargs):
    window_size = kwargs.get('window_size',10)
    inds = []
    for i in range(0,len(x)):
        inds.append((np.arange(max(0,i-np.floor(window_size/2)),min(len(x),i+np.floor(window_size/2)))).astype(int))
    return inds

def str_sign(a):
    if a<0 :
        return '-'
    else:
        return '+'

def mask_outliers(data,**kwargs):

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
            
            
            data_inds = data[inds].copy()
            difference = np.abs(data_inds - np.nanmedian(data_inds))
            median_difference = np.nanmedian(difference)
            if median_difference == 0:
                s = 0
            else:
                s = difference / float(median_difference)
            mask = s > m
            data[inds[mask]] = np.nan    

    return data

def scale(X,min_val,max_val):
    X_scl = (X-np.nanmin(X))/(np.nanmax(X)-np.nanmin(X))*(max_val-min_val)+min_val
    return X_scl

def interp_z_to_grid(x,y,z,X,Y,**kwargs):
    return interp.griddata((x,y),z,(X,Y),**kwargs)

def mean_z_to_grid(x,y,z,X,Y):
    Z = X.copy()*np.nan
    for i in range(0,np.shape(X)[0]-1):
        for j in range(0,np.shape(X)[1]-1):
            inds = np.where((x>=X[i,j])&(x<X[i+1,j+1])&(y>=Y[i,j])&(y<Y[i+1,j+1]))[0]
            if len(inds)>0:
                Z[i,j] = np.nanmean(z[inds])
    return Z

def rm_inds_nan_inf(arrays):
    inds_rm = np.ones(len(arrays[0]))
    for arr in arrays:
        rm = np.where((arr==np.nan)|(np.abs(arr)==np.inf))[0]
        inds_rm[rm] = 0
    for k in range(0,len(arrays)):
        arrays[k] = arrays[k][inds_rm==1]
    return arrays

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
        if len(np.where(mask==True)[0])>0:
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
            if len(np.where(mask==True)[0])>0:
                data[inds[mask]] = np.nan
    return data

def rmse_norm(xref,xfit):
    return np.sqrt(mse(xref,xfit))/np.mean(xref)

def rae(xref,xfit):
    return np.sum(np.abs(xfit-xref))/np.sum(np.abs(xref.mean()-xref))

def mape(xref,xfit):
    return 1./len(xref)*np.sum(np.abs((xref-xfit)/xfit))

def vect_norm_diff(xref,xfit):
    return np.abs(xfit-xref)**2/(np.abs(xfit)*np.abs(xref))

def diff_interp(array):
    diff = np.ma.diff(array)
    diff = np.concatenate((diff,np.array([diff[-1]])))
    return diff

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
    
#    b, a = scp.signal.butter(order, normal_cutoff, btype='low', analog=False)
#    w, h = scp.signal.freqs(b, a)
#    fig1,ax1=plt.subplots()
#    ax1.semilogx(w, 20 * np.log10(abs(h)))
#    ax1.set_title('Butterworth filter frequency response (cutoff frequency='+str(cutoff)+')')
#    ax1.set_xlabel('Frequency [radians / second]')
#    ax1.set_ylabel('Amplitude [dB]')
#    ax1.margins(0, 0.1)
#    plt.grid(which='both', axis='both')
#    ax1.axvline(normal_cutoff, color='green') # cutoff frequency
    #y = scp.signal.filtfilt(b, a,data)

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
        amp = amp[0:int(len(amp)/2)]
        freq = freq[0:int(len(freq)/2)]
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
            sig_flt = sig
    else:
        sig_flt = sig
    
    return sig_flt

def cmp_fft(sig):
    sig_per = np.concatenate((sig,sig[::-1]))
    freq = scp.fftpack.fftfreq(sig_per.size,d=1.)
    ii = freq >= 0
    freq = freq[ii]
    fft = scp.fftpack.fft(sig_per)
    fft = np.abs(fft[ii])
    return freq,fft

def smth_mean(sig,window=10):

    if isinstance(sig,np.ma.MaskedArray):
        sig = mask2nan(sig)

    if len(np.where(np.isnan(sig)==True))>0:
        sig = interp_nan(sig)
    
    if window>=2:
        sig_flt = np.array([np.nanmean(sig[max(0,int(ii-window/2)):min(len(sig),int(ii+window/2))]) for ii in range(0,len(sig))])
    else:
        sig_flt = sig

    return sig_flt

def crosscorr(datax, datay, lag=0, wrap=False, inds_subset=[]):

    """ Lag-N cross correlation.
    Shifted data filled with NaNs

    Parameters
    ----------
    lag : int, default 0
    datax, datay : pandas.Series objects of equal length
    Returns
    ----------
    crosscorr : float
    """

    datax = datax.astype(np.float64)
    datay = datay.astype(np.float64)

    data_interp = np.roll(datay,lag)

    if lag>0:
        inds = np.arange(lag,len(datax))
    else:
        inds = np.arange(0,len(datax)-np.abs(lag))
    
    if inds_subset!=[]:
        data_interp_mask = np.copy(data_interp)*0+1
        data_interp_mask[inds_subset]=0
        data_interp = np.ma.array(data_interp,mask=data_interp_mask)
    dx = datax[inds]
    dy = data_interp[inds]
    
    if inds_subset!=[]:
        dx = dx[~dy.mask]
        dy = dy[~dy.mask]


    nan_inds = np.array(list(set((np.concatenate((np.array([np.where(np.isnan(np.array(dx)))[0],\
                                                                np.where(np.isnan(np.array(dy)))[0]])))))))

    if len(nan_inds)>0:
        dx = np.delete(dx,nan_inds)
        dy = np.delete(dy,nan_inds)

    return scp.stats.pearsonr(dx,dy)[0]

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

def convert_str_array_to_num(A):
    if ((type(A[0])!=np.float32) & (type(A[0])!=np.float64)):
        A_num = A.copy()
        for ii in range(0,len(np.unique(A))):
            A_num[A==np.unique(A)[ii]] = ii
        return A_num
    else:
        return A
    
def month_char2int(month_3dg):
    month_3dg=month_3dg.lower()
    months = np.array(['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec'])
    month_int = '%02d' %(np.where(months==month_3dg)[0]+1)
    return month_int
