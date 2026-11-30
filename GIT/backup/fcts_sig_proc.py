#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Tue Jul  7 11:25:59 2020

@author: lvinour
"""
import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
import numpy as np
import scipy.interpolate as interp
import scipy as scp
import scipy.signal as sig
import scipy.fftpack
import metpy.calc as mpcalc
import scipy.optimize as opt
import xarray as xr

def mask2nan(A):
    B = np.ma.copy(A)
    B = B.data.astype(float)
    B[A.mask]=np.nan
    return B

def sliding_window(x,**kwargs):
    window_size = kwargs.get('window_size',10)
    inds = []
    for i in range(0,len(x)):
        inds.append((np.arange(max(0,i-np.floor(window_size/2)),min(len(x),i+np.floor(window_size/2)))).astype(int))
    return inds

def maquantile(array,k,axis=None):
    array_out = array.copy()
    array_out[array_out.mask==True] = np.nan
    q=np.nanquantile(array_out,k)
    return q

def tonan_outliers(data,**kwargs):
    # Filter outliers based on median absolute difference threshold, with a sliding window option #
    # input : data = 1D signal; kwargs : m=threshold (default 2), 
    #sliding_bool = optional sliding window (provide window_size as integer parameter)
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

def smt_gauss(xar_t,dimt="t",fs=10):
    return xr.concat([mpcalc.smooth_gaussian(xar_t.isel({dimt:tt}),fs) for tt in range(0,len(xar_t[dimt]))],dim=dimt)

def cmp_bootstrap_interval(array_bs,stat='median',kwargs_stat={}):
    
    stats = []
        
    for bs in array_bs:
        if stat=='median':
            stats.append(np.nanmedian(bs,**kwargs_stat))
        elif stat=='mean':
            stats.append(np.nanmean(bs,**kwargs_stat))
    stats = np.array(stats)[~np.isnan(np.array(stats))]
    bs_low = np.quantile(stats,0.025)
    bs_high = np.quantile(stats,0.975)
    bs_conf_interval_2 = [bs_low,bs_high]
    bs_conf_interval = list(scp.stats.t.interval(0.95,len(np.array(stats))-1, loc=np.nanmean(np.array(stats)), scale=scp.stats.sem(np.array(stats))))
    if bs_conf_interval == [np.nan,np.nan]:
        bs_conf_interval = [np.nanmean(np.array(stats)),np.nanmean(np.array(stats))]
    return np.nanmean(np.array(stats)),bs_conf_interval,bs_conf_interval_2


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
        bflt,aflt = scp.signal.butter(N,Wn)
        sig_flt = scp.signal.filtfilt(bflt,aflt,sig_per)
        #Extract 1 period to get back the original shape
        sig_flt = sig_flt[len(sig):2*len(sig)]
    else:
        if len(np.where(np.isnan(sig)==True))>0:
            sig = interp_nan(sig)

    #Apply Butterworth filter
        bflt,aflt = scp.signal.butter(N,Wn)
        sig_flt = scp.signal.filtfilt(bflt,aflt,sig)
    return sig_flt

def sig_envelope(signal):
    analytic_signal = sig.hilbert(signal)
    amplitude_envelope = np.abs(analytic_signal)
    return amplitude_envelope

def inds_peaks(sig):
    return np.where((np.gradient(sig)[0:-1]>0)&(np.gradient(sig)[1::]<0))[0]

def sliding_outlier_detection(data, stepSize, ni=1, nj=1):
	# slide a window across the image
    data_window = 0.0
    for i in range(ni, data.shape[0]-ni, stepSize):
        for j in range(nj, data.shape[1]-nj, stepSize):
            data_window = data[i-ni:i+ni+1, j-nj:j+nj+1]
			# yield the current window
            yield(i, j, data_window)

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
        amp = amp[0:int(len(amp)/2)]
        freq = freq[0:int(len(freq)/2)]
        fs = 1/np.diff(t_vect)[0]
        if len(np.where(amp>0.)[0])>0:

            if cutoff_period==0.:
                # definition of cutoff period of the filter if the signal is not time-dependent #
                freq_co = np.where(np.cumsum(amp)/np.sum(amp)>expvar_pct)[0].min()
                cutoff = freq[freq_co]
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

def interp_by_slices(xx,yy,array,slice_size=10,axis=0,method='linear'):
    array_interp = np.copy(array)*np.nan
    for k in range(0,int(np.shape(array)[axis]/slice_size)):
        inds = np.arange(k*slice_size,min(np.shape(array)[axis],(k+1)*slice_size))
        if axis==0:
            if len(np.where(np.isnan(array[inds])==False)[0])>5:
                array_interp[inds] = interp.griddata((xx[inds][~np.isnan(array[inds])],yy[inds][~np.isnan(array[inds])]),\
                                            array[inds][~np.isnan(array[inds])],(xx[inds],yy[inds]),method=method)
        else:
            if len(np.where(np.isnan(array[:,inds])==False)[0])>5:
                array_interp[inds] = interp.griddata((xx[:,inds][~np.isnan(array[:,inds])],yy[:,inds][~np.isnan(array[:,inds])]),\
                                            array[:,inds][~np.isnan(array[:,inds])],(xx[:,inds],yy[:,inds]),method=method)            
    return array_interp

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

def mask_interp_azim_vect(rad,vect,rad_interp,vect_interp):
    ind_mask = np.where(vect.mask==True)[0]
    vect_interp_out = vect_interp.copy()
    for ii in ind_mask:
        if ii < len(rad)-1:
            vect_interp_out.mask[np.where((rad_interp >= rad[ii-1]) & (rad_interp <= rad[ii+1]))]=True
    return vect_interp_out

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

def harmonize_orientation(dirs,mode='first',amb=360):

    """ This function modifies the values of orientation of consecutive fitted ellipses, so that these values are coherent with each other. \
    For example, if the first ellipse has an orientation of 70 degrees and the next one of -80 degrees, the second one will be corrected \
    to -80+180=100 degrees. The purpose is to have coherent vectors of orientations, for eye rotation assessment.\n\n \
    input : vector with orientations of different ellipses\n\n output : same vectors with coherent orientation values """
    dirs_out = dirs.copy()
    for i in range(1,len(dirs_out)):
        dir_0 = dirs_out[0] %int(amb/2)
        if mode=='first':
            if np.abs(dir_0-dirs_out[i])>amb/4:
                vect_possible = dirs_out[i]+amb/2*np.arange(-10,10)
                dirs_out[i] = vect_possible[np.abs(vect_possible-dir_0).argmin()]
        elif mode=='previous':
            if np.abs(dirs_out[i-1]-dirs_out[i])>amb/4:
                vect_possible = dirs_out[i]+amb/2*np.arange(-10,10)
                dirs_out[i] = vect_possible[np.abs(vect_possible-dirs_out[i-1]).argmin()]

    return dirs_out

def coriolis(lat):
    '''Absolute vorticity.
    Latitude must be in degrees.'''
    Omega = 7.2921e-5                            # Earth rotation vector
    fcor  = 2 * Omega * np.sin(lat * np.pi / 180) # Coriolis parameter at 20° latitude and assuming it's constant 
    return fcor

def hoB(Rmax,Vmax,lat,Pin):
    Pout = 101300
    fcor = coriolis(lat)
    rho = 1.15
    # central pressure parameterized based on Knaff and Zehr, 2006 #
    S=1.
    dP = (Pout-Pin)
    # B regression is based on Vickery and Wadhera, 2008 #
    Rd = 287.
    Ts = 28
    A = Rmax*fcor/np.sqrt(2*Rd*Ts*np.log(1+dP/(Pin*np.exp(1))))
    B = 1.7642-1.2098*np.sqrt(A)
    return B

def holland_bounds(Rmax,Vmax,Lat):

    ### HOLLAND 1980 ###

    param_names_ho = np.array(['Rmax','Vmax','Lat','Pin','B'])
    bounding_factors_ho = np.array([0.,0.,0.01,2.,5.])
    S=1.
    Pin_fg = (23.286-0.483*Vmax*1.944-(Vmax*1.944/24.254)**2-12.587*S-0.483*Lat)*100.+101300
    fg_params_ho=np.array([Rmax,Vmax,Lat,Pin_fg,hoB(Rmax,Vmax,Lat,Pin_fg)])
    fg_bounds_ho = np.transpose(np.array([fg_params_ho-np.sign(fg_params_ho)*fg_params_ho*bounding_factors_ho,\
                          fg_params_ho+np.sign(fg_params_ho)*fg_params_ho*bounding_factors_ho]))
    fg_bounds_ho[param_names_ho=='Pin'] = np.array([86000,101300])
    fg_bounds_ho[param_names_ho=='B'] = [0.1,2.5]
    fg_bounds_ho = np.transpose(fg_bounds_ho)
    fg_bounds_ho[1][fg_bounds_ho.std(axis=0)==0]=fg_bounds_ho[1][fg_bounds_ho.std(axis=0)==0]+1.
    param_names,fg_params,fg_bounds,bfs = param_names_ho,fg_params_ho,fg_bounds_ho,bounding_factors_ho

    return param_names,fg_params,fg_bounds,bfs

def holland_bounds_vmin(Rmax,Vmax,Lat,Vmin):

    ### HOLLAND 1980 ###

    param_names_hovmin = np.array(['Rmax','Vmax','Lat','Vmin','Pin','B'])
    bounding_factors_hovmin = np.array([0.01,0.01,0.01,0.01,0.01,5.])
    Pin_fg = (23.286-0.483*Vmax*1.944-(Vmax*1.944/24.254)**2-12.587-0.483*Lat)*100.+101300
    fg_params_hovmin = np.array([Rmax,Vmax,Lat,Vmin,Pin_fg,hoB(Rmax,Vmax,Lat,Pin_fg)])
    fg_bounds_hovmin = np.transpose(np.array([fg_params_hovmin-np.sign(fg_params_hovmin)*fg_params_hovmin*bounding_factors_hovmin,\
                          fg_params_hovmin+np.sign(fg_params_hovmin)*fg_params_hovmin*bounding_factors_hovmin]))
    #fg_bounds_hovmin[param_names_hovmin=='Pin'] = np.array([86000,101300])
    fg_bounds_hovmin[param_names_hovmin=='Rmax'] = [0.,500.]
    fg_bounds_hovmin[param_names_hovmin=='Vmax'] = [0.,100.]
    fg_bounds_hovmin[param_names_hovmin=='B'] = [0.1,5.]
    fg_bounds_hovmin[param_names_hovmin=='Vmin'] = [0.,Vmax]
    fg_bounds_hovmin = np.transpose(fg_bounds_hovmin)
    fg_bounds_hovmin[1][fg_bounds_hovmin.std(axis=0)==0] = fg_bounds_hovmin[1][fg_bounds_hovmin.std(axis=0)==0]+1.
    param_names,fg_params,fg_bounds,bfs = param_names_hovmin,fg_params_hovmin,fg_bounds_hovmin,bounding_factors_hovmin

    return param_names,fg_params,fg_bounds,bfs


def holland1980(r, Rmax, Vmax, lat, Pin, B):
    
    '''We assume that rho is constant and equals 1.15 kg.m-3'''
    
    Pout = 101300
    rho = 1.15
    fcor = coriolis(lat)
    dP = max((Pout-Pin),0.01)
    V = r * 0.
    V =  - fcor*r/2 + np.sqrt( (fcor*r/2)**2 + dP*B/rho * (Rmax/r)**B * np.exp(-(Rmax/r)**B) )
    V[0] = V[1]
    
    return V*Vmax/V.max()

def holland1980_vmin(r, Rmax, Vmax, lat, Vmin, Pin, B):
    
    '''We assume that rho is constant and equals 1.15 kg.m-3'''
    
    Pout = 101300
    rho = 1.15
    fcor = coriolis(lat)
    dP = max((Pout-Pin),0.01)
    V = r * 0.
    V = Vmin - fcor*r/2 + np.sqrt( (fcor*r/2)**2 + dP*B/rho * (Rmax/r)**B * np.exp(-(Rmax/r)**B) )
    V[0] = V[1]
    V[np.isnan(V)] = 0.

    return V

def holland_with_B(r,lat,Vmin,Rmax,Vmax,b):
    '''We assume that rho is constant and equals 1.15 kg.m-3'''
    fcor  = abs(coriolis(lat))
    rho   = 1.15
    # B     = (Vmax ** 2) * rho * np.e / (pn - pc)
    B     = b
    A     = Rmax ** B
    
    r     = r.astype(float) + 0.001 # To avoid dividing by zero
    V     = r * 0.
    V     = Vmin + np.sqrt((Vmax - Vmin) ** 2 * A * np.exp(1 + (-1) * A / (r ** B)) / (r ** B) + (r ** 2 * fcor ** 2) / 4) - (r * fcor / 2)
    return V

def holland_profile(r, lat, pn, pc, Vmin, Rmax, Vmax):
    '''We assume that rho is constant and equals 1.15 kg.m-3'''
    fcor  = abs(coriolis(lat))
    rho   = 1.15
    # B     = (Vmax ** 2) * rho * np.e / (pn - pc)
    B     = ((Vmax - Vmin) ** 2) * rho * np.e / (pn - pc)
    A     = Rmax ** B
    
    r     = r.astype(float) + 0.001 # To avoid dividing by zero
    V     = r * 0.
    V     = Vmin + np.sqrt(A * B * (pn - pc) * np.exp((-1) * A / (r ** B)) / (rho * r ** B) + (r ** 2 * fcor ** 2) / 4) - (r * fcor / 2)
    return V

def fit_holland(r, spdm, lat, pn, pc, Vmin, Rmax, Vmax):
    '''Fit the Holland profile given initial values of lat, pn, pc, Vmin, Rmax and Vmax.
    Returns the optimal parameters found with curve_fit()'''
    # Define the bounds
    BOUNDS = {
        'pn':   [1000 * 100, 1100 * 100],
        'pc':   [850 * 100,  1000 * 100],
        'Vmin': [0, 100],
        'Rmax': [0 * 1000, 1000 * 1000],
        'Vmax': [Vmax*0.95,Vmax*1.05]
        } 
    # Don't take std into account
    sigma = None
    # Fit
    popt, pcov = opt.curve_fit(
        lambda r, pn, pc, Vmin, Rmax, Vmax: holland_profile(r, lat, pn, pc, Vmin, Rmax, Vmax), 
        r, 
        spdm, 
        p0=[pn, pc, Vmin, Rmax, Vmax], 
        bounds=(tuple([BOUNDS[e][0] for e in BOUNDS.keys()]), # NB: lat is fixed
                tuple([BOUNDS[e][1] for e in BOUNDS.keys()])
               ) 
    )
    return popt, pcov

def get_holland(r,v,lat):
    popt_hol, pcov_hol= fit_holland(r, v, lat, 101300 , 90000, v.max("r")/2,r.isel(r=v.argmax("r")),v.max("r"))
    rho               = 1.15
    pn_hol            = popt_hol[0]
    pc_hol            = popt_hol[1]
    Vmin_hol          = popt_hol[2]
    Rmax_hol          = popt_hol[3]
    Vmax_hol          = popt_hol[4]
    B_hol             = ((Vmax_hol - Vmin_hol) ** 2) * rho * np.e / (pn_hol - pc_hol)
    A_hol             = Rmax_hol ** B_hol
    Vhol = holland_profile(r,lat,pn_hol,pc_hol,Vmin_hol,Rmax_hol,Vmax_hol)
    return B_hol,Vhol

def cmp_w_ekman(vects,Cd):
    [r,V,vort,f] = vects
    r[0] = 0.
    q = (r*Cd*V**2)/(f+vort)
    q_smt = np.array([mpcalc.smooth_gaussian(q[:,tt],n=20) for tt in range(0,len(q[0]))])
    W = 1/r*np.gradient(q_smt.T,axis=0)/np.gradient(r,axis=0)
    return W

def lsqw(vects,W,Cd):
    Wek = cmp_w_ekman(vects,Cd)
    return np.abs(np.nanmax(Wek[~np.isinf(Wek)])-np.nanmax(W[~np.isinf(W)]))

