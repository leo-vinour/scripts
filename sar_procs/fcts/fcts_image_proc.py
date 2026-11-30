import numpy as np
import shapely.geometry as shp
import scipy.interpolate as interp
import matplotlib as mpl
import sklearn.preprocessing as skprepro
import netCDF4 as nc4
from scipy.spatial import ConvexHull
import scipy as scp
import os
import cv2
from fcts_plot import def_map,plot_wns_fourier
from fcts_sig_proc import haversine,mask_interp_azim_vect,mask_outliers,smth_butter,interp_nan,smth_sig_expvar_pct
from scipy.optimize import curve_fit
from scipy.optimize import differential_evolution
import warnings
from scipy.optimize import leastsq


def rmv_outside_field(lon,lat,lon2,lat2,var_list):
    """ Mask the points of variable var on grid lon2,lat2 that are outside of a second grid lon,lat. Masking is carried out \
    by computing the convex hull polygon of the second grid and masking points that are not contained in this polygon """
    hull = ConvexHull(np.transpose([lon.ravel(),lat.ravel()]))
    poly = shp.Polygon(hull.points[hull.vertices])
    for i in range(0,np.shape(lon2)[0]):
        for j in range(0,np.shape(lon2)[1]):
            if poly.contains(shp.Point(lon2[i,j],lat2[i,j]))==False:
                for var in var_list:
                    var.mask[i,j]=True
    return var_list

def interp_field_list(xx_a,yy_a,varlist,xx_b,yy_b,method='nearest',rmv=True):
    
    var_list_interp = []
    for var in varlist:
        var_interp = interp.griddata((xx_a.ravel(),yy_a.ravel()),var.ravel(),(xx_b,yy_b),method=method)
        var_interp = np.ma.array(var_interp,mask = var_interp*0)
        if isinstance(var, np.ma.MaskedArray):
            if len(np.shape(var.mask))==0:
                var.mask = var*0
            var_interp.mask  = interp.griddata((xx_a.ravel(),yy_a.ravel()),var.mask.ravel(),(xx_b,yy_b),method=method)
        var_list_interp.append(var_interp)
    if rmv:
        var_list_interp = rmv_outside_field(xx_a,yy_a,xx_b,yy_b,var_list_interp)
        
    return var_list_interp

def interp_borders(x,y,z,axis=0,method='linear'):
    if axis==0:
        xc = np.concatenate((x,x,x),axis=axis)
        yc = np.concatenate((y,y+np.shape(y)[axis],y+2*np.shape(y)[axis]),axis=axis)
    elif axis==1:
        xc = np.concatenate((x,x+np.shape(x)[axis],x+2*np.shape(x)[axis]),axis=axis)
        yc = np.concatenate((y,y,y),axis=axis)
    zc = np.concatenate((z,z,z),axis=axis)
    zc = interp.griddata((xc[~np.isnan(zc)],yc[~np.isnan(zc)]),
                                    zc[~np.isnan(zc)],
                                    (xc,yc),method)[:,np.shape(y)[axis]:2*np.shape(y)[axis]]
    return zc

def fit_spiral(xData, yData,func,parameterBounds):

    # function for genetic algorithm to minimize (sum of squared error)
    def sumOfSquaredError(parameterTuple):
        warnings.filterwarnings("ignore") # do not print warnings by genetic algorithm
        val = func(xData, *parameterTuple)
        return np.sum((yData - val) ** 2.0)


    def generate_Initial_Parameters(parameterBounds):
        # "seed" the numpy random number generator for repeatable results
        result = differential_evolution(sumOfSquaredError, parameterBounds, seed=3)
        return result.x

    # generate initial parameter values
    geneticParameters = generate_Initial_Parameters(parameterBounds)

    # curve fit the test data
    fittedParameters, pcov = curve_fit(func, xData, yData, geneticParameters)

    print('Parameters', fittedParameters)

    modelPredictions = func(xData, *fittedParameters) 

    absError = modelPredictions - yData

    SE = np.square(absError) # squared errors
    MSE = np.mean(SE) # mean squared errors
    RMSE = np.sqrt(MSE) # Root Mean Squared Error, RMSE
    Rsquared = 1.0 - (np.var(absError) / np.var(yData))
    print('RMSE:', RMSE)
    print('R-squared:', Rsquared)
    xModel = np.linspace(min(xData), max(xData), len(xData))
    yModel = func(xModel, *fittedParameters)
    
    return xModel,yModel,fittedParameters,RMSE,Rsquared

def fit_sine(t,data,fg = None):
    
    if fg==None:
        guess_mean = np.mean(data)
        guess_phase = 0
        guess_freq = 1
        guess_amp = 1
    else:
        guess_mean = fg['mean']
        guess_phase = fg['phase']
        guess_freq = fg['freq']
        guess_amp = fg['amp']

    # Define the function to optimize, in this case, we want to minimize the difference
    # between the actual data and our "guessed" parameters
    optimize_func = lambda x: x[0]*np.sin(x[1]*t+x[2]) + x[3] - data
    est_amp, est_freq, est_phase, est_mean = leastsq(optimize_func, [guess_amp, guess_freq, guess_phase, guess_mean])[0]
    # recreate the fitted curve using the optimized parameters
    data_fit = est_amp*np.sin(est_freq*t+est_phase) + est_mean
    # recreate the fitted curve using the optimized parameters
    fine_t = np.arange(min(t),max(t),0.1)
    data_fit=est_amp*np.sin(est_freq*fine_t+est_phase)+est_mean
    sine_params = dict(zip(['amp','freq','phase','mean'],[est_amp,est_freq,est_phase,est_mean]))
    
    return fine_t,data_fit,sine_params
  
def plot_sine_fit(X,Y,ax,c='k',ms='*',binlen=45,txt='',txtcoords = (0,0)):
    
    inds_nonan = np.where(np.isnan(X)+np.isnan(Y)==False)[0]
    X,Y = X[inds_nonan],Y[inds_nonan]
    rng_x = np.arange(int(np.min(X)),int(np.max(X))+binlen,binlen)
    avgs = np.zeros(len(rng_x))
    qrt1 = np.zeros(len(rng_x))
    qrt2 = np.zeros(len(rng_x))
    stds = np.zeros(len(rng_x))
    for xk in range(0,len(rng_x)):
        Y_b = Y[(X>=rng_x[xk]-binlen/2)&(X<rng_x[xk]+binlen/2)]
#        if len(Y_b)>100:
#            inds_bs = np.array([np.random.choice(np.arange(0,len(X_b)),int(len(Y_b)/100)) for k in range(0,100)])
#            avg,cnf,cnf2 = cmp_bootstrap_interval(Y_b[inds_bs],'median')
#            avgs[xk] = avg
#            cnfs[xk] = cnf
#            cnfs2[xk] = cnf2
#        else:
#            avgs[xk] = np.nan
#            cnfs[xk] = np.nan
#            cnfs2[xk] = np.nan
        avgs[xk] = np.median(Y_b)
        stds[xk] = np.std(Y_b)
        qrt1[xk] = np.quantile(Y_b,0.25)
        qrt2[xk] = np.quantile(Y_b,0.75)        

#    nboots = 1000
#    xpred = np.linspace(np.min(X),np.max(X)+1,100)
    xpred2,fit,sine_params = fit_sine(X*np.pi/180.,Y)
    inds = np.random.choice(np.arange(0,len(X)),int(len(Y)/1000))
    ax.plot(X[inds],Y[inds],ls='',marker=ms,color=c,ms=1.)
    ax.plot(rng_x,avgs,marker='s',ls='',ms=5,color=c)
    ax.errorbar(rng_x,avgs,yerr=stds,capsize=3,ls='none',color=c)
    #ax.errorbar(rng_x,avgs,yerr=qrt2-avgs,capsize=3,fmt='',color=c)
    ax.annotate(txt+' (n='+str(int(len(X)/1000))+'k)',txtcoords,color=c,xycoords='axes fraction',size=7,bbox=dict(boxstyle="round", fc='w', ec=c))
#    ax.fill_between(rng_x,cnfs2[:,0],cnfs2[:,1],color=c,alpha=0.2)
    ax.plot(xpred2*180./np.pi,fit,color=c)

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
    
    return vars_out,wspdcop.mask

def extract_wind_contour(windval,windspd_pol,r_vect,theta_vect,r_vect_refine,az_maxwind):

    """ Extract closed wind contour in the eyewall based on a given wind value (windval) : starting at a given azimuth (az_maxwind), the retrieves radii 
    corresponding to the closest value to windval
    Inputs : winval = reference wind value; windspd_pol = polar projected wind speed; r_vect = radius vector; theta_vect = azimuth vector
    r_vect_refine = refined radius vector with finer definition; az_maxwind = reference azimuth
    Output : rads_shp = distribution of eye shape contour"""
    
    rads_shp = np.ma.zeros(np.shape(theta_vect)[0])
    rads_shp.mask = rads_shp+1
    
    for j in range(0,len(theta_vect)):
    
        jj = (j+az_maxwind)%360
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
                if np.size(np.ma.where(np.ma.abs(np.ma.array(windspd_azim_interp-(windval)))<=windspd_pol.std()/10.))>1:
                    if not (windspd_azim_interp.mask[np.where(r_vect_refine==np.min(r_vect_refine[(np.ma.where(np.ma.abs(np.ma.array(windspd_azim_interp-(windval)))<=windspd_pol.std()/10.))]))][0]):
                        val_rad = np.min(r_vect_refine[(np.ma.where(np.ma.abs(np.ma.array(windspd_azim_interp-(windval)))<=windspd_pol.std()/10.))])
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

def rankine_profile(r, x, alpha, Vmin, Rmax):
    '''We assume V = alpha * r inside and V * r ^ x = alpha outside'''
    V = r * 0.
    Vin = Vmin + alpha * r
    Vou = Vmin + (alpha * Rmax) * (Rmax ** x) / (r ** x)
    V[r <=Rmax] = Vin[r <=Rmax]
    V[r > Rmax] = Vou[r > Rmax]
    return V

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

def comp_dist_pnt_border(lon,lat,windspd,lon_0,lat_0,km=True):
    if km :
        map = def_map(lon,lat,0,0,ax=None)
        lon,lat = map(lon,lat)
        lon_0,lat_0 = map(lon_0,lat_0)
    hull = ConvexHull(np.transpose([lon[windspd.mask==False].ravel(),lat[windspd.mask==False].ravel()]))
    poly = shp.Polygon(hull.points[hull.vertices])
    dist = poly.exterior.distance(shp.Point((lon_0,lat_0)))
    if km :
        dist = dist/1000.
    return dist

def shift_theta(theta1,theta2,r1,r2,rad=1.):
    thetash = theta2[np.abs(r2-rad).argmin()]-theta1[np.abs(r1-rad).argmin()]
    return theta2-thetash

def extract_waveN_fields(radius,azim,lon_pol,lat_pol,windspd_pol,lon_eye,lat_eye,rimw,dir_trck,outpath,outname,nb_comps_rq=181,redo=0,plot=True):

    """ This function performs Bessel decomposition (i.e. cylindrical Fourier decomposition) of TC wind field and extracts the different wavenumber components and the
    associated explained variance. \n\nINPUTS : \nradius vector (radius), azimuth vector (azim), polar coordinates (lon_pol,lat_pol),
    polar wind projection (windspd_pol), eye position (lon_eye,lat_eye), TC propaction direction (dir_trck),
    output path for saving figures (outpath), image ID (safe), option for recomputing (redo)\n\nOUTPUTS : \nspectral amplitude distribution for each radius  value 
    (powers_rad : array of shape [len(radius),len(azim)/2]),spectral phase distribution for each radius value (angles_rad : array of shape=shape(powers_rad) """

    if (not os.path.isfile(outpath+'data/'+outname+'/2D_asym_fields_'+outname+'.nc')) | (redo==1):
        dist_eye_border = comp_dist_pnt_border(lon_pol,lat_pol,windspd_pol,lon_eye,lat_eye)
        len_add_dim = len(np.where(radius>=dist_eye_border)[0])
        lon_pol_c = lon_pol[radius<dist_eye_border]
        lat_pol_c = lat_pol[radius<dist_eye_border]
        windspd_pol_c = windspd_pol[radius<dist_eye_border]
        radius_c = radius[radius<dist_eye_border]
        windspd_pol_cmpnts = []
        means_by_radii = []
        windspd_pol_smth_nonan = []
        powers_rad = []
        angles_rad = []
        i_rmaxwnd = np.mean(windspd_pol_c,axis=1).argmax()
        for r in range(0,len(windspd_pol_c)):
            windspd_r = windspd_pol_c[r].data
            windspd_r[windspd_pol_c[r].mask==True]=np.nan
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
            powers_rad.append(np.abs(fft_nomean[0:int(len(fft_nomean)/2+1)])**2./len(fft_nomean[0:int(len(fft_nomean)/2+1)])**2)
            angles_rad.append(np.angle(fft[0:int(len(fft)/2+1)],deg=True))
            windspd_r_components = np.array([fft[j]*np.exp(2*np.pi*1j*j*np.arange(len(fft))/len(windspd_r_flt))/len(windspd_r_flt) for j in range(0,len(fft))])
            windspd_pol_cmpnts.append(windspd_r_components.transpose())
            means_by_radii.append(mean_r)
        powers_rad = np.ma.array(powers_rad)[:,0:nb_comps_rq+1]
        powers_rad.mask = powers_rad*0
        powers_rad_maskedin = powers_rad.copy()
        powers_rad_maskedin.mask[radius_c<radius_c[i_rmaxwnd]] = 1
        angles_rad = np.array(angles_rad)[:,0:nb_comps_rq+1]
        windspd_pol_cmpnts = np.transpose(np.array(windspd_pol_cmpnts),(2,0,1))
        windspd_pol_cmpnts_nomsk = []
        windspd_pol_cmpnts_msk = []

        for ii in range(0,len(windspd_pol_cmpnts)):
            windspd_pol_cmpnts_ii = np.ma.array(windspd_pol_cmpnts[ii].copy())
            windspd_pol_cmpnts_msk_ii = np.ma.array(windspd_pol_cmpnts[ii].copy())
            windspd_pol_cmpnts_msk_ii.mask = windspd_pol_c.mask
            windspd_pol_cmpnts_nomsk.append(np.real(windspd_pol_cmpnts_ii))
            windspd_pol_cmpnts_msk.append(np.real(windspd_pol_cmpnts_msk_ii))

        windspd_pol_cmpnts = 2*np.ma.array(windspd_pol_cmpnts_nomsk)[0:nb_comps_rq+1]
        mpl.rc('xtick', labelsize=10)
        mpl.rc('ytick', labelsize=10)
#        RAD = haversine(lon_eye,lat_eye,lon_pol,lat_pol)
#        AZ = np.tile(azim,(len(radius),1))
#        rimw = RAD[int(np.mean(np.argmax(windspd_pol_cmpnts_nomsk[0],axis=0)))]
#        x_ct = RAD/rimw*np.cos(dir_trck+AZ*np.pi/180.)
#        y_ct = RAD/rimw*np.sin(dir_trck+AZ*np.pi/180.)

        windmax_r = np.max(windspd_pol_c[:,90])
        windmax_l = np.max(windspd_pol_c[:,-90])
        diff_windmax_rl = windmax_r-windmax_l
        
        if not os.path.isdir(outpath+'data/'+outname+'/'):
            os.system('mkdir -p '+outpath+'data/'+outname+'/')
        if os.path.isfile(outpath+'data/'+outname+'/2D_asym_fields_'+outname+'.nc'):
            os.system('rm '+outpath+'data/'+outname+'/2D_asym_fields_'+outname+'.nc')
        dataset = nc4.Dataset(outpath+'data/'+outname+'/2D_asym_fields_'+outname+'.nc','w',format='NETCDF4')
        dataset.createDimension('rad',np.shape(radius_c)[0])
        dataset.createDimension('az',np.shape(azim)[0])
        dataset.createDimension('freq_comp',np.shape(windspd_pol_cmpnts)[2])
        dataset.createDimension('freq_real',np.shape(powers_rad)[1])
        dataset.createDimension('val',1)

        radius_nc = dataset.createVariable('radius',np.float32,('rad'))
        azim_nc = dataset.createVariable('azimuth',np.float32,('az'))
        dist_border_nc = dataset.createVariable('dist_border',np.float32,('val'))
        lon_pol_nc = dataset.createVariable('lon_pol',np.float32,('rad','az'))
        lat_pol_nc = dataset.createVariable('lat_pol',np.float32,('rad','az'))
        windspd_pol_nc = dataset.createVariable('windspd_pol',np.float32,('rad','az'))
        windspd_pol_cmpnts_nc = dataset.createVariable('windspd_pol_cmpnts',np.float32,('freq_comp','rad','az'))
        powers_rad_nc = dataset.createVariable('powers_rad',np.float32,('rad','freq_real'))
        angles_rad_nc = dataset.createVariable('angles_rad',np.float32,('rad','freq_real'))
        diff_maxwind_rl_nc = dataset.createVariable('diff_maxwind_dirtrck',np.float32,('val'))
        radius_nc[:] = radius_c
        azim_nc[:] = azim
        dist_border_nc[:] = dist_eye_border
        lon_pol_nc[:] = lon_pol_c
        lat_pol_nc[:] = lat_pol_c
        windspd_pol_nc[:] = windspd_pol_c
        windspd_pol_cmpnts_nc[:] = windspd_pol_cmpnts_msk
        powers_rad_nc[:] = powers_rad
        angles_rad_nc[:] = angles_rad
        diff_maxwind_rl_nc[:] = diff_windmax_rl
        dataset.close()
        del windspd_pol_cmpnts_msk,windspd_pol_cmpnts_nomsk

    else:
        
        nc = nc4.Dataset(outpath+'data/'+outname+'/2D_asym_fields_'+outname+'.nc','r',format='NETCDF4')
        powers_rad = nc.variables['powers_rad'][:][:,0:nb_comps_rq]
        angles_rad = nc.variables['angles_rad'][:][:,0:nb_comps_rq]
        windspd_pol_cmpnts = nc.variables['windspd_pol_cmpnts'][:][0:nb_comps_rq]
        lon_pol_c = nc.variables['lon_pol'][:]
        lat_pol_c = nc.variables['lat_pol'][:]
        windspd_pol_c = nc.variables['windspd_pol'][:]
        radius_c = nc.variables['radius'][:]
        dist_eye_border = nc.variables['dist_border'][:]
        diff_windmax_rl = nc.variables['diff_maxwind_dirtrck'][:]
        nc.close()
        i_rmaxwnd = np.mean(windspd_pol,axis=1).argmax()
        len_add_dim = len(lon_pol)-len(windspd_pol_cmpnts[0])
    
    plot_wns_fourier(lon_eye,lat_eye,lon_pol_c,lat_pol_c,windspd_pol_cmpnts,windspd_pol_c,\
                         powers_rad,angles_rad,radius_c,azim,outpath,outname,nb_comps_rq)

    radius_c = np.ma.array(np.concatenate((radius_c,np.repeat(radius_c[-1],len_add_dim))),mask=np.concatenate((radius_c*0,np.repeat(1,len_add_dim))))
    powers_rad = np.ma.array(np.concatenate((powers_rad,np.repeat([powers_rad[-1]],len_add_dim,axis=0))),mask=np.concatenate((powers_rad*0,np.repeat(np.array([powers_rad[-1]])*0+1,len_add_dim,axis=0))))
    angles_rad = np.ma.array(np.concatenate((angles_rad,np.repeat([angles_rad[-1]],len_add_dim,axis=0))),mask=np.concatenate((angles_rad*0,np.repeat(np.array([angles_rad[-1]])*0+1,len_add_dim,axis=0))))
    windspd_pol_cmpnts = np.transpose(np.ma.array(np.concatenate((np.transpose(windspd_pol_cmpnts,(1,0,2)),np.repeat([np.transpose(windspd_pol_cmpnts,(1,0,2))[-1]],len_add_dim,axis=0))),\
                 mask=np.concatenate((np.transpose(windspd_pol_cmpnts,(1,0,2))*0,np.repeat(np.array([np.transpose(windspd_pol_cmpnts,(1,0,2))[-1]])*0+1,len_add_dim,axis=0)))),(1,0,2))

    return radius/radius[i_rmaxwnd],powers_rad,angles_rad,windspd_pol_cmpnts,diff_windmax_rl

def extract_clmps(var_binary,rads_shp,len_cnt_min=10):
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
    return rs_clmp,azs_clmp

def filter_clmps(LON,LAT,rs_clmp,azs_clmp,windspd_pol,rads_shp,RAD,RAD_SHP,frac_smth=0.5):
    dirs_sparse = np.empty(np.shape(windspd_pol))*np.nan
    dirs_theta_sign = np.empty(np.shape(windspd_pol))*np.nan
    clmps_sparse = np.empty(np.shape(windspd_pol))*np.nan
    rs_clmp_flt,azs_clmp_flt = [],[]
    for cl in range(0,len(rs_clmp)):
        rs,azs = rs_clmp[cl].astype(np.int),azs_clmp[cl].astype(np.int)
        dist_rshp = np.array([np.nanmin((np.abs(rs[k]-rads_shp)+np.abs(azs[k]-np.indices(rads_shp.shape)))) for k in range(0,len(rs))])
        rs_d,azs_d = rs[(dist_rshp<=1)|(np.gradient(rs)!=0)],azs[(dist_rshp<=1)|(np.gradient(rs)!=0)]
        if len(rs_d)>10:
            dirs = np.arctan(np.gradient(smth_sig_expvar_pct(rs_d,per_bool=False,expvar_frac=frac_smth))\
                             /np.gradient(smth_sig_expvar_pct(azs_d,per_bool=False,expvar_frac=frac_smth)))
            signs = -np.sign(np.gradient(smth_sig_expvar_pct(azs_d,per_bool=False,expvar_frac=frac_smth)))*\
            np.sign(np.gradient(smth_sig_expvar_pct(rs_d,per_bool=False,expvar_frac=frac_smth)))
            rs_clmp_flt.append(rs_d)
            azs_clmp_flt.append(azs_d)
            for k in range(0,len(rs_d)):
                dirs_sparse[rs_d[k],azs_d[k]] = dirs[k]
                dirs_theta_sign[rs_d[k],azs_d[k]] = signs[k]
                clmps_sparse[rs_d[k],azs_d[k]] = cl
    
    R1 = np.abs(haversine(LON,LAT,np.roll(LON,1,axis=1),np.roll(LAT,1,axis=1))[:,1]-1.).argmin()
    dirs_sparse_noco = dirs_sparse.copy()
    dirs_corr_sp = np.arctan(float(R1)/RAD*np.tan(dirs_sparse))
    clmps_sparse[((np.abs(dirs_corr_sp)*180./np.pi>50.)|(-np.sign(np.mean(LAT))*dirs_corr_sp<0.))&(RAD>np.abs(RAD_SHP).argmin(axis=0))] = np.nan
    dirs_corr_sp[((np.abs(dirs_corr_sp)*180./np.pi>50.)|(-np.sign(np.mean(LAT))*dirs_corr_sp<0.))&(RAD>np.abs(RAD_SHP).argmin(axis=0))] = np.nan
    dirs_sparse = np.copy(dirs_corr_sp)
    dirs_sparse*=-np.sign(np.mean(LAT))
    
    return dirs_sparse,dirs_sparse_noco,dirs_theta_sign,clmps_sparse,rs_clmp_flt,azs_clmp_flt

def proc_sparse_dirs(LON,LAT,RAD,AZ,dirs_sparse,dirs_theta_sign,dirs_sparse_noco):

    dirs = interp.griddata((AZ[~np.isnan(dirs_sparse)],RAD[~np.isnan(dirs_sparse)]),dirs_sparse[~np.isnan(dirs_sparse)],(AZ,RAD),method='linear')

    dirs = interp_borders(AZ,RAD,dirs,axis=1)

    dirs_for_uv = dirs_sparse.copy()
    dirs_for_uv[dirs_for_uv<0]+=np.pi

    u_theta_sp,u_r_sp = dirs_theta_sign*np.cos(np.abs(dirs_for_uv)),-np.sign(LAT.mean())*dirs_theta_sign*np.sin(np.abs(dirs_for_uv))

    u_theta = interp.griddata((AZ[~np.isnan(u_theta_sp)],RAD[~np.isnan(u_theta_sp)]),u_theta_sp[~np.isnan(u_theta_sp)],(AZ,RAD),method='linear')
    u_r = interp.griddata((AZ[~np.isnan(u_r_sp)],RAD[~np.isnan(u_r_sp)]),u_r_sp[~np.isnan(u_r_sp)],(AZ,RAD),method='linear')

    u_theta = interp_borders(AZ,RAD,u_theta,axis=1)
    u_r = interp_borders(AZ,RAD,u_r,axis=1)

    u_theta[(AZ<2)|(AZ>358)|(np.abs(dirs*180./np.pi)>80.)] = np.nan
    u_r[(AZ<2)|(AZ>358)|(np.abs(dirs*180./np.pi)>80.)] = np.nan
    dirs[(AZ<2)|(AZ>358)|(np.abs(dirs*180./np.pi)>80.)] = np.nan
    signs = dirs*0+np.sign(LAT.mean())

    dirs_noco = interp.griddata((AZ[~np.isnan(dirs_sparse_noco)],RAD[~np.isnan(dirs_sparse_noco)]),dirs_sparse_noco[~np.isnan(dirs_sparse_noco)],(AZ,RAD),method='linear')
    dirs_noco = interp_borders(AZ,RAD,dirs_noco,axis=1)
    dirs_for_uv_noco = dirs_sparse_noco.copy()
    dirs_for_uv_noco[dirs_for_uv_noco<0]+=np.pi

    u_theta_sp_noco,u_r_sp_noco = dirs_theta_sign*np.cos(np.abs(dirs_for_uv_noco)),-np.sign(LAT.mean())*dirs_theta_sign*np.sin(np.abs(dirs_for_uv_noco))

    u_theta_noco = interp.griddata((AZ[~np.isnan(u_theta_sp)],RAD[~np.isnan(u_theta_sp)]),u_theta_sp[~np.isnan(u_theta_sp)],(AZ,RAD),method='linear')
    u_r_noco = interp.griddata((AZ[~np.isnan(u_r_sp)],RAD[~np.isnan(u_r_sp)]),u_r_sp[~np.isnan(u_r_sp)],(AZ,RAD),method='linear')

    u_theta_noco = interp_borders(AZ,RAD,u_theta,axis=1)
    u_r_noco = interp_borders(AZ,RAD,u_r,axis=1)
    
    return dirs,signs,dirs_for_uv,dirs_noco,dirs_for_uv_noco,u_theta,u_r,u_theta_noco,u_r_noco

def tracer_tracking(x,y,lon,lat,u,v,ws,xs=[],ys=[],r_start=[],lon_start=[],lat_start=[],theta_start='east',dt=20,dh=24,v_stokes=0.,order=3,retro=False):

    uu_dat=u
    vv_dat=v

    uu_dat.mask[np.isnan(uu_dat)]=1
    vv_dat.mask[np.isnan(vv_dat)]=1

    uu_new=uu_dat
    vv_new=vv_dat

    ut=u.copy()
    vt=v.copy()

    R=6378137.0

    rat=np.pi/180.0

    deg=111358.575 # m/deg along meridians    

    deghav=np.zeros((np.size(y,0)))

    deltaxy=0.01

    minlat=np.min(np.abs(lat))

    # At latitude fixed, distance for 1 degree in longitude -> m/deg
    for i in range(0,np.size(y,0)): # deghv units: m/deg -> u and v in deg/s:
        deghav[i]=2.0*R*np.arcsin(np.sqrt(np.cos((minlat+(i-1)*deltaxy)*rat)*np.cos((minlat+(i-1)*deltaxy)*rat)                                      *np.sin(rat/2.0)*np.sin(rat/2.0)))

    vt=vt/deg # deg/s
    
    for i in range(1,np.size(y,0)):
        ut[i]=ut[i]/deghav[i] # deg/s
    
    radmax = np.array([np.max(np.where(ws[:,k].mask==False)[0]) for k in range(0,np.shape(ws)[1])]).min()
    if r_start==[]:
        r_start = radmax
    if theta_start=='east':
        theta_start = lon[radmax].argmax()
    elif theta_start=='west':
        theta_start = lon[radmax].argmin()
    elif theta_start=='north':
        theta_start = lat[radmax].argmax()
    elif theta_start=='south':
        theta_start = lat[radmax].argmin()
    
    if xs==[]:
        xs=r_start-10
    if ys==[]:
        ys=theta_start
    
    x_start,y_start = xs,ys

    numiter=int(dh*3600/dt)
    
    if lon_start==[]:
        loni = lon[x_start,y_start]
        lati = lat[x_start,y_start]
    else:
        loni = lon_start
        lati = lat_start

    lon_t=np.zeros((numiter,np.size(loni)))
    lat_t=np.zeros((numiter,np.size(lati)))

    upt=np.zeros((numiter,np.size(loni)))
    vpt=np.zeros((numiter,np.size(lati)))

    [lon_t[1] ,lat_t[1]]=[loni, lati]

    lon_taux=np.squeeze(lon_t[1])
    lat_taux=np.squeeze(lat_t[1])

    ui_aux1=ut
    vi_aux1=vt

    inds = np.where((x>=lon_taux.min()-1)&(x<=lon_taux.max()+1)&(y>=lat_taux.min()-1)&(y<=lat_taux.max()+1)&(ut.mask==False))
    upt[0]=interp.griddata((x[inds],y[inds]),ui_aux1[inds],(lon_taux,lat_taux),'nearest')
    vpt[0]=interp.griddata((x[inds],y[inds]),ui_aux1[inds],(lon_taux,lat_taux),'nearest')

    ui_aux2=ui_aux1
    vi_aux2=vi_aux1
    umid=ut
    vmid=vt
    dr = 0.1
    lon0,lat0 = lon[0,0],lat[0,0]
    v_stokes = v_stokes/deg
    
    for time in np.arange(0,numiter):
        # add constant radial displacement at each time
        theta = np.arctan((lat_taux-lat0)/(lon_taux-lon0))
        dlo = -v_stokes*dt*np.cos(theta)*np.sign(lon_taux-lon0)
        dla = -v_stokes*dt*np.sin(theta)*np.sign(lon_taux-lon0)
        inds = np.where((x>=lon_taux.min()-0.1)&(x<=lon_taux.max()+0.1)&(y>=lat_taux.min()-0.1)&(y<=lat_taux.max()+0.1)&(ut.mask==False))
        if len(inds[0])>0:
            if order==3:
                a1=dt*interp.griddata((x[inds],y[inds]),ui_aux1[inds],(lon_taux,lat_taux),'nearest')
                b1=dt*interp.griddata((x[inds],y[inds]),vi_aux1[inds],(lon_taux,lat_taux),'nearest')
                a2=dt*interp.griddata((x[inds],y[inds]),umid[inds],(lon_taux+a1/2.0,lat_taux+b1/2.0),'nearest')
                b2=dt*interp.griddata((x[inds],y[inds]),vmid[inds],(lon_taux+a1/2.0,lat_taux+b1/2.0),'nearest')

                a3=dt*interp.griddata((x[inds],y[inds]),umid[inds],(lon_taux+a2/2.0,lat_taux+b2/2.0),'nearest')
                b3=dt*interp.griddata((x[inds],y[inds]),vmid[inds],(lon_taux+a2/2.0,lat_taux+b2/2.0),'nearest')

                a4=dt*interp.griddata((x[inds],y[inds]),ui_aux2[inds],(lon_taux+a3,lat_taux+b3),'nearest')
                b4=dt*interp.griddata((x[inds],y[inds]),vi_aux2[inds],(lon_taux+a3,lat_taux+b3),'nearest')

                if retro==False:
                    lon_taux=lon_taux+(a1+2.0*a2+2.0*a3+a4)/6.0+dlo
                    lat_taux=lat_taux+(b1+2.0*b2+2.0*b3+b4)/6.0+dla
                else:
                    lon_taux=lon_taux-(a1+2.0*a2+2.0*a3+a4)/6.0+dlo
                    lat_taux=lat_taux-(b1+2.0*b2+2.0*b3+b4)/6.0+dla
            elif order==2:
                a1=dt*interp.griddata((x[inds],y[inds]),ui_aux1[inds],(lon_taux,lat_taux),'nearest')
                b1=dt*interp.griddata((x[inds],y[inds]),vi_aux1[inds],(lon_taux,lat_taux),'nearest')
                a2=dt*interp.griddata((x[inds],y[inds]),umid[inds],(lon_taux+a1/2.0,lat_taux+b1/2.0),'nearest')
                b2=dt*interp.griddata((x[inds],y[inds]),vmid[inds],(lon_taux+a1/2.0,lat_taux+b1/2.0),'nearest')

                a3=dt*interp.griddata((x[inds],y[inds]),umid[inds],(lon_taux+a2/2.0,lat_taux+b2/2.0),'nearest')
                b3=dt*interp.griddata((x[inds],y[inds]),vmid[inds],(lon_taux+a2/2.0,lat_taux+b2/2.0),'nearest')


                if retro==False:
                    lon_taux=lon_taux+(a1+2.0*a2+a3)/4.0+dlo
                    lat_taux=lat_taux+(b1+2.0*b2+b3)/4.0+dla
                else:
                    lon_taux=lon_taux-(a1+2.0*a2+a3)/4.0+dlo
                    lat_taux=lat_taux-(b1+2.0*b2+b3)/4.0+dla
            
            lon_t[time]=lon_taux.ravel()
            lat_t[time]=lat_taux.ravel()
            upt[time]=interp.griddata((x[inds],y[inds]),ui_aux2[inds],(lon_taux,lat_taux),'nearest')
            vpt[time]=interp.griddata((x[inds],y[inds]),vi_aux2[inds],(lon_taux,lat_taux),'nearest')
        else:
            lon_t[time::]=lon_taux*np.nan
            lat_t[time::]=lon_taux*np.nan
            upt[time::]=lon_taux*np.nan
            vpt[time::]=lon_taux*np.nan
            break
    return {'lons_tr':lon_t,'lats_tr':lat_t,'u_tr':upt,'v_tr':vpt}
