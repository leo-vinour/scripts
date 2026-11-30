#!/usr/bin/env python
# coding: utf-8

# In[1]:

import netCDF4 as nc4
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

import shapely.geometry as shp
import scipy as scp
import scipy.signal as signal
import scipy.interpolate as interp
from scipy.spatial import ConvexHull, Delaunay
from plotly import __version__
#%matplotlib inline
from ipywidgets import interactive, HBox, VBox, widgets, Layout
import json
import plotly.offline as pyo
import plotly.tools as tls
import plotly.graph_objs as go
from plotly.tools import FigureFactory as ff
import plotly.plotly as py
from plotly.offline import download_plotlyjs, init_notebook_mode, plot, iplot
init_notebook_mode(connected=True)

import colormap
import tkinter as tk
import tkMessageBox as tkm

import pandas as pd



### function tonan_outliers : sets outliers to NaN ###

def tonan_outliers(data,**kwargs):
    m = kwargs.get('m',2)
    sliding = kwargs.get('sliding_bool',False)
    if sliding==False:
        data = data.copy()
        difference = np.abs(data - np.nanmedian(data))
        median_difference = np.nanmedian(difference)
        if median_difference == 0:
            s = 0
        else:
            s = difference / float(median_difference)
        mask = s > m
        data[mask] = np.nan
    else:
        data = data.copy()
        for inds in sliding_window(data,**kwargs):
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

### function open_SAR_image : open netCDF file and extract variables ###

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
    
    # additional steps to manage longitude anomalies in some files #
    
    if len(np.where(np.isnan(lon))[0])>0:
        windspd.mask[np.where(np.isnan(lon))]=True
        lon[np.where(np.isnan(lon))] = np.nanmin(lon)
        lat[np.where(np.isnan(lat))] = np.nanmin(lat)
    nc.close()
    nanlon = tonan_outliers(np.gradient(lon,axis=0)**2+np.gradient(lon,axis=1)**2,m=10)
    if len(np.where(np.isnan(nanlon)==1)[0])>0:
        lon = interp.griddata((np.indices(np.shape(lon))[0][~np.isnan(nanlon)].ravel(),np.indices(np.shape(lon))[1][~np.isnan(nanlon)].ravel()),lon[~np.isnan(nanlon)].ravel(),                                           (np.indices(np.shape(lon))[0],np.indices(np.shape(lon))[1]),'nearest')
        lat = interp.griddata((np.indices(np.shape(lat))[0][~np.isnan(nanlon)].ravel(),np.indices(np.shape(lat))[1][~np.isnan(nanlon)].ravel()),lat[~np.isnan(nanlon)].ravel(),                                           (np.indices(np.shape(lat))[0],np.indices(np.shape(lat))[1]),'nearest')
    return lon,lat,windspd,winddir,nrcs,nd,FB_2,F_3

### function dist_km2deg : convert distance from kilometers to degrees ###

def dist_km2deg(lon_ref,lat_ref,dkm):
    
    """
    Approximate conversion km distance to degrees distance by finding the closest point at the same latitude as a reference point with a
    precision of 0.001 degree
    """
    
    dist_degs = np.arange(0,float(dkm)*3/100,0.001)
    dist_degrees = dist_degs[np.abs(dkm-haversine(lon_ref,lat_ref,lon_ref+dist_degs*0,lat_ref+dist_degs)).argmin()]
    
    return dist_degrees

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

def interp_nan(sig):

    inds_nan = np.arange(0,len(sig))
    sig_int = interp.griddata(inds_nan[~np.isnan(sig)],sig[~np.isnan(sig)],inds_nan,'linear')
    sig = interp.griddata(inds_nan[~np.isnan(sig_int)],sig_int[~np.isnan(sig_int)],inds_nan,'nearest')
    return sig


# In[2]:


### make color map inputting list of python color names ###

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

def TC_loc(event):
    if event.keysym=='S':
        scatter.on_click(selection_pnt)
        text.insert(tk.END,'Coordinates : ('+'%.3f' %(eye_pos[0])+', '+'%.3f' %(eye_pos[1])+')')
        text.insert(tk.END, 'Press Enter to Confirm or Maj+c to Cancel\n' % (event.char, ))
    return()
def confirm_pos(event):
    if event.keysym=='Return':
        text.insert(tk.END,'Eye Center Position : '+'%.3f' %(eye_pos[0])+', '+'%.3f' %(eye_pos[1])+')')
    elif event.keysym=='C':
        text.delete(1,-1)
    return()


# In[3]:


def selection_pnt(trace,points,selector):
    if len(eye_pos)==0:
        eye_first_guess = [trace['x'][points.point_inds],trace['y'][points.point_inds]]
        print('Coordinates : ('+'%.3f' %(eye_first_guess[0])+', '+'%.3f' %(eye_first_guess[1])+')')
        root=tk.Tk()
        box = tkm.askyesno('Eye Location','Do you confirm eye location ?')
        if not box:
            print ('CLICK AGAIN')
        else:
            confirm_eye_loc=1
            eye_pos.append(eye_first_guess)
            print('Eye coordinates : ('+'%.3f' %(eye_pos[0][0])+', '+'%.3f' %(eye_pos[0][1])+')')
            print('CLICK ON HIGH WIND AREA TO COMPUTE RMW')
        root.destroy()
    else:
        hw_first_guess = [trace['x'][points.point_inds],trace['y'][points.point_inds]]
        rmw_first_guess = haversine(hw_first_guess[0],hw_first_guess[1],eye_pos[0][0],eye_pos[0][1])[0]
        print('Coordinates : ('+'%.3f' %(hw_first_guess[0])+', '+'%.3f' %(hw_first_guess[1])+')'+'\n'+             'RMW Guess = '+str(rmw_first_guess)+' km')
        root=tk.Tk()
        box = tkm.askyesno('Hiwh Wind area','RMW guess : '+str(rmw_first_guess)+' km'+'\n'+'Do you confirm high wind area location ?')
        if not box:
            print('CLICK AGAIN')
        else:
            confirm_eye_loc=1
            RMW.append(rmw_first_guess)
            print('RMW : '+str(rmw_first_guess)+' km')
            print('EYE POSITION AND RMW PROCESSED')
        root.destroy()


# In[4]:
def rmv_outside_field(lon,lat,lon2,lat2,var):
    hull = ConvexHull(np.transpose([lon.ravel(),lat.ravel()]))
    poly = shp.Polygon(hull.points[hull.vertices])
    for i in range(0,np.shape(lon2)[0]):
        for j in range(0,np.shape(lon2)[1]):
            if poly.contains(shp.Point(lon2[i,j],lat2[i,j]))==False:
                var.mask[i,j]=True
    return var

def cart2pol(rad,az,x_c,y_c,xx,yy,var,method='nearest'):
    if type(var) != np.ma.MaskedArray:
        var = np.ma.array(var)
        var.mask = var*0
    x_pol = []
    y_pol = []
    var_pol = []
    for r in rad:
        thetar = az*np.pi/180.
        x_pol.append(x_c+r*np.cos(thetar))
        y_pol.append(y_c+r*np.sin(thetar))
    x_pol = np.array(x_pol)
    y_pol = np.array(y_pol)
    var_pol = interp.griddata((xx.ravel(),yy.ravel()),var.ravel(),(x_pol,y_pol),method)
    var_pol = rmv_outside_field(xx,yy,x_pol,y_pol,var_pol)
    var_pol.mask[np.isnan(var_pol)]=True
    return x_pol,y_pol,var_pol


def cart2pol_sar(r_vect,theta_vect,x_c,y_c,xx,yy,variables,method='nearest',redo=0):

    vars_pol = []
    for var in variables:
        lon_pol,lat_pol,var_pol = cart2pol(r_vect,theta_vect,x_c,y_c,xx,yy,var,method=method)
        vars_pol.append(var_pol)

    return lon_pol,lat_pol,vars_pol


def extract_waveN_fields(radius,azim,lon_pol,lat_pol,windspd_pol,lon_eye,lat_eye,RMW,ncfl):

    """ This function performs Bessel decomposition (i.e. cylindrical Fourier decomposition) of TC wind field and extracts the different wavenumber components and the
    associated explained variance. \n\nINPUTS : \nradius vector (radius), azimuth vector (azim), polar coordinates (lon_pol,lat_pol),
    polar wind projection (windspd_pol), eye position (lon_eye,lat_eye), TC propaction direction (dir_trck),
    output path for saving figures (outpath), image ID (safe), option for recomputing (redo)\n\nOUTPUTS : \nspectral amplitude distribution for each radius  value 
    (powers_rad : array of shape [len(radius),len(azim)/2]),spectral phase distribution for each radius value (angles_rad : array of shape=shape(powers_rad) """

    hull = ConvexHull(np.transpose([lon_pol[windspd_pol.mask==False].ravel(),lat_pol[windspd_pol.mask==False].ravel()]))
    poly = shp.Polygon(hull.points[hull.vertices])
    dist_eye_vertices = []
    for ii in range(0,len(poly.exterior.xy[0])-1):
        dist_eye_vertices.append(dist_pnt_line(lon_eye,lat_eye,(poly.exterior.xy[0][ii],poly.exterior.xy[1][ii]),(poly.exterior.xy[0][ii+1],poly.exterior.xy[1][ii+1])))
    dist_eye_border = np.min(dist_eye_vertices)
    windspd_pol = windspd_pol[radius<dist_eye_border]
    lon_pol = lon_pol[radius<dist_eye_border]
    lat_pol = lat_pol[radius<dist_eye_border]
    radius = radius[radius<dist_eye_border]
    xx,yy = poly.exterior.xy
    windspd_pol_cmpnts = []
    means_by_radii = []
    windspd_pol_smth_nonan = []
    powers_rad = []
    angles_rad = []
    i_rmaxwnd = np.where(windspd_pol==np.max(windspd_pol))[0][0]
    for r in range(0,len(radius)):
        windspd_r = windspd_pol[r].data
        windspd_r[windspd_pol[r].mask==True]=np.nan
        mean_r = np.nanmean(windspd_r)

        windspd_r = interp_nan(windspd_r)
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
    powers_rad = np.ma.array(powers_rad)
    powers_rad.mask = powers_rad*0
    powers_rad.mask[radius<radius[i_rmaxwnd]] = 1
    angles_rad = np.array(angles_rad)
    windspd_pol_cmpnts = np.transpose(np.array(windspd_pol_cmpnts),(2,0,1))
    windspd_pol_cmpnts_msk = []
    for ii in range(0,len(windspd_pol_cmpnts)):
        windspd_pol_cmpnts_ii = np.ma.array(windspd_pol_cmpnts[ii].copy())
        #windspd_pol_cmpnts_ii.mask = windspd_pol.mask
        windspd_pol_cmpnts_msk.append(np.real(windspd_pol_cmpnts_ii))
    windspd_pol_cmpnts_msk = np.ma.array(windspd_pol_cmpnts_msk)
    mpl.rc('xtick', labelsize=10)
    mpl.rc('ytick', labelsize=10)
    RAD = haversine(lon_eye,lat_eye,lon_pol,lat_pol)
    AZ = np.tile(azim,(len(radius),1))
    x_ct = RAD/RMW*np.cos(AZ*np.pi/180)
    y_ct = RAD/RMW*np.sin(AZ*np.pi/180)
    
    return RAD,AZ,x_ct,y_ct,powers_rad,angles_rad,windspd_pol_cmpnts_msk


# In[5]:

def dist_pnt_line(x0,y0,P1,P2):
    x1,y1=P1
    x2,y2=P2
    dist = np.abs((x2-x1)*(y1-y0) - (x1-x0)*(y2-y1)) / np.sqrt(np.square(x2-x1) + np.square(y2-y1))
    return dist


def plot_WNs(WN_0,WN_1,windspd_pol_cmpnts_msk,powers_rad,x_ct,y_ct,RMW,RMW_range=5):

    cm_cyc = make_cmap(['k','darkslategrey','teal','darkturquoise',
                        'turquoise','paleturquoise','lightcyan','azure','ivory','gold','darkorange','orangered','firebrick','m','magenta'])


    windspd_pol_cmpnts = windspd_pol_cmpnts_msk[0:180]

    fig, ax = plt.subplots(figsize=(10,10),sharex=True,sharey=True)
    gs = mpl.gridspec.GridSpec(nrows=5, ncols=1)
    plt.axis('off')
    ax1 = fig.add_subplot(gs[0:4])
    ax1.set_title('WN '+str(WN_0)+'-'+str(WN_1))
    wind = np.sum(windspd_pol_cmpnts_msk[WN_0:WN_1],axis=0)
    levels = np.linspace(np.min(wind),np.max(wind),50)
    wndfield = ax1.contourf(x_ct,y_ct,wind,int(np.floor((np.max(wind)-np.min(wind)))),vmin=np.min(wind),                           vmax=np.max(wind),levels=levels,cmap=cm_cyc
                           ,zorder=1)
    ax1.contour(x_ct,y_ct,wind,10,colors='dimgrey',linewidths=0.2,zorder=2)
    #ax1.annotate('Mean percentage of \nexplained variance \nfor r>RMW : '+'%.2f' \
    #            %(np.ma.mean([powers_rad[jj,WN_0:WN_1]/np.ma.sum(powers_rad[jj])*100 for jj in range(0,len(powers_rad))])),xy=(0.96, 0.96), \
    #            xycoords='axes fraction',ha='right',va='top',bbox=dict(fc='white',alpha=0.8))
    #ax.arrow(0,0,5*np.cos(dir_trck),5*np.sin(dir_trck),head_width=0.4,head_length=1.5,facecolor='k')
    circle = mpl.patches.Circle((0,0),1,ls='--',lw=2,color='k',fill=False)
    ax1.add_patch(circle)
    ax1.set_xlim(left=-RMW_range,right=RMW_range)
    ax1.set_ylim(bottom=-RMW_range,top=RMW_range)
    ax1.set_xlabel('Radius/RMW')
    ax1.set_ylabel('Radius/RMW')
    plt.axis('equal')
    divider = make_axes_locatable(ax1)
    cax = divider.append_axes("right", size = "2%", pad=0.1)
    ticks_cbar = np.linspace(np.min(wind),np.max(wind),10)
    cbar = mpl.colorbar.Colorbar(cax,wndfield,ticks=ticks_cbar)
    #cbar.set_ticklabels(['%.2f' %(ii) for ii in windvals])
    cbar.ax.set_ylabel('Wind Speed (m/s)')

    ax2 = fig.add_subplot(gs[4:5])
    ax2.set_title('Mean Radial Percentage of Explained Variance')
    ax2.plot(np.arange(0,len(powers_rad)),
             np.ma.sum(powers_rad[:,WN_0:WN_1],axis=1)/np.ma.sum(powers_rad,axis=1)*100)
    ax2.set_xlabel('Radius/RMW')
    ax2.set_ylabel('% of explained variance')
    ax2.set_xlim(right=RMW_range)
    plt.grid(True)
    plt.tight_layout()


# In[ ]:

