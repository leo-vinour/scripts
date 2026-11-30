#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Feb  6 10:44:52 2023

@author: lvinour
"""
import xarray as xr
import numpy as np
import os
import glob
import numpy as np
#import netCDF4 as nc4
import datetime
import sys
from mpl_toolkits.basemap import Basemap

def subsamp_d3D(dxar,z=0,zvect=[]):
    if type(z)==np.int:
        return dxar.isel(isobaricInhPa=z)
    else:
        return dxar.isel(isobaricInhPa=np.abs(zvect-z).argmin())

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

def cmp_intrate(vmaxs,dates):
    return vmaxs.differentiate(coord='t')/((dates-dates.isel(t=0)).astype(float)*10**(-9)/(24*3600)).differentiate(coord='t')

def cmp_trackdir(lons,lats):
    return ((np.arctan(lats.differentiate('t')/lons.differentiate('t'))+np.sign(lons.differentiate('t'))*np.pi)*180./np.pi)

def tsmt(ds,varlist,dt=1):
    for kv in range(0,len(varlist)):
        ds[varlist[kv]+"_smt"] = xr.concat([ds[varlist[kv]].roll(t=dti) for dti in range(-dt,dt+1)],dim="dt").sum("dt")/(2*dt+1)
    return ds

def annotated_curve(x,y,annot,fig,ax,idx=0.7,npts=0.05,**kwargs):
    #idx,npts = int(kidx*len(x)),int(knpts*len(x))
    ax.plot(x,y,**kwargs['kwargs_plot'])

    # >> Compute angle for text
    # --> get width and height of axes in physical units (pts)
    bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    width, height = bbox.width, bbox.height

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()

    # --> compute scaling from data units to physical units
    scale_x = width / (xlim[1] - xlim[0])
    scale_y = height / (ylim[1] - ylim[0])

    # --> compute and plot angle
    angle_rad = np.arctan2(float((y.isel(r=idx+npts) - y.isel(r=idx-npts))*scale_y),float((x.isel(r=idx+npts) - x.isel(r=idx-npts))*scale_x))

    angle = np.degrees(angle_rad)
    ax.text(x[idx], y[idx], annot, ha='center', va='center', rotation=angle,**kwargs['kwargs_text'])

def extend_mask(msk,nm=3,xdim="x",ydim="y"):
    rolls = np.array([[0,0,1,-1,1,1,-1,-1],[1,-1,0,0,1,-1,1,-1]]).transpose()*nm
    for kr in range(0,len(rolls)):
        msk = msk+msk.roll({xdim:rolls[kr][0],ydim:rolls[kr][1]})
    msk = msk.where(msk==0,1)
    return msk

def get_info(fl_trk,date):
    txt = open(fl_trk)
    lines = txt.readlines()
    lines = np.array(lines)[np.where(np.array([ln.split(', ')[11] for ln in lines]).astype('float')==34.)[0]]
    dates_trk = np.array([datetime.datetime.strptime(ln.split(', ')[2],'%Y%m%d%H')+datetime.timedelta(hours=float(ln.split(', ')[5])) for ln in lines])
    bas = lines[0].split(',')[0]
    vmaxs = np.array([tk.split(', ')[8] for tk in lines],dtype=np.float64)/1.944
    lons = np.array([float(ln.split(', ')[7][0:-1])*0.1 for ln in lines])
    if (lines[0].split(', ')[7][-1]=='W'):
        lons = -lons
    lats = np.array([float(ln.split(', ')[6][0:-1])*0.1 for ln in lines])
    if (lines[0].split(', ')[6][-1]=='S'):
        lats = -lats
    info = xr.Dataset({'basin':bas,'vmax':('t',vmaxs),'lon':('t',lons),'lat':('t',lats),'date':('t',dates_trk)})
    dirs = cmp_trackdir(info.lon,info.lat)
    dirs[dirs<-180]+=360
    dirs[dirs>180]-=360
    dirs = dirs.interpolate_na(dim='t')
    info['dir'] = ('t',dirs.data)
    intrate = cmp_intrate(info.vmax,info.date)
    info['intrate'] = ('t',intrate.data)
    return info.isel(t=np.abs(info.date-date.data).argmin())

def cmp_len(xdat):
    return xr.broadcast(xr.DataArray([xdat.dims['t']]),xdat)[0].isel(r=0,m=0,dim_0=0)

def xrconcat(dsx,dim='t',lenmax=10):
    dscc = []
    for k in range(0,int(len(dsx)/lenmax+1)):
        dscc.append(xr.concat(dsx[k:int(min(len(dsx),k+lenmax))],dim='t'))
    return dscc
   
def get_2D_fields(fl,zsel=0):
    
    """ This function extracts the 2D HWRF variables at the chosen level or altitude zsel (integer=level, float=altitude in m) from a 3D grib file, returning an xarray dataset """
    print('Processing '+fl)
    vlist = ['u','v','w','absv','gh']
    ds_sf = xr.open_dataset(fl,engine='cfgrib',filter_by_keys={'typeOfLevel': 'surface','stepType':'instant'})
    ds_3D = xr.open_dataset(fl,engine='cfgrib',filter_by_keys={'typeOfLevel': 'isobaricInhPa'})[vlist]

    z3D = ds_3D.variables['gh'].values/9.81
    zvect = z3D.mean(axis=1).mean(axis=1)

    ds_3D_surf = subsamp_d3D(ds_3D,z=zsel)
    if 'prate' in np.array(list(ds_sf.keys())):
        vlist_s = ['sp','prate','sr','elon','nlat','lsm']
        ds_surf = ds_sf[vlist_s]
    else:
        vlist_s = ['sp','sr','elon','nlat','lsm']
        ds_surf = ds_sf[vlist_s]
        ds_surf['prate'] = (list(dict(ds_surf.dims).keys()), ds_surf['sp'].data*np.nan, \
        {'standard_name':'Precipitation Rate','GRIB_shortName':'PRATE','long_name':'Precipitation rate','units':'mm/hr'})

    ds_all = xr.merge([ds_3D_surf,ds_surf])

    x = np.arange(0,ds_surf.dims['longitude'])
    y = np.arange(0,ds_surf.dims['latitude'])
    if ds_all.longitude.argmax()==0:
        x = x[::-1]
    if ds_all.latitude.argmax()==0:
        y = y[::-1]

    #ds_all = ds_all.reset_index(('longitude', 'latitude'))
    #ds_all = ds_all.rename({'longitude': 'x', 'latitude': 'y'})
    ds_all = ds_all.assign_coords({'longitude':ds_all.longitude,'latitude':ds_all.latitude,'x': x, 'y': y})
    for ky in list(ds_all.keys()):
        if not (ky in ['lsm','elon','nlat']):
            ds_all[ky].values=np.ma.array(ds_all[ky].values,mask=ds_all['lsm'].values)

    ds_new = xr.Dataset()

    keys = ["u","v","w","absv","gh","sp","prate","sr","elon","nlat","lsm"]
    newkeys = ["U","V","W","VORT","HGEO","PSFC","PRECIP_RATE","Z0","LON","LAT","LANDMASK"]
    attrskeys = ["name","shortname","long_name","units"]
    attrskeysgrb = ["standard_name","GRIB_shortName","long_name","units"]

    for k in range(0,len(newkeys)):
        ds_new[newkeys[k]] = (('y','x'),ds_all[keys[k]].data,dict(zip(attrskeys,[ds_all[keys[k]].attrs[ak] for ak in attrskeysgrb])))

    ds_new = ds_new.assign_coords({'x':x,'y':y})
    
    return ds_new

def rb2ll(dis: np.ndarray,
          bearing: np.ndarray,
          lon1: np.ndarray,
          lat1: np.ndarray):
    """
    From range, bearing compute latitude, longitude .
    INPUTS:
    lon1, lat1: longitude, latitude of starting point (deg).
    dis: distance to point of interest in kilometers.
    bearing :azimuth to point of interest (degrees).

    OUTPUTS:
    lon2, lat: longitude, latitude of point of interest (deg).
    """
    
    EARTH_RADIUS = 6371
    
    lat1 = np.deg2rad(lat1)
    lon1 = np.deg2rad(lon1)
    bearing = np.deg2rad(bearing)
    dis = dis / EARTH_RADIUS
    inside_arcsin = (np.sin(lat1) * np.cos(dis)
            + np.cos(lat1) * np.sin(dis) * np.cos(bearing))
    inside_arcsin = inside_arcsin.clip(min=-1, max=1)
    lat2 = np.arcsin(inside_arcsin)
    lon2 = (lon1 + np.arctan2(np.sin(bearing) * np.sin(dis) * np.cos(lat1),
                              np.cos(dis) - np.sin(lat1) * np.sin(lat2)))

    lat2 = np.rad2deg(lat2)
    lon2 = np.rad2deg(lon2)

    return lon2, lat2

def get_center_loc(ds,uvar="U",vvar="U"):
    
    lon_coords = ds.LON.isel(y=0).astype(np.float64)
    lat_coords = ds.LAT.isel(x=0).astype(np.float64)
    theta_find_center = xr.DataArray(np.arange(0,360,15), dims='theta_c')
    ds = ds.assign_coords({'x': lon_coords, 'y': lat_coords})

    ds = ds.isel(x=np.arange(int(ds.dims['x']/2-ds.dims['x']/4),int(ds.dims['x']/2+ds.dims['x']/4)),\
                y=np.arange(int(ds.dims['y']/2-ds.dims['y']/4),int(ds.dims['y']/2+ds.dims['y']/4)))
    # Compute center first guess as maximum wind location #
    centerloc = (ds[uvar]**2+ds[vvar]**2).rolling(x=40,y=40).mean().argmax()
    ds_center_fg = ds.stack(xc=('x','y')).isel(xc=centerloc)
    coar = 2

    # Set radii of circles for cost function computation (km) #
    rrs = xr.DataArray(np.array([20,30,40,50,75,100]),dims='rrs_c')
    lons_center = np.zeros(len(rrs))
    lats_center = np.zeros(len(rrs))

    # Define circles locations using rb2ll function #
    lon_circles, lat_circles = rb2ll(rrs, theta_find_center, ds.x, ds.y)

    # Compute circles on every point of the grid #
    U10_interp_circles = xr.concat([ds[uvar].astype(np.float64).interp(x=lon_circles.isel(rrs_c=rr), y=lat_circles.isel(rrs_c=rr))\
                                    for rr in range(0,lon_circles.shape[2])],'rrs_c')
    V10_interp_circles = xr.concat([ds[vvar].astype(np.float64).interp(x=lon_circles.isel(rrs_c=rr), y=lat_circles.isel(rrs_c=rr))\
                                    for rr in range(0,lon_circles.shape[2])],'rrs_c')

    # For every circle at each grid point, compute the cost function #
    # Cost function is defined as the sum of directions along all azimuths for a given circle around a given grid point #
    cost_function = np.abs(np.sin(np.arctan2(U10_interp_circles, V10_interp_circles) - \
                  np.deg2rad(theta_find_center))).sum('theta_c')

    # Define the second guess center positions as the locations of maximum cost function for each radius of circle #
    argmax = cost_function.argmax(('x','y'))
    lons_center = ds.isel(x=argmax['x']).x
    lats_center = ds.isel(y=argmax['y']).y
    ds2 = xr.Dataset()
    ds['LONS_CENTER'] = lons_center
    ds['LATS_CENTER'] = lats_center

    # Refine the procedure by recomputing the cost function with more circles (ten circles, every 20km radius) #

    rrs2 = xr.DataArray(np.arange(10,200,10),dims='rrs_c2')
    theta_find_center = xr.DataArray(np.arange(0,360,2), dims='theta_c')

    lon_circles, lat_circles = rb2ll(rrs2, theta_find_center, ds.LONS_CENTER, ds.LATS_CENTER)

    U10_interp_circles = ds[uvar].astype(np.float64).interp(x=lon_circles, y=lat_circles)
    V10_interp_circles = ds[vvar].astype(np.float64).interp(x=lon_circles, y=lat_circles)

    cf = np.abs(np.sin(np.arctan2(U10_interp_circles, V10_interp_circles) - \
                  np.deg2rad(theta_find_center))).sum('theta_c')

    # Final position corresponds to the location where the mean cost function around all circles is minimal #

    ds['lonc'] = ds.LONS_CENTER.isel(rrs_c = cf.mean(dim='rrs_c2').argmax())
    ds['latc'] = ds.LATS_CENTER.isel(rrs_c = cf.mean(dim='rrs_c2').argmax())
    ds = ds.expand_dims('t')
    
    return ds

def polar_proj(ds,dir_trck=0):

    radius = xr.DataArray(np.arange(0,500.,1),dims='r',attrs={"units":"km","long_name":"Radius from Center"})
    theta = xr.DataArray(np.arange(0,360,1)+dir_trck,dims='az',attrs={"units":"degrees north from track direction","long_name":"Azimuth from track direction"})

    xcp,ycp = radius*np.cos(theta*np.pi/180.),radius*np.sin(theta*np.pi/180.)

    xcpi,ycpi = (np.sign(ds.LON-ds.lonc)*haversine(ds.LON,ds.LAT*0+ds.latc,ds.lonc,ds.latc)),\
                (np.sign(ds.LAT-ds.latc)*haversine(ds.LON*0+ds.lonc,ds.LAT,ds.lonc,ds.latc))

    ds['x'] = xcpi.mean('y')
    ds['y'] = ycpi.mean('x')

    ds_t_polar = ds.interp(x=xcp,y=ycp,method='nearest')

    #ds_t_polar_i = ds_t_polar.interpolate_na(dim='az',method='linear',fill_value="extrapolate")
    ds_t_polar['XKM'] = (('r','az'),ds_t_polar.x.values,{"units":"km","name":"xkm",\
                "long_name":"X distance from center (negative west,positive east)"})
    ds_t_polar['YKM'] = (('r','az'),ds_t_polar.y.values,{"units":"km","name":"ykm",\
                "long_name":"Y distance from center (negative south, positive north)"})
    ds_t_polar.drop_vars(["x","y"])
    ds_t_polar = ds_t_polar.expand_dims('t')
    
    return ds_t_polar

def def_map(lon,lat,lon_spc,lat_spc,ax=None):
    map = Basemap(projection = 'merc',llcrnrlon = np.nanmin(lon)-lon_spc,llcrnrlat = np.nanmin(lat)-lat_spc,urcrnrlon = np.nanmax(lon)+lon_spc,urcrnrlat \
                  = np.nanmax(lat)+lat_spc,resolution='l',ax=ax)
    return map


def def_map_objects(map, nb_par, nb_mer, par_spacing=None, mer_spacing=None, tickfontsize=10, bmbl=False, etopo=False, rotate_labels=0.):
    map.drawcoastlines()
    map.drawcountries()
    if (bmbl==False) & (etopo==False):
        map.drawmapboundary(fill_color='azure')
        map.fillcontinents(color='#ddaa66',lake_color='azure')
    elif bmbl != False:
        map.bluemarble()
    elif etopo!=False:
        map.etopo()
    map.drawcountries()
    if par_spacing==None:
        parallels = np.arange(np.floor(map.llcrnrlat*10+1)/10.,np.floor(map.urcrnrlat*10+1)/10.,(np.floor(map.urcrnrlat*10+1)/10.-np.floor(map.llcrnrlat*10+1)/10.)/nb_par)
    else:
        parallels = np.arange(np.floor(map.llcrnrlat)+1,np.floor(map.urcrnrlat)+1,par_spacing)
    if mer_spacing==None:
        meridians = np.arange(np.floor(map.llcrnrlon*10+1)/10.,np.floor(map.urcrnrlon*10+1)/10.,(np.floor(map.urcrnrlon*10+1)/10.-np.floor(map.llcrnrlon*10+1)/10.)/nb_mer)
    else:
        meridians = np.arange(np.floor(map.llcrnrlon)+1,np.floor(map.urcrnrlon)+1,mer_spacing)

    par_objects = map.drawparallels(parallels,labels = [1,0,0,0],fontsize = tickfontsize)
    mer_objects = map.drawmeridians(meridians,labels = [0,0,0,1],fontsize = tickfontsize)
    if rotate_labels!=0:
        for m in mer_objects:
            try:
                mer_objects[m][1][0].set_rotation(rotate_labels)
            except:
                pass
        for p in par_objects:
            try:
                par_objects[p][1][0].set_rotation(rotate_labels)
            except:
                pass


