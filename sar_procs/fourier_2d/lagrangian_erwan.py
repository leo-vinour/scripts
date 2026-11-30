#!/usr/bin/env python
# coding: utf-8

# In[ ]:

import numpy as np
import subprocess
import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/sar_procs/fcts/')
from fcts_sar_proc import open_SAR_image_l3
import scipy.interpolate as interp
import matplotlib.pyplot as plt


path_sar = '/home/datawork-cersat-public/project/shoc/dls_sar_images/cyclobs_l3/'
list_imgs = subprocess.check_output('ls '+path_sar+'*_polar.nc',shell=True).decode().split('\n')[0:-1]
fl = list_imgs[0]

sar_dict = open_SAR_image_l3(fl)

radius = np.arange(0,np.shape(sar_dict['WIND'])[0])
azim = np.arange(0,np.shape(sar_dict['WIND'])[1])
lon = sar_dict['LON']
lat = sar_dict['LAT']
ws = sar_dict['WIND']
uu = sar_dict['U']
vv = sar_dict['V']
ws.mask = np.isnan(ws)

uu_dat=uu*ws
vv_dat=vv*ws

uu_dat[np.isnan(uu_dat)]=0.0
vv_dat[np.isnan(vv_dat)]=0.0

uu_new=uu_dat
vv_new=vv_dat

x=np.arange(min(lon),max(lon),(max(lon)-min(lon))/(1000-1))
y=np.arange(min(lat),max(lat),(max(lat)-min(lat))/(1000-1))

[x , y]=np.meshgrid(x,y)

[C,I]=np.unique([lon,lat],'rows')
lo=C[:,1]
la=C[:,2]
unv=uu_new(I)
vnv=vv_new(I)

u=interp.griddata((lon.ravel(),lat.ravel()),uu_new.ravel(),(x,y),'cubic')
v=interp.griddata((lon.ravel(),lat.ravel()),vv_new.ravel(),(x,y),'cubic')

ut=u
vt=v

R=6378137.0

rat=np.pi/180.0

deg=111358.575 # m/deg along meridians    

deghav=np.zeros(1,np.size(lat,1))

deltaxy=0.01

minlat=min(np.abs(lat))

# At latitude fixed, distance for 1 degree in longitude -> m/deg
for i in range(1,np.size(lat,1)): # deghv units: m/deg -> u and v in deg/s:
    deghav[i]=2.0*R*np.arcsin(np.sqrt(np.cos((minlat+(i-1)*deltaxy)*rat)*np.cos((minlat+(i-1)*deltaxy)*rat)                                      *np.sin(rat/2.0)*np.sin(rat/2.0)))

    
vt=vt/deg # deg/s
for i in range(1,np.size(lat,1)):
    ut[i,:]=ut[i,:]/deghav[i] # deg/s

numiter=1600
dt=80

loni=np.arange(-85.5,-85,0.25)
lati=np.arange(26.5,27,0.25)

lon_t=np.zeros(numiter,np.size(lati,2),np.size(loni,2))
lat_t=np.zeros(numiter,np.size(lati,2),np.size(loni,2))

upt=np.zeros(numiter,np.size(lati,2),np.size(loni,2))
vpt=np.zeros(numiter,np.size(lati,2),np.size(loni,2))

[lon_t[1,:,:] ,lat_t[1,:,:]]=np.meshgrid(loni,lati)

lon_taux=np.squeeze(lon_t[1,:,:])
lat_taux=np.squeeze(lat_t[1,:,:])

ui_aux1=ut
vi_aux1=vt

upt[1,:,:]=interp.griddata((x.ravel(),y.ravel()),ui_aux1.ravel(),(lon_taux,lat_taux),'cubic')
vpt[1,:,:]=interp.griddata((x.ravel(),y.ravel()),vi_aux1.ravel(),(lon_taux,lat_taux),'cubic')

ui_aux2=ui_aux1
vi_aux2=vi_aux1
umid=ut
vmid=vt


for time in np.arange(1,numiter-1):
    a1=dt*interp.griddata((x.ravel(),y.ravel()),ui_aux1.ravel(),(lon_taux,lat_taux),'cubic')
    b1=dt*interp.griddata((x.ravel(),y.ravel()),vi_aux1.ravel(),(lon_taux,lat_taux),'cubic')
    a2=dt*interp.griddata((x.ravel(),y.ravel()),umid.ravel(),(lon_taux+a1/2.0,lat_taux+b1/2.0),'cubic')
    b2=dt*interp.griddata((x.ravel(),y.ravel()),vmid.ravel(),(lon_taux+a1/2.0,lat_taux+b1/2.0),'cubic')

    a3=dt*interp.griddata((x.ravel(),y.ravel()),umid.ravel(),(lon_taux+a2/2.0,lat_taux+b2/2.0),'cubic')
    b3=dt*interp.griddata((x.ravel(),y.ravel()),vmid.ravel(),(lon_taux+a2/2.0,lat_taux+b2/2.0),'cubic')
    
    a4=dt*interp.griddata((x.ravel(),y.ravel()),ui_aux2.ravel(),(lon_taux+a3,lat_taux+b3),'cubic')
    b4=dt*interp.griddata((x.ravel(),y.ravel()),vi_aux2.ravel(),(lon_taux+a3,lat_taux+b3),'cubic')
    
    lon_taux=lon_taux+(a1+2.0*a2+2.0*a3+a4)/6.0
    lat_taux=lat_taux+(b1+2.0*b2+2.0*b3+b4)/6.0

    lon_t[time+1,:,:]=lon_taux
    lat_t[time+1,:,:]=lat_taux
    upt[time+1,:,:]=interp.griddata((x.ravel(),y.ravel()),ui_aux2.ravel(),(lon_taux,lat_taux),'cubic')
    vpt[time+1,:,:]=interp.griddata((x.ravel(),y.ravel()),vi_aux2.ravel(),(lon_taux,lat_taux),'cubic')
    
plt.figure()
plt.plot(lon_t[1::,1::],lat_t[1::,1::])

 

