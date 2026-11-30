#!/usr/bin/env python
# coding: utf-8

# In[8]:


import numpy as np

def lognorm(y,flog=10):
    return np.sign(y)*(np.log(np.abs(y)*flog+1)/np.log(flog+1))

def lognorm_r(yl,flog=10):
    return np.sign(yl)*(np.exp(np.abs(yl)*np.log(flog+1))-1)/flog

def willoughby2006(r,Rmax,Vmax,Vmin,X1,n):
    # r : radius from center in km #
    # Rmax, Vmax : km, m.s-1 #
    # Vmin,X1,n : take from regression #
    # X1 = 
    rkm = r
    Rmaxkm = Rmax
    V = r * 0.
    Vinf = (Vmax - Vmin) * ((rkm / Rmaxkm) ** n) + Vmin
    Vsup = (Vmax-Vmin) * np.exp((-1.) * ((rkm - Rmaxkm) / X1)) + Vmin
    V[r <=Rmax] = Vinf[r <=Rmax]
    V[r > Rmax] = Vsup[r > Rmax]
    V[np.isnan(V)] = 0.

    return V

# paramètres de régression : Vmax, Rmax, Lat #
r=np.arange(0,500)
Vmax,Rmax,Lat = 60,20,14

lRmax = np.log(Rmax+1.)
log_lRmax = lognorm(lRmax)
aLat = np.abs(Lat)

coefs_X1 = np.array([-6.76185606e-01, -4.26222529e-03,  2.43920061e+00,  2.16848930e-03])
coefs_n = np.array([ 0.50059178,  0.00938338,  0.09585347, -0.00068845])
coefs_Vmin = np.array([ 35.32295299,   0.1158487 , -21.55613096,   0.09711043])

X1 = lognorm_r(coefs_X1[0]+np.sum([coefs_X1[1::]*[Vmax,log_lRmax,aLat]]))
n = lognorm_r(coefs_n[0]+np.sum([coefs_n[1::]*[Vmax,log_lRmax,aLat]]))
Vmin = coefs_Vmin[0]+np.sum([coefs_Vmin[1::]*[Vmax,log_lRmax,aLat]])

V_willoughby = willoughby2006(r,Rmax,Vmax,Vmin,X1,n)

