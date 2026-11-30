#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 13 18:05:24 2018

@author: lvinour
"""

import matplotlib.pyplot as plt
import numpy as np
import scipy as scp
from scipy import signal

lons_maxgrd = []
lats_maxgrd = []
lons_minwnd = []
lats_minwnd = []
wind_maxgrd = []
rminwnd = []
for j in range(0,len(azim)):
    windspd_azim = windspd_pol[:,j]
    if (len(np.where(windspd_azim.mask==False)[0])>0)&(not np.isnan(rmaxwnd[j])):
        minazimwnd_rmw = np.min(windspd_azim[np.where(radius<rmaxwnd[j])])
        if not np.ma.is_masked(minazimwnd_rmw):
            iwindlow = np.max(np.where((windspd_azim <= minazimwnd_rmw+0.2*(np.max(windspd_azim)-minazimwnd_rmw))&(radius<rmaxwnd[j]))[0])
            rad_minwnd = radius[iwindlow]
            lons_minwnd.append(lon_eye+rad_minwnd*np.cos(azim[j]*np.pi/180))
            lats_minwnd.append(lat_eye+rad_minwnd*np.sin(azim[j]*np.pi/180))
            rminwnd.append(rad_minwnd)
            b,a = signal.butter(1,0.05)
            windspd_azim_smth = signal.filtfilt(b,a,windspd_azim)
            i_inrMw = np.where(dist_deg(lon_pol[:,j],lat_pol[:,j],[lon_eye],[lat_eye])<=rmaxwnd[j])[0]
            i_outrmw = np.where(dist_deg(lon_pol[:,j],lat_pol[:,j],[lon_eye],[lat_eye])>=rad_minwnd)[0]
            if (len(i_inrMw)>=1) & (len(i_outrmw)>=1):
                if len(np.where(np.array([ii in i_inrMw for ii in i_outrmw])==True)[0])<1:
                    i_inrmw = np.array([np.max(i_inrMw),np.min(i_outrmw)])
                else:
                    i_inrmw = np.intersect1d(i_inrMw,i_outrmw)
                windspd_azim_grd = gradient_xlen(windspd_azim_smth,5)
                i_maxgrd = np.where(windspd_azim_grd[i_inrmw] == np.max(windspd_azim_grd[i_inrmw]))[0]
                wind_maxgrd.append(windspd_azim_smth[i_inrmw[i_maxgrd]][0])
                lons_maxgrd.append(lon_pol[i_inrmw[i_maxgrd],j][0])
                lats_maxgrd.append(lat_pol[i_inrmw[i_maxgrd],j][0])
            else:
                wind_maxgrd.append(np.nan)
                lons_maxgrd.append(np.nan)
                lats_maxgrd.append(np.nan)
        else:
            wind_maxgrd.append(np.nan)
            lons_maxgrd.append(np.nan)
            lats_maxgrd.append(np.nan)
    else:
        wind_maxgrd.append(np.nan)
        lons_maxgrd.append(np.nan)
        lats_maxgrd.append(np.nan)
locs_maxgrd = np.array([lons_maxgrd,lats_maxgrd])
rad_maxgrd = dist_deg([lon_eye],[lat_eye],locs_maxgrd[0],locs_maxgrd[1])[0]
rmaxwnd = np.array(rmaxwnd)
r34 = np.array(r34)
maxwnds = np.array(maxwnds)
rmaxwnd_norm = rmaxwnd-np.nansum(rmaxwnd)/len(rmaxwnd[~np.isnan(rmaxwnd)])
rmaxwnd_norm_per = np.hstack((rmaxwnd_norm,rmaxwnd_norm,rmaxwnd_norm))
r34_norm = r34-np.nansum(r34)/len(r34[~np.isnan(r34)])
r34_norm_per = np.hstack((r34_norm,r34_norm,r34_norm))
maxwnd_norm = maxwnds-np.nansum(maxwnds)/len(maxwnds[~np.isnan(maxwnds)])
maxwnd_norm_per = np.hstack((maxwnd_norm,maxwnd_norm,maxwnd_norm))
rad_maxgrd_norm = rad_maxgrd-np.nansum(rad_maxgrd)/len(rad_maxgrd[~np.isnan(rad_maxgrd)])
rad_maxgrd_norm_per = np.hstack((rad_maxgrd_norm,rad_maxgrd_norm,rad_maxgrd_norm))
b,a = signal.butter(3,0.05)
rmaxwnd_norm_flt = signal.filtfilt(b,a,rmaxwnd_norm_per)
rmaxwnd_norm_flt = rmaxwnd_norm_flt[len(rmaxwnd):2*len(rmaxwnd)]
r34_norm_flt = signal.filtfilt(b,a,r34_norm_per)
r34_norm_flt = r34_norm_flt[len(r34):2*len(r34)]
maxwnd_norm_flt = signal.filtfilt(b,a,maxwnd_norm_per)
maxwnd_norm_flt = maxwnd_norm_flt[len(maxwnds):2*len(maxwnds)]
rad_maxgrd_norm_flt = signal.filtfilt(b,a,rad_maxgrd_norm_per)
rad_maxgrd_norm_flt = rad_maxgrd_norm_flt[len(rad_maxgrd):2*len(rad_maxgrd)]
rad_maxgrd_flt = signal.filtfilt(b,a,rad_maxgrd)

if len(np.where(np.isnan(rad_maxgrd_norm_flt)==False)[0])>0:
    freq,fft_rad,azim_pks_rad,azim_pks_energy_rad,integral_rad,f90_rad,e90_rad,i_sec_rad,int_main_rad,int_sec_rad = fft_spec(azim,rad_maxgrd_norm_flt)
else:
    [azim_pks_rad,azim_pks_energy_rad],[integral_rad,i_sec_rad,int_main_rad,int_sec_rad,f90_rad,e90_rad] = [np.nan,np.nan],[np.nan,np.nan,np.nan,np.nan,np.nan,np.nan]

if len(np.where(np.isnan(rmaxwnd_norm_flt)==False)[0])>0:
    freq,fft_rmw,azim_pks_rmw,azim_pks_energy_rmw,integral_rmw,f90_rmw,e90_rmw,i_sec_rmw,int_main_rmw,int_sec_rmw = fft_spec(azim,rmaxwnd_norm_flt)
else:
    [azim_pks_rmw,azim_pks_energy_rmw],[integral_rmw,i_sec_rmw,int_main_rmw,int_sec_rmw,f90_rmw,e90_rmw] = [np.nan,np.nan],[np.nan,np.nan,np.nan,np.nan,np.nan,np.nan]

if len(np.where(np.isnan(r34_norm_flt)==False)[0])>0:
    freq,fft_r34,azim_pks_r34,azim_pks_energy_r34,integral_r34,f90_r34,e90_r34,i_sec_r34,int_main_r34,int_sec_r34 = fft_spec(azim,r34_norm_flt)
else:
    [azim_pks_r34,azim_pks_energy_r34],[integral_r34,i_sec_r34,int_main_r34,int_sec_r34,f90_r34,e90_r34] = [np.nan,np.nan],[np.nan,np.nan,np.nan,np.nan,np.nan,np.nan]

if len(np.where(np.isnan(maxwnd_norm_flt)==False)[0])>0:
    freq,fft_mwnd,azim_pks_mwnd,azim_pks_energy_mwnd,integral_mwnd,f90_mwnd,e90_mwnd,i_sec_mwnd,int_main_mwnd,int_sec_mwnd = fft_spec(azim,maxwnd_norm_flt)
else:
    [azim_pks_mwnd,azim_pks_energy_mwnd],[integral_mwnd,i_sec_mwnd,int_main_mwnd,int_sec_mwnd,f90_mwnd,e90_mwnd] = [np.nan,np.nan],[np.nan,np.nan,np.nan,np.nan,np.nan,np.nan]


lons_maxgrd_smth = [lon_eye+rad_maxgrd_flt[i]*np.cos(azim[i]*np.pi/180) for i in range(0,len(azim))]
lats_maxgrd_smth = [lat_eye+rad_maxgrd_flt[i]*np.sin(azim[i]*np.pi/180) for i in range(0,len(azim))]
locs_maxgrd_smth = np.array([lons_maxgrd_smth,lats_maxgrd_smth])

lons_rMw = [lon_eye+rmaxwnd[i]*np.cos(azim[i]*np.pi/180) for i in range(0,len(azim))]
lats_rMw = [lat_eye+rmaxwnd[i]*np.sin(azim[i]*np.pi/180) for i in range(0,len(azim))]
lons_rmw = [lon_eye+rminwnd[i]*np.cos(azim[i]*np.pi/180) for i in range(0,len(azim))]
lats_rmw = [lat_eye+rminwnd[i]*np.sin(azim[i]*np.pi/180) for i in range(0,len(azim))]

plt.figure(),
plt.plot(freq,fft_rad,'k')
plt.stem(freq,fft_rad,'k')
plt.axvline(freq[i_sec_rad],label='limit between main and secondary frequencies',color='y',linestyle='--'),
plt.axhline(y=e90_rad,color='r',linestyle='-.'),
plt.axvline(x=f90_rad,color='r',linestyle='-.',label='90% of total area under the curve'),
plt.legend(),
plt.title('Radial gradient : integral='+'%.3f' %(integral_rad)+', int_main='+'%.3f' %(int_main_rad)+', f90='+'%.3f' %(f90_rad)),
plt.xlim(-0.1,20),
#plt.ylim(0,1.1),
plt.axhline(y=0.1,color='darkgrey',label='threshold for peak detection'),
plt.stem(azim_pks_rad,azim_pks_energy_rad,linefmt='g',markerfmt='none', basefmt='none',label='detected peaks')
plt.legend()

plt.figure(),
plt.plot(freq,fft_mwnd,'k')
plt.stem(freq,fft_mwnd,'k')
plt.axvline(freq[i_sec_mwnd],label='limit between main and secondary frequencies',color='y',linestyle='--'),
plt.axhline(y=e90_mwnd,color='r',linestyle='-.'),
plt.axvline(x=f90_mwnd,color='r',linestyle='-.',label='90% of total area under the curve'),
plt.legend(),
plt.title('Maximum Wind : integral='+'%.3f' %(integral_mwnd)+', int_main='+'%.3f' %(int_main_mwnd)+', f90='+'%.3f' %(f90_mwnd)),
plt.xlim(-0.1,20),
#plt.ylim(0,1.1),
plt.axhline(y=0.1,color='darkgrey',label='threshold for peak detection'),
plt.stem(azim_pks_mwnd,azim_pks_energy_mwnd,linefmt='g',markerfmt='none', basefmt='none',label='detected peaks')
plt.legend()

plt.figure(),
plt.plot(freq,fft_rmw,'k')
plt.stem(freq,fft_rmw,'k')
plt.axvline(freq[i_sec_rmw],label='limit between main and secondary frequencies',color='y',linestyle='--'),
plt.axhline(y=e90_rmw,color='r',linestyle='-.'),
plt.axvline(x=f90_rmw,color='r',linestyle='-.',label='90% of total area under the curve'),
plt.legend(),
plt.title('RMW : integral='+'%.3f' %(integral_rmw)+', int_main='+'%.3f' %(int_main_rmw)+', f90='+'%.3f' %(f90_rmw)),
plt.xlim(-0.1,20),
#plt.ylim(0,1.1),
plt.axhline(y=0.1,color='darkgrey',label='threshold for peak detection'),
plt.stem(azim_pks_rmw,azim_pks_energy_rmw,linefmt='g',markerfmt='none', basefmt='none',label='detected peaks')
plt.legend()

plt.figure(),
plt.plot(freq,fft_rad,'k')
plt.stem(freq,fft_rad,'k')
plt.axvline(freq[i_sec],label='limit between main and secondary frequencies',color='y',linestyle='--'),
plt.axhline(y=e90_rad,color='r',linestyle='-.'),
plt.axvline(x=f90_rad,color='r',linestyle='-.',label='90% of total area under the curve'),
plt.legend(),
plt.title('RMW : integral='+'%.3f' %(integral)+', int_main='+'%.3f' %(int_main)+', f90='+'%.3f' %(f90)),
plt.xlim(-0.1,20),
#plt.ylim(0,1.1),
plt.axhline(y=0.1,color='darkgrey',label='threshold for peak detection'),
plt.stem(azim_pks,azim_pks_energy,linefmt='g',markerfmt='none', basefmt='none',label='detected peaks')
plt.legend()

plt.figure(),
plt.pcolormesh(lon_pol,lat_pol,windspd_pol,cmap='gray'),
plt.plot(lons_maxgrd,lats_maxgrd,'y',label='No filtering'),
plt.plot(lons_maxgrd_smth,lats_maxgrd_smth,'r',label='Low-pass Butterworth filter applied'),
plt.plot(lons_rMw,lats_rMw,'darkblue',label='RMW'),
plt.plot(lons_rmw,lats_rmw,'blue',label='0.2xRMW'),
plt.legend()

plt.figure(),
plt.plot(azim,rad_maxgrd_m,'y',label='No filtering'),
plt.plot(azim,rad_maxgrd_m_flt,'red',label='Low-pass Butterworth filter applied'),
plt.plot(azim,rmaxwnd_m,'gray',label='RMW'),
plt.plot(azim,rminwnd_m,'darkgray',label='RmW'),
plt.xlabel('Azimuth (degrees)'),
plt.ylabel('Radius of Maximal Radial Gradient (km)'),
plt.legend()

plt.figure(),
plt.plot(azim,rad_maxgrd_m_norm,'y',label='No filtering'),
plt.plot(azim,rad_maxgrd_m_norm_flt,'red',label='Low-pass Butterworth filter applied'),
plt.xlabel('Azimuth (degrees)'),
plt.ylabel('Radius of Maximal Radial Gradient (km)'),
plt.legend()



#%% old method

    lons_maxgrd = []
    lats_maxgrd = []
    wind_maxgrd = []
    rminwnd = []
    for j in range(0,len(azim)):
        windspd_azim = windspd_pol[:,j]
        if (len(np.where(windspd_azim.mask==False)[0])>0)&(not np.isnan(rmaxwnd[j])):
            minazimwnd_rmw = np.min(windspd_azim[np.where(radius<rmaxwnd[j])])
            iwindlow = np.max(np.where((windspd_azim <= minazimwnd_rmw+0.2*(np.max(windspd_azim)-minazimwnd_rmw))&(radius<rmaxwnd[j]))[0])
            rad_minwnd = radius[iwindlow]
            rminwnd.append(rad_minwnd)
            b,a = signal.butter(1,0.05)
            windspd_azim_smth = signal.filtfilt(b,a,windspd_azim)
            i_inrMw = np.where(dist_deg(lon_pol[:,j],lat_pol[:,j],[lon_eye],[lat_eye])<=rmaxwnd[j])[0]
            i_outrmw = np.where(dist_deg(lon_pol[:,j],lat_pol[:,j],[lon_eye],[lat_eye])>=rad_minwnd)[0]
            if (len(i_inrMw)>=1) & (len(i_outrmw)>=1):
                if len(np.where(np.array([ii in i_inrMw for ii in i_outrmw])==True)[0])<1:
                    i_inrmw = np.array([np.max(i_inrMw),np.min(i_outrmw)])
                else:
                    i_inrmw = np.intersect1d(i_inrMw,i_outrmw)
                windspd_azim_grd = gradient_xlen(windspd_azim_smth,5)
                i_maxgrd = np.where(windspd_azim_grd[i_inrmw] == np.max(windspd_azim_grd[i_inrmw]))[0]
                wind_maxgrd.append(windspd_azim_smth[i_inrmw[i_maxgrd]][0])
                lons_maxgrd.append(lon_pol[i_inrmw[i_maxgrd],j][0])
                lats_maxgrd.append(lat_pol[i_inrmw[i_maxgrd],j][0])
            else:
                wind_maxgrd.append(np.nan)
                lons_maxgrd.append(np.nan)
                lats_maxgrd.append(np.nan)
        else:
            wind_maxgrd.append(np.nan)
            lons_maxgrd.append(np.nan)
            lats_maxgrd.append(np.nan)
    locs_maxgrd = np.array([lons_maxgrd,lats_maxgrd])
    rad_maxgrd = dist_deg([lon_eye],[lat_eye],locs_maxgrd[0],locs_maxgrd[1])[0]
    b,a = signal.butter(3,0.05)
    rad_maxgrd_flt = signal.filtfilt(b,a,rad_maxgrd)
    if len(np.where(np.isnan(rad_maxgrd_flt)==False)[0])>0:
        fft_radmax = scp.fftpack.fft(rad_maxgrd_flt)
        freq = scp.fftpack.fftfreq(rad_maxgrd_flt.size, d=(azim[1]-azim[0])/len(azim))
        ii = freq >= 0
        fft_radmax = np.abs(fft_radmax[ii])/np.max(fft_radmax[ii])
        freq = freq[ii]
        ind_peaks,_ = signal.find_peaks(fft_radmax, height=0.01)
        azim_pks = freq[ind_peaks]
        azim_pks_energy = fft_radmax[ind_peaks]
        azim_pk = freq[fft_radmax.argmax()]
        azim_pk_energy = np.max(fft_radmax)
        if not azim_pk in azim_pks:
            azim_pks = np.hstack((azim_pk,azim_pks))
            azim_pks_energy = np.hstack((azim_pk_energy,azim_pks_energy))
        integral_spc = []
        for k in range(0, len(freq)-1):
            h = freq[k+1]-freq[k]
            B = (fft_radmax[k]+fft_radmax[k+1])/2
            area = h*B
            integral_spc.append(area)
        integral_spc.append(integral_spc[-1])
        integral_spc_cumul = []
        for k in range(0, len(freq)-1):
            integral_spc_cumul.append(np.sum(integral_spc[0:k]))
        integral_spc_cumul.append(integral_spc_cumul[-1])
        integral = np.sum(integral_spc)
        i_90 = np.abs(integral_spc_cumul-0.9*integral).argmin()
        f90 = freq[i_90]
        e90 = fft_radmax[i_90]
        if len(azim_pks)>1:
            i_sec = np.where(freq==azim_pks[1])[0][0]-1
            int_main = np.sum(integral_spc[0:i_sec])/integral
            int_sec = np.sum(integral_spc[i_sec:i_90])/integral
        else:
            i_sec = 0.
            int_main = np.sum(integral_spc[0:i_90])/integral
            int_sec = 0.
    else:
        [azim_pks,azim_pks_energy],[integral,int_main,int_sec,f90,e90] = [np.nan,np.nan],[np.nan,np.nan,np.nan,np.nan,np.nan]

    lons_maxgrd_smth = [lon_eye+rad_maxgrd_flt[i]*np.cos(azim[i]*np.pi/180) for i in range(0,len(azim))]
    lats_maxgrd_smth = [lat_eye+rad_maxgrd_flt[i]*np.sin(azim[i]*np.pi/180) for i in range(0,len(azim))]
    locs_maxgrd_smth = np.array([lons_maxgrd_smth,lats_maxgrd_smth])

    return locs_maxgrd,locs_maxgrd_smth,[azim_pks,azim_pks_energy],[integral,int_main,int_sec,f90,e90]


