#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Fri Feb  7 09:26:31 2020

@author: lvinour
"""



import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
import numpy as np
import datetime
import netCDF4 as nc4
from basic_functions import haversine,str_sign,smth_sig_expvar_pct,mask_outliers
from data_process_lib import cmp_chavas_profile,cat_saff_simp,harmonize_orientation,smth_sig_list,extract_events_from_sig,grad_sig_list
import pandas as pds
import os
import matplotlib.pyplot as plt
import scipy.interpolate as interp



""" This is the main script for statistical processing of SAR image extracted data. \n \

1st section : definition of functions, reading the input file with image data and defining additional variables, \
making control plots of comparison with best-track data

"""



def extract_statistical_dataset(file_list,path_out_proc,type_data='WRF',do_chavas_adjustment=False,plot_radial_profiles=False,fct_smp=1,ct_per=12.):

    nc = nc4.Dataset(file_list,'r')

    if type_data=='SAR':
        imgIDs = np.squeeze(nc.variables['ID'][:])
        cycnames = np.squeeze(nc.variables['cycname'][:])
        dates = np.array([datetime.datetime.strptime(str(dt[0]),'%Y/%m/%d, %H:%M:%S') for dt in nc.variables['date'][:]])
        times = np.squeeze(nc.variables['time_bt'][:])
        years = np.array([date.year for date in dates])
        basins = np.squeeze(nc.variables['basin'][:])
        windmaxs_bt = np.squeeze(nc.variables['max_spd_bt'][:])
        categories = np.squeeze(nc.variables['cat_safsimp'][:])
        rmws_bt = np.squeeze(nc.variables['rmw_bt'][:])
        trspds = np.squeeze(nc.variables['trspd'][:])
        int_vect = np.squeeze(nc.variables['int_vec_bt'][:])
        #dates_shear_allvalues = np.squeeze(nc.variables['shear_dates'][:])
        #shear_allvalues = np.squeeze(nc.variables['shear_values'][:])
        #sst_100s = np.squeeze(nc.variables['SST_R100km'][:])
        #sst_200s = np.squeeze(nc.variables['SST_R200km'][:])
        #cw_100s  = np.squeeze(nc.variables['CW_R100km'][:])
        #cw_200s = np.squeeze(nc.variables['CW_R200km'][:])
        lons_eye = np.squeeze(nc.variables['lon_eye_img'][:])
        lats_eye = np.squeeze(nc.variables['lat_eye_img'][:])
        windmaxs = np.squeeze(nc.variables['max_spd_img'][:])
        windmaxs_distrib = nc.variables['maxwind_distrib'][:]
        rmws = np.squeeze(nc.variables['rmw_img'][:])
        rmw_distrib = nc.variables['rmw_distrib'][:]
        yslp_mean_avg = np.squeeze(nc.variables['mean_eyewall_slp_1'][:])
#        yslp_mean_reg = np.squeeze(nc.variables['mean_eyewall_slp_2'][:])
        yslps_1 = nc.variables['eye_slps_1'][:]
        yslps_2 = nc.variables['eye_slps_2'][:]
        hetero_ratio = np.squeeze(nc.variables['hetero_ratio'][:])
        categories = np.array([cat_saff_simp(ii) for ii in windmaxs]).astype('unicode')
        radius_vectors = nc.variables['radius_vector'][:]
        radial_profiles = nc.variables['radial_profile'][:]

        ffts = nc.groups['Azimuthal_Analysis']
        power_levels_sigs = ffts.variables['power_levels_WN_sigs'][:]
        [el_shp,el_rmw,el_r34,el_mw,el_yslp1,el_yslp2] = np.transpose(power_levels_sigs,[1,0,2])
        [int_shp,int_rmw,int_r34,int_mw,int_yslp1,int_yslp2] = np.transpose(ffts.variables['integral_value_sigs'][:])
        [var_shp,var_rmw,var_r34,var_mw,var_yslp1,var_yslp2] = np.transpose(ffts.variables['variance_value_sigs'][:])

        eye = nc.groups['Eye_Properties']
#        center_wind = eye.variables['wind_value_eye_center'][:]
        avg_eye_wind = eye.variables['average_wind_eye'][:]
        var_eye_wind = eye.variables['variance_wind_eye'][:]

        vars_proc_dh = [windmaxs,rmws,var_shp,var_rmw,var_mw,var_yslp1,el_shp,el_rmw,el_mw,el_yslp1]
        names_vars_proc_dh = np.array(['MAXWIND','RMW','VAR_SHP','VAR_RMW','VAR_MW','VAR_DVDR','PW_SHP','PW_RMW','PW_MW','PW_DVDR'])
        h_interp = [1,2,3,4,5,6]
        vars_dh = []
        for ii in range(0,len(vars_proc_dh)):
            var_dh = []
            for hh in h_interp:
                var_h = []
                for jj in range(0,len(dates)):
                    var_h_d = [np.nan*vars_proc_dh[ii][0],np.nan*vars_proc_dh[ii][0]]
                    var_h.append(var_h_d)
                var_dh.append(var_h)
            vars_dh.append(var_dh)
        vars_dh = np.array(vars_dh)

    #ell = nc.groups['Ellipse_Fitting']
    #ell_wr_windval = ell.variables['ellipse_wr_values'][:]
    #ell_wr_angles = ell.variables['ellipse_angles_wr'][:]
    #ell_wr_npts = ell.variables['ellipse_npts_wr'][:]
    #ell_wr_errors = ell.variables['ellipse_errors_wr'][:]

        bess = nc.groups['Bessel_Decomposition']
        bess_lons = bess.variables['lon_bessel'][:]
        bess_lats = bess.variables['lat_bessel'][:]
        bess_powers = np.transpose(bess.variables['power_bessel_comp'][:],(0,2,1))
        bess_angles = bess_powers.copy()
#        diff_wn1 = bess.variables['diff_wn_1'][:]

    elif type_data=='WRF':
        imgIDs = np.squeeze(nc.variables['ID'][:])
        cycnames = np.squeeze(nc.variables['CYC_NAME'][:])
        dates = np.array([datetime.datetime.strptime(str(dt[0]),'%Y/%m/%d_%H:%M:%S') for dt in nc.variables['DATE'][:]])
        times = np.squeeze(nc.variables['T_VECT'][:])
        years = np.array([date.year for date in dates])
        basins = np.squeeze(nc.variables['BASIN'][:])
        categories = np.squeeze(nc.variables['CAT'][:])
        trspds = np.squeeze(nc.variables['TRSPD'][:])
        int_vect = np.squeeze(nc.variables['SPD_VECT'][:])
        lons_eye = np.squeeze(nc.variables['EYE_POS'][:][:,0])
        lats_eye = np.squeeze(nc.variables['EYE_POS'][:][:,1])
        windmaxs = np.squeeze(nc.variables['MAXWIND'][:])
        windmaxs_distrib = nc.variables['WNDS'][:]
        rmws = np.squeeze(nc.variables['RMW'][:])
        rmw_distrib = nc.variables['RMAXWND_KM'][:]
        yslp_mean_avg = np.squeeze(nc.variables['EYE_SLP_1'][:])
#        yslp_mean_reg = np.squeeze(nc.variables['EYE_SLP_2'][:])
        yslps_1 = nc.variables['EYE_SLPs_1'][:]
        yslps_2 = nc.variables['EYE_SLPs_2'][:]
        categories = np.array([cat_saff_simp(ii) for ii in windmaxs]).astype('unicode')
        radius_vectors = nc.variables['RADIUS'][:]
        radial_profiles = nc.variables['AVG_RAD_PROFILE'][:]
        windmaxs_bt = windmaxs.copy()
        rmws_bt = rmws.copy()
        hetero_ratio = windmaxs.copy()*0
        power_levels_sigs = nc.variables['FFTS'][:,1]
        [el_shp,el_rmw,el_r34,el_mw,el_yslp1,el_yslp2] = np.transpose(power_levels_sigs,[1,0,2])
        [int_shp,int_rmw,int_r34,int_mw,int_yslp1,int_yslp2] = np.transpose(nc.variables['INTEGRALS'][:,0])
        [var_shp,var_rmw,var_r34,var_mw,var_yslp1,var_yslp2] = np.transpose(nc.variables['INTEGRALS'][:,1])

        vars_proc_dh = [windmaxs,rmws,var_shp,var_rmw,var_mw,var_yslp1,el_shp,el_rmw,el_mw,el_yslp1]
        names_vars_proc_dh = np.array(['MAXWIND','RMW','VAR_SHP','VAR_RMW','VAR_MW','VAR_DVDR','PW_SHP','PW_RMW','PW_MW','PW_DVDR'])
        h_interp = [0,1,2,3,4,5,6]
        vars_dh = []
        for ii in range(0,len(vars_proc_dh)):
            if len(np.shape(vars_proc_dh[ii][0]))>0:
                len_v = len(vars_proc_dh[ii][0])
            else:
                len_v = 0
            var_dh = np.zeros((len(h_interp),len(dates),2,len_v))*np.nan
            for hh in h_interp:
                for jj in range(0,len(dates)):
                    var_dh[hh,jj,0] = vars_proc_dh[ii][max(0,jj-hh)]
                    var_dh[hh,jj,1] = vars_proc_dh[ii][min(jj+hh,len(dates)-1)]
            vars_dh.append(var_dh)
        dct_proc_dh = {names_vars_proc_dh[k]:vars_dh[k] for k in range(len(vars_dh))}
        # lbs_vars = ['SHP','RMW','MW','DVDR']
        # pw2ds = [el_shp,el_rmw,el_mw,el_yslp1]
        # for k in range(0,len(lbs_vars)):
        #     dct_proc_dh['PW2D_'+lbs_vars[k]] = pw2ds[k]
        avg_eye_wind = np.squeeze(nc.variables['AVG_EYE_WIND'][:])
        var_eye_wind = np.squeeze(nc.variables['VAR_EYE_WIND'][:])
        
        bess_lons = nc.variables['LON_POL'][:]
        bess_lats = nc.variables['LAT_POL'][:]
        bess_powers = nc.variables['POWERS_WN_RADIAL_DISTRIB'][:]
        bess_angles = nc.variables['ANGLES_WN_RADIAL_DISTRIB'][:]
        
    nc.close()
    
    def dh_var(tvect,var,kh=0,dh=0):
        i_t = np.abs(np.array([tt.total_seconds() for tt in tvect[max(0,min(len(tvect)-1,kh+dh))]-tvect])).argmin()
        v_t = var[i_t]
        return i_t,v_t
    
    dates_flo = np.array([(tt-datetime.datetime(1,1,1)).total_seconds() for tt in dates])

    yslp_max_1 = [yslps_1[i][windmaxs_distrib[i].argmax()] for i in range(0,len(yslps_1))]
    yslp_max_2 = [yslps_2[i][windmaxs_distrib[i].argmax()] for i in range(0,len(yslps_2))]

    ###           manips intensification           ###


    labels_int_rate = ['0_1_1','0_2_2','0_3_3','0_6_6','0_9_9','0_12_12','-1_1_1','-2_2_2','-3_3_3','-6_6_6','-9_9_9','-12_12_12',\
                       '1_1_1','2_2_2','3_3_3','6_6_6','9_9_9','12_12_12']
    int_rates = []
    for j in range(0,len(labels_int_rate)):
        int_rate = []
        maturity = []
        for i in range(0,len(int_vect)):
    #        if len(spd) > 6:
    #            order=min(1,len(spd)/3-1)
    #            spd_smth = smth_sig_expvar_pct(spd,order,0.15,per_bool=False)
    #        else:
    #            spd_smth=spd
            date_acq = dates[i]

            if type_data=='SAR':
                spd = int_vect[i][times[i]!='nan']
                time_bt = np.array([datetime.datetime.strptime(ii,'%Y/%m/%d, %H:%M:%S') for ii in times[i][times[i]!='nan']])               
            elif type_data=='WRF':
                spd = windmaxs[cycnames==cycnames[i]]
                time_bt = dates[cycnames==cycnames[i]]
            spd_t = np.interp((date_acq-time_bt[0]).total_seconds(), [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd)
            hours_interp = np.array([0,1,2,4,3,6,9,12,18,24])
            time_stamps = []
            time_t_vect = []
            spd_t_vect = []

            for hh in hours_interp:
                time_stamps.append(['t-'+str(hh)+'H','t+'+str(hh)+'H'])
                time_t_vect.append([date_acq-datetime.timedelta(hours=float(hh)),date_acq+datetime.timedelta(hours=float(hh))])
                spd_t_vect.append([np.interp((date_acq-datetime.timedelta(hours=float(hh))-time_bt[0]).total_seconds(), [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd),
                                   np.interp((date_acq+datetime.timedelta(hours=float(hh))-time_bt[0]).total_seconds(), [(tt-time_bt[0]).total_seconds() for tt in time_bt], spd)])
            time_stamps = np.array(time_stamps)
            time_t_vect = np.array(time_t_vect)
            spd_t_vect = np.array(spd_t_vect)

            t_0,t_1 = int(labels_int_rate[j].split('_')[0])-int(labels_int_rate[j].split('_')[1]),int(labels_int_rate[j].split('_')[0])+int(labels_int_rate[j].split('_')[2])
            sign_0,sign_1 = str_sign(t_0),str_sign(t_1)
            int_rate.append((spd_t_vect[time_stamps=='t'+sign_1+str(np.abs(t_1))+'H']-spd_t_vect[time_stamps=='t'+sign_0+str(np.abs(t_0))+'H'])[0]/ \
                            (time_t_vect[time_stamps=='t'+sign_1+str(np.abs(t_1))+'H']-time_t_vect[time_stamps=='t'+sign_0+str(np.abs(t_0))+'H'])[0].total_seconds()*3600*24)
    #        if len(scp.signal.argrelextrema(spd_smth,np.greater)[0]) > 0:
    #            dt_windmax = (date-time_bt[scp.signal.argrelextrema(spd_smth,np.greater)[0]][np.argmin(np.abs(time_bt[scp.signal.argrelextrema\
    #                         (spd_smth,np.greater)[0]]-date))]).total_seconds()
    #        else:
    #            dt_windmax = None
            maturity.append((spd_t-np.min(spd))/(np.max(spd)-np.min(spd)))
        int_rates.append(int_rate)

    int_rates_b = int_rates[6:12]
    int_rates_a = int_rates[12:18]
    int_rates = int_rates[0:6]
    [int_rate_1h,int_rate_3h,int_rate_3h,int_rate_6h,int_rate_9h,int_rate_12h] = int_rates
    [int_rate_1h_1hb,int_rate_3h_2hb,int_rate_3h_3hb,int_rate_6h_6hb,int_rate_9h_9hb,int_rate_12h_12hb] = int_rates_b
    [int_rate_1h_1ha,int_rate_3h_2ha,int_rate_3h_3ha,int_rate_6h_6ha,int_rate_9h_9ha,int_rate_12h_12ha] = int_rates_a

    int_rates_smth = []
    int_rates_smth_b = []
    int_rates_smth_a = []
    int_rates_rates_smth = []
    trefs = [1,3,6,12,18,24,36,48]
    for tt in range(0,len(trefs)):
        dates_seconds = np.array([(date_t-datetime.datetime(1,1,1)).total_seconds() for date_t in dates])
        if type_data=='WRF':
            windmaxs_smth = smth_sig_list([windmaxs],cycnames,dates,cutoff_period=trefs[tt])[0]
            int_rate_smth = windmaxs_smth.copy()
            int_rate_rate_smth = windmaxs_smth.copy()
            for cyc in list(set(cycnames)):
                inds_cyc = np.where(cycnames==cyc)[0]
                int_rate_smth[inds_cyc] = np.gradient(windmaxs_smth[inds_cyc])/(np.gradient(dates_seconds[inds_cyc])/(3600.*24))
                int_rate_rate_smth[inds_cyc] = np.gradient(np.gradient(windmaxs_smth[inds_cyc]))
            int_rates_smth.append(int_rate_smth)
            int_rates_smth_a.append(int_rate_smth)
            int_rates_smth_b.append(int_rate_smth)
            int_rates_rates_smth.append(int_rate_rate_smth)
        elif type_data=='SAR':
            int_rate_smth = []
            int_rate_smth_b = []
            int_rate_smth_a = []
            int_rate_rate_smth = []
            for ii in range(0,len(int_vect)):
                tvect_ii = times[ii][times[ii]!='nan']
                t_vect_sec = np.array([(datetime.datetime.strptime(dt,'%Y/%m/%d, %H:%M:%S')-\
                                        datetime.datetime(1,1,1)).total_seconds() for dt in tvect_ii])
                int_vect_ii = int_vect[ii][times[ii]!='nan']
                windmaxs_smth = smth_sig_expvar_pct(int_vect_ii,t_vect=t_vect_sec,cutoff_period=trefs[tt])
                int_rate_smth_ii = np.interp((dates[ii]-datetime.datetime(1,1,1)).total_seconds(),t_vect_sec,np.gradient(windmaxs_smth)/(np.gradient(t_vect_sec)/(3600.*24.)))
                int_rate_smth_ii_b = np.interp((dates[ii]-datetime.datetime(1,1,1)-datetime.timedelta(hours=6)).total_seconds(),t_vect_sec,np.gradient(windmaxs_smth)/(np.gradient(t_vect_sec)/(3600.*24.)))
                int_rate_smth_ii_a = np.interp((dates[ii]-datetime.datetime(1,1,1)+datetime.timedelta(hours=6)).total_seconds(),t_vect_sec,np.gradient(windmaxs_smth)/(np.gradient(t_vect_sec)/(3600.*24.)))
                int_rate_rate_smth_ii = np.interp((dates[ii]-datetime.datetime(1,1,1)).total_seconds(),t_vect_sec,np.gradient(np.gradient(windmaxs_smth)))
                int_rate_smth.append(int_rate_smth_ii)
                int_rate_smth_b.append(int_rate_smth_ii_b)
                int_rate_smth_a.append(int_rate_smth_ii_a)
                int_rate_rate_smth.append(int_rate_rate_smth_ii)
            int_rates_smth.append(int_rate_smth)
            int_rates_smth_b.append(int_rate_smth_b)
            int_rates_smth_a.append(int_rate_smth_a)
            int_rates_rates_smth.append(int_rate_rate_smth)
    [int_rate_1h,int_rate_3h,int_rate_6h,int_rate_12h,int_rate_18h,int_rate_24h,int_rate_36h,int_rate_48h] = int_rates_smth
    [int_rate_1h_b,int_rate_3h_b,int_rate_6h_b,int_rate_12h_b,int_rate_18h_b,int_rate_24h_b,int_rate_36h_b,int_rate_48h_b] = int_rates_smth_b
    [int_rate_1h_a,int_rate_3h_a,int_rate_6h_a,int_rate_12h_a,int_rate_18h_a,int_rate_24h_a,int_rate_36h_a,int_rate_48h_a] = int_rates_smth_a
    [int_rate_rate_1h,int_rate_rate_3h,int_rate_rate_6h,int_rate_rate_12h,int_rate_rate_18h,int_rate_rate_24h,int_rate_rate_36h,int_rate_rate_48h] = int_rates_rates_smth            

    int_rate_rates = []
    vars_life_cycle = []

    for ii in range(0,len(int_rates)):

        int_rate_rates.append(np.array(int_rates_a[ii])-np.array(int_rates_b[ii]))
        var_life_cycle = np.array(maturity)*0
        var_life_cycle[np.where((np.array(int_rates_a[ii])>=0) & (np.array(int_rates_b[ii])>=0))[0]] = 1.
        var_life_cycle[np.where((np.array(int_rates_a[ii])<0) & (np.array(int_rates_b[ii])>=0))[0]] = 2.
        var_life_cycle[np.where((np.array(int_rates_a[ii])>=0) & (np.array(int_rates_b[ii])<0))[0]] = 0.
        var_life_cycle[np.where((np.array(int_rates_a[ii])<0) & (np.array(int_rates_b[ii])<0))[0]] = -1.
        vars_life_cycle.append(var_life_cycle)


    vars_exp_rad = np.ma.array([bess_powers[:,:,ii]/np.ma.sum(bess_powers,axis=2) for ii in range(0,np.shape(bess_powers)[2])])*100
    nb_pts_longdist = np.array([len(np.where((haversine(lons_eye[ii],lats_eye[ii],bess_lons[ii,:,0],\
                bess_lats[ii,:,0])>3*rmws[ii])==True)[0]) for ii in range(0,len(lons_eye))])
        
    r0_ind = bess_powers[:,0,0].argmax()

    angles_2rmw_wn1 = lons_eye.copy()*0.
    perturb_angle_wn1 = lons_eye.copy()*0.
    vars_exp_rad[:,nb_pts_longdist<15,:] = np.nan
    for ii in range(0,len(lons_eye)):
        inds_mask = np.where((haversine(lons_eye[ii],lats_eye[ii],bess_lons[ii,:,0],\
                                         bess_lats[ii,:,0])<rmws[ii]) | \
        (haversine(lons_eye[ii],lats_eye[ii],bess_lons[ii,:,0],\
                                         bess_lats[ii,:,0])>5*rmws[ii]))[0]
        vars_exp_rad.mask[:,ii,inds_mask] = True
        angle_distrib_wn1 = harmonize_orientation(bess_angles[ii,:,1],mode='previous')
        angle_distrib_wn1.mask[inds_mask]=True
        angles_2rmw_wn1[ii] = angle_distrib_wn1[np.abs(haversine(lons_eye[ii],lats_eye[ii],bess_lons[ii,:,0],\
                                         bess_lats[ii,:,0])-2*rmws[ii]).argmin()]
        angle_distrib_wn1_evol = np.ma.copy(angle_distrib_wn1)
        angle_distrib_wn1_evol.mask[np.where(np.gradient(np.sign(mask_outliers(np.diff(angle_distrib_wn1),m=10)))!=0.0)[0]]=True
        nb_inc = 0.
        pnts_nomask = []
        for r in range(1,len(angle_distrib_wn1_evol)-2):
            if len(np.where(angle_distrib_wn1_evol.mask[r-1:r+2]==1)[0])==0:
                pnts_nomask.append(angle_distrib_wn1_evol[r])
            else:
                if len(pnts_nomask)>1 : #& len(pnts_nomask)<np.max(np.where(angle_distrib_wn1.mask==False)[0])/10:
#                    if np.abs(pnts_nomask[-1]-pnts_nomask[0])>=20:
                    nb_inc+=np.abs(pnts_nomask[-1]-pnts_nomask[0])
                pnts_nomask = []
        perturb_angle_wn1[ii] = nb_inc

    vars_exp_mean = np.ma.mean(vars_exp_rad,axis=2)
    vars_exp_2D_smth = smth_sig_list(vars_exp_mean,cycnames,dates,cutoff_period=ct_per)
    dt_vars_exp_2D = [np.gradient(vars_exp_2D_smth[wk])/np.gradient(np.array([(ii-datetime.datetime(1,1,1)).total_seconds() for ii in dates])) for wk in range(0,len(vars_exp_mean))]
    
    wn_ranges = [np.arange(0,3),np.arange(3,6),np.arange(6,180)]
    labels_wnrngs = ['low','mid','high']
    labels_siggrps = ['SHP','RMW','MW','DVDR']
    

    nb_wn = 180
    
    for i in range(0,nb_wn+1):
        expvar_shp.append([ii[i]/np.sum(ii)*100 for ii in el_shp])
        expvar_rmw.append([ii[i]/np.sum(ii)*100 for ii in el_rmw])
        expvar_r34.append([ii[i]/np.sum(ii)*100 for ii in el_r34])
        expvar_mw.append([ii[i]/np.sum(ii)*100 for ii in el_mw])
        expvar_yslp.append([ii[i]/np.sum(ii)*100 for ii in el_yslp1])

    expvar_shp_dh = []
    expvar_rmw_dh = []
    expvar_mw_dh = []
    expvar_yslp_dh = []

    for hh in np.array(h_interp)-1:
        expvar_shp_h =[]
        expvar_rmw_h = []
        expvar_mw_h = []
        expvar_yslp_h = []
        for i in range(0,nb_wn+1):
                expvar_shp_h.append([ii[i]/np.sum(ii)*100 for ii in np.array(vars_dh[names_vars_proc_dh=='PW_SHP']).squeeze()[hh,:,0]])
                expvar_rmw_h.append([ii[i]/np.sum(ii)*100 for ii in np.array(vars_dh[names_vars_proc_dh=='PW_RMW']).squeeze()[hh,:,0]])
                expvar_mw_h.append([ii[i]/np.sum(ii)*100 for ii in np.array(vars_dh[names_vars_proc_dh=='PW_MW']).squeeze()[hh,:,0]])
                expvar_yslp_h.append([ii[i]/np.sum(ii)*100 for ii in np.array(vars_dh[names_vars_proc_dh=='PW_DVDR']).squeeze()[hh,:,0]])
        expvar_shp_dh.append(expvar_shp_h)
        expvar_rmw_dh.append(expvar_rmw_h)
        expvar_mw_dh.append(expvar_mw_h)
        expvar_yslp_dh.append(expvar_yslp_h)

    
    var_exp_2D_wn1 = vars_exp_mean[1]
    var_exp_2D_wn2 = vars_exp_mean[2]
    var_exp_2D_wn3 = vars_exp_mean[3]
    var_exp_2D_wn4 = vars_exp_mean[4]
    var_exp_2D_wn5 = vars_exp_mean[5]

    var_exp_2D_wnlow = np.sum(vars_exp_mean[0:3],axis=0)
    var_exp_2D_wnmid = np.sum(vars_exp_mean[3:6],axis=0)
    var_exp_2D_wnhigh = np.sum(vars_exp_mean[6::],axis=0)

    [var_exp_2D_wn1_smth,var_exp_2D_wn2_smth,var_exp_2D_wn3_smth,var_exp_2D_wn4_smth,var_exp_2D_wn5_smth,\
     var_exp_2D_wnlow_smth,var_exp_2D_wnmid_smth,var_exp_2D_wnhigh_smth] = smth_sig_list([var_exp_2D_wn1,var_exp_2D_wn2,\
     var_exp_2D_wn3,var_exp_2D_wn4,var_exp_2D_wn5,
     var_exp_2D_wnlow,var_exp_2D_wnmid,var_exp_2D_wnhigh],cycnames,dates,cutoff_period=ct_per)

    dt_var_exp_2D_wn1 = np.gradient(var_exp_2D_wn1_smth)/np.gradient(np.array([(ii-datetime.datetime(1,1,1)).total_seconds() for ii in dates]))
    dt_var_exp_2D_wn2 = np.gradient(var_exp_2D_wn2_smth)/np.gradient(np.array([(ii-datetime.datetime(1,1,1)).total_seconds() for ii in dates]))
    dt_var_exp_2D_wn3 = np.gradient(var_exp_2D_wn3_smth)/np.gradient(np.array([(ii-datetime.datetime(1,1,1)).total_seconds() for ii in dates]))
    dt_var_exp_2D_wn4 = np.gradient(var_exp_2D_wn4_smth)/np.gradient(np.array([(ii-datetime.datetime(1,1,1)).total_seconds() for ii in dates]))
    dt_var_exp_2D_wn5 = np.gradient(var_exp_2D_wn5_smth)/np.gradient(np.array([(ii-datetime.datetime(1,1,1)).total_seconds() for ii in dates]))
    dt_var_exp_2D_wnlow = np.gradient(var_exp_2D_wnlow_smth)/np.gradient(np.array([(ii-datetime.datetime(1,1,1)).total_seconds() for ii in dates]))
    dt_var_exp_2D_wnmid = np.gradient(var_exp_2D_wnmid_smth)/np.gradient(np.array([(ii-datetime.datetime(1,1,1)).total_seconds() for ii in dates]))
    dt_var_exp_2D_wnhigh = np.gradient(var_exp_2D_wnhigh_smth)/np.gradient(np.array([(ii-datetime.datetime(1,1,1)).total_seconds() for ii in dates]))

    wns_dom_rad = []
    nbcomps_expvar = []

    for i in range(0,np.shape(vars_exp_rad)[1]):
        var_exp_rad = vars_exp_rad[:,i]
        wn_dom_rad = [np.argmax(var_exp_rad[ii]) for ii in range(0,np.shape(var_exp_rad)[0])]
        wns_dom_rad.append(wn_dom_rad)
        wns_sorted = np.sort(var_exp_rad,1)
        wns_sums = [len(np.where((np.cumsum(wns_sorted[ii,::-1])>80)==False)[0]) for ii in range(0,np.shape(wns_sorted)[0])]
        nbcomps_expvar.append(wns_sums)

    wns_dom_rad = np.ma.array(wns_dom_rad)
    wns_dom_rad.mask = vars_exp_rad.mask[:,:,0]
    mean_wn_2D = wns_dom_rad.mean(axis=1)
    std_wn_2D = wns_dom_rad.std(axis=1)

    nbcomps_expvar = np.ma.array(nbcomps_expvar)
    nbcomps_expvar.mask = vars_exp_rad.mask[:,:,0]
    mean_nbcomp_expvar = nbcomps_expvar.mean(axis=1)
    std_nbcomp_expvar = nbcomps_expvar.std(axis=1)

        
    expvar_shp = []
    expvar_rmw = []
    expvar_r34 = []
    expvar_mw = []
    expvar_yslp = []

    
    var_exp_shp_low = np.sum(expvar_shp[0:3],axis=0)
    var_exp_shp_mid = np.sum(expvar_shp[3:6],axis=0)
    var_exp_shp_high = np.sum(expvar_shp[6::],axis=0)
    var_exp_rmw_low = np.sum(expvar_rmw[0:3],axis=0)
    var_exp_rmw_mid = np.sum(expvar_rmw[3:6],axis=0)
    var_exp_rmw_high = np.sum(expvar_rmw[6::],axis=0)
    var_exp_mw_low = np.sum(expvar_mw[0:3],axis=0)
    var_exp_mw_mid = np.sum(expvar_mw[3:6],axis=0)
    var_exp_mw_high = np.sum(expvar_mw[6::],axis=0)
    var_exp_yslp_low = np.sum(expvar_yslp[0:3],axis=0)
    var_exp_yslp_mid = np.sum(expvar_yslp[3:6],axis=0)
    var_exp_yslp_high = np.sum(expvar_yslp[6::],axis=0)

    var_shp_low = np.sum(el_shp[:,0:3],axis=1)
    var_shp_mid = np.sum(el_shp[:,3:6],axis=1)
    var_shp_high = np.sum(el_shp[:,6::],axis=1)
    var_rmw_low = np.sum(el_rmw[:,0:3],axis=1)
    var_rmw_mid = np.sum(el_rmw[:,3:6],axis=1)
    var_rmw_high = np.sum(el_rmw[:,6::],axis=1)
    var_mw_low = np.sum(el_mw[:,0:3],axis=1)
    var_mw_mid = np.sum(el_mw[:,3:6],axis=1)
    var_mw_high = np.sum(el_mw[:,6::],axis=1)
    var_yslp_low = np.sum(el_yslp1[:,0:3],axis=1)
    var_yslp_mid = np.sum(el_yslp1[:,3:6],axis=1)
    var_yslp_high = np.sum(el_yslp1[:,6::],axis=1)

    [var_exp_shp_low_smth,var_exp_shp_mid_smth,var_exp_shp_high_smth,var_exp_rmw_low_smth,var_exp_rmw_mid_smth,var_exp_rmw_high_smth,\
     var_exp_mw_low_smth,var_exp_mw_mid_smth,var_exp_mw_high_smth,var_exp_yslp_low_smth,var_exp_yslp_mid_smth,var_exp_yslp_high_smth] \
     = smth_sig_list([var_exp_shp_low,var_exp_shp_mid,var_exp_shp_high,var_exp_rmw_low,var_exp_rmw_mid,var_exp_rmw_high,\
     var_exp_mw_low,var_exp_mw_mid,var_exp_mw_high,var_exp_yslp_low,var_exp_yslp_mid,var_exp_yslp_high],cycnames,dates,cutoff_period=ct_per)

    if type_data=='WRF':
        dt_wn1 = [np.nanmean(np.diff(np.array(sig),axis=0),axis=0)[1] for sig in [expvar_shp_dh,expvar_mw_dh,expvar_rmw_dh,expvar_yslp_dh]]
        dt_wn2 = [np.nanmean(np.diff(np.array(sig),axis=0),axis=0)[2] for sig in [expvar_shp_dh,expvar_mw_dh,expvar_rmw_dh,expvar_yslp_dh]]
        dt_wn3 = [np.nanmean(np.diff(np.array(sig),axis=0),axis=0)[3] for sig in [expvar_shp_dh,expvar_mw_dh,expvar_rmw_dh,expvar_yslp_dh]]
        dt_wn4 = [np.nanmean(np.diff(np.array(sig),axis=0),axis=0)[4] for sig in [expvar_shp_dh,expvar_mw_dh,expvar_rmw_dh,expvar_yslp_dh]]
        dt_wn5 = [np.nanmean(np.diff(np.array(sig),axis=0),axis=0)[5] for sig in [expvar_shp_dh,expvar_mw_dh,expvar_rmw_dh,expvar_yslp_dh]]
        dt_wnlow = grad_sig_list([var_exp_shp_low_smth,var_exp_rmw_low_smth,var_exp_mw_low_smth,var_exp_yslp_low_smth],cycnames)
        dt_wnmid = grad_sig_list([var_exp_shp_mid_smth,var_exp_rmw_mid_smth,var_exp_mw_mid_smth,var_exp_yslp_mid_smth],cycnames)
        dt_wnhigh = grad_sig_list([var_exp_shp_high_smth,var_exp_rmw_high_smth,var_exp_mw_high_smth,var_exp_yslp_high_smth],cycnames)
    else:
        dt_wn1 = [windmaxs*0. for i in range(0,4)]
        dt_wn2 = [windmaxs*0. for i in range(0,4)]
        dt_wn3 = [windmaxs*0. for i in range(0,4)]
        dt_wn4 = [windmaxs*0. for i in range(0,4)]
        dt_wn5 = [windmaxs*0. for i in range(0,4)]
        dt_wnlow = [windmaxs*0. for i in range(0,4)]
        dt_wnmid = [windmaxs*0. for i in range(0,4)]
        dt_wnhigh = [windmaxs*0. for i in range(0,4)]

    int_var_6ha_shp = np.sum(vars_dh[names_vars_proc_dh=='VAR_SHP'].squeeze()[0:6,:,0],axis=0)
    int_var_6ha_mw = np.sum(vars_dh[names_vars_proc_dh=='VAR_MW'].squeeze()[0:6,:,0],axis=0)
    int_var_6ha_rmw = np.sum(vars_dh[names_vars_proc_dh=='VAR_RMW'].squeeze()[0:6,:,0],axis=0)
    int_var_6ha_yslp = np.sum(vars_dh[names_vars_proc_dh=='VAR_DVDR'].squeeze()[0:6,:,0],axis=0)

    """ Radial profiles, Chavas approximation and RMSE between image and Chavas """

    radius_vectors_km = haversine(np.transpose([lons_eye]),np.transpose([lats_eye]),np.transpose([lons_eye])+radius_vectors,np.transpose([lats_eye])+radius_vectors*0)
    rmws_wn0 = [radius_vectors_km[ii][radial_profiles[ii].argmax()] for ii in range(0,len(radius_vectors_km))]

    rads_scaled = np.ma.array([radius_vectors_km[ii]/rmws_wn0[ii] for ii in range(0,len(radius_vectors_km))])
    radial_profiles.mask[(rads_scaled>10)|(radial_profiles==0)] = True
    radius_scaled = np.linspace(0,20,300)
    radial_profiles_scaled = np.ma.array([interp.griddata(rads_scaled[ii][radial_profiles[ii].mask==False],radial_profiles[ii][radial_profiles[ii].mask==False],radius_scaled,'linear') for ii in range(0,len(radial_profiles))])
    radial_profiles_scaled.mask = np.isnan(radial_profiles_scaled)
    radial_profiles_scaled_radius_wind = radial_profiles_scaled/np.transpose([np.array([np.nanmax(prof) for prof in radial_profiles_scaled])])
    radius_vectors_km_scaled = np.array([interp.griddata(rads_scaled[ii][radius_vectors_km[ii].mask==False],radius_vectors_km[ii][radius_vectors_km[ii].mask==False],radius_scaled,'linear') for ii in range(0,len(radial_profiles))])

    radial_profiles_scaled_ic = []
    radial_profiles_scaled_nc = []
    chavas_profiles_scaled_alpha = []
    chavas_profiles_scaled_ck_cd = []
    chavas_profiles_scaled_opt = []
    adjustment_power_ic = []
    ck_cd_adjusted = []
    radial_prof_grads = []
    r_eye_0 = []
    r_eye_1 = []
    V_eye_0 = []
    V_eye_1 = []

    mean_grad_nc_2 = []
    mean_grad_nc_3 = []
    mean_secder_nc_2 = []
    mean_secder_nc_3 = []
    V1 = []
    R1 = []
    R1_bis = []
    V2 = []
    V3 = []

    for i in range(0,len(radial_profiles_scaled)):

        radial_prof_ic = np.ma.copy(radial_profiles_scaled[i])
        radial_prof_nc = np.ma.copy(radial_profiles_scaled[i])
        V1.append(np.max(radial_prof_ic))
        R1.append(radius_vectors_km_scaled[i][radial_prof_ic.argmax()])
        R1_bis.append(radius_vectors_km_scaled[i][r0_ind])
        V2.append(interp.griddata(radius_scaled[radial_prof_ic.mask==False],radial_prof_ic[radial_prof_ic.mask==False],2.,'linear'))
        V3.append(interp.griddata(radius_scaled[radial_prof_ic.mask==False],radial_prof_ic[radial_prof_ic.mask==False],3.,'linear'))
        radial_prof_ic.mask[radial_prof_ic.argmax()::]=True
        radial_prof_ic.mask[np.gradient(radial_prof_ic)<0]=True
        radial_prof_ic.mask[np.gradient(radial_prof_ic)<np.ma.min(np.gradient(radial_prof_ic))+0.2*(np.ma.max(np.gradient(radial_prof_ic))-np.ma.min(np.gradient(radial_prof_ic)))]=True
        if len(np.where(radial_prof_ic[0:np.gradient(radial_prof_ic).argmax()].mask)[0])>0:
            radial_prof_ic.mask[0:np.max(np.where(radial_prof_ic[0:np.gradient(radial_prof_ic).argmax()].mask)[0])] = True
        radial_prof_ic.mask[np.isnan(radial_prof_ic)]=True
        radial_prof_ic.mask[radial_prof_ic.argmax()::]=True
        radial_profiles_scaled_ic.append(radial_prof_ic)
        radial_prof_grads.append(np.ma.mean(np.gradient(radial_prof_ic)/np.gradient(radius_vectors_km_scaled[i])))

        radial_prof_nc.mask[0:radial_prof_nc.argmax()]=True
        radial_prof_nc.mask[np.gradient(radial_prof_nc)>0]=True
        radial_prof_nc.mask[radius_vectors_km_scaled[i]>3*radius_vectors_km_scaled[i][radial_profiles_scaled[i].argmax()]]=True
        radial_prof_nc_msk = radial_prof_nc.mask
        if len(radial_prof_nc[~radial_prof_nc.mask])>3:
            radial_prof_nc_smth = np.ma.array(smth_sig_expvar_pct(radial_prof_nc,expvar_frac=0.4),mask=radial_prof_nc_msk)
        else:
            radial_prof_nc_smth = radial_prof_nc
        mean_grad_nc_2.append(np.ma.mean((np.gradient(radial_prof_nc_smth)/
        np.gradient(radius_vectors_km_scaled[i]))[0:np.nanargmin(np.abs(radius_vectors_km_scaled[i]-2*radius_vectors_km_scaled[i][radial_prof_nc_smth.argmax()]))]))
        mean_grad_nc_3.append(np.ma.mean((np.gradient(radial_prof_nc_smth)/
        np.gradient(radius_vectors_km_scaled[i]))[0:np.nanargmin(np.abs(radius_vectors_km_scaled[i]-3*radius_vectors_km_scaled[i][radial_prof_nc_smth.argmax()]))]))
        mean_secder_nc_2.append(np.ma.mean((np.gradient(np.gradient((radial_prof_nc_smth)/np.gradient((radius_vectors_km_scaled[i]))))/np.gradient((radius_vectors_km_scaled[i])))
        [0:np.nanargmin(np.abs(radius_vectors_km_scaled[i]-2*radius_vectors_km_scaled[i][radial_prof_nc_smth.argmax()]))]))
        mean_secder_nc_3.append(np.ma.mean((np.gradient(np.gradient((radial_prof_nc_smth)/np.gradient((radius_vectors_km_scaled[i]))))/np.gradient((radius_vectors_km_scaled[i])))
        [0:np.nanargmin(np.abs(radius_vectors_km_scaled[i]-3*radius_vectors_km_scaled[i][radial_prof_nc_smth.argmax()]))]))
        r_eye_0.append(radius_vectors_km_scaled[i][np.min(np.where(radial_prof_ic.mask==False)[0])])
        r_eye_1.append(radius_vectors_km_scaled[i][np.max(np.where(radial_prof_ic.mask==False)[0])])

        V_eye_0.append(radial_prof_ic[np.min(np.where(radial_prof_ic.mask==False)[0])])
        V_eye_1.append(radial_prof_ic[np.max(np.where(radial_prof_ic.mask==False)[0])])
        radial_profiles_scaled_nc.append(radial_prof_nc)

        if do_chavas_adjustment:
            alphas=np.arange(0,2,0.2)
            alphas=[1.]
            profiles_chavas = []
            radius_chavas_s = []
            rmses = []
            ck_cds = np.arange(0,4.,0.1)
            alphas_all = []
            ck_cds_all = []
            for alpha in alphas:
                for ck_cd in ck_cds:

                    profile_chavas,radius_chavas = cmp_chavas_profile(radius_vectors_km_scaled[i][np.where(radial_profiles_scaled[i]==np.nanmax(radial_profiles_scaled[i]))[0][0]],\
                                                                          np.nanmax(radial_profiles_scaled[i]),lats_eye[i],alpha=alpha,ck_cd=ck_cd)
                    profile_chavas_scaled = interp.griddata(radius_chavas,profile_chavas,radius_vectors_km_scaled[i])
                    profiles_chavas.append(profile_chavas_scaled)
                    radius_chavas_s.append(radius_chavas)
                    rmses.append(np.sqrt(1/np.float(len(radial_prof_ic))*np.sum((radial_prof_ic-profile_chavas_scaled)**2)))
                    alphas_all.append(alpha)
                    ck_cds_all.append(ck_cd)
            inds_rmse_min = np.where((np.gradient(rmses[0:-1])<0.)&(np.gradient(rmses[1::])>0.))[0]
            if len(inds_rmse_min)==0:
                inds_rmse_min = np.array([np.array(rmses).argmin()])
            adjustment_power_ic.append(alphas_all[inds_rmse_min[0]])
            ck_cd_adjusted.append(ck_cds_all[inds_rmse_min[0]])
            chavas_profiles_scaled_opt.append(profiles_chavas[inds_rmse_min[0]])
#            alpha_opt = alphas_all[np.where((np.gradient(rmses[0:-1])<0.)&(np.gradient(rmses[1::])>0.))[0][0]]
#            ck_cd_opt = ck_cds_all[np.where((np.gradient(rmses[0:-1])<0.)&(np.gradient(rmses[1::])>0.))[0][0]]
#            rmses = []
#
#            for ck_cd in ck_cds:
#
#                profile_chavas = cmp_chavas_profile(radius_vectors_km_scaled[i][np.where(radial_profiles_scaled[i]==np.nanmax(radial_profiles_scaled[i]))[0][0]],\
#                                                                      np.nanmax(radial_profiles_scaled[i]),lats_eye[i],ck_cd = ck_cd)[0]
#                radius_chavas = cmp_chavas_profile(radius_vectors_km_scaled[i][np.where(radial_profiles_scaled[i]==np.nanmax(radial_profiles_scaled[i]))[0][0]],\
#                                                                      np.nanmax(radial_profiles_scaled[i]),lats_eye[i],ck_cd = ck_cd)[1]
#                profile_chavas_scaled = interp.griddata(radius_chavas,profile_chavas,radius_vectors_km_scaled[i])
#                profiles_chavas.append(profile_chavas_scaled)
#                radius_chavas_s.append(radius_chavas)
#                rmses.append(np.sqrt(1/np.float(len(radial_prof_ic))*np.sum((radial_prof_ic-profile_chavas_scaled)**2)))
#
#            ck_cd_adjusted.append(ck_cds[np.abs(np.gradient(np.array(rmses))).argmin()])
#            chavas_profiles_scaled_ck_cd.append(profiles_chavas[np.abs(np.gradient(np.array(rmses))).argmin()])
#            ck_cds_opt = ck_cds[np.where((np.gradient(rmses[0:-1])<0.)&(np.gradient(rmses[1::])>0.))[0][0]]
#            chavas_profile_scaled_opt,radius_chavas_opt=cmp_chavas_profile(radius_vectors_km_scaled[i][np.where(radial_profiles_scaled[i]==np.nanmax(radial_profiles_scaled[i]))[0][0]],\
#                                                                      np.nanmax(radial_profiles_scaled[i]),lats_eye[i],\
#                                                                      alpha=alpha_opt,ck_cd=ck_cd_opt)
#            profile_chavas_scaled_opt = interp.griddata(radius_chavas_opt,chavas_profile_scaled_opt,radius_vectors_km_scaled[i])
#            chavas_profiles_scaled_opt.append(profile_chavas_scaled_opt)
            

    V1 = np.array(V1)
    R1 = np.array(R1)
    R1_bis = np.array(R1_bis)
    V2 = np.array(V2)
    V3 = np.array(V3)

    r_eye_0 = np.array(r_eye_0)
    r_eye_1 = np.array(r_eye_1)
    V_eye_0 = np.array(V_eye_0)
    V_eye_1 = np.array(V_eye_1)

    grad_NC = (V1-V3)/(2*R1)

    resiliency = (V3-V1)/(2*R1)-(V2-V1)/R1
    #adjustment_power_oc = np.log(V1/V2)/np.log(3.)
    #ck_cd_adjusted = np.array(ck_cd_adjusted)
    radial_prof_grads = np.array(radial_prof_grads)
    grad_eyewall = (V_eye_1-V_eye_0)/(r_eye_1-r_eye_0)

    ew_cmp_rk = grad_eyewall-V1/R1
    
    windmaxs_distrib_smth = np.ma.array([smth_sig_expvar_pct(ii,expvar_frac=0.3) for ii in windmaxs_distrib])
    windmaxs_distrib_smth.mask=windmaxs_distrib.mask
    windmaxs_smth = np.max(windmaxs_distrib_smth,axis=1)
    
    [radial_prof_grads_smth,grad_eyewall_smth,ew_cmp_rk_smth,resiliency_smth,grad_NC_smth] = smth_sig_list([radial_prof_grads,grad_eyewall,ew_cmp_rk,resiliency,grad_NC],cycnames,dates,cutoff_period=ct_per)

    if type_data=='WRF':
        [dt_var_exp_2D_wn1_smth,dt_var_exp_2D_wn2_smth,dt_var_exp_2D_wn3_smth,dt_var_exp_2D_wn4_smth,dt_var_exp_2D_wn5_smth,\
         dt_var_exp_2D_wnlow_smth,dt_var_exp_2D_wnmid_smth,dt_var_exp_2D_wnhigh_smth,dt_radial_prof_grads,dt_grad_eyewall,dt_ew_cmp_rk,dt_resiliency,dt_grad_NC] = \
         grad_sig_list([var_exp_2D_wn1_smth,var_exp_2D_wn2_smth,var_exp_2D_wn3_smth,var_exp_2D_wn4_smth,var_exp_2D_wn5_smth,\
         var_exp_2D_wnlow_smth,var_exp_2D_wnmid_smth,var_exp_2D_wnhigh_smth,radial_prof_grads_smth,grad_eyewall_smth,\
         ew_cmp_rk_smth,resiliency_smth,grad_NC_smth],cycnames,time_vect=dates)
    else:
        [dt_var_exp_2D_wn1_smth,dt_var_exp_2D_wn2_smth,dt_var_exp_2D_wn3_smth,dt_var_exp_2D_wn4_smth,dt_var_exp_2D_wn5_smth,\
         dt_var_exp_2D_wnlow_smth,dt_var_exp_2D_wnmid_smth,dt_var_exp_2D_wnhigh_smth,dt_radial_prof_grads,dt_grad_eyewall,dt_ew_cmp_rk,dt_resiliency,dt_grad_NC] = \
         [windmaxs*0.,windmaxs*0.,windmaxs*0.,windmaxs*0.,windmaxs*0.,windmaxs*0.,windmaxs*0.,windmaxs*0.,windmaxs*0.,windmaxs*0.,windmaxs*0.,windmaxs*0.,windmaxs*0.]
    
    # adjustment power OC formula LATEX :  \overline{V_{1}}/\overline{V_{2}} = (r_{2}/r_{1})^{\alpha}

    if do_chavas_adjustment:
        diff_model_obs = chavas_profiles_scaled_opt-radial_profiles_scaled
    else:
        diff_model_obs = windmaxs*0.
    #rmse_avg_prof_chavas = [np.sqrt(1/np.float(len(radial_profiles_scaled[ii]))*np.sum((radial_profiles_scaled[ii]-chavas_profiles_scaled_alpha[ii])**2)) for ii in range(0,len(radial_profiles_scaled))]

    #rmse_avg_prof_chavas_inner_core = [np.sqrt(1/np.float(len(radial_profiles_scaled_ic[ii]))*np.sum((radial_profiles_scaled_ic[ii]-chavas_profiles_scaled_alpha[ii])**2)) for ii in range(0,len(radial_profiles_scaled_ic))]

    #rmse_avg_prof_chavas_inner_core_gradient = [np.sqrt(1/np.float(len(radial_profiles_scaled_ic[ii]))*np.sum((np.gradient(radial_profiles_scaled_ic[ii])-np.gradient(chavas_profiles_scaled_alpha[ii]))**2)) for ii in range(0,len(radial_profiles_scaled_ic))]
    # compute wn transfer for mw and shp
#    varnames = ['shp_low','shp_high','mw_low','mw_high']
#    vars_transfers = [var_exp_shp_low,var_exp_shp_high,var_exp_mw_low,var_exp_mw_high]
#
#    mw_transfer = np.ma.copy(windmaxs)*0
#    mw_transfer_cnt = np.ma.copy(windmaxs)*0
#    shp_transfer = np.ma.copy(windmaxs)*0
#    shp_transfer_cnt = np.ma.copy(windmaxs)*0
#
#    if type_data=='WRF':
#        for event in list(set(cycnames)):
#            inds_event = np.where(cycnames==event)[0]
#            time_vect = dates      
#
#            for i in range(0,len(vars_transfers)):
#                varname = varnames[i]
#                var = vars_transfers[i][inds_event]
#                t_vect = time_vect[inds_event]
#                if varname=='mw_low':
#                    flag_fluct_low_mw,flag_vars_low_mw,flag_pk_low_mw,flag_tg_low_mw = extract_events_from_sig(var,t_vect)
#                    var_mw_low_cnt = np.gradient(smth_sig_expvar_pct(var,cutoff_period=ct_per,t_vect=np.array([(tt-datetime.datetime(1,1,1)).total_seconds() for tt in t_vect]))[1])
#                elif varname=='mw_high':
#                    flag_fluct_high_mw,flag_vars_high_mw,flag_pk_high_mw,flag_tg_high_mw = extract_events_from_sig(var,t_vect)
#                    var_mw_high_cnt = np.gradient(smth_sig_expvar_pct(var,cutoff_period=ct_per,t_vect=np.array([(tt-datetime.datetime(1,1,1)).total_seconds() for tt in t_vect]))[1])
#                elif varname=='shp_low':
#                    flag_fluct_low_shp,flag_vars_low_shp,flag_pk_low_shp,flag_tg_low_shp = extract_events_from_sig(var,t_vect)
#                    var_shp_low_cnt = np.gradient(smth_sig_expvar_pct(var,cutoff_period=ct_per,t_vect=np.array([(tt-datetime.datetime(1,1,1)).total_seconds() for tt in t_vect]))[1])
#                elif varname=='shp_high':
#                    flag_fluct_high_shp,flag_vars_high_shp,flag_pk_high_shp,flag_tg_high_shp = extract_events_from_sig(var,t_vect)
#                    var_shp_high_cnt = np.gradient(smth_sig_expvar_pct(var,cutoff_period=ct_per,t_vect=np.array([(tt-datetime.datetime(1,1,1)).total_seconds() for tt in t_vect]))[1])
#            transfer_wns_mw = (np.array([max(np.abs(flag_vars_high_mw)[iii],np.abs(flag_vars_low_mw)[iii]) for iii in \
#                                         range(0,len(flag_vars_high_mw))])-np.abs(np.abs(flag_vars_high_mw)-\
#                    np.abs(flag_vars_low_mw)))*np.sign(flag_vars_high_mw)
#            transfer_wns_mw[np.sign(flag_vars_high_mw)*np.sign(flag_vars_low_mw)>0]=np.nan
#            mw_transfer[inds_event] = transfer_wns_mw
#            transfer_wns_mw_cnt = (np.array([max(np.abs(var_mw_high_cnt)[iii],np.abs(var_mw_low_cnt)[iii]) for iii in \
#                                         range(0,len(var_mw_high_cnt))])-np.abs(np.abs(var_mw_high_cnt)-\
#                                         np.abs(var_mw_low_cnt)))*np.sign(var_mw_high_cnt)
#            transfer_wns_mw_cnt[np.sign(var_mw_high_cnt)*np.sign(var_mw_low_cnt)>0]=np.nan
#            mw_transfer_cnt[inds_event] = transfer_wns_mw_cnt
#            transfer_wns_shp = (np.array([max(np.abs(flag_vars_high_shp)[iii],np.abs(flag_vars_low_shp)[iii]) for iii in \
#                                          range(0,len(flag_vars_high_shp))])-np.abs(np.abs(flag_vars_high_shp)-\
#            np.abs(flag_vars_low_shp)))*np.sign(flag_vars_high_shp)
#            transfer_wns_shp[np.sign(flag_vars_high_shp)*np.sign(flag_vars_low_shp)>0]=np.nan
#            shp_transfer[inds_event] = transfer_wns_shp
#            transfer_wns_shp_cnt = (np.array([max(np.abs(var_shp_high_cnt)[iii],np.abs(var_shp_low_cnt)[iii]) for iii in \
#                                         range(0,len(var_shp_high_cnt))])-np.abs(np.abs(var_shp_high_cnt)-\
#                    np.abs(var_shp_low_cnt)))*np.sign(var_shp_high_cnt)
#            transfer_wns_shp_cnt[np.sign(var_shp_high_cnt)*np.sign(var_shp_low_cnt)>0]=np.nan
#            shp_transfer_cnt[inds_event] = transfer_wns_shp_cnt
#        mw_transfer.mask = mw_transfer*0
#        shp_transfer.mask = shp_transfer*0
#        mw_transfer.mask[np.where(np.isnan(mw_transfer))]=True
#        shp_transfer.mask[np.where(np.isnan(shp_transfer))]=True
#        mw_transfer_cnt.mask = mw_transfer_cnt*0
#        shp_transfer_cnt.mask = shp_transfer_cnt*0
#        mw_transfer_cnt.mask[np.where(np.isnan(mw_transfer_cnt))]=True
#        shp_transfer_cnt.mask[np.where(np.isnan(shp_transfer_cnt))]=True

    vars_transfers_low = [var_exp_shp_low_smth,var_exp_mw_low_smth,var_exp_rmw_low_smth,var_exp_yslp_low_smth]
    vars_transfers_high = [var_exp_shp_high_smth,var_exp_mw_high_smth,var_exp_rmw_high_smth,var_exp_yslp_high_smth]

    transfers = []
    transfers_cnt = []

    if type_data=='WRF':
        for i in range(0,len(vars_transfers_low)):
            transfer_i = np.ma.copy(windmaxs)*0
            transfer_cnt_i = np.ma.copy(windmaxs)*0
            for event in list(set(cycnames)):
                inds_event = np.where(cycnames==event)[0]
                time_vect = dates      

                var_low = vars_transfers_low[i][inds_event]
                var_high = vars_transfers_high[i][inds_event]
                t_vect = time_vect[inds_event]
                #if varname=='mw_low':
                flag_fluct_low,flag_vars_low,flag_pk_low,flag_tg_low = extract_events_from_sig(var_low,t_vect)
                var_low_cnt = np.gradient(smth_sig_expvar_pct(var_low,cutoff_period=ct_per,t_vect=np.array([(tt-datetime.datetime(1,1,1)).total_seconds() for tt in t_vect])))
                flag_fluct_high,flag_vars_high,flag_pk_high,flag_tg_high = extract_events_from_sig(var_high,t_vect)
                var_high_cnt = np.gradient(smth_sig_expvar_pct(var_high,cutoff_period=ct_per,t_vect=np.array([(tt-datetime.datetime(1,1,1)).total_seconds() for tt in t_vect])))
                transfer_wns= (np.array([max(np.abs(flag_vars_high)[iii],np.abs(flag_vars_low)[iii]) for iii in \
                                         range(0,len(flag_vars_high))])-np.abs(np.abs(flag_vars_high)-\
                                         np.abs(flag_vars_low)))*np.sign(flag_vars_high)
                transfer_wns[np.sign(flag_vars_high)*np.sign(flag_vars_low)>0]=np.nan
                transfer_i[inds_event] = transfer_wns
                transfer_wns_cnt = (np.array([max(np.abs(var_high_cnt)[iii],np.abs(var_low_cnt)[iii]) for iii in \
                                         range(0,len(var_high_cnt))])-np.abs(np.abs(var_high_cnt)-\
                                         np.abs(var_low_cnt)))*np.sign(var_high_cnt)
                transfer_wns_cnt[np.sign(var_high_cnt)*np.sign(var_low_cnt)>0]=np.nan
                transfer_cnt_i[inds_event] = transfer_wns_cnt
            transfer_i.mask = transfer_i*0
            transfer_i.mask[np.where(np.isnan(transfer_i))]=True
            transfer_cnt_i.mask = transfer_cnt_i*0
            transfer_cnt_i.mask[np.where(np.isnan(transfer_cnt_i))]=True
            transfers.append(transfer_i)
            transfers_cnt.append(transfer_cnt_i)
    else:
        for i in range(0,len(vars_transfers_low)):
            transfer_i = np.ma.copy(windmaxs)*0
            transfer_cnt_i = np.ma.copy(windmaxs)*0
            transfers.append(transfer_i)
            transfers_cnt.append(transfer_cnt_i)

    if plot_radial_profiles:
        
        for ii in range(0,len(radial_profiles_scaled)):
            fig = plt.figure(figsize=(5,5))
            plt.plot(radius_vectors_km_scaled[ii],radial_profiles_scaled[ii],c='k',lw=4)
            plt.plot(radius_vectors_km_scaled[ii],radial_profiles_scaled_ic[ii],c='y',lw=3,label='eyewall profile')
            plt.plot(radius_vectors_km_scaled[ii],radial_profiles_scaled_nc[ii],c='r',lw=3,label='near-core profile')
            plt.axvspan(0,radius_vectors_km_scaled[ii][radial_profiles_scaled_ic[ii].argmin()],color='b',alpha=0.3,label='eye area')
            plt.axvspan(radius_vectors_km_scaled[ii][radial_profiles_scaled_ic[ii].argmin()],radius_vectors_km_scaled[ii][radial_profiles_scaled_ic[ii].argmax()],color='y',alpha=0.3,label='eyewall area')
            plt.axvspan(radius_vectors_km_scaled[ii][radial_profiles_scaled[ii].argmax()],3*radius_vectors_km_scaled[ii][radial_profiles_scaled[ii].argmax()],color='r',alpha=0.3,label='near-core area')
            
            plt.legend(loc='lower right',fontsize='large')
            plt.xlim((0,3.2*radius_vectors_km_scaled[ii][radial_profiles_scaled[ii].argmax()]))
            plt.xlabel('Radius (km)')
            plt.ylabel('Azimuthally-averaged Wind Speed ($m.s^{-1}$)')
            plt.ylim((0,np.max(radial_profiles_scaled[ii])+5))
            plt.grid(True)
            safe = imgIDs[ii]
            sat_img = safe[0:2]
            if sat_img == 'S1':
                sat_img = 'S1'
            else:
                sat_img='RS2'
            path_img = path_out_proc+sat_img+'/plots/'+safe+'/'
            if not os.path.isdir(path_img):
                os.system('mkdir -p '+path_img)
            plt.savefig(path_img+'radial_profile_comp_chavas_'+safe+'.png',dpi=200)
            plt.close(fig)

    neutral_var = windmaxs_bt*0+10
    random_val_0 = np.random.normal(size=len(windmaxs_bt))
    random_val_1 = np.random.normal(size=len(windmaxs_bt))
    random_val_2 = np.random.normal(size=len(windmaxs_bt))
    random_val_3 = np.random.normal(size=len(windmaxs_bt))

    variables = [imgIDs,neutral_var,cycnames,dates,years,basins,windmaxs_bt,categories,
                 rmws_bt,np.log(rmws_bt),trspds,int_rate_6h,
                 int_rate_1h,int_rate_3h,int_rate_6h,int_rate_12h,int_rate_18h,int_rate_24h,int_rate_36h,int_rate_48h,
                 int_rate_1h_1hb,int_rate_3h_2hb,int_rate_3h_3hb,int_rate_6h_b,int_rate_9h_9hb,int_rate_12h_12hb,
                 int_rate_1h_1ha,int_rate_3h_2ha,int_rate_3h_3ha,int_rate_6h_a,int_rate_9h_9ha,int_rate_12h_12ha,
                 int_rate_rate_1h,int_rate_rate_3h,int_rate_rate_6h,int_rate_rate_12h,int_rate_rate_18h,int_rate_rate_24h,
                 int_rates_smth[0],int_rates_smth[1],int_rates_smth[2],int_rates_smth[3],int_rates_smth[4],
                 int_rates_rates_smth[0],int_rates_rates_smth[1],int_rates_rates_smth[2],int_rates_rates_smth[3],int_rates_rates_smth[4],
                 vars_life_cycle[0],vars_life_cycle[1],vars_life_cycle[2],vars_life_cycle[3],vars_life_cycle[4],vars_life_cycle[5],
                 maturity,
                 #sst_100s,sst_200s,cw_100s,cw_200s,
                 lons_eye,lats_eye,np.abs(lats_eye),windmaxs,windmaxs_smth,V1,R1,R1_bis,
                 rmws,np.log(R1),1/rmws,r_eye_0,r_eye_1,yslp_mean_avg,1/yslp_mean_avg,np.log(yslp_mean_avg),
                 #rmse_avg_prof_chavas_inner_core/windmaxs,rmse_avg_prof_chavas_inner_core_gradient,
                 #ck_cd_adjusted,adjustment_power_ic,adjustment_power_oc,
                 radial_prof_grads,grad_eyewall,grad_eyewall-V1/R1,grad_NC,
                 dt_radial_prof_grads,dt_grad_eyewall,dt_ew_cmp_rk,dt_grad_NC,
                 (windmaxs-avg_eye_wind)/rmws,
                 (windmaxs-avg_eye_wind)/rmws-yslp_max_1,(windmaxs-avg_eye_wind)/rmws-yslp_max_2,
                 np.log((windmaxs-avg_eye_wind)/rmws),
                 resiliency,dt_resiliency,mean_grad_nc_2,mean_grad_nc_3,mean_grad_nc_2/windmaxs,mean_grad_nc_3/windmaxs,mean_secder_nc_2,mean_secder_nc_3,
                 hetero_ratio,int_shp,int_rmw,int_r34,int_mw,int_yslp1,
                 var_shp,var_rmw,var_r34,var_mw,var_yslp1,
                 1/(var_shp),1/(var_rmw),1/(var_r34),1/(var_mw),1/(var_yslp1),
                 np.log(var_shp),np.log(var_rmw),np.log(var_r34),np.log(var_mw),np.log(var_yslp1),var_exp_2D_wn1,var_exp_2D_wn2,
                 var_exp_2D_wn3,var_exp_2D_wn4,var_exp_2D_wn5,
                 var_exp_2D_wnlow,var_exp_2D_wnmid,var_exp_2D_wnhigh,
                 dt_var_exp_2D_wn1,dt_var_exp_2D_wn2,
                 dt_var_exp_2D_wn3,dt_var_exp_2D_wn4,dt_var_exp_2D_wn5,
                 dt_var_exp_2D_wnlow,dt_var_exp_2D_wnmid,dt_var_exp_2D_wnhigh,
                 mean_wn_2D, 
                 std_wn_2D,angles_2rmw_wn1,perturb_angle_wn1,np.log(perturb_angle_wn1),
                 mean_nbcomp_expvar,std_nbcomp_expvar,
                 #shear_2days,np.abs(shear_2days),np.log(np.abs(shear_2days)),shear_1day,np.abs(shear_1day),np.log(np.abs(shear_1day)),
                 expvar_shp[1],expvar_shp[2],expvar_shp[3],expvar_shp[4],expvar_shp[5],
                 expvar_mw[1],expvar_mw[2],expvar_mw[3],expvar_mw[4],expvar_mw[5],
                 expvar_rmw[1],expvar_rmw[2],expvar_rmw[3],expvar_rmw[4],expvar_rmw[5],
                 expvar_yslp[1],expvar_yslp[2],expvar_yslp[3],expvar_yslp[4],expvar_yslp[5],
                 dt_wn1[0],dt_wn1[1],dt_wn1[2],dt_wn1[3],
                 dt_wn2[0],dt_wn2[1],dt_wn2[2],dt_wn2[3],
                 dt_wn3[0],dt_wn3[1],dt_wn3[2],dt_wn3[3],
                 dt_wn4[0],dt_wn4[1],dt_wn4[2],dt_wn4[3],
                 dt_wn5[0],dt_wn5[1],dt_wn5[2],dt_wn5[3],
                 dt_wnlow[0],dt_wnlow[1],dt_wnlow[2],dt_wnlow[3],
                 dt_wnmid[0],dt_wnmid[1],dt_wnmid[2],dt_wnmid[3],
                 dt_wnhigh[0],dt_wnhigh[1],dt_wnhigh[2],dt_wnhigh[3],
                 int_var_6ha_shp,int_var_6ha_mw,int_var_6ha_rmw,int_var_6ha_yslp,
                 vars_dh[names_vars_proc_dh=='MAXWIND'].squeeze()[0,:,0],vars_dh[names_vars_proc_dh=='MAXWIND'].squeeze()[0,:,1],             
                 vars_dh[names_vars_proc_dh=='RMW'].squeeze()[0,:,0],vars_dh[names_vars_proc_dh=='RMW'].squeeze()[0,:,1],
                 vars_dh[names_vars_proc_dh=='VAR_SHP'].squeeze()[0,:,0],vars_dh[names_vars_proc_dh=='VAR_SHP'].squeeze()[0,:,1],
                 vars_dh[names_vars_proc_dh=='VAR_MW'].squeeze()[0,:,0],vars_dh[names_vars_proc_dh=='VAR_MW'].squeeze()[0,:,1],
                 vars_dh[names_vars_proc_dh=='VAR_RMW'].squeeze()[0,:,0],vars_dh[names_vars_proc_dh=='VAR_RMW'].squeeze()[0,:,1],
                 vars_dh[names_vars_proc_dh=='VAR_DVDR'].squeeze()[0,:,0],vars_dh[names_vars_proc_dh=='VAR_DVDR'].squeeze()[0,:,1],                 
                 avg_eye_wind/windmaxs,var_eye_wind,var_exp_shp_low,var_exp_shp_mid,var_exp_shp_high,var_exp_rmw_low,var_exp_rmw_mid,var_exp_rmw_high,
                 var_exp_mw_low,var_exp_mw_mid,var_exp_mw_high,var_exp_yslp_low,var_exp_yslp_mid,var_exp_yslp_high,
                 var_shp_low,var_shp_mid,var_shp_high,var_rmw_low,var_rmw_mid,var_rmw_high,
                 var_mw_low,var_mw_mid,var_mw_high,var_yslp_low,var_yslp_mid,var_yslp_high,
                 transfers[0],transfers[1],transfers[2],transfers[3],
                 transfers_cnt[0],transfers_cnt[1],transfers_cnt[2],transfers_cnt[3],
                 random_val_0,random_val_1,random_val_2,random_val_3]

    variable_names = ['ID','NEUTRAL','EVENT','DATE','YEAR','BASIN','MAXWIND_BT','CAT',
                      'RMW_BT','LOG_RMW_BT','TRSPD','INT_RATE_D6H_BT',
                      'INT_RATE_D1H','INT_RATE_D3H','INT_RATE_D6H','INT_RATE_D12H','INT_RATE_D18H','INT_RATE_D24H','INT_RATE_D36H','INT_RATE_D48H',
                      'INT_RATE_D1H_1HB','INT_RATE_D3H_2HB','INT_RATE_D3H_3HB','INT_RATE_D6H_6HB','INT_RATE_D9H_9HB','INT_RATE_D12H_12HB',
                      'INT_RATE_D1H_1HA','INT_RATE_D3H_2HA','INT_RATE_D3H_3HA','INT_RATE_D6H_6HA','INT_RATE_D9H_9HA','INT_RATE_D12H_12HA',
                      'INT_RATE_RATE_D1H','INT_RATE_RATE_D3H','INT_RATE_RATE_D6H','INT_RATE_RATE_D12H','INT_RATE_RATE_D18H','INT_RATE_RATE_D24H',
                      'INT_RATE_SMTH_1H','INT_RATE_SMTH_3H','INT_RATE_SMTH_6H','INT_RATE_SMTH_12H','INT_RATE_SMTH_18H',
                      'INT_RATE_RATE_SMTH_1H','INT_RATE_RATE_SMTH_3H','INT_RATE_RATE_SMTH_6H','INT_RATE_RATE_SMTH_12H','INT_RATE_RATE_SMTH_18H',
                      'LC_PHASE_D1H','LC_PHASE_D2H','LC_PHASE_D3H','LC_PHASE_D6H','LC_PHASE_D9H','LC_PHASE_D12H',
                      'MATURITY',
                      #'SST_100','SST_200','CW_100','CW_200',
                      'LON','LAT','ABS_LAT',
                      'MAXWIND','MAXWIND_SMTH','MAXWIND_AZIM_AVG','RMW_AZIM_AVG','RMW_AZIM_AVG_BIS',
                      'RMW','LOG_RMW','INV_RMW','EYE_RADIUS','EYEWALL_RADIUS','DVDR','INV_DVDR','LOG_DVDR',
                      #'RMSE_CHAVAS_IC','RMSE_CHAVAS_GRAD_IC',
                      #'CK_CD_ADJUSTED','IC_ADJUST_POWER','OC_ADJUST_POWER',
                      'EYEWALL_GRAD_AVG','EYEWALL_GRAD','EYEWALL_GRAD_v_RK','NC_GRAD',
                      'DT_EYEWALL_GRAD_AVG','DT_EYEWALL_GRAD','DT_EYEWALL_GRAD_v_RK','DT_NC_GRAD',
                      'MAXWND_%_RMW','RANKINE_DIST_1','RANKINE_DIST_2',
                      'LOG_MAXWND_%_RMW',
                      'RESILIENCY','DT_RESILIENCY','MEAN_GRAD_NC_2','MEAN_GRAD_NC_3','MEAN_GRAD_NC_2_MAXWND','MEAN_GRAD_NC_3_MAXWND','MEAN_SECDER_NC_2','MEAN_SECDER_NC_3',
                      'HRATIO','INT_SHP','INT_RMW','INT_R34',
                      'INT_MW','INT_DVDR','VAR_SHP','VAR_RMW','VAR_R34',
                      'VAR_MW','VAR_DVDR','INV_VAR_SHP','INV_VAR_RMW','INV_VAR_R34',
                      'INV_VAR_MW','INV_VAR_DVDR','LOG_VAR_SHP','LOG_VAR_RMW','LOG_VAR_R34',
                      'LOG_VAR_MW','LOG_VAR_DVDR',
                      'VAR_EXP_WN1','VAR_EXP_WN2',
                      'VAR_EXP_WN3','VAR_EXP_WN4','VAR_EXP_WN5',
                      'VAR_EXP_WNLOW','VAR_EXP_WNMID','VAR_EXP_WNHIGH',
                      'DT_VAR_EXP_WN1','DT_VAR_EXP_WN2',
                      'DT_VAR_EXP_WN3','DT_VAR_EXP_WN4','DT_VAR_EXP_WN5',
                      'DT_VAR_EXP_WNLOW','DT_VAR_EXP_WNMID','DT_VAR_EXP_WNHIGH',
                      'MEAN_WN_2D','STD_WN_2D','DIFF_ANGLE_WN1','PERTURB_ANGLE_WN1','LOG_PERTURB_ANGLE_WN1',
                      'MEAN_NBCMP_EXPVAR','STD_NBCMP_EXPVAR',
                      #'SHEAR_2DAYS','ABS_SHEAR_2DAYS','LOG_ABS_SHEAR_2DAYS','SHEAR_1DAY','ABS_SHEAR_1DAY','LOG_ABS_SHEAR_1DAY',
                      'SHP_WN1','SHP_WN2','SHP_WN3','SHP_WN4','SHP_WN5',
                      'MW_WN1','MW_WN2','MW_WN3','MW_WN4','MW_WN5',
                      'RMW_WN1','RMW_WN2','RMW_WN3','RMW_WN4','RMW_WN5',
                      'DVDR_WN1','DVDR_WN2','DVDR_WN3','DVDR_WN4','DVDR_WN5',
                      'DT_WN1_SHP','DT_WN1_MW','DT_WN1_RMW','DT_WN1_DVDR',
                      'DT_WN2_SHP','DT_WN2_MW','DT_WN2_RMW','DT_WN2_DVDR',
                      'DT_WN3_SHP','DT_WN3_MW','DT_WN3_RMW','DT_WN3_DVDR',
                      'DT_WN4_SHP','DT_WN4_MW','DT_WN4_RMW','DT_WN4_DVDR',
                      'DT_WN5_SHP','DT_WN5_MW','DT_WN5_RMW','DT_WN5_DVDR',
                      'DT_WNLOW_SHP','DT_WNLOW_RMW','DT_WNLOW_MW','DT_WNLOW_DVDR',
                      'DT_WNMID_SHP','DT_WNMID_RMW','DT_WNMID_MW','DT_WNMID_DVDR',
                      'DT_WNHIGH_SHP','DT_WNHIGH_RMW','DT_WNHIGH_MW','DT_WNHIGH_DVDR',
                      'INTEGRAL_VAR_SHP','INTEGRAL_VAR_MW','INTEGRAL_VAR_RMW','INTEGRAL_VAR_DVDR',
                      'MAXWND_1HB','MAXWND_1HA','RMW_1HB','RMW_1HA',
                      'VAR_SHP_1HB','VAR_SHP_1HA','VAR_MW_1HB','VAR_MW_1HA','VAR_RMW_1HB','VAR_RMW_1HA','VAR_DVDR_1HB','VAR_DVDR_1HA',
                      'FRACTION_EYE_WIND','VAR_EYE_WIND',
                      'VAR_EXP_SHP_LOW','VAR_EXP_SHP_MID','VAR_EXP_SHP_HIGH',
                      'VAR_EXP_RMW_LOW','VAR_EXP_RMW_MID','VAR_EXP_RMW_HIGH',
                      'VAR_EXP_MW_LOW','VAR_EXP_MW_MID','VAR_EXP_MW_HIGH',
                      'VAR_EXP_DVDR_LOW','VAR_EXP_DVDR_MID','VAR_EXP_DVDR_HIGH',
                      'VAR_SHP_LOW','VAR_SHP_MID','VAR_SHP_HIGH','VAR_RMW_LOW','VAR_RMW_MID','VAR_RMW_HIGH',
                      'VAR_MW_LOW','VAR_MW_MID','VAR_MW_HIGH','VAR_DVDR_LOW','VAR_DVDR_MID','VAR_DVDR_HIGH',
                      'SHP_TRANSFER','MW_TRANSFER','RMW_TRANSFER','DVDR_TRANSFER',
                      'SHP_TRANSFER_CNT','MW_TRANSFER_CNT','RMW_TRANSFER_CNT','DVDR_TRANSFER_CNT',
                      'RANDOM_0','RANDOM_1','RANDOM_2','RANDOM_3']

    variable_long_names = ['Image ID','Neutral','Event name','Event date','Year','Basin',
                           '$V_{MAX}$ ($m.s^{-1}$, from BT)',
                           'Category (Saffir-Simpson scale)',
                           'RMW (km, from b.-t.)','Logarithm of Radius of Maximum Wind (km, from b.-t.)',
                           'Translation speed ($m.s^{-1}$, from b.-t.)','Intensification rate ($m.s^{-1}.day^{-1}$, from BT)',
                           '$\partial_{t}(V_{MAX})^{1H}$','$\partial_{t}(V_{MAX})^{3H}$','$\partial_{t}(V_{MAX})^{6H}$','$\partial_{t}(V_{MAX})$','$\partial_{t}(V_{MAX})^{18H}$','$\partial_{t}(V_{MAX})^{24H}$','$\partial_{t}(V_{MAX})^{36H}$','$\partial_{t}(V_{MAX})^{48H}$',
                           'Intensification rate ($m.s^{-1}.day^{-1}, \Delta2H, t-1H$)','Intensification rate ($m.s^{-1}.day^{-1}$, \Delta4H$, t-2H)',
                           'Intensification rate ($m.s^{-1}.day^{-1}, \Delta6H, t-3H$)','Intensification rate ($m.s^{-1}.day^{-1}$, t-6H)',
                           'Intensification rate ($m.s^{-1}.day^{-1}$, t-6H)','Intensification rate ($m.s^{-1}.day^{-1}, \Delta24H$, t-12H)',
                           'Intensification rate ($m.s^{-1}.day^{-1}, \Delta2H$, t+1H)','Intensification rate ($m.s^{-1}.day^{-1}, \Delta4H$, t+2H)',
                           'Intensification rate ($m.s^{-1}.day^{-1}, \Delta6H$, t+3H)','Intensification rate ($m.s^{-1}.day^{-1}$, t+6H)',
                           'Intensification rate ($m.s^{-1}.day^{-1}$, t+6H)','Intensification rate ($m.s^{-1}.day^{-1}, \Delta24H$, t+12H)',
                           '$\partial^{2}_{t}(V_{MAX})^{1H}$','$\partial^{2}_{t}(V_{MAX})^{3H}$','$\partial^{2}_{t}(V_{MAX})^{6H}$','$\partial^{2}_{t}(V_{MAX})$','$\partial^{2}_{t}(V_{MAX})^{18H}$','$\partial^{2}_{t}(V_{MAX})^{24H}$',
                           '$\partial_{t}(V_{MAX})^{1H}$','$\partial_{t}(V_{MAX})^{3H}$','$\partial_{t}(V_{MAX})^{6H}$','$\partial_{t}(V_{MAX})$','$\partial_{t}(V_{MAX})^{18H}$',
                           '$\partial^{2}_{t}(V_{MAX})^{1H}$','$\partial^{2}_{t}(V_{MAX})^{3H}$','$\partial^{2}_{t}(V_{MAX})^{6H}$','$\partial^{2}_{t}(V_{MAX})$','$\partial^{2}_{t}(V_{MAX})^{18H}$',
                           'Life cycle phase ($m.s^{-1}.day^{-1}, \Delta2H$)','Life cycle phase ($m.s^{-1}.day^{-1}, \Delta4H$)',
                           'Life cycle phase ($m.s^{-1}.day^{-1}, \Delta6H$)','Life cycle phase ($m.s^{-1}.day^{-1}, \Delta12H$)',
                           'Life cycle phase ($m.s^{-1}.day^{-1}, \Delta18H$)','Life cycle phase ($m.s^{-1}.day^{-1}, \Delta24H$)',
                           'TC maturity',
                           #'SST (100 km radius)','SST (200 km radius)','Cold Wake (100 km radius)','Cold Wake (200 km radius)',
                           'TC center longitude','TC center latitude','Abs. latitude',
                           '$V_{MAX}$','$V_{MAX}$','Azimuthally Averaged Maximum Wind ($m.s{-1}$)','RMW','RMW',
                           'RMW','Logarithm of Radius of maximum wind (km)','Inverse of Radius of maximum wind (km)','Eye outer limit radius (km)','Eyewall outer limit radius (km)',
                           'Average inner-core wind radial gradient (dV/dR, $m.s^{-1}.km^{-1}$)','Inverse of average inner-core wind radial gradient (dV/dR, $m.s^{-1}.km^{-1}$)',
                           'Logarithm of average inner-core wind radial gradient (dV/dR, $m.s^{-1}.km^{-1}$)',
                           #'RMSE between Chavas profile and average radial profile','RMSE between gradient of Chavas profile and gradient of average radial profile',
                           #'Ck/Cd value for adjustment to ER11','Adjustment power for inner-core radial model','Adjustment power for outer-core radial model',
                           'Eyewall radial gradient','$dV/dR_{EW}$','$dV/dR_{EW} - V_{MAX}/RMW$','$dV/dR_{NC}$',
                           'dt(Eyewall radial gradient)','$\partial_{t}(dV/dR_{EW})$','$\partial_{t}(dV/dR_{EW} - V_{MAX}/RMW)$','$\partial_{t}(dV/dR_{NC})$',
                           '(Max. Wind-central wind)/RMW',
                           'Difference between Rankine approx. and dV/dR (1)','Difference between Rankine approx. and dV/dR (2)',
                           'Logarithm of (Max. Wind-central wind)/RMW',
                           '$Res_{AZ}$','$\partial_{t}(Res_{AZ})$','Average near-core gradient, R<2RMW','Average near-core gradient, R<3RMW',
                           'Scaled average near-core gradient, R<2RMW','Scaled average near-core gradient, R<3RMW',
                           'Average near-core second der., R<2RMW','Average near-core second der., R<3RMW',
                           'Heterogeneity ratio',
                           '$ES_{AZ}$ spectrum integral','RMW spectrum integral','R34 spectrum integral',
                           'Max. wind spectrum integral','dV/dR spectrum integral','$Var(ES_{AZ})$','$Var(RMW_{AZ})$','R34 variance',
                           '$Var(Vmax_{AZ})$','$Var(dV/dR_{AZ})$','Inverse of $ES_{AZ}$ variance','Inverse of RMW variance','Inverse of R34 variance',
                           'Inverse of Max. wind variance','Inverse of dV/dR variance','Logarithm of $ES_{AZ}$ variance','Logarithm of RMW variance','Logarithm of R34 variance',
                           'Logarithm of Max. wind variance','Logarithm of dV/dR variance',
                           'WN 1$\%EV$',
                           'WN 2$\%EV$','WN 3$\%EV$',
                           'WN 4$\%EV$','WN 5$\%EV$',
                           'WN 1-2$\%EV$','WN 3-5$\%EV$','WN 6-180$\%EV$',
                           'dt(WN 1$\%EV$',
                           'dt(WN 2$\%EV$','dt(WN 3$\%EV$',
                           'dt(WN 4$\%EV$','dt(WN 5$\%EV$',
                           'dt(WNs 1-2$\%EV$','dt(WNs 3-5$\%EV$',
                           'dt(WNs 6-180$\%EV)$',
                           'Average dominant wave number on the wind field',
                           'Standard deviation of dominant wavenumbers',
                           'Orientation of WN1 at 2RMW','Perturbation of WN1 angle distribution','Log. Perturbation of\n WN1 angle distribution',
                           'Average number of components explaining 90% of the variance',
                           'Standard deviation of number of components exp. 90% of the variance',
    #                       'Vertical wind shear 2 days before TC passage','Absolute vertical wind shear 2 days before TC passage',
    #                       'Logarithm of Absolute vertical wind shear 2 days before TC passage','Vertical wind shear 1 day before TC passage',
    #                       'Absolute vertical wind shear 1 day before TC passage','Logarithm of Absolute vertical wind shear 1 day before TC passage',
                           '$ES_{AZ}$ WN 1','$ES_{AZ}$ WN 2',
                           '$ES_{AZ}$ WN 3','$ES_{AZ}$ WN 4',
                           '$ES_{AZ}$ WN 5',
                           '$Vmax_{AZ}$ WN 1','$Vmax_{AZ}$ WN 2',
                           '$Vmax_{AZ}$ WN 3','$Vmax_{AZ}$ WN 4',
                           '$Vmax_{AZ}$ WN 5',
                           '$RMW_{AZ}$ WN 1','$RMW_{AZ}$ WN 2',
                           '$RMW_{AZ}$ WN 3','$RMW_{AZ}$ WN 4',
                           '$RMW_{AZ}$ WN 5',
                           '$dV/dR_{AZ}$ WN 1','$dV/dR_{AZ}$ WN 2',
                           '$dV/dR_{AZ}$ WN 3','$dV/dR_{AZ}$ WN 4',
                           '$dV/dR_{AZ}$ WN 5',
                           'DT_WN1_SHP','DT_WN1_MW','DT_WN1_RMW','DT_WN1_DVDR',
                           'DT_WN2_SHP','DT_WN2_MW','DT_WN2_RMW','DT_WN2_DVDR',
                           'DT_WN3_SHP','DT_WN3_MW','DT_WN3_RMW','DT_WN3_DVDR',
                           'DT_WN4_SHP','DT_WN4_MW','DT_WN4_RMW','DT_WN4_DVDR',
                           'DT_WN5_SHP','DT_WN5_MW','DT_WN5_RMW','DT_WN5_DVDR',
                           '$\partial_{t}(Var_{0-2}(ES_{AZ}))$','$\partial_{t}(Var_{0-2}(RMW_{AZ}))$','$\partial_{t}(Var_{0-2}(Vmax_{AZ}))$','$\partial_{t}(Var_{0-2}(dV/dR_{AZ}))$',
                           '$\partial_{t}(Var_{3-5}(ES_{AZ}))$','$\partial_{t}(Var_{3-5}(RMW_{AZ}))$','$\partial_{t}(Var_{3-5}(Vmax_{AZ}))$','$\partial_{t}(Var_{3-5}(dV/dR_{AZ}))$',
                           '$\partial_{t}(Var_{6-180}(ES_{AZ}))$','$\partial_{t}(Var_{6-180}(RMW_{AZ}))$','$\partial_{t}(Var_{6-180}(Vmax_{AZ}))$','$\partial_{t}(Var_{6-180}(dV/dR_{AZ}))$',
                           'INTEGRAL_VAR_SHP','INTEGRAL_VAR_MW','INTEGRAL_VAR_RMW','INTEGRAL_VAR_DVDR',
                           'MAXWND_1HB','MAXWND_1HA','RMW_1HB','RMW_1HA',
                           'VAR_SHP_1HB','VAR_SHP_1HA','VAR_MW_1HB','VAR_MW_1HA','VAR_RMW_1HB','VAR_RMW_1HA','VAR_DVDR_1HB','VAR_DVDR_1HA',
                           'Wind Speed in the eye w.r.t. Max. Wind','Variance of wind speed in the eye ($m.s^{-1}$)',
                           '$Var_{0-2}(ES_{AZ})$','$Var_{3-5}(ES_{AZ})$','$Var_{6-180}(ES_{AZ})$',
                           '$Var_{0-2}(RMW_{AZ})$','$Var_{3-5}(RMW_{AZ})$','$Var_{6-180}(RMW_{AZ})$',
                           '$Var_{0-2}(Vmax_{AZ})$','$Var_{3-5}(Vmax_{AZ})$','$Var_{6-180}(Vmax_{AZ})$',
                           '$Var_{0-2}(dV/dR_{AZ})$','$Var_{3-5}(dV/dR_{AZ})$','$Var_{6-180}(dV/dR_{AZ})$',
                           'Power level of WNs 0-2 for $ES_{AZ}$','Power level of WNs 3-5 for $ES_{AZ}$','Power level of WNs 6-180 for$ES_{AZ}$',
                           'Power level of WNs 0-2 for RMW','Power level of WNs 3-5 for RMW','Power level of WNs 6-180 for RMW',
                           'Power level of WNs 0-2 for Max. Wind','Power level of WNs 3-5 for Max. Wind','Power level of WNs 6-180 for Max. Wind',
                           'Power level of WNs 0-2 for dV/dR','Power level of WNs 3-5 for dV/dR','Power level of WNs 6-180 for dV/dR',
                           '$ES_{AZ}$ Discrete WNT$',' $Vmax_{AZ}$ Discrete WNT$',
                           '$RMW_{AZ} Discrete WNT$','$dV/dR_{AZ}$ Discrete WNT$',
                           '$WNT(ES_{AZ})$','$WNT(Vmax_{AZ})$',
                           '$WNT(RMW_{AZ})$','$WNT(dV/dR_{AZ})$',
                           'Random 0','Random 1','Random 2','Random 3']

    variables_units = ['','','','','','',
                           '($m.s^{-1}$, from b.-t.)',
                           '(Saffir-Simpson scale)',
                           '(km, from b.-t.)','(km, from b.-t.)',
                           '($m.s^{-1}$, from b.-t.)',
                           '($m.s^{-1}.day^{-1})',
                           '($m.s^{-1}.day^{-1})','($m.s^{-1}.day^{-1})',
                           '($m.s^{-1}.day^{-1})','($m.s^{-1}.day^{-1})',
                           '($m.s^{-1}.day^{-1}$)','($m.s^{-1}.day^{-1}$, t-2H)',
                           '($m.s^{-1}.day^{-1}$)','($m.s^{-1}.day^{-1}$, t-6H)',
                           '($m.s^{-1}.day^{-1}$)','($m.s^{-1}.day^{-1}$, t-12H)',
                           '($m.s^{-1}.day^{-1}$, t+1H)','($m.s^{-1}.day^{-1}$, t+2H)',
                           '($m.s^{-1}.day^{-1}$, t+3H)','($m.s^{-1}.day^{-1}$, t+6H)',
                           '($m.s^{-1}.day^{-1}$, t+9H)','($m.s^{-1}.day^{-1}$, t+12H)',
                           '($m.s^{-1}.day^{-1}$)',
                           '($m.s^{-1}.day^{-1}$)','($m.s^{-1}.day^{-1}$)',
                           '($m.s^{-1}.day^{-1}$)','($m.s^{-1}.day^{-1}$)',
                           '(1H smoothing)','(3H smoothing)','(6H smoothing)',
                           '(12H smoothing)','Intensification rate (18H smoothing)',
                           '(1H smoothing)','(3H smoothing)','(6H smoothing)',
                           '(12H smoothing)','(18H smoothing)',
                           '($m.s^{-1}.day^{-1}, \Delta2H$)','($m.s^{-1}.day^{-1}, \Delta4H$)',
                           '($m.s^{-1}.day^{-1}, \Delta6H$)','($m.s^{-1}.day^{-1}, \Delta12H$)',
                           '($m.s^{-1}.day^{-1}, \Delta18H$)','($m.s^{-1}.day^{-1}, \Delta24H$)',
                           'TC maturity',
                           #'SST (100 km radius)','SST (200 km radius)','Cold Wake (100 km radius)','Cold Wake (200 km radius)',
                           'TC center longitude','TC center latitude','Abs. latitude',
                           '$V_{MAX}$','$V_{MAX}$','Azimuthally Averaged Maximum Wind ($m.s{-1}$)','RMW','RMW',
                           'RMW','Logarithm of Radius of maximum wind (km)','Inverse of Radius of maximum wind (km)','Eye outer limit radius (km)','Eyewall outer limit radius (km)',
                           'Average inner-core wind radial gradient (dV/dR, $m.s^{-1}.km^{-1}$)','Inverse of average inner-core wind radial gradient (dV/dR, $m.s^{-1}.km^{-1}$)',
                           'Logarithm of average inner-core wind radial gradient (dV/dR, $m.s^{-1}.km^{-1}$)',
                           #'RMSE between Chavas profile and average radial profile','RMSE between gradient of Chavas profile and gradient of average radial profile',
                           #'Ck/Cd value for adjustment to ER11','Adjustment power for inner-core radial model','Adjustment power for outer-core radial model',
                           'Eyewall radial gradient','$dV/dR_{EW}$','$dV/dR_{EW} - V_{MAX}/RMW$','$dV/dR_{NC}$',
                           'dt(Eyewall radial gradient','$\partial_{t}(dV/dR_{EW}$','$\partial_{t}(dV/dR_{EW} - V_{MAX}/RMW$','$\partial_{t}(dV/dR_{NC}$',
                           '(Max. Wind-central wind)/RMW',
                           'Difference between Rankine approx. and dV/dR (1)','Difference between Rankine approx. and dV/dR (2)',
                           'Logarithm of (Max. Wind-central wind)/RMW',
                           'Vortex Resiliency','dt(Vortex Resiliency','Average near-core gradient, R<2RMW','Average near-core gradient, R<3RMW',
                           'Scaled average near-core gradient, R<2RMW','Scaled average near-core gradient, R<3RMW',
                           'Average near-core second der., R<2RMW','Average near-core second der., R<3RMW',
                           'Heterogeneity ratio',
                           '$ES_{AZ}$ spectrum integral','RMW spectrum integral','R34 spectrum integral',
                           'Max. wind spectrum integral','dV/dR spectrum integral','$ES_{AZ}$ variance','$RMW_{AZ}$ variance','R34 variance',
                           '$V_{MAX}$ variance','$dV/dR_{AZ}$ variance','Inverse of $ES_{AZ}$ variance','Inverse of RMW variance','Inverse of R34 variance',
                           'Inverse of Max. wind variance','Inverse of dV/dR variance','Logarithm of $ES_{AZ}$ variance','Logarithm of RMW variance','Logarithm of R34 variance',
                           'Logarithm of Max. wind variance','Logarithm of dV/dR variance',
                           'WN 1 mean exp. var. (%)',
                           'WN 2 mean exp. var. (%)','WN 3 mean exp. var. (%)',
                           'WN 4 mean exp. var. (%)','WN 5 mean exp. var. (%)',
                           'WN 1-2 mean exp. var. (%)','WN 3-5 mean exp. var. (%)','WN 6-180 mean exp. var. (%)',
                           'dt(WN 1 mean exp. var. (%)',
                           'dt(WN 2 mean exp. var. (%)','dt(WN 3 mean exp. var. (%)',
                           'dt(WN 4 mean exp. var. (%)','dt(WN 5 mean exp. var. (%)',
                           'dt(WNs 1-2 mean exp. var. (%)','dt(WNs 3-5 mean exp. var. (%)',
                           'dt(WNs 6-180 mean exp. var. (%)',
                           'Average dominant wave number on the wind field',
                           'Standard deviation of dominant wavenumbers',
                           'Orientation of WN1 at 2RMW','Perturbation of WN1 angle distribution','Log. Perturbation of\n WN1 angle distribution',
                           'Average number of components explaining 90% of the variance',
                           'Standard deviation of number of components exp. 90% of the variance',
    #                       'Vertical wind shear 2 days before TC passage','Absolute vertical wind shear 2 days before TC passage',
    #                       'Logarithm of Absolute vertical wind shear 2 days before TC passage','Vertical wind shear 1 day before TC passage',
    #                       'Absolute vertical wind shear 1 day before TC passage','Logarithm of Absolute vertical wind shear 1 day before TC passage',
                           '$ES_{AZ}$ WN 1','$ES_{AZ}$ WN 2',
                           '$ES_{AZ}$ WN 3','$ES_{AZ}$ WN 4',
                           '$ES_{AZ}$ WN 5',
                           '$Vmax_{AZ}$ WN 1','$Vmax_{AZ}$ WN 2',
                           '$Vmax_{AZ}$ WN 3','$Vmax_{AZ}$ WN 4',
                           '$Vmax_{AZ}$ WN 5',
                           '$RMW_{AZ}$ WN 1','$RMW_{AZ}$ WN 2',
                           '$RMW_{AZ}$ WN 3','$RMW_{AZ}$ WN 4',
                           '$RMW_{AZ}$ WN 5',
                           '$dV/dR_{AZ}$ WN 1','$dV/dR_{AZ}$ WN 2',
                           '$dV/dR_{AZ}$ WN 3','$dV/dR_{AZ}$ WN 4',
                           '$dV/dR_{AZ}$ WN 5',
                           'DT_WN1_SHP','DT_WN1_MW','DT_WN1_RMW','DT_WN1_DVDR',
                           'DT_WN2_SHP','DT_WN2_MW','DT_WN2_RMW','DT_WN2_DVDR',
                           'DT_WN3_SHP','DT_WN3_MW','DT_WN3_RMW','DT_WN3_DVDR',
                           'DT_WN4_SHP','DT_WN4_MW','DT_WN4_RMW','DT_WN4_DVDR',
                           'DT_WN5_SHP','DT_WN5_MW','DT_WN5_RMW','DT_WN5_DVDR',
                           '$\partial_{t}({ES_{AZ}})$','$\partial_{t}(RMW)$','$\partial_{t}(MW)$','$\partial_{t}(DVDR)$',
                           '$\partial_{t}({ES_{AZ}})$','$\partial_{t}(RMW)$','$\partial_{t}(MW)$','$\partial_{t}(DVDR)$',
                           '$\partial_{t}({ES_{AZ}})$','$\partial_{t}(RMW)$','$\partial_{t}(MW)$','$\partial_{t}(DVDR)$',
                           'INTEGRAL_VAR_SHP','INTEGRAL_VAR_MW','INTEGRAL_VAR_RMW','INTEGRAL_VAR_DVDR',
                           'MAXWND_1HB','MAXWND_1HA','RMW_1HB','RMW_1HA',
                           'VAR_SHP_1HB','VAR_SHP_1HA','VAR_MW_1HB','VAR_MW_1HA','VAR_RMW_1HB','VAR_RMW_1HA','VAR_DVDR_1HB','VAR_DVDR_1HA',
                           'Wind Speed in the eye w.r.t. Max. Wind','Variance of wind speed in the eye ($m.s^{-1}$)',
                           '${ES_{AZ}}$','${ES_{AZ}}$','${ES_{AZ}}$',
                           '${RMW_{AZ}}$','${RMW_{AZ}}$','${RMW_{AZ}}$',
                           '${Vmax_{AZ}}$','${Vmax_{AZ}}$','${Vmax_{AZ}}$',
                           '${dV/dR_{AZ}}$','${dV/dR_{AZ}}$','${dV/dR_{AZ}}$',
                           'Power level of WNs 0-2 for $ES_{AZ}$','Power level of WNs 3-5 for $ES_{AZ}$','Power level of WNs 6-180 for$ES_{AZ}$',
                           'Power level of WNs 0-2 for RMW','Power level of WNs 3-5 for RMW','Power level of WNs 6-180 for RMW',
                           'Power level of WNs 0-2 for Max. Wind','Power level of WNs 3-5 for Max. Wind','Power level of WNs 6-180 for Max. Wind',
                           'Power level of WNs 0-2 for dV/dR','Power level of WNs 3-5 for dV/dR','Power level of WNs 6-180 for dV/dR',
                           '$ES_{AZ}$ Discrete WNT',' $Vmax_{AZ}$ Discrete WNT',
                           '$RMW_{AZ}$ Discrete WNT','$dV/dR_{AZ}$ Discrete WNT',
                           '$WNT(ES_{AZ})$','$WNT(Vmax_{AZ})$',
                           '$WNT(RMW_{AZ})$','$WNT(dV/dR_{AZ})$',
                           'Random 0','Random 1','Random 2','Random 3']

    for ii in range(0,len(variables)):
        var = np.copy(variables[ii])
        if ((type_data=='WRF') & (fct_smp>1)):
            inds_random = np.random.choice(len(var),len(var)/fct_smp)
            var = var[inds_random]
        var = np.ma.array(var)
        if len(var)>0:
            var.mask = np.arange(0,len(var))*0
        else:
            var.mask=0.
        var.mask[var==np.nan]=True
        variables[ii] = var

    flattened_vars = []
    for i in range(0,np.shape(variables)[1]):
        props_i = [[i,variable_names[j],variable_long_names[j],variables[0][i],variables[4][i],variables[3][i],variables[8][i],variables[j][i]]\
                   for j in range(0,len(variables))]
        flattened_vars.extend(props_i)

    flattened_vars = np.array(flattened_vars)

    dict_data = {'VAR_INDEX':flattened_vars[:,0],'VAR_NAME':flattened_vars[:,1],'VAR_LONG_NAME':flattened_vars[:,2],\
                 'VAR_ID':flattened_vars[:,3],\
                 'BASIN':flattened_vars[:,4],'YEAR':flattened_vars[:,5],'CAT':flattened_vars[:,6],'VAR_VALUE':flattened_vars[:,7]}
    data = pds.DataFrame(data=dict_data)

    ###      images à enlever     ###

    img_names_delete_sar = np.array(['S1A_IW_OWI_CM_20180421T063953_20180421T064029_021561_02528B',
                        'S1A_EW_OWIH_CM_20181005T192200_20181005T192500_024005_029F65',
                        'S1B_EW_OWIH_CM_20180208T001605_20180208T001805_009524_011249',
                        'S1A_IW_OWIH_CM_20181017T011247_20181017T011402_024169_02A4C5',
                        'S1A_EW_OWIH_CM_20160920T092323_20160920T092627_013134_014DC9',
                        'S1A_IW_OWIH_CM_20180107T021126_20180107T021241_020042_022264',
                        'S1A_IW_OWIH_CM_20180823T093905_20180823T093959_023372_028AED',
                        'S1A_EW_OWIH_CM_20180914T170504_20180914T170647_023697_029545',
                        'S1A_IW_OWIH_CM_20180806T011151_20180806T011245_023119_0282CD',
                        'S1B_IW_OWIH_CM_20180912T042156_20180912T042314_012677_017649',
                        'S1B_EW_OWIH_CM_20180120T020305_20180120T020607_009248_01093D',
                        'S1B_EW_OWIH_CM_20181004T093511_20181004T093712_013001_018034',
                        'S1A_EW_OWIH_CM_20180724T205502_20180724T205706_022941_027D46',
                        'S1A_EW_OWIH_CM_20160829T203410_20160829T203714_012820_01437E',
                        'S1A_IW_OWIH_CM_20180616T004702_20180616T004817_022375_026C31',
                        'S1B_IW_OWIH_CM_20180929T092801_20180929T092916_012928_017E09',
                        'S1B_EW_OWIH_CM_20180829T151110_20180829T151216_012479_01703D',
                        'S1B_EW_OWIH_CM_20181006T095207_20181006T095411_013030_01811B',
                        'S1A_EW_OWIH_CM_20180812T172848_20180812T173053_023216_0285E5',
                        'S1A_EW_OWIM_CM_20180905T034104_20180905T034309_023558_0290D7',
                        'S1A_IW_OWIH_CM_20191002T080415_20191002T080555_029277_0353A1',
                        'S1A_EW_OWIM_CM_20180819T032959_20180819T033303_023310_0288F7',
                        'S1A_IW_OWIH_CM_20191002T080415_20191002T080555_029277_0353A1',
                        'S1B_EW_OWIM_CM_20181005T215009_20181005T215213_013023_0180E1',
                        'S1A_IW_OWIH_CM_20180824T084311_20180824T084426_023386_028B5C',
                        'S1B_IW_OWIH_CM_20171015T184330_20171015T184511_007844_00DD96',
                        'S1A_EW_OWIM_CM_20160923T222132_20160923T222431_013186_014F7C',
                        'S1A_EW_OWIM_CM_20181005T100006_20181005T100311_023999_029F41',
                        'S1A_EW_OWIM_CM_20160926T093348_20160926T093714_013222_01509C',
                        'S1A_EW_OWIM_CM_20181025T203134_20181025T203308_024297_02A8D5',
                        'S1B_EW_OWIM_CM_20180120T020305_20180120T020607_009248_01093D',
                        'S1A_EW_OWIM_CM_20180925T211906_20180925T212211_023860_029AA3',
                        'S1B_EW_OWIM_CM_20181004T093407_20181004T093712_013001_018034',
                        'S1A_IW_OWIH_CM_20180807T203457_20180807T203609_023145_02839F',
                        'S1A_EW_OWIM_CM_20190308T142434_20190308T142620_026247_02EEA4',
                        'S1B_EW_OWIM_CM_20190309T141317_20190309T141622_015278_01C976',
                        'S1B_IW_OWIH_CM_20180912T042127_20180912T042314_012677_017649',
                        'S1A_IW_OWIH_CM_20190914T231126_20190914T231306_029024_034AF8',
                        'RS2__OWI_CM_20170727T201017_20170727T201126_50210_0240B',
                        'RS2__OWI_CM_20170802T185532_20170802T185648_50295_0B25E',
                        'RS2__OWI_CM_20180308T012408_20180308T012739_53400_9C4C8',
                        'RS2__OWI_CM_20150801T072303_20150801T072419_39827_E0BEB',
                        'RS2__OWI_CM_20150803T152928_20150803T153044_39860_E0BF0',
                        'RS2__OWI_CM_20160925T092440_20160925T092703_45845_28142',
                        'RS2__OWI_CM_20151023T124550_20151023T124825_41016_2D9AB',
                        'RS2__OWI_CM_20160825T093014_20160825T093130_45402_BDC5F',
                        'RS2__OWI_CM_20150510T215025_20150510T215141_38649_BDBE0',
                        'RS2__OWI_CM_20170918T220558_20170918T221002_50969_32A96'])
    
    img_names_delete_wrf = np.array(['LANE_20180824_070000', 'LANE_20180824_080000',
                                     'LANE_20180824_090000', 'LANE_20180824_100000',
                                     'LANE_20180824_110000', 'LANE_20180824_120000',
                                     'LANE_20180824_130000', 'LANE_20180824_140000',
                                     'LANE_20180824_150000', 'LANE_20180824_160000',
                                     'LANE_20180824_170000', 'LANE_20180824_180000',
                                     'LANE_20180824_190000', 'LANE_20180824_200000',
                                     'LANE_20180824_210000', 'LANE_20180824_220000',
                                     'LANE_20180824_230000', 'LANE_20180825_000000',
                                     'LANE_20180825_010000', 'LANE_20180825_020000',
                                     'LANE_20180825_030000', 'LANE_20180825_040000',
                                     'LANE_20180825_050000', 'LANE_20180825_060000', 
                                     'LANE_20180825_070000',
                                     'LANE_20180825_080000', 'LANE_20180825_090000',
                                     'LANE_20180825_100000', 'LANE_20180825_110000',
                                     'LANE_20180825_120000', 'LANE_20180825_130000',
                                     'LANE_20180825_140000', 'LANE_20180825_150000',
                                     'LANE_20180825_160000', 'LANE_20180825_170000',
                                     'MANGKHUT_20180914_160000',
                                     'MANGKHUT_20180915_070000', 'MANGKHUT_20180915_080000',
                                     'MANGKHUT_20180915_090000', 'MANGKHUT_20180915_100000',
                                     'MANGKHUT_20180915_110000', u'MANGKHUT_20180915_120000',
                                     'MANGKHUT_20180915_130000', 'MANGKHUT_20180915_140000',
                                     'MANGKHUT_20180915_150000', 'MANGKHUT_20180915_160000',
                                     'MANGKHUT_20180915_170000', 'MANGKHUT_20180915_180000',
                                     'MANGKHUT_20180915_190000', 'MANGKHUT_20180915_200000',
                                     'MANGKHUT_20180915_210000', 'MANGKHUT_20180915_220000',
                                     'MANGKHUT_20180915_230000', 'MANGKHUT_20180916_000000',
                                     'MANGKHUT_20180916_010000', 'MANGKHUT_20180916_020000',
                                     'TRAMI_20180929_160000','TRAMI_20180929_170000',
                                     'TRAMI_20180929_180000','TRAMI_20180929_190000',
                                     'TRAMI_20180929_200000','TRAMI_20180929_210000',
                                     'IRMA_20170907_100000',
                                     'IRMA_20170907_110000', 'IRMA_20170907_120000',
                                     'IRMA_20170907_130000', 'IRMA_20170907_140000',
                                     'IRMA_20170907_150000', 'IRMA_20170907_160000',
                                     'IRMA_20170907_170000', 'IRMA_20170907_180000',
                                     'IRMA_20170907_190000', 'IRMA_20170907_200000',
                                     'IRMA_20170907_210000', 'IRMA_20170907_220000',
                                     'IRMA_20170907_230000', 'IRMA_20170908_000000',
                                     'IRMA_20170908_020000', 'IRMA_20170908_030000',
                                     'IRMA_20170908_040000', 'IRMA_20170908_050000',
                                     'IRMA_20170908_060000', 'IRMA_20170908_070000',
                                     'IRMA_20170908_080000', 'IRMA_20170908_090000',
                                     'IRMA_20170908_100000', 'IRMA_20170908_110000',
                                     'IRMA_20170908_120000', 'IRMA_20170908_130000',
                                     'IRMA_20170908_140000', 'IRMA_20170908_150000',
                                     'IRMA_20170908_160000', 'IRMA_20170908_170000',
                                     'IRMA_20170908_180000', 'IRMA_20170908_190000',
                                     'IRMA_20170908_200000', 'IRMA_20170908_210000',
                                     'IRMA_20170908_220000', 'IRMA_20170908_230000',
                                     'IRMA_20170909_000000', 'IRMA_20170909_010000',
                                     'IRMA_20170909_020000', 'IRMA_20170909_030000',
                                     'IRMA_20170909_040000', 'IRMA_20170909_050000',
                                     'IRMA_20170909_060000', 'IRMA_20170909_070000',
                                     'IRMA_20170909_080000', 'IRMA_20170909_090000',
                                     'IRMA_20170909_100000', 'IRMA_20170909_110000',
                                     'FANI_20190501_220000', 'FANI_20190501_230000',
                                     'FANI_20190502_000000', 'FANI_20190502_010000',
                                     'FANI_20190502_020000', 'FANI_20190502_030000',
                                     'FANI_20190502_040000'])

    if type_data=='WRF':
        img_names_delete=img_names_delete_wrf
    else:
        img_names_delete=img_names_delete_sar

    exclude_IDs = [np.where(data.VAR_ID==ii)[0][0]/len(variable_names) for ii in img_names_delete if (len(np.where(data.VAR_ID==ii)[0])>0)]
    indices = []
    indices_pds = []
    for img in img_names_delete:
        if img in np.array(data.VAR_ID.tolist()):
            indices_pds.extend(np.where(np.array(data.VAR_ID.tolist())==img)[0])
            indices.append(np.where(np.array(imgIDs)==img)[0][0])
    data = data.drop(indices_pds)
    add_vars = [radius_scaled,radial_profiles_scaled,radial_profiles_scaled_radius_wind,radius_vectors_km_scaled,\
                windmaxs_distrib,windmaxs_distrib_smth,rmw_distrib,yslps_1,avg_eye_wind,times,int_vect]

    if do_chavas_adjustment:
        add_vars.append(diff_model_obs)
    
    for k in range(0,len(add_vars)):
        add_var = add_vars[k]
        if len(np.shape(add_var))>1.:
            add_var = add_var[::fct_smp]
            add_var = np.delete(add_var,indices,axis=0)
        add_vars[k] = add_var
#    int_vects = int_vect[::fct_smp]
#    time_vects = times[::fct_smp]
#    radial_profiles_scaled = radial_profiles_scaled[::fct_smp]
#    radial_profiles_scaled_radius_wind = radial_profiles_scaled_radius_wind[::fct_smp]
#    radius_vectors_km_scaled = radius_vectors_km_scaled[::fct_smp]
#    windmaxs_distrib = windmaxs_distrib[::fct_smp]
#    windmaxs_distrib_smth = windmaxs_distrib_smth[::fct_smp]
#    rmw_distrib = rmw_distrib[::fct_smp]
#    yslps_1 = yslps_1[::fct_smp]
#    avg_eye_wind = avg_eye_wind[::fct_smp]
#    diff_model_obs = diff_model_obs[::fct_smp]
#    radial_profiles_scaled = np.delete(radial_profiles_scaled,indices,axis=0)
#    radial_profiles_scaled_radius_wind = np.delete(radial_profiles_scaled_radius_wind,indices,axis=0)
#    radius_vectors_km_scaled = np.delete(radius_vectors_km_scaled,indices,axis=0)
#    int_vects = np.delete(int_vects,indices,axis=0)
#    time_vects = np.delete(time_vects,indices,axis=0)
    

        
    return data,exclude_IDs,add_vars

def get_data_from_dict(data_dict,varname):
    return np.ma.array(data_dict.VAR_VALUE[data_dict.VAR_NAME==varname].tolist(),mask=np.zeros(np.shape(np.array(data_dict.VAR_VALUE[data_dict.VAR_NAME==varname].tolist()))))

def get_long_label(var_short_name,data):
    if var_short_name=='NONE':
        return 'None'
    if var_short_name=='RANDOM':
        return 'Random'
    else:
        return data.VAR_LONG_NAME[data.VAR_NAME==var_short_name].values[0]

