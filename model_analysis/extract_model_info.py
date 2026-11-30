#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Thu Feb  7 10:35:49 2019

@author: lvinour
"""
import os
import sys
import datetime
import subprocess
import numpy as np
import scipy.interpolate as interp
import netCDF4 as nc4
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
from basic_functions import dist_km2deg, dist_deg
from data_process_lib import haversine, open_WRF_file, cmp_WRF_evolution,cmp_props_temp,track_eye_sar, center_eye, mask_outlier_points, mask_hetero, cart2pol_sar, \
RiMW_SAR, shape_extractions, check_pnt_in_field, extract_ellipses, extract_waveN_fields, secondary_eyewalls,\
comp_dist_pnt_border,cmp_eye_props,cat_saff_simp,extract_infos_bt,pol2norm,pol2cart
from file_lib import generate_output_file_netcdf
from data_plot_lib import plot_recap_image_infos,plot_recap_life_cycle
import pandas as pd

def orig_file_ref(path,flname):
    fl_out = open(path+'scfile_'+flname.split('/')[-2]+'.txt','w')
    fl_out.write(flname)
    fl_out.close()

def extract_model_step_info(model_files,time_steps,cyc_names,basins,outpath_gen,process_name,redos,dos,ii_beg='beg',ii_end='end',ssts=[],cws=[],shears=[]):
    if ii_beg=='beg' :
        ii_beg = 0
    if ii_end=='end' :
        ii_end = len(time_steps)
    outpath_gen_loc = outpath_gen+process_name+'/'
#    WRF_infos = []
    WRF_infos_dict = pd.DataFrame(data=[{}])
    for i in range(ii_beg,ii_end):
        print(str(i+1)+'/'+str(ii_end))
        ncfl = model_files[i]
        outdir_name = ncfl.split('/')[-3]+'_'+datetime.datetime.strftime(time_steps[i],format='%Y%m%d_%H%M%S')
        if not os.path.isdir(outpath_gen_loc+'data/'+outdir_name):
            os.system('mkdir -p '+outpath_gen_loc+'data/'+outdir_name)
        if not os.path.isdir(outpath_gen_loc+'plots/'+outdir_name):
            os.system('mkdir -p '+outpath_gen_loc+'plots/'+outdir_name)

        cycname = cyc_names[i]
        WRF_info_dict = {'ID':ncfl.split('/')[-1],'CYC_NAME':np.nan,'DATE':np.nan,'BASIN':np.nan,'CAT':np.nan,'T_VECT':np.nan,'LON_VECT':np.nan,'LAT_VECT':np.nan,'SPD_VECT':np.nan,\
                         'TRSPD':np.nan,'INT_RATE':np.nan,'STORM_DIR':np.nan,'EYE_POS':np.nan,'MAXWIND':np.nan,'RIMW':np.nan,\
                         'RMW':np.nan,'FFTS':np.nan,'INTEGRALS':np.nan,'R34':np.nan,'RMAXWND':np.nan,'WNDS':np.nan,\
                         'EYE_SLP_1':np.nan,'EYE_SLP_SMTH_1':np.nan,'EYE_SLP_2':np.nan,'EYE_SLP_SMTH_2':np.nan,'RADIUS':np.nan,\
                         'AZIM':np.nan,'LON_POL':np.nan,'LAT_POL':np.nan,'LOCS':np.nan,'LOCS_SMTH':np.nan,'EL_SHP':np.nan,\
                         'EL_MAXWND':np.nan,'EL_WR':np.nan,'FRAC_PTS_WR':np.nan,'ERR_WR_STD':np.nan,'LON_POL_BESS':np.nan,\
                         'LAT_POL_BESS':np.nan,'POWERS_WN_RADIAL_DISTRIB':np.nan,'ANGLES_WN_RADIAL_DISTRIB':np.nan,\
                         'WINDSPD_POL_CMPNTS':np.nan,'DIFF_WINDMAX_SIDES':np.nan,'ERROR_MESSAGE':np.nan}

        lon,lat,windspd,winddir,psfc,[vorticity] = open_WRF_file(ncfl,time_steps[i],addvars=['VORTICITY'])
        t_vect,lon_vect_p,lat_vect_p,lon_vect_v,lat_vect_v,spd_vect,psfc_vect = cmp_WRF_evolution(ncfl,[])

        trspd_wrf,int_rate_wrf,dir_trck_wrf = cmp_props_temp(t_vect,lon_vect_p,lat_vect_p,spd_vect,time_steps[i])
        trspd_wrf_b,int_rate_wrf_b,dir_trck_wrf_b = cmp_props_temp(t_vect,lon_vect_p,lat_vect_p,spd_vect,time_steps[i-1])
        trspd_wrf_a,int_rate_wrf_a,dir_trck_wrf_a = cmp_props_temp(t_vect,lon_vect_p,lat_vect_p,spd_vect,time_steps[i+1])
        
#        radmax = max(rmw_bt,r34_bt/2)

        inds_near_center = np.where((np.indices(np.shape(lon))[0]>=len(lon)/2-10)&(np.indices(np.shape(lon))[0]<len(lon)/2+10)&
                                    (np.indices(np.shape(lon))[1]>=len(lon[0])/2-10)&(np.indices(np.shape(lon))[1][0]<len(lon[0])/2+10))

        if (np.ma.max(windspd)*1.944>17.) & (float(len(np.where(windspd.mask)[0]))/np.size(windspd)<0.1) & \
            (float(len(np.where(windspd[inds_near_center].mask)[0]))/np.size(windspd[inds_near_center])<0.05):
            lon_eye_fg,lat_eye_fg = lon[len(lon)/2,len(lon[0])/2].squeeze(),lat[len(lon)/2,len(lon[0])/2].squeeze()

            lon_eye_old,lat_eye_old,error_tracking = track_eye_sar(lon,lat,lon_eye_fg,lat_eye_fg,windspd,100,outpath_gen_loc,outdir_name,redo=1,plot=True)

            print('Re-centering eye...')
            if dos >= 3:

                lon_eye,lat_eye,rmw_raw_estim = center_eye(lon,lat,lon_eye_old,lat_eye_old,windspd,outpath_gen_loc,\
                                             outdir_name,redo=redos[2],plot=True)

                dist_eye_border = comp_dist_pnt_border(lon,lat,windspd,lon_eye,lat_eye)
                len1 = np.shape(lon)[0]
                len2 = np.shape(lon)[1]
                step_grid_center = dist_deg(lon[len1/2,len2/2],\
                                       lat[len1/2,len2/2],lon[len1/2+1,len2/2+1],lat[len1/2+1,len2/2+1])/np.sqrt(2)                    

                if (dist_eye_border >= 5*step_grid_center):
                    if dos >= 4:
                        eye_pos = np.array([lon_eye,lat_eye])

                        rmw_raw = haversine(lon_eye,lat_eye,lon[np.where(windspd==np.max(windspd))],lat[np.where(windspd==np.max(windspd))])[0]
                        
                        radius = np.arange(0,np.max(np.sqrt((lon_eye-lon)**2+(lat_eye-lat)**2)),step_grid_center)

                        azim = np.linspace(0,360,360+1,endpoint=True)
                        print('Converting to polar coordinates...')
                        try:
                            lon_pol,lat_pol,[windspd_pol] = cart2pol_sar(radius,azim,lon_eye,lat_eye,lon,lat,dir_trck_wrf, \
                                            [windspd],outpath_gen_loc,outdir_name,'nearest',redo=redos[3],plot=True)
                        except:
                            lon_pol,lat_pol,[windspd_pol] = cart2pol_sar(radius,azim,lon_eye,lat_eye,lon,lat,dir_trck_wrf, \
                                            [windspd],outpath_gen_loc,outdir_name,'nearest',redo=1,plot=True)
                        print('Computing RMW ...')
                        rimw = RiMW_SAR(lon_eye,lat_eye,radius,azim,windspd_pol)
                        
                    if dos >=5:
                        print('Searching for secondary eyewall...')

                        #bool_secondary_eyewall = secondary_eyewalls(radius,azim,lon_pol,lat_pol,windspd_pol,lon_eye,lat_eye,outpath_gen_loc,ncfl,ncfl.split('/')[-1],redo=1)
                        #print bool_secondary_eyewall


                    if dos >= 6:
                        print('Extracting azimuthal shape and properties...')
                        #r34,rmaxwnd_deg,rmaxwnd_m,wnds,qdt_r34_deg,qdt_r34_m,qdt_maxwind = R34_maxwnd_SAR(radius,azim,lon_eye,\
                        #lat_eye,lon_pol,lat_pol,windspd_pol,theta,rimw)
                        try:
                            rmaxwnd,rmaxwnd_m,rshp,r34,wnds,wnds_smth,eye_slp_1,eye_slp_2,eye_slp_smth_1,eye_slp_smth_2,locs,locs_smth,ffts,integrals \
                            = shape_extractions(radius,azim,lon_eye,lat_eye,dir_trck_wrf,lon_pol, \
                            lat_pol,windspd_pol,outpath_gen_loc,outdir_name,redo=redos[4],plot=True)
                        except:
                            #print('Failed to estimate shape ...')
                            rmaxwnd,rmaxwnd_m,rshp,r34,wnds,wnds_smth,eye_slp_1,eye_slp_2,eye_slp_smth_1,eye_slp_smth_2,locs,locs_smth,ffts,integrals \
                            = shape_extractions(radius,azim,lon_eye,lat_eye,dir_trck_wrf,lon_pol, \
                            lat_pol,windspd_pol,outpath_gen_loc,outdir_name,redo=1,plot=True)
                        rmw = rmaxwnd_m[np.where(wnds==np.nanmax(wnds))[0][0]]
                        maxwind = np.nanmax(wnds)
                        cat_cyc = cat_saff_simp(maxwind)
                        print('Evaluating asymmetry...')

                    if dos >= 7:
                        print('Computing eye properties...')
                        windval_eye,avg_wind_eye,var_wind_eye = cmp_eye_props(lon_eye,lat_eye,radius,azim,lon_pol,lat_pol,windspd_pol,lon,lat,windspd,rshp,locs_smth[0])
                    if dos >=7:
                        print('Computing radial mean profile...')
                        avg_rad_profile = np.ma.mean(windspd_pol,axis=1)
#                        if dos >= 7:
#                            print 'Fitting ellipses on TC structure...'
#                            try:
#                                el_shp,el_maxwnd,el_wr,frac_pts_wr,err_wr_std,tau_wr = extract_ellipses(radius,azim,lon_eye,\
#                                lat_eye,lon_pol_l2m,lat_pol_l2m,windspd_pol_l2m,locs_smth[0],locs_smth[1],outpath_gen_loc,\
#                                ncfl.split('/')[-1],redo=redos[5], plot=True)
#                            except:
#                                el_shp,el_maxwnd,el_wr,frac_pts_wr,err_wr_std,tau_wr = extract_ellipses(radius,azim,lon_eye,\
#                                lat_eye,lon_pol_l2m,lat_pol_l2m,windspd_pol_l2m,locs_smth[0],locs_smth[1],outpath_gen_loc,\
#                                ncfl.split('/')[-1],redo=1,plot=True)
                    if dos >= 8:
                        print('Extracting asymmetric 2D fields...')
                        rad_normed_bess,powers_WN_radial_distrib,angles_WN_radial_distrib,windspd_pol_cmpnts,diff_windmax_sides = extract_waveN_fields(radius,\
                                azim,lon_pol,lat_pol,windspd_pol,lon_eye,lat_eye,rimw,dir_trck_wrf,outpath_gen_loc,\
                                outdir_name,redo=redos[6],plot=True)
                        WRF_info_dict = {'ID':outdir_name,'CYC_NAME':cycname,'DATE':datetime.datetime.strftime(time_steps[i],format='%Y/%m/%d_%H:%M:%S'),'BASIN':basins[i],'CAT':cat_cyc,\
                                         'T_VECT':np.array([datetime.datetime.strftime(tt,format='%Y/%m/%d_%H:%M:%S') for tt in t_vect]),\
                                         'LON_VECT':lon_vect_p,'LAT_VECT':lat_vect_p,'SPD_VECT':spd_vect,\
                                         'TRSPD':trspd_wrf,'INT_RATE':int_rate_wrf,'STORM_DIR':dir_trck_wrf,'EYE_POS':eye_pos,'MAXWIND':maxwind,\
                                         'RIMW':rimw,'RMW':rmw,'FFTS':ffts,'INTEGRALS':integrals,\
                                         'R34':r34,'RMAXWND':rmaxwnd,'RMAXWND_KM':rmaxwnd_m,'WNDS':wnds,'WNDS_SMTH':wnds_smth,'EYE_SLPs_1':eye_slp_1,'EYE_SLPs_2':eye_slp_2,\
                                         'EYE_SLPs_SMTH_1':eye_slp_smth_1,'EYE_SLPs_SMTH_2':eye_slp_smth_2,'EYE_SLP_1':np.nanmean(eye_slp_1),'EYE_SLP_SMTH_1':np.nanmean(eye_slp_smth_1),\
                                         'EYE_SLP_2':np.nanmean(eye_slp_2),'EYE_SLP_SMTH_2':np.nanmean(eye_slp_smth_2),'RADIUS':radius,\
                                         'AZIM':azim,'LON_POL':lon_pol,'LAT_POL':lat_pol,'WIND_SPEED_POL':windspd_pol,'LOCS':locs,'LOCS_SMTH':locs_smth,'EYE_CENTER_WIND':windval_eye,\
                                         'AVG_EYE_WIND':avg_wind_eye,'VAR_EYE_WIND':var_wind_eye,'AVG_RAD_PROFILE':avg_rad_profile,'RAD_BESS':rad_normed_bess,\
                                         'POWERS_WN_RADIAL_DISTRIB':powers_WN_radial_distrib,'ANGLES_WN_RADIAL_DISTRIB':angles_WN_radial_distrib,\
                                         'WINDSPD_POL_CMPNTS':windspd_pol_cmpnts,'DIFF_WINDMAX_SIDES':diff_windmax_sides,'ERROR_MESSAGE':'none'}
                        WRF_info_dict = pd.DataFrame(data=[WRF_info_dict])
                        generate_output_file_netcdf(WRF_info_dict,outpath_gen_loc+'data/',outdir_name,'extracted_fields')

                    if dos >= 9:
                        plot_recap_image_infos(time_steps[i],lon_eye,lat_eye,lon,lat,windspd,rmaxwnd,rshp,\
                            r34,wnds,wnds_smth,rmw,locs,locs_smth,ffts,integrals,\
                            spd_vect,rmw_raw,trspd_wrf,t_vect,lon_vect_p,lat_vect_p,\
                            cycname,outpath_gen_loc,outdir_name,redo=redos[7])
                    if dos >= 10:
                        plot_recap_life_cycle(time_steps[i],lon_eye,lat_eye,lon,lat,windspd,vorticity,locs,locs_smth,\
                                              wnds_smth,spd_vect,rmw_raw,trspd_wrf,t_vect,lon_vect_p,lat_vect_p,\
                                              cycname,[int_rate_wrf_b,int_rate_wrf,int_rate_wrf_a],\
                                              outpath_gen_loc,outdir_name,redo=redos[8])
                    print('OK !')
                
                else:
                    if np.max(windspd)*1.944 < 20.:
                        error_msg = 'wind speed too low on image'
                        print('ERROR : '+error_msg)
                    elif ((np.max(windspd)==80.0) & (np.float(len(np.where((windspd>70) & (windspd <= 80))[0]))/np.size(windspd) < 0.0001)):
                        error_msg = 'high wind outliers remaining'
                        print('ERROR : '+error_msg)
                    elif dist_eye_border < 5*step_grid_center:
                        error_msg = 'eye too close to image border'
                        print('ERROR : '+error_msg)
                    elif error_tracking==1:
                        error_msg+=', eye track proc. failed'
                        print('ERROR : '+error_msg)
                    elif error_tracking==2:
                        error_msg = 'Eye tracking inconsistent'
                        print('ERROR : '+error_msg)
                    
                #                        WRF_info = (np.ones(100)*(-300.)).tolist()
                    WRF_info_dict['ERROR_MESSAGE'] = error_msg
                    WRF_info_dict = pd.DataFrame(data=[WRF_info_dict])
        else:
            if (len(np.where(np.isinf(lon)==True)[0])!=0):
                error_msg = 'infinite values detected in longitudes'
                print('ERROR : '+error_msg)
            elif np.max(windspd)*1.944 < 20.:
                error_msg = 'wind speed too low on the image (<20 knots)'
                print('ERROR : '+error_msg)
            elif (float(np.size(np.where(windspd.mask==True)[0]))/float(np.size(windspd.mask)) > 0.95):
                error_msg = 'more than 95% of the image is on land'
                print('ERROR : '+error_msg)
            else:
                error_msg = 'Unknown Error'
#                WRF_info = (np.ones(100)*(-300.)).tolist()
            WRF_info_dict['ERROR_MESSAGE'] = error_msg
            WRF_info_dict = pd.DataFrame(data=[WRF_info_dict])
#                WRF_info.append(error_msg)
    else:
        if (np.max(windspd)*1.944<20.):
            error_msg = 'wind speed too low on the image (<20 knots)'
            print('ERROR : '+error_msg)
#            WRF_info = (np.ones(100)*(-300.)).tolist()
        WRF_info_dict['ERROR_MESSAGE'] = error_msg
        WRF_info_dict = pd.DataFrame(data=[WRF_info_dict])
#            WRF_info.append(error_msg)
    if dos >= 8:
#            WRF_infos.append(WRF_info)
        if i == 0:
            WRF_infos_dict = WRF_info_dict
        else:
            WRF_infos_dict = pd.concat([WRF_infos_dict,WRF_info_dict])
    return WRF_infos_dict


def extract_WRF_main_props(model_files,time_steps,cyc_names,basins,outpath_gen,process_name,redos,dos,ii_beg='beg',ii_end='end',ssts=[],cws=[],shears=[]):
    if ii_beg=='beg' :
        ii_beg = 0
    if ii_end=='end' :
        ii_end = len(time_steps)
    outpath_gen_loc = outpath_gen+process_name+'/'
#    WRF_infos = []
    for i in range(ii_beg,ii_end):
        print(str(i+1)+'/'+str(ii_end))
        ncfl = model_files[i]
        outdir_name = ncfl.split('/')[-3]+'_'+datetime.datetime.strftime(time_steps[i],format='%Y%m%d_%H%M%S')
        if not os.path.isdir(outpath_gen_loc+'data/'+outdir_name):
            os.system('mkdir -p '+outpath_gen_loc+'data/'+outdir_name)
        if not os.path.isdir(outpath_gen_loc+'plots/'+outdir_name):
            os.system('mkdir -p '+outpath_gen_loc+'plots/'+outdir_name)

        cycname = cyc_names[i]
        WRF_info_dict = {'ID':ncfl.split('/')[-1],'CYC_NAME':np.nan,'DATE':np.nan,'BASIN':np.nan,'CAT':np.nan,'WINDSPD_10':np.nan,
                         'W10':np.nan,'VORTICITY':np.nan,'DIVERGENCE':np.nan,'PRECIP_SURF':np.nan,'WN1':np.nan,'WN2':np.nan,'WN3':np.nan,
                         'WN4':np.nan,'WN5':np.nan,'WN6':np.nan,'WN7':np.nan,'WN8':np.nan,'WN9':np.nan,'WN10':np.nan,'ERROR_MESSAGE':np.nan}

        lon,lat,windspd,winddir,psfc,[precip,vort,div,w] = open_WRF_file(ncfl,time_steps[i],['PRECIP_SURF','VORTICITY','DIVERGENCE','W10'])
        t_vect,lon_vect_p,lat_vect_p,lon_vect_v,lat_vect_v,spd_vect,psfc_vect = cmp_WRF_evolution(ncfl,[time_steps[i]])

        trspd_wrf,int_rate_wrf,dir_trck_wrf = cmp_props_temp(t_vect,lon_vect_p,lat_vect_p,spd_vect,time_steps[i])

        inds_near_center = np.where((np.indices(np.shape(lon))[0]>=len(lon)/2-10)&(np.indices(np.shape(lon))[0]<len(lon)/2+10)&
                                    (np.indices(np.shape(lon))[1]>=len(lon[0])/2-10)&(np.indices(np.shape(lon))[1][0]<len(lon[0])/2+10))

        if (np.ma.max(windspd)*1.944>17.) & (float(len(np.where(windspd.mask)[0]))/np.size(windspd)<0.1) & \
            (float(len(np.where(windspd[inds_near_center].mask)[0]))/np.size(windspd[inds_near_center])<0.05):
            lon_eye_fg,lat_eye_fg = lon[len(lon)/2,len(lon[0])/2].squeeze(),lat[len(lon)/2,len(lon[0])/2].squeeze()

            lon_eye_old,lat_eye_old = track_eye_sar(lon,lat,lon_eye_fg,lat_eye_fg,windspd,100,outpath_gen_loc,outdir_name,redo=1,plot=True)

            print('Re-centering eye...')
            if dos >= 3:

                lon_eye,lat_eye = center_eye(lon,lat,lon_eye_old,lat_eye_old,windspd,outpath_gen_loc,\
                                             outdir_name,redo=redos[2],plot=True)

                dist_eye_border = comp_dist_pnt_border(lon,lat,windspd,lon_eye,lat_eye)
                len1 = np.shape(lon)[0]
                len2 = np.shape(lon)[1]
                step_grid_center = dist_deg(lon[len1/2,len2/2],\
                                       lat[len1/2,len2/2],lon[len1/2+1,len2/2+1],lat[len1/2+1,len2/2+1])/np.sqrt(2)                    

                if (dist_eye_border >= 5*step_grid_center):
                    if dos >= 4:
                        eye_pos = np.array([lon_eye,lat_eye])

                        rmw_raw = haversine(lon_eye,lat_eye,lon[np.where(windspd==np.max(windspd))],lat[np.where(windspd==np.max(windspd))])[0]
                        
                        radius = np.arange(0,np.max(np.sqrt((lon_eye-lon)**2+(lat_eye-lat)**2)),step_grid_center)

                        azim = np.linspace(0,360,360+1,endpoint=True)
                        print('Converting to polar coordinates...')
                        try:
                            lon_pol,lat_pol,[windspd_pol,vort_pol,div_pol,precip_pol,w_pol] = cart2pol_sar(radius,azim,lon_eye,lat_eye,lon,lat,dir_trck_wrf, \
                                            [windspd,vort,div,precip,w],outpath_gen_loc,outdir_name,'nearest',redo=redos[3],plot=True)
                        except:
                            lon_pol,lat_pol,[windspd_pol,vort_pol,div_pol,precip_pol,w_pol] = cart2pol_sar(radius,azim,lon_eye,lat_eye,lon,lat,dir_trck_wrf, \
                                            [windspd,vort,div,precip,w],outpath_gen_loc,outdir_name,'nearest',redo=1,plot=True)
                        print('Computing RMW ...')
                        rimw = RiMW_SAR(lon_eye,lat_eye,radius,azim,windspd_pol)

                    if dos >= 8:
                        print('Extracting asymmetric 2D fields...')
                        rad_normed_bess,powers_WN_radial_distrib,angles_WN_radial_distrib,windspd_pol_cmpnts,diff_windmax_sides = extract_waveN_fields(radius,\
                                azim,lon_pol,lat_pol,windspd_pol,lon_eye,lat_eye,rimw,dir_trck_wrf,outpath_gen_loc,\
                                outdir_name,nb_comps_rq=11,redo=redos[6],plot=True)
                        vars_pol = np.concatenate((np.array([lon_pol,lat_pol,windspd_pol,vort_pol,div_pol,precip_pol,\
                                                                         w_pol]),windspd_pol_cmpnts[0:11]),axis=0)
                        names_vars_pol = np.array(['LON','LAT','WIND','VORT','DIV','PRECIP','W','WN0','WN1','WN2','WN3','WN4','WN5','WN6','WN7','WN8','WN9','WN10'])
                        X_norm,Y_norm,vars_norm = pol2norm(radius,azim,lon_pol,lat_pol,vars_pol,names_vars_pol)
                        WRF_info_dict = {'ID':ncfl.split('/')[-1],'CYC_NAME':cycname,'DATE':time_steps[i].strftime('%Y/%m/%d_%H:%M:%S'),
                                         'BASIN':basins[i],'CAT':cat_saff_simp(spd_vect[12]),'DIR_CYC':dir_trck_wrf*180/np.pi,'X_NORM':X_norm,'Y_NORM':Y_norm,
                                         'LONS_NORM':vars_norm[0],'LATS_NORM':vars_norm[1],'WINDSPD_10':vars_norm[2],
                                         'VORTICITY':vars_norm[3],'DIVERGENCE':vars_norm[4],'PRECIP_SURF':vars_norm[5],'W10':vars_norm[6],
                                         'WN0':vars_norm[7],'WN1':vars_norm[8],'WN2':vars_norm[9],'WN3':vars_norm[10],
                                         'WN4':vars_norm[11],'WN5':vars_norm[12],'WN6':vars_norm[11],'WN7':vars_norm[14],
                                         'WN8':[15],'WN9':vars_norm[16],'WN10':vars_norm[17],'ERROR_MESSAGE':'None'}
                        WRF_info_dict = pd.DataFrame(data=[WRF_info_dict])
                        generate_output_file_netcdf(WRF_info_dict,outpath_gen_loc+'data/',outdir_name,'normalized_fields')
                        vars_cart = pol2cart(radius,azim,lon,lat,lon_pol,lat_pol,vars_pol,names_vars_pol)
                        WRF_info_dict = {'ID':ncfl.split('/')[-1],'CYC_NAME':cycname,'DATE':time_steps[i].strftime('%Y/%m/%d_%H:%M:%S'),
                                         'BASIN':basins[i],'CAT':cat_saff_simp(spd_vect[12]),'DIR_CYC':dir_trck_wrf*180/np.pi,'LON':lon,'LAT':lat,
                                         'WINDSPD_10':vars_cart[2],
                                         'VORTICITY':vars_cart[3],'DIVERGENCE':vars_cart[4],'PRECIP_SURF':vars_cart[5],'W10':vars_cart[6],
                                         'WN0':vars_cart[7],'WN1':vars_cart[8],'WN2':vars_cart[9],'WN3':vars_cart[10],
                                         'WN4':vars_cart[11],'WN5':vars_cart[12],'WN6':vars_cart[11],'WN7':vars_cart[14],
                                         'WN8':[15],'WN9':vars_cart[16],'WN10':vars_cart[17],'ERROR_MESSAGE':'None'}
                        WRF_info_dict = pd.DataFrame(data=[WRF_info_dict])
                        generate_output_file_netcdf(WRF_info_dict,outpath_gen_loc+'data/',outdir_name,'cartesian_fields')
                    del windspd_pol_cmpnts,vars_pol
                    print('OK !')
                else:
                    if dist_eye_border < 5*step_grid_center:
                        error_msg = 'eye too close to image border'
                        print('ERROR : '+error_msg)
#                        WRF_info = (np.ones(100)*(-300.)).tolist()
#                    WRF_info_dict['ERROR_MESSAGE'] = error_msg
#                    WRF_info_dict = pd.DataFrame(data=[WRF_info_dict])
#                        WRF_info.append(error_msg)
#                WRF_info.append(error_msg)
        else:
            if np.ma.max(windspd)<17.:
                error_msg = 'wind speed too low on the image (<20 knots)'
                print('ERROR : '+error_msg)
            if (float(len(np.where(windspd.mask)[0]))/np.size(windspd)>=0.3):
                error_msg = 'too much land on image'
                print('ERROR : '+error_msg)
            if (float(len(np.where(windspd[inds_near_center].mask)[0]))/np.size(windspd[inds_near_center])>=0.05):
                error_msg = 'center is masked'
                print('ERROR : '+error_msg)
                #            WRF_info = (np.ones(100)*(-300.)).tolist()
#            WRF_info_dict['ERROR_MESSAGE'] = error_msg
#            WRF_info_dict = pd.DataFrame(data=[WRF_info_dict])
    #            WRF_info.append(error_msg)
#        if dos >= 8:
    #            WRF_infos.append(WRF_info)
#            if i == 0:
#                WRF_infos_dict = WRF_info_dict
#            else:
#                WRF_infos_dict = pd.concat([WRF_infos_dict,WRF_info_dict])
    WRF_info_dict['ERROR_MESSAGE'] = error_msg
    WRF_info_dict = pd.DataFrame(data=[WRF_info_dict])
