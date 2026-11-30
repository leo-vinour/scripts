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
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
from basic_functions import dist_km2deg,dist_deg,smth_butter,smth_sig_expvar_pct,tonan_outliers
from data_process_lib import haversine, open_SAR_image, track_eye_sar, center_eye, mask_outlier_points, mask_hetero, cart2pol_sar, \
RiMW_SAR, shape_extractions, check_pnt_in_field, extract_ellipses, extract_waveN_fields, secondary_eyewalls,\
comp_dist_pnt_border,cmp_eye_props,comp_methods_eye_shape,harmonize_orientation
from data_plot_lib import plot_recap_image_infos,plot_recap_life_cycle,plot_recap_internal_params
import matplotlib.pyplot as plt
import pandas as pd

def orig_file_ref(path,flname):
    fl_out = open(path+'scfile_'+flname.split('/')[-2]+'.txt','w')
    fl_out.write(flname)
    fl_out.close()

def extract_sar_image_info(imlist,infos_bt,cycnames,fl_out,outpath_gen,process_name,redos,dos,ii_beg='beg',ii_end='end',ssts=[],cws=[],shears=[],ftype='new'):
    if ii_beg=='beg' :
        ii_beg = 0
    if ii_end=='end' :
        ii_end = len(imlist)
    outpath_gen_loc = outpath_gen+process_name+'/'
    SAR_infos_dict = pd.DataFrame(data=[{}])
    redos_0 = np.copy(redos)
    for i in range(ii_beg,ii_end):
        redos = redos_0
        print(str(i+1)+'/'+str(len(imlist)))
        ncfl = '/'.join(imlist[i].split('/')[0:-1])
        if not os.path.isdir(outpath_gen_loc+'data/'+ncfl.split('/')[-1]):
            os.system('mkdir '+outpath_gen_loc+'data/'+ncfl.split('/')[-1])
        if not os.path.isdir(outpath_gen_loc+'plots/'+ncfl.split('/')[-1]):
            os.system('mkdir '+outpath_gen_loc+'plots/'+ncfl.split('/')[-1])
        orig_file_ref(outpath_gen_loc+'data/'+ncfl.split('/')[-1]+'/',imlist[i])
        ncfile = subprocess.getoutput('find '+ncfl+'/post_processing/nclight_L2M/*owi*-000003-*_ll_gd.nc')
        date_beg = datetime.datetime.strptime(ncfile.split('/')[-1].split('-')[4],'%Y%m%dT%H%M%S')
        date_end = datetime.datetime.strptime(ncfile.split('/')[-1].split('-')[5],'%Y%m%dT%H%M%S')
        cycname = cycnames[i]
        SAR_info_dict = {'ID':ncfl.split('/')[-1],'CYCNAME':cycname,'DATE':datetime.datetime.strftime(date_beg,format='%Y/%m/%d_%H:%M:%S'),\
                         'EYE_POS':np.nan,'MAXWIND':np.nan,'RIMW':np.nan,'RMW':np.nan,'MASK_H':np.nan, 'HETERO_RATIO':np.nan,'FFTS':np.nan,'INTEGRALS':np.nan,\
                     'R34':np.nan,'RMAXWND':np.nan,'WNDS':np.nan,'EYE_SLP_1':np.nan,'EYE_SLP_SMTH_1':np.nan,
                     'EYE_SLP_2':np.nan,'EYE_SLP_SMTH_2':np.nan,'RADIUS':np.nan,\
                     'AZIM':np.nan,'LON_POL':np.nan,'LAT_POL':np.nan,'LOCS':np.nan,'LOCS_SMTH':np.nan,'EL_SHP':np.nan,\
                     'EL_MAXWND':np.nan,'EL_WR':np.nan,'FRAC_PTS_WR':np.nan,'ERR_WR_STD':np.nan,'LON_POL_BESS':np.nan,\
                     'LAT_POL_BESS':np.nan,'POWERS_WN_RADIAL_DISTRIB':np.nan,'ANGLES_WN_RADIAL_DISTRIB':np.nan,\
                     'WINDSPD_POL_CMPNTS':np.nan,'DIFF_WINDMAX_SIDES':np.nan,'ERROR_MESSAGE':np.nan}
        if ((cycname != 'no_name') & (np.abs(date_end-date_beg)<=datetime.timedelta(minutes=10)) & \
        (infos_bt[i]['SPD']*1.944>=20.)):
            lon_eye_bt,lat_eye_bt,spd_bt,rmw_bt,r34_bt,trspd_bt,dir_trck_bt,time_bt,lons_bt,lats_bt,winds_bt = \
            infos_bt[i]['X_EYE'],infos_bt[i]['Y_EYE'],infos_bt[i]['SPD'],infos_bt[i]['RMW'],infos_bt[i]['R34'],infos_bt[i]['TRSPD'],\
            infos_bt[i]['STORM_DIR'],infos_bt[i]['TIME_VECT'],infos_bt[i]['XEYE_VECT'],infos_bt[i]['YEYE_VECT'],infos_bt[i]['INTENS_VECT']
            r34_bt = np.mean(r34_bt)

            lon,lat,windspd,winddir,nrcs,nd,FB,[h_msk] = open_SAR_image(ncfile,ftype=ftype,extra_vars=['heterogeneity_mask'])
            uu,vv=-np.cos((winddir-90.)*np.pi/180.),np.sin((winddir-90.)*np.pi/180.)
            lon_l2m,lat_l2m,windspd_l2m,winddir_l2m,nrcs_l2m,nd_l2m,FB_l2m = open_SAR_image(ncfile,ftype=ftype)
            
            landmask=windspd.mask.copy()
            
            if len(np.where(windspd.mask==False)[0])==0:
                windspd[0,0]=0
            print('Max. Wind : '+str(np.ma.max(windspd)*1.944))

            radmax = max(rmw_bt,r34_bt/2)

            i_far_bt,j_far_bt = np.where(haversine(lon,lat,lon_eye_bt,lat_eye_bt)>radmax)
            i_close_bt,j_close_bt = np.where(haversine(lon,lat,lon_eye_bt,lat_eye_bt)<=radmax)

            q_pts_masked_near_eye_bt = float(len(np.where(windspd.mask[i_close_bt,j_close_bt]==True)[0]))/float(np.size(windspd[i_close_bt,j_close_bt])+1)
            windspd_near_bt = windspd.copy()
            windspd_near_bt.mask[i_far_bt,j_far_bt] = True

            if ((len(np.where(np.isinf(lon)==True)[0])==0) & (np.ma.max(windspd)*1.944>20.) & (len(np.where(windspd_near_bt.mask!=True)[0])!=0)\
                & (q_pts_masked_near_eye_bt<=0.5)) &  \
            (float(np.size(np.where(windspd.mask==True)[0]))/float(np.size(windspd.mask)) <= 0.95) & (float(np.size(np.where(FB==1)[0]))/np.size(FB)>0.1):
                dist_bt_img = check_pnt_in_field(lon,lat,windspd,lon_eye_bt,lat_eye_bt)
                if (dist_bt_img<=20):
#                    try:
#                    if dist_bt_img>5:
#                        i_hwind,j_hwind = [np.ma.where(np.abs(windspd-np.quantile(windspd[windspd.mask==False],0.999))<=1.)[0],
#                                        np.ma.where(np.abs(windspd-np.quantile(windspd[windspd.mask==False],0.999))<=1.)[1]]
#                        lon_eye_bt = lon[int(np.mean(i_hwind)),int(np.mean(j_hwind))]
#                        lat_eye_bt = lat[int(np.mean(i_hwind)),int(np.mean(j_hwind))]
                    print('Computing mask of heterogeneity and removing outliers...')
                    if dos >= 1:
                        [windspd,nd,nrcs],mask_flt = mask_outlier_points(lon,lat,windspd,[nd,nrcs],outpath_gen_loc,\
                        ncfl.split('/')[-1],redo=redos[0])
                        #[windspd_l2m,nd_l2m,nrcs_l2m],mask_flt = mask_outlier_points(lon_l2rm,lat_l2m,windspd_l2m,\
                        #[nd_l2m,nrcs_l2m],outpath_gen_loc,ncfl_l2m.split('/')[-1],redo=redos[0])
                        windspd_l2m.mask = mask_flt
                    print('Localizing Cyclone eye...')
                    if dos >= 2:

                        [windspd_hetero_msk,nd_hetero_msk],mask_h = mask_hetero(lon,lat,windspd,[nd],FB,lon_eye_bt,lat_eye_bt,\
                        max(2*rmw_bt,r34_bt/2),outpath_gen_loc,ncfl.split('/')[-1],plot=False)

                        lon_eye_old,lat_eye_old,error_flag_tracking = track_eye_sar(lon,lat,lon_eye_bt,lat_eye_bt,windspd_hetero_msk,\
                        max(2*rmw_bt,r34_bt/2),outpath_gen_loc,ncfl.split('/')[-1],redo=redos[1])

                        [windspd,nd,nrcs],mask_h = mask_hetero(lon,lat,windspd,[nd,nrcs],FB,lon_eye_old,lat_eye_old,\
                        max(2*rmw_bt,r34_bt/2),outpath_gen_loc,ncfl.split('/')[-1],plot=False)

                        windspd_l2m = interp.griddata((np.indices(np.shape(windspd_l2m))[0][~windspd_l2m.mask].ravel(),\
                                                       np.indices(np.shape(windspd_l2m))[1][~windspd_l2m.mask].ravel()),\
                                                       windspd_l2m[~windspd_l2m.mask].ravel(),(np.indices(np.shape(windspd_l2m))[0],\
                                                       np.indices(np.shape(windspd_l2m))[1]),'nearest')
                        SAR_info_dict['MASK_H'] = mask_h
                    print('Re-centering eye...')
                    if dos >= 3:
                        lon_eye,lat_eye,rmw_raw_estim = center_eye(lon,lat,lon_eye_old,lat_eye_old,windspd,outpath_gen_loc,\
                                                     ncfl.split('/')[-1],land=landmask,redo=redos[2],plot=True)
                    dist_eye_border = comp_dist_pnt_border(lon,lat,windspd,lon_eye,lat_eye)
                    len1 = np.shape(lon)[0]
                    len2 = np.shape(lon)[1]
                    p=2               
                    step_grid_center = dist_deg(lon[int(len1/p),int(len2/p)],\
                                       lat[int(len1/p),int(len2/p)],lon[int(len1/p+1),int(len2/p+1)],lat[int(len1/p+1),int(len2/p+1)])/np.sqrt(2)
                    step_grid_center_km = haversine(lon[int(len1/p),int(len2/p)],\
                                       lat[int(len1/p),int(len2/p)],lon[int(len1/p+1),int(len2/p+1)],lat[int(len1/p+1),int(len2/p+1)])/np.sqrt(2)

                    max_0 = windspd[dist_deg(lon,lat,lon_eye,lat_eye)<=2*rmw_raw_estim]
                    max_0[np.isnan(tonan_outliers(max_0-smth_sig_expvar_pct(tonan_outliers(max_0,m=20),expvar_frac=0.8)[1],m=10))] = np.nan
                    maxwind_estim = np.nanmax(max_0)
                    windspd.mask[windspd>maxwind_estim] = True
                    i_eye,j_eye = np.where(np.sqrt((lon-lon_eye)**2+(lat-lat_eye)**2)==np.min((np.sqrt((lon-lon_eye)**2+(lat-lat_eye)**2))))
                    nb_lines_masked_around_eye = np.array([float(len(np.where(np.mean(windspd.mask,axis=1)[i_eye[0]-30:i_eye[0]]>0.95)[0]))/30,
                                                  float(len(np.where(np.mean(windspd.mask,axis=1)[i_eye[0]:i_eye[0]+30]>0.95)[0]))/30])

                    i_close_eye,j_close_eye = np.where(haversine(lon,lat,lon_eye,lat_eye)<=rmw_raw_estim)

                    q_pts_masked_near_eye = float(len(np.where(windspd.mask[i_close_eye,j_close_eye]==True)[0]))/float(np.size(windspd[i_close_eye,j_close_eye])+1)
                    eye_pos = np.array([lon_eye,lat_eye])

                    SAR_info_dict['EYE_POS'] = eye_pos
                    
                    if ((np.max(windspd)*1.944 >= 17.) & (dist_eye_border >= 5*step_grid_center) & \
                        (len(np.where(nb_lines_masked_around_eye>0.5)[0])==0) & (error_flag_tracking!=2) &\
                        (q_pts_masked_near_eye<0.5) & (check_pnt_in_field(lon,lat,windspd,lon_eye,lat_eye)<5*step_grid_center_km)):
                        if dos >= 4:
                            hetero_ratio = 1-np.mean(FB)
                            SAR_info_dict['HETERO_RATIO'] = hetero_ratio

                            if rmw_bt > 0:
                                rmw_raw = rmw_bt
                            else:
                                rmw_raw = haversine(lon_eye,lat_eye,lon[np.where(windspd==np.max(windspd))],lat[np.where(windspd==np.max(windspd))])[0]

                            radius = np.arange(0,10*dist_km2deg(lon_eye,lat_eye,rmw_raw),step_grid_center)

                            azim = np.linspace(0,360,1440+1,endpoint=True)
                            print('Converting to polar coordinates...')
                            try:
                                lon_pol,lat_pol,[windspd_pol,FB_pol,uu_pol,vv_pol,h_msk_pol] = cart2pol_sar(radius,azim,lon_eye,lat_eye,lon,lat,dir_trck_bt, \
                                                [windspd,FB,uu,vv,h_msk],outpath_gen_loc,ncfl.split('/')[-1],'nearest',redo=redos[3],plot=True)
                                rimw = RiMW_SAR(lon_eye,lat_eye,radius,azim,windspd_pol)
                            except:
                                lon_pol,lat_pol,[windspd_pol,FB_pol,uu_pol,vv_pol,h_msk_pol] = cart2pol_sar(radius,azim,lon_eye,lat_eye,lon,lat,dir_trck_bt, \
                                                [windspd,FB,uu,vv,h_msk],outpath_gen_loc,ncfl.split('/')[-1],'nearest',redo=1,plot=True)
                                rimw = RiMW_SAR(lon_eye,lat_eye,radius,azim,windspd_pol)
                                redos = [0,0,0,0,1,1,1,1,1]
                            
                            k_rimw = windspd_pol.mean(axis=1).argmax()
                            stds = np.zeros(20)
                            rls = np.arange(-10,10)
                            for kk in range(0,len(rls)):
                                rl = rls[kk]
                                stds[kk]=np.nanmean(np.nanstd(np.array([np.roll(np.gradient(smth_sig_expvar_pct(windspd_pol[k],expvar_frac=0.4)),rl*(k-int(k_rimw))) for k in range(np.int(k_rimw*1.5),min(3*k_rimw,len(radius)))]),axis=0))
                            angle_mean_inflow = np.arange(-10,10)[stds.argmin()]
                            angle_mean_inflow_minwnd = np.median(np.diff(windspd_pol.argmin(axis=1)[np.int(1.5*k_rimw):3*k_rimw]))
                            angle_mean_inflow_maxwnd = np.median(np.diff(windspd_pol.argmax(axis=1)[np.int(1.5*k_rimw):3*k_rimw]))
                            rad_inflow = radius*0
                            rad_inflow[np.int(k_rimw*1.5):min(3*k_rimw,len(radius))]=-angle_mean_inflow*(np.arange(np.int(k_rimw*1.5),min(3*k_rimw,len(radius)))-int(k_rimw))
                            maxgrd_rad = np.array(rad_inflow,dtype=np.int)
#                            maxgrd_rad = np.array([np.argmax(np.gradient(smth_sig_expvar_pct(h_msk_pol[rr,:],per_bool=True,expvar_frac=0.7))) for rr in range(0,len(radius))])
#                            mingrd_rad = np.array([np.argmin(np.gradient(smth_sig_expvar_pct(windspd_pol[rr,:],per_bool=True,expvar_frac=0.7))) for rr in range(0,len(radius))])
#                            maxgrd_rad_smt = tonan_outliers(np.array(harmonize_orientation(maxgrd_rad),dtype=np.float),m=8,sliding_bool=True)
#                            maxgrd_rad_smt = np.ma.array(maxgrd_rad_smt,dtype=np.int,mask=np.isnan(maxgrd_rad_smt))
                            rimw_inds = np.abs(haversine(lon_pol,lat_pol,lon_eye,lat_eye)-rimw).argmin(axis=0)
                            lons_maxgrd = np.array([lon_pol[kk,maxgrd_rad[kk]] for kk in np.where(maxgrd_rad!=0)[0]])
                            lats_maxgrd = np.array([lat_pol[kk,maxgrd_rad[kk]] for kk in np.where(maxgrd_rad!=0)[0]])
                            lons_rimw = np.array([lon_pol[rimw_inds[kk],kk] for kk in range(0,len(rimw_inds))])
                            lats_rimw = np.array([lat_pol[rimw_inds[kk],kk] for kk in range(0,len(rimw_inds))])
                            rad_maxgrd = haversine(lons_maxgrd,lats_maxgrd,lon_eye,lat_eye)
                            theta_maxgrd = maxgrd_rad[maxgrd_rad!=0]
                            theta_maxgrd=smth_sig_expvar_pct(theta_maxgrd,expvar_frac=0.8)
                            inflow_angle = np.arcsin((rad_maxgrd[1::]-rad_maxgrd[0:-1]*np.cos(np.diff(theta_maxgrd)*np.pi/180.))/haversine(lons_maxgrd[1::],lats_maxgrd[1::],lons_maxgrd[0:-1],lats_maxgrd[0:-1]))
                            inflow_angle = np.abs(np.arctan(np.gradient(rad_maxgrd)/((rad_maxgrd+np.gradient(rad_maxgrd))*np.gradient(theta_maxgrd*np.pi/180.)))*180/np.pi)
#                            inflow_angle_in = np.abs(np.arctan(rad _maxgrd*np.gradient(theta_maxgrd*np.pi/180.)/np.gradient(rad_maxgrd))*180/np.pi)
                            dist_inflow_center = haversine(lons_maxgrd,lats_maxgrd,lon_eye,lat_eye)
                            mean_inflow_angle = np.mean(inflow_angle[(dist_inflow_center>rimw)&(dist_inflow_center<3*rimw)])
                            
                            u_r = np.abs(windspd_pol*np.sqrt(uu_pol**2+vv_pol**2)*np.cos(np.arctan(vv_pol/uu_pol)-np.repeat([azim],len(radius),axis=0)*np.pi/180.))
                            u_theta = np.abs(windspd_pol*np.sqrt(uu_pol**2+vv_pol**2)*np.sin(np.arctan(vv_pol/uu_pol)-np.repeat([azim],len(radius),axis=0)*np.pi/180.))
                            mean_inflow_from_streaks = np.mean(np.arctan(u_r/u_theta)[np.where((dist_inflow_center>rimw)&(dist_inflow_center<3*rimw))[0],:]*180./np.pi)
                            print('Computing RMW ...')
                            
                            SAR_info_dict['RIMW'] = rimw
                            SAR_info_dict['RADIUS'] = radius
                            SAR_info_dict['AZIM'] = azim
                            SAR_info_dict['LON_POL'] = lon_pol
                            SAR_info_dict['LAT_POL'] = lat_pol
                            SAR_info_dict['WIND_SPEED_POL'] = windspd_pol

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
                                = shape_extractions(radius,azim,lon_eye,lat_eye,dir_trck_bt,lon_pol, \
                                lat_pol,windspd_pol,outpath_gen_loc,ncfl.split('/')[-1],redo=redos[4])
                            except:
                                #print('Failed to estimate shape ...')
                                rmaxwnd,rmaxwnd_m,rshp,r34,wnds,wnds_smth,eye_slp_1,eye_slp_2,eye_slp_smth_1,eye_slp_smth_2,locs,locs_smth,ffts,integrals \
                                = shape_extractions(radius,azim,lon_eye,lat_eye,dir_trck_bt,lon_pol, \
                                lat_pol,windspd_pol,outpath_gen_loc,ncfl.split('/')[-1],redo=1)
                            rmw = rmaxwnd_m[np.where(wnds==np.nanmax(wnds))[0][0]]
                            maxwind = np.nanmax(wnds)
                            print('Evaluating asymmetry...')
                            #asym_coefs,qdt_hwinds,qdt_num_maxwind = eval_asymmetry(lon_eye,lat_eye,radius,azim,lon_pol,lat_pol,\
                            #windspd_pol,theta,wnds,rmaxwnd)
                            #windspd_pol.mask[(FB_pol==0)&(haversine(lon_eye,lat_eye,lon_pol,lat_pol)>1.1*rmaxwnd_m)]=True

                        if dos >= 7:
                            print('Computing eye properties...')
                            windval_eye,avg_wind_eye,var_wind_eye = cmp_eye_props(lon_eye,lat_eye,radius,azim,lon_pol,lat_pol,windspd_pol,lon,lat,windspd,rshp,locs_smth[0])
                        if dos >=7:
                            print('Computing radial mean profile...')
                            avg_rad_profile = np.ma.mean(windspd_pol,axis=1)
                        if dos >=8:
                            comp_methods_eye_shape(lon_eye,lat_eye,lon_pol,lat_pol,radius,azim,dir_trck_bt,windspd_pol,outpath_gen_loc,ncfl.split('/')[-1])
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
                        if dos >= 9:
                            print('Extracting asymmetric 2D fields...')
                            radius_normalized,powers_WN_radial_distrib,angles_WN_radial_distrib,windspd_pol_cmpnts,diff_windmax_sides = extract_waveN_fields(radius,\
                                    azim,lon_pol,lat_pol,windspd_pol,lon_eye,lat_eye,rimw,dir_trck_bt,outpath_gen_loc,\
                                    ncfl.split('/')[-1],redo=redos[6],plot=True)
                            asym_cmp_vt = windspd_pol_cmpnts[1][np.where(windspd_pol_cmpnts[1]==np.max(windspd_pol_cmpnts[1]))]-trspd_bt
                            asym_cmp_vt = diff_windmax_sides/2.-trspd_bt
                            radial_asym_cmp_vt = np.max(windspd_pol_cmpnts[1][np.where((dist_inflow_center>rimw)&(dist_inflow_center<3*rimw))],axis=1)-trspd_bt
                            radial_asym_cmp_vt = windspd_pol[np.where((dist_inflow_center>rimw)&(dist_inflow_center<3*rimw))[0],90]-\
                            windspd_pol[np.where((dist_inflow_center>rimw)&(dist_inflow_center<3*rimw))[0],-90]-trspd_bt
                            azim_maxwn1 = np.where(windspd_pol_cmpnts[1]==np.max(windspd_pol_cmpnts[1]))[1]
                            SAR_info_dict = {'ID':ncfl.split('/')[-1],'CYCNAME':cycname,'DATE':datetime.datetime.strftime(date_beg,format='%Y/%m/%d_%H:%M:%S'),\
                                             'EYE_POS':eye_pos,'MAXWIND':maxwind,'RIMW':rimw,'RMW':rmw,'MASK_H':mask_h, 'HETERO_RATIO':hetero_ratio,'FFTS':ffts,'INTEGRALS':integrals,\
                                             'R34':r34,'RMAXWND':rmaxwnd,'RMAXWND_KM':rmaxwnd_m,'WNDS':wnds,'WNDS_SMTH':wnds_smth,'EYE_SLPs_1':eye_slp_1,'EYE_SLPs_2':eye_slp_2,\
                                             'EYE_SLPs_SMTH_1':eye_slp_smth_1,'EYE_SLPs_SMTH_2':eye_slp_smth_2,'EYE_SLP_1':np.nanmean(eye_slp_1),'EYE_SLP_SMTH_1':np.nanmean(eye_slp_smth_1),\
                                             'EYE_SLP_2':np.nanmean(eye_slp_2),'EYE_SLP_SMTH_2':np.nanmean(eye_slp_smth_2),'RADIUS':radius,\
                                             'AZIM':azim,'LON_POL':lon_pol,'LAT_POL':lat_pol,'WIND_SPEED_POL':windspd_pol,'LOCS':locs,'LOCS_SMTH':locs_smth,\
                                             'INFLOW_STREAKS':mean_inflow_from_streaks,'INFLOW_RAINBAND':mean_inflow_angle,'EYE_CENTER_WIND':windval_eye,\
                                             'AVG_EYE_WIND':avg_wind_eye,'VAR_EYE_WIND':var_wind_eye,'AVG_RAD_PROFILE':avg_rad_profile,'RAD_NORM':radius_normalized,\
                                             'POWERS_WN_RADIAL_DISTRIB':powers_WN_radial_distrib,'ANGLES_WN_RADIAL_DISTRIB':angles_WN_radial_distrib,\
                                             'WINDSPD_POL_CMPNTS':windspd_pol_cmpnts,'DIFF_WINDMAX_SIDES':diff_windmax_sides,'ASYM_CMP_VT':asym_cmp_vt,\
                                             'RADIAL_ASYM_CMP_VT':radial_asym_cmp_vt,'AZIM_MAXWN1':azim_maxwn1,'ERROR_MESSAGE':'none'}
                        SAR_info_dict = pd.DataFrame(data=[SAR_info_dict])
                            
                        if dos >= 10:
#                            plot_recap_proc(date_beg,lon_eye,lat_eye,lon,lat,windspd,nrcs,rmaxwnd,rshp,r34,\
#                                            wnds,wnds_smth,rmw,locs,locs_smth,ffts,integrals,winds_bt,rmw_raw,\
#                                            trspd_bt,time_bt,lons_bt,lats_bt,\
#                                            cycname,outpath_gen_loc,ncfl.split('/')[-1],redo=redos[7])
                                                        
                            plot_recap_image_infos(date_beg,lon_eye,lat_eye,lon,lat,windspd,rmaxwnd,rshp,\
                            r34,wnds,wnds_smth,rmw,locs,locs_smth,ffts,integrals,\
                            winds_bt,rmw_raw,trspd_bt,time_bt,lons_bt,lats_bt,\
                            cycname,outpath_gen_loc,ncfl.split('/')[-1],redo=redos[7])
                            
                            plot_recap_internal_params(lon_pol,lat_pol,windspd_pol,radius,uu_pol,vv_pol,winds_bt,date_beg,time_bt,lons_bt,lats_bt,\
                            lon_eye,lat_eye,cycname,rmw,rmw_bt,maxwind,spd_bt,trspd_bt,\
                            lons_maxgrd,lats_maxgrd,lons_rimw,lats_rimw,mean_inflow_angle,mean_inflow_from_streaks,\
                            windspd_pol_cmpnts,dir_trck_bt,diff_windmax_sides,asym_cmp_vt,azim_maxwn1,powers_WN_radial_distrib,outpath_gen_loc,ncfl.split('/')[-1])
#                        if dos >= 11:
#                            plot_recap_life_cycle(ncfl,lon_eye,lat_eye,lon,lat,spd_bt,rmw_raw,r34_bt,trspd_bt,time_bt,lons_bt,lats_bt,winds_bt,cycname,\
#                                                  outpath_gen_loc,ncfl.split('/')[-1],redo=redos[8])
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
                        elif error_flag_tracking==1:
                            error_msg+=', eye track proc. failed'
                            print('ERROR : '+error_msg)
                        elif error_flag_tracking==2:
                            error_msg = 'Eye tracking inconsistent'
                            print('ERROR : '+error_msg)
                        elif (q_pts_masked_near_eye>0.5):
                            error_msg = 'land or island too close to TC center'
                            print('ERROR : '+error_msg)
                        elif (check_pnt_in_field(lon,lat,windspd,lon_eye,lat_eye)>=5*step_grid_center_km):
                            error_msg = 'eye outside image'
                            print('ERROR : '+error_msg)
                        
                    #                        SAR_info = (np.ones(100)*(-300.)).tolist()
                        SAR_info_dict['ERROR_MESSAGE'] = error_msg
                        SAR_info_dict = pd.DataFrame(data=[SAR_info_dict])
#                        SAR_info.append(error_msg)
                else:
                    if (dist_bt_img>5):
                        error_msg = 'image does not contain the eye'
                        print('ERROR : '+error_msg)
#                    SAR_info = (np.ones(100)*(-300.)).tolist()
                    SAR_info_dict['ERROR_MESSAGE'] = error_msg
                    SAR_info_dict = pd.DataFrame(data=[SAR_info_dict])
#                    SAR_info.append(error_msg)
            else:
                if (len(np.where(np.isinf(lon)==True)[0])!=0):
                    error_msg = 'infinite values detected in longitudes'
                    print('ERROR : '+error_msg)
                elif np.max(windspd)*1.944 < 20.:
                    error_msg = 'wind speed too low on the image (<20 knots)'
                    print('ERROR : '+error_msg)
                elif (len(np.where(windspd_near_bt.mask!=True)[0])==0):
                    error_msg = 'cyclone eye is masked'
                    print('ERROR : '+error_msg)
                elif (float(np.size(np.where(windspd.mask==True)[0]))/float(np.size(windspd.mask)) > 0.95):
                    error_msg = 'more than 95% of the image is on land'
                    print('ERROR : '+error_msg)
                elif (float(np.size(np.where(FB==1)[0]))/np.size(FB)<=0.1):
                    error_msg = 'More than 90% of the image is highly heterogeneous'
                    print('ERROR : '+error_msg)
                elif (q_pts_masked_near_eye_bt>0.5):
                    error_msg = 'land or island too close to TC center'
                    print('ERROR : '+error_msg)
                else:
                    error_msg = 'Unknown Error'
#                SAR_info = (np.ones(100)*(-300.)).tolist()
                SAR_info_dict['ERROR_MESSAGE'] = error_msg
                SAR_info_dict = pd.DataFrame(data=[SAR_info_dict])
#                SAR_info.append(error_msg)
        else:
            if (cycnames[i] == 'no_name'):
                error_msg = 'no name'
                print('ERROR : '+error_msg)
            elif (np.abs(date_end-date_beg)>datetime.timedelta(minutes=10)):
                error_msg = 'two different images in the same file'
                print('ERROR : '+error_msg)
            elif (infos_bt[i]['SPD']*1.944<20.):
                error_msg = 'wind speed too low on the image (<20 knots)'
                print('ERROR : '+error_msg)
#            SAR_info = (np.ones(100)*(-300.)).tolist()
            SAR_info_dict['ERROR_MESSAGE'] = error_msg
            SAR_info_dict = pd.DataFrame(data=[SAR_info_dict])
#            SAR_info.append(error_msg)
        if dos >= 8:
#            SAR_infos.append(SAR_info)
            if i == 0:
                SAR_infos_dict = SAR_info_dict
            else:
                SAR_infos_dict = pd.concat([SAR_infos_dict,SAR_info_dict])
    return SAR_infos_dict