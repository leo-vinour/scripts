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
from basic_functions import dist_km2deg, dist_deg,smth_butter,tonan_outliers
from data_process_lib import haversine, open_SAR_image, track_eye_sar, center_eye, mask_outlier_points, mask_hetero, cart2pol_sar, \
RiMW_SAR, shape_extractions, check_eye_bt_in_field, extract_ellipses, extract_waveN_fields, secondary_eyewalls,\
comp_dist_pnt_border,cmp_eye_props
from data_plot_lib import plot_recap_image_infos,plot_recap_life_cycle
import pandas as pd

def orig_file_ref(path,flname):
    fl_out = open(path+'scfile_'+flname.split('/')[-2]+'.txt','w')
    fl_out.write(flname)
    fl_out.close()

def extract_sar_image_info(iml2m_list,infos_bt,cycnames,fl_out,outpath_gen,process_name,redos,dos,ii_beg='beg',ii_end='end',ssts=[],cws=[],shears=[]):
    if ii_beg=='beg' :
        ii_beg = 0
    if ii_end=='end' :
        ii_end = len(iml2m_list)
    outpath_gen_loc = outpath_gen+process_name+'/'
    SAR_infos_dict = pd.DataFrame(data=[{}])
    redos_0 = np.copy(redos)
    for i in range(ii_beg,ii_end):
        redos = redos_0
        print str(i+1)+'/'+str(len(iml2m_list))
        ncfl = '/'.join(iml2m_list[i].split('/')[0:-1])
        if not os.path.isdir(outpath_gen_loc+'data/'+ncfl.split('/')[-1]):
            os.system('mkdir '+outpath_gen_loc+'data/'+ncfl.split('/')[-1])
        if not os.path.isdir(outpath_gen_loc+'plots/'+ncfl.split('/')[-1]):
            os.system('mkdir '+outpath_gen_loc+'plots/'+ncfl.split('/')[-1])
        orig_file_ref(outpath_gen_loc+'data/'+ncfl.split('/')[-1]+'/',iml2m_list[i])
        ncfile = subprocess.check_output('find '+ncfl+'/*owi*.nc',shell=True).split('\n')[0:-1][0]
        date_beg = datetime.datetime.strptime(ncfile.split('/')[-1].split('-')[4],'%Y%m%dT%H%M%S')
        date_end = datetime.datetime.strptime(ncfile.split('/')[-1].split('-')[5],'%Y%m%dT%H%M%S')
        cycname = cycnames[i]
        SAR_info_dict = {'ID':ncfl.split('/')[-1],'EYE_POS':np.nan,'MAXWIND':np.nan,'RIMW':np.nan,'RMW':np.nan,'MASK_H':np.nan, 'HETERO_RATIO':np.nan,'FFTS':np.nan,'INTEGRALS':np.nan,\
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
            lon,lat,windspd,winddir,nrcs,nd,FB_2,FB_3 = open_SAR_image(ncfile)
            lon_l2m,lat_l2m,windspd_l2m,winddir_l2m,nrcs_l2m,nd_l2m,FB_2_l2m,F_3_l2m = open_SAR_image(iml2m_list[i])

            if len(np.where(windspd.mask==False)[0])==0:
                windspd[0,0]=0

            print 'Max. Wind : '+str(np.ma.max(windspd)*1.944)
            
            if rmw_bt < 0:
                rmw_bt = 50
            radmax = 3*rmw_bt

            i_far_bt,j_far_bt = np.where(haversine(lon,lat,lon_eye_bt,lat_eye_bt)>radmax)
            i_close_bt,j_close_bt = np.where(haversine(lon,lat,lon_eye_bt,lat_eye_bt)<=radmax)

            q_pts_masked_near_eye = float(len(np.where(windspd.mask[i_close_bt,j_close_bt]==True)[0]))/float(np.size(windspd[i_close_bt,j_close_bt])+1)
            windspd_near_bt = windspd.copy()
            windspd_near_bt.mask[i_far_bt,j_far_bt] = True

            q_onland = float(len(np.where(windspd.mask)[0]))/np.size(windspd)

            if ((len(np.where(np.isinf(lon)==True)[0])==0) & (np.ma.max(windspd)*1.944>20.) & (len(np.where(windspd_near_bt.mask!=True)[0])!=0)\
                & (q_pts_masked_near_eye<=0.5)) & (q_onland<0.4):
                dist_bt_img = check_eye_bt_in_field(lon,lat,windspd,lon_eye_bt,lat_eye_bt)
                if (dist_bt_img<=5):
#                    try:
                    print 'Computing mask of heterogeneity and removing outliers...'
                    if dos >= 1:
                        [windspd,nd,nrcs],mask_flt = mask_outlier_points(lon,lat,windspd,[nd,nrcs],outpath_gen_loc,\
                        ncfl.split('/')[-1],redo=1)
                        #[windspd_l2m,nd_l2m,nrcs_l2m],mask_flt = mask_outlier_points(lon_l2rm,lat_l2m,windspd_l2m,\
                        #[nd_l2m,nrcs_l2m],outpath_gen_loc,ncfl_l2m.split('/')[-1],redo=redos[0])
                        windspd_l2m.mask = mask_flt
                    print 'Localizing Cyclone eye...'
                    if dos >= 2:
                        
                        
                        
                        [windspd_hetero_msk,nd_hetero_msk],mask_h = mask_hetero(lon,lat,windspd,[nd],FB_2,lon_eye_bt,lat_eye_bt,\
                        max(4*rmw_bt,r34_bt),outpath_gen_loc,ncfl.split('/')[-1],plot=False)
                        
                        lon_eye_old,lat_eye_old = track_eye_sar(lon,lat,lon_eye_bt,lat_eye_bt,windspd_hetero_msk,nd_hetero_msk,\
                        max(2*rmw_bt,r34_bt/2),outpath_gen_loc,ncfl.split('/')[-1],redo=redos[1])
                        
                        [windspd,nd,nrcs],mask_h = mask_hetero(lon,lat,windspd,[nd,nrcs],FB_2,lon_eye_old,lat_eye_old,\
                        max(2*rmw_bt,r34_bt/2),outpath_gen_loc,ncfl.split('/')[-1],plot=False)
                        
                        windspd_l2m = interp.griddata((np.indices(np.shape(windspd_l2m))[0][~windspd_l2m.mask].ravel(),\
                                                       np.indices(np.shape(windspd_l2m))[1][~windspd_l2m.mask].ravel()),\
                                                       windspd_l2m[~windspd_l2m.mask].ravel(),(np.indices(np.shape(windspd_l2m))[0],\
                                                       np.indices(np.shape(windspd_l2m))[1]),'nearest')
                    print 'Re-centering eye...'
                    if dos >= 3:
                        lon_eye,lat_eye = center_eye(lon,lat,lon_eye_old,lat_eye_old,windspd,max(rmw_bt,r34_bt/3),outpath_gen_loc,\
                                                     ncfl.split('/')[-1],redo=redos[2],plot=True)
                        #lon_eye_l2m,lat_eye_l2m = center_eye(lon_l2m,lat_l2m,lon_eye_l2m,lat_eye_l2m,windspd_l2m,max(rmw_bt,r34_bt/3),\
                        #outpath_gen_loc,ncfl_l2m.split('/')[-1],redo=redos[5])                
                    #lon_eye_shape,lat_eye_shape = eye_shaping(lon,lat,windspd_near_bt)
                    dist_eye_border = comp_dist_pnt_border(lon,lat,windspd,lon_eye,lat_eye)
                    len1 = np.shape(lon)[0]
                    len2 = np.shape(lon)[1]
                    p=2               
                    step_grid_center = dist_deg(lon[len1/p,len2/p],\
                                       lat[len1/p,len2/p],lon[len1/p+1,len2/p+1],lat[len1/p+1,len2/p+1])/np.sqrt(2)
                    while windspd.mask[len1/p,len2/p] :
                        p *= 2
                        step_grid_center = dist_deg(lon[len1/p,len2/p],\
                                           lat[len1/p,len2/p],lon[len1/p+1,len2/p+1],lat[len1/p+1,len2/p+1])/np.sqrt(2)

                    max_0 = windspd[haversine(lon,lat,lon_eye,lat_eye)<=2*rmw_bt]
                    #max_1 = np.max(windspd[haversine(lon,lat,lon_eye,lat_eye)<=3*rmw_bt],axis=1)
                    max_0[np.isnan(tonan_outliers(max_0-smth_butter(tonan_outliers(max_0,m=5),3,0.05),m=10))] = np.nan
#                    max_1[np.isnan(tonan_outliers(max_1-smth_butter(tonan_outliers(max_1,m=5),3,0.05),m=10))] = np.nan
                    maxwind_estim = np.nanmax(max_0)
                    windspd.mask[windspd>maxwind_estim] = True
                    i_eye,j_eye = np.where(np.sqrt((lon-lon_eye)**2+(lat-lat_eye)**2)==np.min((np.sqrt((lon-lon_eye)**2+(lat-lat_eye)**2))))
                    nb_lines_masked_around_eye = np.array([float(len(np.where(np.mean(windspd.mask,axis=1)[i_eye[0]-30:i_eye[0]]>0.95)[0]))/30,
                                                  float(len(np.where(np.mean(windspd.mask,axis=1)[i_eye[0]:i_eye[0]+30]>0.95)[0]))/30])
                    if ((np.max(windspd)*1.944 >= 17.) & (dist_eye_border >= 5*step_grid_center) & (len(np.where(nb_lines_masked_around_eye>0.5)[0])==0)):
                        if dos >= 4:
                            hetero_ratio = 1-np.mean(FB_3)
                            eye_pos = np.array([lon_eye,lat_eye])

                            if rmw_bt > 0:
                                rmw_raw = rmw_bt
                            else:
                                rmw_raw = haversine(lon_eye,lat_eye,lon[np.where(windspd==np.max(windspd))],lat[np.where(windspd==np.max(windspd))])[0]
                            
                            radius = np.arange(0,10*dist_km2deg(lon_eye,lat_eye,rmw_raw),step_grid_center)

                            azim = np.linspace(0,360,360+1,endpoint=True)
                            print 'Converting to polar coordinates...'
                            try:
                                lon_pol,lat_pol,[windspd_pol,FB_pol] = cart2pol_sar(radius,azim,lon_eye,lat_eye,lon,lat, \
                                                [windspd,FB_3],outpath_gen_loc,ncfl.split('/')[-1],'nearest',redo=redos[3],plot=True)
                                rimw = RiMW_SAR(lon_eye,lat_eye,radius,azim,windspd_pol)
                            except:
                                lon_pol,lat_pol,[windspd_pol,FB_pol] = cart2pol_sar(radius,azim,lon_eye,lat_eye,lon,lat, \
                                                [windspd,FB_3],outpath_gen_loc,ncfl.split('/')[-1],'nearest',redo=1,plot=True)
                                rimw = RiMW_SAR(lon_eye,lat_eye,radius,azim,windspd_pol)
                                redos = [0,0,0,0,1,1,1,1,1]
#                            lon_pol_l2m,lat_pol_l2m,[windspd_pol_l2m] = cart2pol_sar(radius,azim,lon_eye,lat_eye,lon_l2m,lat_l2m, \
#                                            [windspd_l2m],outpath_gen_loc,ncfl.split('/')[-1],'nearest',redo=redos[3],plot=False)
                            print 'Computing RMW ...'
                            
                        if dos >=5:
                            print 'Searching for secondary eyewall...'

                            #bool_secondary_eyewall = secondary_eyewalls(radius,azim,lon_pol,lat_pol,windspd_pol,lon_eye,lat_eye,outpath_gen_loc,ncfl,ncfl.split('/')[-1],redo=1)
                            #print bool_secondary_eyewall


                        if dos >= 6:
                            print 'Extracting azimuthal shape and properties...'
                            #r34,rmaxwnd_deg,rmaxwnd_m,wnds,qdt_r34_deg,qdt_r34_m,qdt_maxwind = R34_maxwnd_SAR(radius,azim,lon_eye,\
                            #lat_eye,lon_pol,lat_pol,windspd_pol,theta,rimw)
                            try:
                                rmaxwnd,rmaxwnd_m,rshp,r34,wnds,wnds_smth,eye_slp_1,eye_slp_2,eye_slp_smth_1,eye_slp_smth_2,locs,locs_smth,ffts,integrals \
                                = shape_extractions(radius,azim,lon_eye,lat_eye,lon_pol, \
                                lat_pol,windspd_pol,dir_trck_bt,outpath_gen_loc,ncfl.split('/')[-1],redo=redos[4])
                            except:
                                #print('Failed to estimate shape ...')
                                rmaxwnd,rmaxwnd_m,rshp,r34,wnds,wnds_smth,eye_slp_1,eye_slp_2,eye_slp_smth_1,eye_slp_smth_2,locs,locs_smth,ffts,integrals \
                                = shape_extractions(radius,azim,lon_eye,lat_eye,lon_pol, \
                                lat_pol,windspd_pol,dir_trck_bt,outpath_gen_loc,ncfl.split('/')[-1],redo=1)
                            rmw = rmaxwnd_m[np.where(wnds==np.nanmax(wnds))[0][0]]
                            maxwind = np.nanmax(wnds)
                            print 'Evaluating asymmetry...'
                            #asym_coefs,qdt_hwinds,qdt_num_maxwind = eval_asymmetry(lon_eye,lat_eye,radius,azim,lon_pol,lat_pol,\
                            #windspd_pol,theta,wnds,rmaxwnd)
                            windspd_pol.mask[(FB_pol==0)&(haversine(lon_eye,lat_eye,lon_pol,lat_pol)>1.1*rmaxwnd_m)]=True

                        if dos >= 7:
                            print 'Computing eye properties...'
                            windval_eye,avg_wind_eye,var_wind_eye = cmp_eye_props(lon_eye,lat_eye,radius,azim,lon_pol,lat_pol,windspd_pol,lon,lat,windspd,rshp,locs_smth[0])
                        if dos >=7:
                            print 'Computing radial mean profile...'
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
                            print 'Extracting asymmetric 2D fields...'
                            lon_pol_bess,lat_pol_bess,powers_WN_radial_distrib,angles_WN_radial_distrib,windspd_pol_cmpnts,diff_windmax_sides = extract_waveN_fields(radius,\
                                    azim,lon_pol,lat_pol,windspd_pol,lon_eye,lat_eye,rimw,dir_trck_bt,outpath_gen_loc,ncfl,\
                                    ncfl.split('/')[-1],redo=redos[6],plot=True)
                            SAR_info_dict = {'ID':ncfl.split('/')[-1],'EYE_POS':eye_pos,'MAXWIND':maxwind,'RIMW':rimw,'RMW':rmw,'MASK_H':mask_h, 'HETERO_RATIO':hetero_ratio,'FFTS':ffts,'INTEGRALS':integrals,\
                                                 'R34':r34,'RMAXWND':rmaxwnd,'RMAXWND_KM':rmaxwnd_m,'WNDS':wnds,'WNDS_SMTH':wnds_smth,'EYE_SLPs_1':eye_slp_1,'EYE_SLPs_2':eye_slp_2,\
                                                 'EYE_SLPs_SMTH_1':eye_slp_smth_1,'EYE_SLPs_SMTH_2':eye_slp_smth_2,'EYE_SLP_1':np.nanmean(eye_slp_1),'EYE_SLP_SMTH_1':np.nanmean(eye_slp_smth_1),\
                                                 'EYE_SLP_2':np.nanmean(eye_slp_2),'EYE_SLP_SMTH_2':np.nanmean(eye_slp_smth_2),'RADIUS':radius,\
                                                 'AZIM':azim,'LON_POL':lon_pol,'LAT_POL':lat_pol,'WIND_SPEED_POL':windspd_pol,'LOCS':locs,'LOCS_SMTH':locs_smth,'EYE_CENTER_WIND':windval_eye,\
                                                 'AVG_EYE_WIND':avg_wind_eye,'VAR_EYE_WIND':var_wind_eye,'AVG_RAD_PROFILE':avg_rad_profile,'LON_POL_BESS':lon_pol_bess,\
                                                 'LAT_POL_BESS':lat_pol_bess,'POWERS_WN_RADIAL_DISTRIB':powers_WN_radial_distrib,'ANGLES_WN_RADIAL_DISTRIB':angles_WN_radial_distrib,\
                                                 'WINDSPD_POL_CMPNTS':windspd_pol_cmpnts,'DIFF_WINDMAX_SIDES':diff_windmax_sides,'ERROR_MESSAGE':'none'}
                            SAR_info_dict = pd.DataFrame(data=[SAR_info_dict])
                            
                        if dos >= 9:
                            plot_recap_image_infos(ncfl,lon_eye,lat_eye,lon,lat,windspd,lon_l2m,lat_l2m,windspd_l2m,rmaxwnd,rshp,\
                                r34,wnds,wnds_smth,rmw,locs,locs_smth,ffts,integrals,\
                                spd_bt,rmw_raw,r34_bt,trspd_bt,time_bt,lons_bt,lats_bt,\
                                winds_bt,cycname,outpath_gen_loc,ncfl.split('/')[-1],sst=ssts[i],cw=cws[i],\
                                shear=None,redo=redos[7])
                        if dos >= 10:
                            plot_recap_life_cycle(ncfl,lon_eye,lat_eye,lon,lat,spd_bt,rmw_raw,r34_bt,trspd_bt,time_bt,lons_bt,lats_bt,winds_bt,cycname,\
                                                  outpath_gen_loc,ncfl.split('/')[-1],sst=ssts[i],cw=cws[i],shear=None,redo=redos[8])
                        print 'OK !'
                    else:
                        if np.max(windspd)*1.944 < 17.:
                            error_msg = 'wind speed too low on image'
#                        elif ((np.max(windspd)==80.0) & (np.float(len(np.where((windspd>70) & (windspd <= 80))[0]))/np.size(windspd) < 0.0001)):
#                            error_msg = 'high wind outliers remaining'
                        elif dist_eye_border < 5*step_grid_center:
                            error_msg = 'eye too close to image border'
                        elif len(np.where(nb_lines_masked_around_eye>0.5)[0])>0:
                            error_msg = 'eye too close to line spacing'
 
                        print 'ERROR : '+error_msg
#                        SAR_info = (np.ones(100)*(-300.)).tolist()
                        SAR_info_dict['ERROR_MESSAGE'] = error_msg
                        SAR_info_dict = pd.DataFrame(data=[SAR_info_dict])
#                        SAR_info.append(error_msg)
                else:
                    if (dist_bt_img>5):
                        error_msg = 'image does not contain the eye'
                        print 'ERROR : '+error_msg
#                    SAR_info = (np.ones(100)*(-300.)).tolist()
                    SAR_info_dict['ERROR_MESSAGE'] = error_msg
                    SAR_info_dict = pd.DataFrame(data=[SAR_info_dict])
#                    SAR_info.append(error_msg)
            else:
                if (len(np.where(np.isinf(lon)==True)[0])!=0):
                    error_msg = 'infinite values detected in longitudes'
                elif np.max(windspd)*1.944 < 20.:
                    error_msg = 'wind speed too low on the image (<20 knots)'
                elif (len(np.where(windspd_near_bt.mask!=True)[0])==0):
                    error_msg = 'cyclone eye is masked'
                elif (q_pts_masked_near_eye>0.5):
                    error_msg = 'more than 50% of points near eye are masked'
                elif q_onland>=0.4:
                    error_msg = 'more than 40% of the image is on land'
                else:
                    error_msg = 'Unknown Error'

      
                print 'ERROR : '+error_msg
#                SAR_info = (np.ones(100)*(-300.)).tolist()
                SAR_info_dict['ERROR_MESSAGE'] = error_msg
                SAR_info_dict = pd.DataFrame(data=[SAR_info_dict])
#                SAR_info.append(error_msg)
        else:
            if (cycnames[i] == 'no_name'):
                error_msg = 'no name'
            elif (np.abs(date_end-date_beg)>datetime.timedelta(minutes=10)):
                error_msg = 'two different images in the same file'
            elif (infos_bt[i]['SPD']*1.944<20.):
                error_msg = 'wind speed too low on the image (<20 knots)'
            print 'ERROR : '+error_msg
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