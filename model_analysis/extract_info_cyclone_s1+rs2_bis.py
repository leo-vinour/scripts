#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Mon Nov  5 08:10:05 2018

@author: Leo VINOUR

This script is the main script for extracting and storing information about the SAR images database.
1st part : make image lists
2nd part : extract best-track, SST and shear information
3rd part : Make recap plot for database information before processing
4th & 5th parts : extract information from S1 and RS2 and run script for visual assessment of processing results
6th part : store data to a text file, for statistical analysis

"""

import sys
import os
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/model_analysis/')
from data_process_lib import extract_infos_bt, basin_code_name, generate_GIF
import subprocess
import numpy as np
import datetime
import csv
#from plot_eye_SAR_carac import plot_eye_SAR_carac
from check_box import yes_no
from extract_sst_cw import extract_sst_cw
from extract_model_info import extract_model_step_info
from extract_shear_from_gdas import extract_shear_from_GDAS
from make_sar_database_recap import plot_recap_sar_database
import netCDF4 as nc4


""" update IBTRACS file """
#os.system('rm /home/datawork-cersat-public/project/shoc/best_tracks/IBTrACS.ALL.v04r00.nc*')
#os.system('wget -q -P /home/datawork-cersat-public/project/shoc/best_tracks/ https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r00/access/netcdf/IBTrACS.ALL.v04r00.nc')

files_model_outputs = '/home/datawork-cersat-public/project/shoc/outputs_model/'
proc_name_all = 'simus_moving_nest'
fls_model = np.array(subprocess.check_output('ls '+files_model_outputs+'*/*.nc',shell=True).split('\n')[0:-1])


#%%

generate_gif_outputs = False

if generate_gif_outputs :
    for file_wrf in fls_model :
        output_gif = files_model_outputs+file_wrf.split('/')[-2]+'_simu.gif'
        generate_GIF(file_wrf,output_gif)
        

#%% 1. make file lists for L2C and L2M modes (L2M = same data at lower resolution used for several processing steps)

time_limits = [[datetime.datetime(2018,8,17,20,0,0),datetime.datetime(2018,8,24,0,0,0)]]
basins_manual = [['Eastern Pacific']]
cycnames = []
time_vectors = []
model_files = []
basins = []
for i in range(0,len(fls_model)):
    ncfl = nc4.Dataset(fls_model[i],'r')
    time_vect = np.array([datetime.datetime.strptime(''.join(ii),'%Y-%m-%d_%H:%M:%S') for ii in ncfl.variables['Times'][:]])
    if time_limits[i] != []:
        inds = np.where((time_vect>=time_limits[i][0]+datetime.timedelta(hours=6))&(time_vect<=time_limits[i][1]-datetime.timedelta(hours=6)))[0]
    else:
        inds = np.where((time_vect>time_vect[0]+datetime.timedelta(hours=6))&(time_vect<time_vect[-1]-datetime.timedelta(hours=6)))[0]
    time_vectors.extend(time_vect[inds])
    model_files.extend(np.repeat(fls_model[i],len(time_vect[inds])))
    cycnames.extend(np.repeat(fls_model[i].split('/')[-2],len(time_vect[inds])))
    basins.extend(np.repeat(basins_manual[i],len(time_vect[inds])))
    ncfl.close()

time_steps = time_vectors


#%%

outpath_gen = '/home/datawork-cersat-public/project/shoc/model_processing_leo/'
redo_sort=0

fl_out = '/home/datawork-cersat-public/project/shoc/scripts/model_ananlysis/recap_WRF_data.txt'
process_name = proc_name_all+'/WRF'

redo_mask_outliers,redo_track_eye,redo_center_eye,redo_polar_conv,redo_azim_spec,redo_fit_ellipses,redo_2D_asym_field,redo_plot_recap,\
redo_plot_life_cycle = 0,0,0,0,0,0,0,0,0
do_steps = 10
redos = [redo_mask_outliers,redo_track_eye,redo_center_eye,redo_polar_conv,redo_azim_spec,redo_fit_ellipses,redo_2D_asym_field,\
         redo_plot_recap,redo_plot_life_cycle]

ii_beg='beg'

info_model = extract_model_step_info(model_files,time_steps,cycnames,basins,outpath_gen,process_name,redos,do_steps,ii_beg=ii_beg,ii_end='end')




#%% saving output files


process_name = proc_name_all

nb_img_slct = len(info_model)

if not os.path.isdir('/home/datawork-cersat-public/project/shoc/model_stat_analysis/'+process_name):
    os.system('mkdir -p ' + '/home/datawork-cersat-public/project/shoc/model_stat_analysis/'+process_name)


fl_recap_sar_data = '/home/datawork-cersat-public/project/shoc/model_stat_analysis/'+process_name+'/recap_model_data.txt'
fl_nc_sar_data = '/home/datawork-cersat-public/project/shoc/model_stat_analysis/'+process_name+'/recap_model_data.nc'

maxlen_radius = np.max([np.shape(ii)[0] for ii in info_model.RADIUS.values])
maxlen_rad_bess = np.max([np.shape(ii)[1] for ii in info_model.WINDSPD_POL_CMPNTS.values])
maxlen_t_vect = np.max([np.shape(ii)[0] for ii in info_model.T_VECT.values])

if os.path.isfile(fl_nc_sar_data):
    os.system('rm '+fl_nc_sar_data)


dataset = nc4.Dataset(fl_nc_sar_data,'w',format='NETCDF4')

dtype = np.dtype([('date', 'f4'),('station_name','S12')])
dataset.createDimension('cnt',nb_img_slct)
dataset.createDimension('val',1)
dataset.createDimension('tup',2)
dataset.createDimension('qdts',4)
#dataset.createDimension('tt_shear',len(shear_slct[0][0]))
dataset.createDimension('az',np.shape(info_model.AZIM.values[0])[0])
dataset.createDimension('freq',np.shape(info_model.FFTS.values[0])[2])
dataset.createDimension('rad',maxlen_radius)
dataset.createDimension('rad_bess',maxlen_rad_bess)
dataset.createDimension('t_bt',maxlen_t_vect)
dataset.createDimension('nsigs',np.shape(info_model.FFTS.values[0])[1])
#dataset.createDimension('wind_ranges',np.shape(info_model.EL_WR.values)[0])
char_type = dataset.createCompoundType(dtype,'strunlim')


pdt_ID = dataset.createVariable('ID','S12',('cnt','val'))
cyc_name = dataset.createVariable('cycname','S12',('cnt','val'))
date = dataset.createVariable('date','S12',('cnt','val'))
basin = dataset.createVariable('basin','S12',('cnt','val'))
cat_safsimp = dataset.createVariable('cat_safsimp','S12',('cnt','val'))
dir_trck = dataset.createVariable('dir_trck_bt',np.float32,('cnt','val'))
trspd = dataset.createVariable('trspd',np.float32,('cnt','val'))
int_rate = dataset.createVariable('int_rate',np.float32,('cnt','val'))
time_vec = dataset.createVariable('time_bt','S12',('cnt','t_bt'))
int_vec = dataset.createVariable('int_vec_bt',np.float32,('cnt','t_bt'))

lon_eye_img = dataset.createVariable('lon_eye_img',np.float32,('cnt','val'))
lat_eye_img = dataset.createVariable('lat_eye_img',np.float32,('cnt','val'))
max_spd_img = dataset.createVariable('max_spd_img',np.float32,('cnt','val'))
maxwind_distrib = dataset.createVariable('maxwind_distrib',np.float32,('cnt','az'))
lon_pol = dataset.createVariable('lon_pol',np.float32,('cnt','rad','az'))
lat_pol = dataset.createVariable('lat_pol',np.float32,('cnt','rad','az'))
windspd_pol = dataset.createVariable('windspd_pol',np.float32,('cnt','rad','az'))
rimw = dataset.createVariable('rimw',np.float32,('cnt','val'))
rmw_img = dataset.createVariable('rmw_img',np.float32,('cnt','val'))
rmw_distrib = dataset.createVariable('rmw_distrib',np.float32,('cnt','az'))
mean_eyewall_slp_1 = dataset.createVariable('mean_eyewall_slp_1',np.float32,('cnt','val'))
mean_eyewall_slp_2 = dataset.createVariable('mean_eyewall_slp_2',np.float32,('cnt','val'))
eye_slps_1 = dataset.createVariable('eye_slps_1',np.float32,('cnt','az'))
eye_slps_2 = dataset.createVariable('eye_slps_2',np.float32,('cnt','az'))
radius = dataset.createVariable('radius_vector',np.float32,('cnt','rad'))
radial_profile = dataset.createVariable('radial_profile',np.float32,('cnt','rad'))
hetero_ratio = dataset.createVariable('hetero_ratio',np.float32,('cnt','val'))
error_msg = dataset.createVariable('error_message','S12',('cnt'))
scfl = dataset.createVariable('source_file','S12',('cnt'))

fft = dataset.createGroup('Azimuthal_Analysis')
frequencies = fft.createVariable('frequencies',np.float32,('cnt','freq'))
power_levels_WN_sigs = fft.createVariable('power_levels_WN_sigs',np.float32,('cnt','nsigs','freq'))
integral_value_sigs =  fft.createVariable('integral_value_sigs',np.float32,('cnt','nsigs'))
variance_value_sigs =  fft.createVariable('variance_value_sigs',np.float32,('cnt','nsigs'))

eye = dataset.createGroup('Eye_Properties')
center_wind = eye.createVariable('wind_value_eye_center',np.float32,('cnt'))
avg_eye_wind = eye.createVariable('average_wind_eye',np.float32,('cnt'))
var_eye_wind = eye.createVariable('variance_wind_eye',np.float32,('cnt'))
#
#ell_fitting = dataset.createGroup('Ellipse_Fitting')
#ellipse_wr_values = ell_fitting.createVariable('ellipse_wr_values',np.float32,('cnt','wind_ranges'))
#ellipse_angles_wr = ell_fitting.createVariable('ellipse_angles_wr',np.float32,('cnt','wind_ranges'))
#ellipse_angle_shp = ell_fitting.createVariable('ellipse_angle_shp',np.float32,('cnt','val'))
#ellipse_angle_rmw = ell_fitting.createVariable('ellipse_angle_rmw',np.float32,('cnt','val'))
#ellipse_npts_wr = ell_fitting.createVariable('ellipse_npts_wr',np.float32,('cnt','wind_ranges'))
#ellipse_errors_wr = ell_fitting.createVariable('ellipse_errors_wr',np.float32,('cnt','wind_ranges'))
#ellipse_error_shp = ell_fitting.createVariable('ellipse_error_shp',np.float32,('cnt','val'))
#ellipse_error_rmw = ell_fitting.createVariable('ellipse_error_rmw',np.float32,('cnt','val'))

bessel_decomp = dataset.createGroup('Bessel_Decomposition')
lon_bess_pol = bessel_decomp.createVariable('lon_bessel',np.float32,('cnt','rad_bess','az'))
lat_bess_pol = bessel_decomp.createVariable('lat_bessel',np.float32,('cnt','rad_bess','az'))
#azim_pol = bessel_decomp.createVariable('azimuth_vector',np.float32,('cnt','az'))
power_bessel_comp = bessel_decomp.createVariable('power_bessel_comp',np.float32,('cnt','freq','rad_bess'))
#wn_distrib_polgrid = bessel_decomp.createVariable('wn_distrib_polgrid',np.float32,('cnt','freq','rad','az'))
diff_wn_1 = bessel_decomp.createVariable('diff_wn_1',np.float32,('cnt'))

pdt_ID[:] = info_model.ID.values
cyc_name[:] = info_model.CYC_NAME.values
date[:] = info_model.DATE.values
basin[:] = info_model.BASIN.values
cat_safsimp[:] = info_model.CAT.values
dir_trck[:] = info_model.STORM_DIR.values
trspd[:] = info_model.TRSPD.values

lon_eye_img[:] = [ii[0] for ii in info_model.EYE_POS.values]
lat_eye_img[:] = [ii[1] for ii in info_model.EYE_POS.values]
max_spd_img[:] = info_model.MAXWIND.values
maxwind_distrib[:] = [ii for ii in info_model.WNDS.values]
rimw[:] = info_model.RIMW.values
rmw_distrib[:] = [ii for ii in info_model.RMAXWND_KM.values]
rmw_img[:] = info_model.RMW.values
mean_eyewall_slp_1[:] = info_model.EYE_SLP_1.values
mean_eyewall_slp_2[:] = info_model.EYE_SLP_2.values
eye_slps_1[:] = [ii for ii in info_model.EYE_SLPs_1.values]
eye_slps_2[:] = [ii for ii in info_model.EYE_SLPs_2.values]
#hetero_ratio[:] = info_model.HETERO_RATIO.values
error_msg[:] = info_model.ERROR_MESSAGE.values.astype('S12')
#scfl[:] = np.array(SAR_infos_slct[:,-1]).astype('S400')

center_wind[:] = info_model.EYE_CENTER_WIND.values
avg_eye_wind[:] = info_model.AVG_EYE_WIND.values
var_eye_wind[:] = info_model.VAR_EYE_WIND.values

frequencies[:] = [ii[0][0] for ii in info_model.FFTS.values]
power_levels_WN_sigs[:] = [ii[1] for ii in info_model.FFTS.values]
integral_value_sigs[:] = [ii[0] for ii in info_model.INTEGRALS.values]
variance_value_sigs[:] = [ii[1] for ii in info_model.INTEGRALS.values]
#ellipse_wr_values[:] = [ii[:,7] for ii in info_model.EL_WR.values,SAR_infos_rs2_dict.EL_WR.values))]
#ellipse_angles_wr[:] = [[jj[4] for jj in ii[:,5]] for ii in info_model.EL_WR.values,SAR_infos_rs2_dict.EL_WR.values))]
#ellipse_angle_shp[:] = [ii[5][4] for ii in info_model.EL_SHP.values,SAR_infos_rs2_dict.EL_SHP.values))]
#ellipse_angle_rmw[:] = [ii[5][4] for ii in info_model.EL_MAXWND.values,SAR_infos_rs2_dict.EL_MAXWND.values))]
#ellipse_npts_wr[:] = [ii for ii in info_model.FRAC_PTS_WR.values,SAR_infos_rs2_dict.FRAC_PTS_WR.values))]
#ellipse_errors_wr[:] = [ii[:,4] for ii in info_model.EL_WR.values,SAR_infos_rs2_dict.EL_WR.values))]
#ellipse_error_shp[:] = [ii[4] for ii in info_model.EL_SHP.values,SAR_infos_rs2_dict.EL_SHP.values))]
#ellipse_error_rmw[:] = [ii[4] for ii in info_model.EL_MAXWND.values,SAR_infos_rs2_dict.EL_MAXWND.values))]


time_vecs = np.ma.array([])
intens_vecs = np.ma.array([])
for ii in range(0,len(info_model)):
    time_vec_raw = [tt.strftime('%Y/%m/%d, %H:%M:%S') for tt in info_model.T_VECT.values[ii].copy()]
    intens_vec_raw = np.ma.copy(info_model.SPD_VECT.values[ii])
    while len(time_vec_raw)<maxlen_t_vect:
        time_vec_raw = np.ma.concatenate((time_vec_raw,np.ma.array([time_vec_raw[-1]],mask=True)))
        intens_vec_raw = np.ma.concatenate((intens_vec_raw,np.ma.array([intens_vec_raw[-1]*0],mask=True)))
    if ii==0:
        time_vecs = time_vec_raw
        intens_vecs = intens_vec_raw
    else:
        time_vecs = np.ma.column_stack((time_vecs,time_vec_raw))
        intens_vecs = np.ma.column_stack((intens_vecs,intens_vec_raw))

time_vec[:] = np.transpose(time_vecs.data,(1,0))
int_vec[:] = np.transpose(intens_vecs,(1,0))

radius_var = []
radial_profile_var = []
bessel_comps = []
lons_pol_bess = []
lats_pol_bess = []
lons_pol = []
lats_pol = []
windspds_pol = []
#wn_distribs = []
#build 3D array with bessel components by filling missing radii values with mask
for ii in range(0,len(info_model.POWERS_WN_RADIAL_DISTRIB.values)):
    radius_raw = info_model.RADIUS.values[ii].copy()
    radius_raw_msk = radius_raw*0
    radial_profile_raw = info_model.AVG_RAD_PROFILE.values[ii].copy()
    radial_profile_raw_msk = radial_profile_raw*0
    lon_pol_raw = info_model.LON_POL.values[ii].copy()
    lon_pol_raw_msk = lon_pol_raw*0
    lat_pol_raw = info_model.LAT_POL.values[ii].copy()
    lat_pol_raw_msk = lat_pol_raw*0
    windspd_pol_raw = info_model.WIND_SPEED_POL.values[ii].copy()
    windspd_pol_raw_msk = windspd_pol_raw*0
    lons_pol_bess_raw = info_model.LON_POL_BESS.values[ii].copy()
    lons_pol_bess_raw_msk = lons_pol_bess_raw*0
    lats_pol_bess_raw = info_model.LAT_POL_BESS.values[ii].copy()
    lats_pol_bess_raw_msk = lats_pol_bess_raw*0
    bessel_comps_raw = info_model.POWERS_WN_RADIAL_DISTRIB.values[ii].copy()
    bessel_comps_raw_msk = bessel_comps_raw*0

#    wns_distrib_raw = np.ma.transpose(SAR_infos_slct[ii,28].copy(),(1,2,0))[:,:,0:len(bessel_comps_raw[0])]
#    wns_distrib_raw_msk = np.copy(wns_distrib_raw.mask)

    while len(radius_raw)<maxlen_radius:
        radius_raw = np.ma.concatenate((radius_raw,[radius_raw[-1]*0]))
        radius_raw_msk = np.ma.concatenate((radius_raw_msk,[radius_raw_msk[-1]*0+1]))
        radial_profile_raw = np.ma.concatenate((radial_profile_raw,[radial_profile_raw[-1]*0]))
        radial_profile_raw_msk = np.ma.concatenate((radial_profile_raw_msk,[radial_profile_raw_msk[-1]*0+1]))
        lon_pol_raw = np.ma.concatenate((lon_pol_raw,[lon_pol_raw[-1]*0]))
        lon_pol_raw_msk = np.ma.concatenate((lon_pol_raw_msk,[lon_pol_raw_msk[-1]*0+1]))
        lat_pol_raw = np.ma.concatenate((lat_pol_raw,[lat_pol_raw[-1]*0]))
        lat_pol_raw_msk = np.ma.concatenate((lat_pol_raw_msk,[lat_pol_raw_msk[-1]*0+1]))
        windspd_pol_raw = np.ma.concatenate((windspd_pol_raw,[windspd_pol_raw[-1]*0]))
        windspd_pol_raw_msk = np.ma.concatenate((windspd_pol_raw_msk,[windspd_pol_raw_msk[-1]*0+1]))        

    while len(bessel_comps_raw)<maxlen_rad_bess:
        lons_pol_bess_raw = np.ma.concatenate((lons_pol_bess_raw,[lons_pol_bess_raw[-1]*0]))
        lats_pol_bess_raw = np.ma.concatenate((lats_pol_bess_raw,[lats_pol_bess_raw[-1]*0]))
        lons_pol_bess_raw_msk = np.ma.concatenate((lons_pol_bess_raw_msk,[lons_pol_bess_raw_msk[-1]*0+1]))
        lats_pol_bess_raw_msk = np.ma.concatenate((lats_pol_bess_raw_msk,[lats_pol_bess_raw_msk[-1]*0+1]))
        bessel_comps_raw = np.ma.concatenate((bessel_comps_raw,[bessel_comps_raw[-1]*0]))
        bessel_comps_raw_msk = np.ma.concatenate((bessel_comps_raw_msk,[bessel_comps_raw_msk[-1]*0+1]))
#        wns_distrib_raw = np.ma.concatenate((wns_distrib_raw,[wns_distrib_raw[-1]*0]))
#        wns_distrib_raw_msk = np.ma.concatenate((wns_distrib_raw_msk,[wns_distrib_raw_msk[-1]*0+1]))

    radius_raw = np.ma.array(radius_raw,mask=radius_raw_msk)
    radial_profile_raw.mask = radial_profile_raw_msk
    lon_pol_raw = np.ma.array(lon_pol_raw,mask=lon_pol_raw_msk)
    lat_pol_raw = np.ma.array(lat_pol_raw,mask=lat_pol_raw_msk)
    windspd_pol_raw = np.ma.array(windspd_pol_raw,mask=windspd_pol_raw_msk)
    lons_pol_bess_raw.mask = lons_pol_bess_raw_msk
    lats_pol_bess_raw.mask = lats_pol_bess_raw_msk
    bessel_comps_raw.mask = bessel_comps_raw_msk
    radius_var.append(radius_raw)
    radial_profile_var.append(radial_profile_raw)
    lons_pol.append(lon_pol_raw)
    lats_pol.append(lat_pol_raw)
    windspds_pol.append(windspd_pol_raw)
    lons_pol_bess.append(lons_pol_bess_raw)
    lats_pol_bess.append(lats_pol_bess_raw)
    bessel_comps.append(bessel_comps_raw)



max_wn_0_loc = [np.argmax(ii[0,:,0]) for ii in info_model.WINDSPD_POL_CMPNTS.values]
diff_wn1 = [np.max(info_model.WINDSPD_POL_CMPNTS.values[ii][1,max_wn_0_loc[ii],:]) - \
    np.min(info_model.WINDSPD_POL_CMPNTS.values[ii][1,max_wn_0_loc[ii],:]) \
    for ii in range(0,len(info_model.WINDSPD_POL_CMPNTS.values))]


radius[:] = np.ma.array(radius_var)
radial_profile[:] = np.ma.array(radial_profile_var)
lon_pol[:] = np.ma.array(lons_pol)
lat_pol[:] = np.ma.array(lats_pol)
windspd_pol[:] = np.ma.array(windspds_pol)


lon_bess_pol[:] = np.ma.array(lons_pol_bess)
lat_bess_pol[:] = np.ma.array(lats_pol_bess)
power_bessel_comp[:] = np.ma.transpose(np.ma.array(bessel_comps),(0,2,1))
#wn_distrib_polgrid[:] = np.ma.transpose()
diff_wn_1[:] = np.ma.array(diff_wn1)

dataset.close()
