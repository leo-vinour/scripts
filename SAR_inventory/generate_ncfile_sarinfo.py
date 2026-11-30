#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 20 15:51:00 2018

@author: lvinour
"""
import numpy as np
import netCDF4 as nc4
import datetime

def generate_ncfile_sarinfo(nc_s1,cycname,lon,lat,windspd,windspd_pol,infos_bt,SST,CW,SAR_info,outpath):
    
    lon_eye_bt,lat_eye_bt,maxwnd_bt,cat_bt,minpres_bt,rmw_bt,r34_mean_bt,trspd_bt,spd_slp_bt,pres_slp_bt,trspd_slp_bt,dir_trck_bt = infos_bt
    
    eye_pos,maxwnd,rimw,rmw,qdt_r34_m,qdt_maxwnd,mask_hetero,hetero_ratio,asym_coefs,qdt_hwinds,qdt_num_maxwnd,azim_pks,integrals,r34,rmaxwnd_deg,qdt_r34_deg,maxwnd,radius,azim, \
    lon_pol,lat_pol,locs,locs_smth,error_msg = SAR_info
    
    dataset = nc4.Dataset(outpath+nc_s1.split('/')[-1]+'_infos.nc','w',format='NETCDF4')
    dataset.createDimension('owiAzSize',np.shape(lon)[0])
    dataset.createDimension('owiRaSize',np.shape(lon)[1])
    dataset.createDimension('time',1)

    RecTime = dataset.createVariable('RecTime','c',('time',))
    owiLon = dataset.createVariable('owiLon',np.float32,('time','owiAzSize','owiRaSize'))
    owiLat = dataset.createVariable('owiLat',np.float32,('time','owiAzSize','owiRaSize'))
    owiWindSpeed = dataset.createVariable('owiWindSpeed',np.float32,('time','owiAzSize','owiRaSize'),fill_value = -3000.)
    [owiLon.units,owiLat.units,owiWindSpeed.units] = ['degrees','degrees','m/s']

    bt_info = dataset.createGroup('BT_INFO')

    Lon_eye_BT = bt_info.createVariable('Lon_eye_BT',np.float32,('time',))
    Lat_eye_BT = bt_info.createVariable('Lat_eye_BT',np.float32,('time',))
    Max_Wind_BT = bt_info.createVariable('Max_Wind_BT',np.float32,('time',))
    Cyclone_Category = bt_info.createVariable('Cyclone_Category','S1',('time',))
    Min_Pres_BT = bt_info.createVariable('Min_Pres_BT',np.float32,('time',))
    RMW_BT = bt_info.createVariable('RMW_BT',np.float32,('time',))
    R34_BT = bt_info.createVariable('R34_BT',np.float32,('time',))
    Tr_Speed_BT = bt_info.createVariable('Tr_Speed_BT',np.float32,('time',))
    Max_Wind_Slope_BT = bt_info.createVariable('Max_Wind_Slope_BT',np.float32,('time',))
    Min_Pres_Slope_BT = bt_info.createVariable('Min_Pres_Slope_BT',np.float32,('time',))
    Tr_Speed_Slope_BT = bt_info.createVariable('Tr_Speed_Slope_BT',np.float32,('time',))
    Track_Direction = bt_info.createVariable('Track_Direction',np.float32,('time',))
    [Lon_eye_BT.units,Lat_eye_BT.units,Max_Wind_BT.units,Cyclone_Category.units,Min_Pres_BT.units,RMW_BT.units,R34_BT.units,Tr_Speed_BT.units,Max_Wind_Slope_BT.units, \
     Min_Pres_Slope_BT.units,Tr_Speed_Slope_BT.units,Track_Direction.units] = ['degrees','degrees','m/s','Saffir-Simpson scale','Pa','km','km','m/s','m/s/day','Pa/day',\
     'm/s/day','degrees (origin east, counterclockwise)']

    sst_info = dataset.createGroup('SST_INFO')

    SST_from_MUR_r100 = sst_info.createVariable('SST_from_MUR_r100',np.float32,('time',))
    CW_from_MUR_r100 = sst_info.createVariable('CW_from_MUR_r100',np.float32,('time',))
    SST_from_MUR_r200 = sst_info.createVariable('SST_from_MUR_r200',np.float32,('time',))
    CW_from_MUR_r200 = sst_info.createVariable('CW_from_MUR_r200',np.float32,('time',))
    [SST_from_MUR_r100.units,CW_from_MUR_r100.units,SST_from_MUR_r200.units,CW_from_MUR_r200.units] = ['Celsius degrees','Celsius degrees','Celsius degrees','Celsius degrees']    

    time = datetime.datetime.strptime(nc_s1.split('/')[-1].split('_')[4],'%Y%m%dT%H%M%S')
    RecTime[:] = np.array([datetime.datetime.strftime(time,'%Y-%m-%d, %H:%M:%S')])
    owiLon[:] = lon
    owiLat[:] = lat
    owiWindSpeed[:] = windspd

    Lon_eye_BT[:] = lon_eye_bt
    Lat_eye_BT[:] = lat_eye_bt
    Max_Wind_BT[:] = maxwnd_bt
    Cyclone_Category[:] = cat_bt
    Min_Pres_BT[:] = minpres_bt
    RMW_BT[:] = rmw_bt
    R34_BT[:] = r34_mean_bt
    Tr_Speed_BT[:] = trspd_bt
    Max_Wind_Slope_BT[:] = spd_slp_bt
    Min_Pres_Slope_BT[:] = pres_slp_bt
    Tr_Speed_Slope_BT[:] = trspd_slp_bt
    Track_Direction[:] = dir_trck_bt

    SST_from_MUR_r100[:] = SST[0]
    CW_from_MUR_r100[:] = CW[0]
    SST_from_MUR_r200[:] = SST[1]
    CW_from_MUR_r200[:] = CW[1]

    sar_info = dataset.createGroup('SAR_INFO')
    
    if error_msg == 'none':
        
        dataset.createDimension('rad',len(radius))
        dataset.createDimension('azim',len(azim))
        dataset.createDimension('qdts',4)
        Mask_Hetero = dataset.createVariable('Mask_Hetero',np.float32,('time','owiAzSize','owiRaSize'))
        Radius = dataset.createVariable('Radius',np.float32,('rad',))
        Azimuth = dataset.createVariable('Azimuth',np.float32,('azim',))
        Lon_pol = dataset.createVariable('Lon_pol',np.float32,('rad','azim'))
        Lat_pol = dataset.createVariable('Lat_pol',np.float32,('rad','azim'))
        WindSpeed_pol = dataset.createVariable('WindSpeed_pol',np.float32,('time','rad','azim'))
        [Radius.units,Azimuth.units,Lon_pol.units,Lat_pol.units,WindSpeed_pol.units] = ['kilometers','degrees','degrees','degrees','m/s']
        
        Mask_Hetero[:] = mask_hetero
        Radius[:] = radius
        Azimuth[:] = azim
        Lon_pol[:] = lon_pol
        Lat_pol[:] = lat_pol
        WindSpeed_pol[:] = windspd_pol
        
        [locs_rad,locs_rmw,locs_r34,locs_mw],[locs_rad_smth,locs_rmw_smth,locs_r34_smth,locs_mw_smth] = locs,locs_smth
        [[azim_pks_rad,azim_pks_rmw,azim_pks_r34,azim_pks_mw],[azim_ener_rad,azim_ener_rmw,azim_ener_r34,azim_ener_mw]] = azim_pks
        [[int_rad,int_rmw,int_r34,int_mw],[int_main_rad,int_main_rmw,int_main_r34,int_main_mw],[int_sec_rad,int_sec_rmw,int_sec_r34,int_sec_mw],[f90_rad,f90_rmw,f90_r34,f90_mw], \
        [e90_rad,e90_rmw,e90_r34,e90_mw]] = integrals
    
        Lon_eye = sar_info.createVariable('Lon_eye',np.float32,('time',))
        Lat_eye = sar_info.createVariable('Lat_eye',np.float32,('time',))
        Max_Wind = sar_info.createVariable('Max_Wind',np.float32,('time','azim'))
        Ring_MW = sar_info.createVariable('Ring_MW',np.float32,('time',))
        RMW = sar_info.createVariable('RMW',np.float32,('time',))
        R34_QDT_m = sar_info.createVariable('R34_QDT_m',np.float32,('time','qdts'))
        R34_QDT_deg = sar_info.createVariable('R34_QDT_deg',np.float32,('time','qdts'))
        Max_Wind_QDT = sar_info.createVariable('Max_Wind_QDT',np.float32,('time','qdts'))
        Heterogeneity_Ratio = sar_info.createVariable('Heterogeneity_Ratio',np.float32,('time',))
        Asym_Coef_main = sar_info.createVariable('Asym_Coef_main',np.float32,('time',))
        Asym_Coef_sec = sar_info.createVariable('Asym_Coef_sec',np.float32,('time',))
        High_Wind_QDT = sar_info.createVariable('High_Wind_QDT',np.float32,('time','qdts'))
        Max_Wind_QDT_number = sar_info.createVariable('Max_Wind_QDT_number',np.int,('time',))

        [Lon_eye.units,Lat_eye.units,Max_Wind.units,Ring_MW.units,RMW.units,R34_QDT_m.units,R34_QDT_deg.units,Max_Wind_QDT.units,Asym_Coef_main.units, \
        Asym_Coef_sec.units] = ['degrees','degrees','m/s','km','km','km','degrees','m/s','m/s','m/s']
        [Lon_eye.description,Lat_eye.description,Max_Wind.description,Ring_MW.description,RMW.description,R34_QDT_m.description,R34_QDT_deg.description,Max_Wind_QDT.description, \
        Heterogeneity_Ratio.description,Asym_Coef_main.description,Asym_Coef_sec.description,High_Wind_QDT.description,Max_Wind_QDT_number.description] = \
        ['Eye longitude from SAR image','Eye latitude from SAR image','Maximum Wind Speed from SAR image','Ring of Maximum Wind from SAR image','Radius of Maximum Wind from SAR image', \
         '34 knots radius by quadrant (Left Front, Left Back, Right Back, Right Front)','34 knots radius by quadrant (Left Front, Left Back, Right Back, Right Front)','Maximum Wind by ' \
         +'quadrant, (Left Front, Left Back, Right Back, Right Front)','Heterogeneity Ratio (number of heterogeneous points over total number of points)','Main Asymmetry Coefficient', \
         'Secondary Asymmetry Coefficient','High Wind Ratio (above 10% of wind speed range by quadrant (Left Front, Left Back, Right Back, Right Front)','Quadrant containing maximum wind ' \
         +'(1: Left Front, 2: Left Back, 3: Right Back, 4: Right Front)']

        Lon_RadGrad = sar_info.createVariable('Lon_RadGrad',np.float32,('time','azim'))
        Lat_RadGrad = sar_info.createVariable('Lat_RadGrad',np.float32,('time','azim'))
        Lon_Smooth_RadGrad = sar_info.createVariable('Lon_Smooth_RadGrad',np.float32,('time','azim'))
        Lat_Smooth_RadGrad = sar_info.createVariable('Lat_Smooth_RadGrad',np.float32,('time','azim'))
        Azim_Peaks_RadGrad = sar_info.createVariable('Azim_Peaks_RadGrad','S1',('time',))
        Azim_Energ_RadGrad = sar_info.createVariable('Azim_Energ_RadGrad','S1',('time',))
        Spec_Integ_RadGrad = sar_info.createVariable('Spec_Integ_RadGrad',np.float32,('time',))
        Main_SpecInt_Ratio_RadGrad = sar_info.createVariable('Main_SpecInt_Ratio_RadGrad',np.float32,('time',))
        F90_SpecInt_RadGrad = sar_info.createVariable('F90_SpecInt_RadGrad',np.float32,('time',))
        E90_SpecInt_RadGrad = sar_info.createVariable('E90_SpecInt_RadGrad',np.float32,('time',))

        [Lon_RadGrad.units,Lat_RadGrad.units,Lon_Smooth_RadGrad.units,Lat_Smooth_RadGrad.units,Azim_Peaks_RadGrad.units,Azim_Energ_RadGrad.units] = ['degrees','degrees','degrees', \
        'degrees','degrees^(-1)','(m/s)/km']
        [Lon_RadGrad.description,Lat_RadGrad.description,Lon_Smooth_RadGrad.description,Lat_Smooth_RadGrad.description,Azim_Peaks_RadGrad.description,Azim_Energ_RadGrad.description, \
         Spec_Integ_RadGrad.description,Main_SpecInt_Ratio_RadGrad.description,F90_SpecInt_RadGrad.description,E90_SpecInt_RadGrad.description] = ['Maximal Wind Radial Gradient Longitude', \
        'Maximal Wind Radial Gradient Latitude','Smoothed Maximal Wind Radial Gradient Longitude','Smoothed Maximal Wind Radial Gradient Latitude','Maximal Wind Radial Gradient Azimuthal ' \
        +'Spectrum Peaks','Maximal Wind Radial Gradient Azimuthal Spectrum Peaks Energy levels','Maximal Wind Radial Gradient Azimuthal Spectrum Integral','Ratio of Radial Gradient Spectrum Integral Main Peak' \
        +'over total integral','Frequency corresponding to 90% of Radial Gradient Azimuthal Spectrum Energy','Energy level for Radial Gradient F90']

        Lon_RMW = sar_info.createVariable('Lon_RMW',np.float32,('time','azim'))
        Lat_RMW = sar_info.createVariable('Lat_RMW',np.float32,('time','azim'))
        Lon_Smooth_RMW = sar_info.createVariable('Lon_Smooth_RMW',np.float32,('time','azim'))
        Lat_Smooth_RMW = sar_info.createVariable('Lat_Smooth_RMW',np.float32,('time','azim'))
        Azim_Peaks_RMW = sar_info.createVariable('Azim_Peaks_RMW','S1',('time',))
        Azim_Energ_RMW = sar_info.createVariable('Azim_Energ_RMW','S1',('time',))
        Spec_Integ_RMW = sar_info.createVariable('Spec_Integ_RMW',np.float32,('time',))
        Main_SpecInt_Ratio_RMW = sar_info.createVariable('Main_SpecInt_Ratio_RMW',np.float32,('time',))
        F90_SpecInt_RMW = sar_info.createVariable('F90_SpecInt_RMW',np.float32,('time',))
        E90_SpecInt_RMW = sar_info.createVariable('E90_SpecInt_RMW',np.float32,('time',))

        [Lon_RMW.units,Lat_RMW.units,Lon_Smooth_RMW.units,Lat_Smooth_RMW.units,Azim_Peaks_RMW.units,Azim_Energ_RMW.units] = ['degrees','degrees','degrees', \
        'degrees','degrees^(-1)','(m/s)/km']
        [Lon_RMW.description,Lat_RMW.description,Lon_Smooth_RMW.description,Lat_Smooth_RMW.description,Azim_Peaks_RMW.description,Azim_Energ_RMW.description, \
         Spec_Integ_RMW.description,Main_SpecInt_Ratio_RMW.description,F90_SpecInt_RMW.description,E90_SpecInt_RMW.description] = ['Radius of Maximum Wind Longitude', \
        'Radius of Maximum Wind Latitude','Smoothed Radius of Maximum Wind Longitude','Smoothed Radius of Maximum Wind Latitude','Radius of Maximum Wind Azimuthal ' \
        +'Spectrum Peaks','Radius of Maximum Wind Azimuthal Spectrum Peaks Energy levels','Radius of Maximum Wind Azimuthal Spectrum Integral','Ratio of RMW Spectrum Integral Main Peak' \
        +'over total integral','Frequency corresponding to 90% of RMW Azimuthal Spectrum Energy','Energy level for RMW F90']

        Lon_R34 = sar_info.createVariable('Lon_R34',np.float32,('time','azim'))
        Lat_R34 = sar_info.createVariable('Lat_R34',np.float32,('time','azim'))
        Lon_Smooth_R34 = sar_info.createVariable('Lon_Smooth_R34',np.float32,('time','azim'))
        Lat_Smooth_R34 = sar_info.createVariable('Lat_Smooth_R34',np.float32,('time','azim'))
        Azim_Peaks_R34 = sar_info.createVariable('Azim_Peaks_R34','S1',('time',))
        Azim_Energ_R34 = sar_info.createVariable('Azim_Energ_R34','S1',('time',))
        Spec_Integ_R34 = sar_info.createVariable('Spec_Integ_R34',np.float32,('time',))
        Main_SpecInt_Ratio_R34 = sar_info.createVariable('Main_SpecInt_Ratio_R34',np.float32,('time',))
        F90_SpecInt_R34 = sar_info.createVariable('F90_SpecInt_R34',np.float32,('time',))
        E90_SpecInt_R34 = sar_info.createVariable('E90_SpecInt_R34',np.float32,('time',))

        [Lon_R34.units,Lat_R34.units,Lon_Smooth_R34.units,Lat_Smooth_R34.units,Azim_Peaks_R34.units,Azim_Energ_R34.units] = ['degrees','degrees','degrees', \
        'degrees','degrees^(-1)','(m/s)/km']
        [Lon_R34.description,Lat_R34.description,Lon_Smooth_R34.description,Lat_Smooth_R34.description,Azim_Peaks_R34.description,Azim_Energ_R34.description, \
         Spec_Integ_R34.description,Main_SpecInt_Ratio_R34.description,F90_SpecInt_R34.description,E90_SpecInt_R34.description] = ['34 Knots Radius Longitude', \
        '34 Knots Radius Latitude','Smoothed 34 Knots Radius Longitude','Smoothed 34 Knots Radius Latitude','34 Knots Radius Azimuthal ' \
        +'Spectrum Peaks','34 Knots Radius Azimuthal Spectrum Peaks Energy levels','34 Knots Radius Azimuthal Spectrum Integral','Ratio of R34 Spectrum Integral Main Peak' \
        +'over total integral','Frequency corresponding to 90% of R34 Azimuthal Spectrum Energy','Energy level for R34 F90']

        Lon_MW = sar_info.createVariable('Lon_MW',np.float32,('time','azim'))
        Lat_MW = sar_info.createVariable('Lat_MW',np.float32,('time','azim'))
        Lon_Smooth_MW = sar_info.createVariable('Lon_Smooth_MW',np.float32,('time','azim'))
        Lat_Smooth_MW = sar_info.createVariable('Lat_Smooth_MW',np.float32,('time','azim'))
        Azim_Peaks_MW = sar_info.createVariable('Azim_Peaks_MW','S1',('time',))
        Azim_Energ_MW = sar_info.createVariable('Azim_Energ_MW','S1',('time',))
        Spec_Integ_MW = sar_info.createVariable('Spec_Integ_MW',np.float32,('time',))
        Main_SpecInt_Ratio_MW = sar_info.createVariable('Main_SpecInt_Ratio_MW',np.float32,('time',))
        F90_SpecInt_MW = sar_info.createVariable('F90_SpecInt_MW',np.float32,('time',))
        E90_SpecInt_MW = sar_info.createVariable('E90_SpecInt_MW',np.float32,('time',))

        [Lon_MW.units,Lat_MW.units,Lon_Smooth_MW.units,Lat_Smooth_MW.units,Azim_Peaks_MW.units,Azim_Energ_MW.units] = ['degrees','degrees','degrees', \
        'degrees','degrees^(-1)','(m/s)/km']
        [Lon_MW.description,Lat_MW.description,Lon_Smooth_MW.description,Lat_Smooth_MW.description,Azim_Peaks_MW.description,Azim_Energ_MW.description, \
         Spec_Integ_MW.description,Main_SpecInt_Ratio_MW.description,F90_SpecInt_MW.description,E90_SpecInt_MW.description] = ['Maximum Wind Longitude', \
        'Maximum Wind Latitude','Smoothed Maximum Wind Longitude','Smoothed Maximum Wind Latitude','Maximum Wind Azimuthal ' \
        +'Spectrum Peaks','Maximum Wind Azimuthal Spectrum Peaks Energy levels','Maximum Wind Azimuthal Spectrum Integral','Ratio of Max. Wind Spectrum Integral Main Peak' \
        +'over total integral','Frequency corresponding to 90% of Max. Wind Azimuthal Spectrum Energy','Energy level for Max. Wind F90']

        Lon_eye[:] = eye_pos[0]
        Lat_eye[:] = eye_pos[1]
        Max_Wind[:] = maxwnd
        Ring_MW[:] = rimw
        RMW[:] = rmw
        R34_QDT_m[:] = qdt_r34_m
        R34_QDT_deg[:] = qdt_r34_deg
        Max_Wind_QDT[:] = qdt_maxwnd
        Heterogeneity_Ratio[:] = hetero_ratio
        Asym_Coef_main[:] = asym_coefs[0]
        Asym_Coef_sec[:] = asym_coefs[1]
        High_Wind_QDT[:] = qdt_hwinds
        Max_Wind_QDT_number[:] = qdt_num_maxwnd
        Lon_RadGrad[:] = locs_rad[0]
        Lat_RadGrad[:] = locs_rad[1]
        Lon_Smooth_RadGrad[:] = locs_rad_smth[0]
        Lat_Smooth_RadGrad[:] = locs_rad_smth[1]
        Azim_Peaks_RadGrad[:] = str(azim_pks_rad)
        Azim_Energ_RadGrad[:] = str(azim_ener_rad)
        Spec_Integ_RadGrad[:] = int_rad
        Main_SpecInt_Ratio_RadGrad[:] = int_main_rmw
        F90_SpecInt_RadGrad[:] = f90_rad
        E90_SpecInt_RadGrad[:] = e90_rad
        Lon_RMW[:] = locs_rmw[0]
        Lat_RMW[:] = locs_rmw[1]
        Lon_Smooth_RMW[:] = locs_rmw_smth[0]
        Lat_Smooth_RMW[:] = locs_rmw_smth[1]
        Azim_Peaks_RMW[:] = str(azim_pks_rmw)
        Azim_Energ_RMW[:] = str(azim_ener_rmw)
        Spec_Integ_RMW[:] = int_rmw
        Main_SpecInt_Ratio_RMW[:] = int_main_rmw
        F90_SpecInt_RMW[:] = f90_rmw
        E90_SpecInt_RMW[:] = e90_rmw
        Lon_R34[:] = locs_r34[0]
        Lat_R34[:] = locs_r34[1]
        Lon_Smooth_R34[:] = locs_r34_smth[0]
        Lat_Smooth_R34[:] = locs_r34_smth[1]
        Azim_Peaks_R34[:] = str(azim_pks_r34)
        Azim_Energ_R34[:] = str(azim_ener_r34)
        Spec_Integ_R34[:] = int_r34
        Main_SpecInt_Ratio_R34[:] = int_main_r34
        F90_SpecInt_R34[:] = f90_r34
        E90_SpecInt_R34[:] = e90_r34
        Lon_MW[:] = locs_mw[0]
        Lat_MW[:] = locs_mw[1]
        Lon_Smooth_MW[:] = locs_mw_smth[0]
        Lat_Smooth_MW[:] = locs_mw_smth[1]
        Azim_Peaks_MW[:] = str(azim_pks_mw)
        Azim_Energ_MW[:] = str(azim_ener_mw)
        Spec_Integ_MW[:] = int_mw
        Main_SpecInt_Ratio_MW[:] = int_main_mw
        F90_SpecInt_MW[:] = f90_mw
        E90_SpecInt_MW[:] = e90_mw
        
    else:
        Error_Message = sar_info.createVariable('Error_Message','S1',('time',))
        Error_Message[:] = error_msg

    dataset.close()