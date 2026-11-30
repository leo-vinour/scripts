#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Tue Jun 19 09:33:23 2018

@author: lvinour
"""

import sys  
sys.path.append('/home3/homedir7/perso/lvinour/Documents/these/scripts_python/')



import numpy as np
from extract_track import extract_track
import datetime
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import subprocess
import cmocean.cm as cm
from reverse_cm import reverse_colourmap
from palette import getColorMap
from data_import_lib import read_netcdf_wrf_2D, read_netcdf_wrf_3D_inst, regrid_3D_stagvars, extend_mask, mask_data_3D, read_netcdf_GPM
from data_process_lib import track_eye, cross_45, crossview_GPM, precip_WRF_3D, track_dir_s1, cross_45_GPM, extract_cross_var
from data_plot_lib import def_map, def_map_objects, plot_track, cmap_trck


curl_r = reverse_colourmap(cm.curl,'curl_r')
delta_r = reverse_colourmap(cm.delta,'delta_r')
palette = '/home3/homedir7/perso/lvinour/Documents/these/scripts_python/high_wind_speed.pal'
cwnd = getColorMap(rgbFile = palette)

cyclone_name = 'LESTER_ep_2016'

track,spd,pres,time,basin,RMW = extract_track(cyclone_name)
date_trck = []
for ii in time:
    date_trck.append(datetime.datetime(int(ii[0:4]),int(ii[4:6]),int(ii[6:8]),int(ii[8:10])))
date_trck = np.asarray(date_trck)
lons_trck = np.asarray(track[0])
lons_trck[lons_trck<0] = lons_trck[lons_trck<0]+360
lats_trck = np.asarray(track[1])

file_list = '/home3/homedir7/perso/lvinour/Documents/these/GPM_track_matching/recap_GPM_3D_LESTER_ep_2016.txt'

fl = open(file_list,'r')
records = fl.readlines()
fl.close()


path_wrf = '/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/LESTER/leo/'
file_list_wrf = subprocess.check_output('ls '+path_wrf+'wrfout_*_rain.nc',shell='True').split('\n')[0:-1]

#%%

for i in range(0,len(records)):
    
    file_GPM = records[i].split(' ')[0]
    date_t, lats, lons, precipTotRate, altitude = read_netcdf_GPM(file_GPM)

    beg = np.where(date_t-date_trck==np.min(date_t-date_trck[date_t-date_trck>datetime.timedelta(0)]))[0][0]
    end = np.where(date_trck-date_t==np.min(date_trck[date_trck-date_t>datetime.timedelta(0)]-date_t))[0][0]
    
    lon_eye_GPM = [np.interp((date_t-date_trck[0]).total_seconds(), [(date-date_trck[0]).total_seconds() for date in date_trck], lons_trck)]
    lat_eye_GPM = [np.interp((date_t-date_trck[0]).total_seconds(), [(date-date_trck[0]).total_seconds() for date in date_trck], lats_trck)]
    lon_eye_GPM.extend([(lon_eye_GPM-np.abs(lon_eye_GPM-lons_trck[beg])/10)[0], (lon_eye_GPM+np.abs(lon_eye_GPM-lons_trck[beg])/10)[0]])
    lat_eye_GPM.extend([(lat_eye_GPM-np.abs(lat_eye_GPM-lats_trck[beg])/10)[0], (lat_eye_GPM+np.abs(lat_eye_GPM-lats_trck[beg])/10)[0]])
    
    for ii in range(0,len(lon_eye_GPM)):
        if ii == 0:
            R,indi_rf,indj_rf,indi_lb,indj_lb,indi_lf,indj_lf,indi_rb,indj_rb = cross_45(lons,lats,[date_trck[beg],date_t,date_trck[end]], \
                                                    [lons_trck[beg],lon_eye_GPM[ii],lons_trck[end]],[lats_trck[beg],lat_eye_GPM[ii],lats_trck[end]],3)
        
            indi_rf = np.array(indi_rf[1])
            indj_rf = np.array(indj_rf[1])
            indi_lb = np.array(indi_lb[1][::-1])
            indj_lb = np.array(indj_lb[1][::-1])
            indi_lf = np.array(indi_lf[1])
            indj_lf = np.array(indj_lf[1])
            indi_rb = np.array(indi_rb[1][::-1])
            indj_rb = np.array(indj_rb[1][::-1])
            
            [[precip_lfrb_m,precip_rflb_m],[lon_lfrb_m,lon_rflb_m],[lat_lfrb_m,lat_rflb_m],[alti_lfrb_m,alti_rflb_m]] = crossview_GPM([precipTotRate, \
            lons,lats,altitude],[[indi_rf,indj_rf],[indi_lb,indj_lb],[indi_lf,indj_lf],[indi_rb,indj_rb]],['rf','lb','lf','rb'])
        else:
            R,indi_rf,indj_rf,indi_lb,indj_lb,indi_lf,indj_lf,indi_rb,indj_rb = cross_45(lons,lats,[date_trck[beg],date_t,date_trck[end]], \
                                                    [lons_trck[beg],lon_eye_GPM[ii],lons_trck[end]],[lats_trck[beg],lat_eye_GPM[ii],lats_trck[end]],3)
        
            indi_rf = np.array(indi_rf[1])
            indj_rf = np.array(indj_rf[1])
            indi_lb = np.array(indi_lb[1][::-1])
            indj_lb = np.array(indj_lb[1][::-1])
            indi_lf = np.array(indi_lf[1])
            indj_lf = np.array(indj_lf[1])
            indi_rb = np.array(indi_rb[1][::-1])
            indj_rb = np.array(indj_rb[1][::-1])
            
            [[precip_lfrb,precip_rflb],[lon_lfrb,lon_rflb],[lat_lfrb,lat_rflb],[alti_lfrb,alti_rflb]] = crossview_GPM([precipTotRate, \
            lons,lats,altitude],[[indi_rf,indj_rf],[indi_lb,indj_lb],[indi_lf,indj_lf],[indi_rb,indj_rb]],['rf','lb','lf','rb'])
    
            [precip_lfrb_m,precip_rflb_m] = [np.ma.array((precip_lfrb_m,precip_lfrb)).mean(axis=0),np.ma.array((precip_rflb_m,precip_rflb)).mean(axis=0)]
            [lon_lfrb_m,lon_rflb_m] = [np.ma.array((lon_lfrb_m,lon_lfrb)).mean(axis=0),np.ma.array((lon_rflb_m,lon_rflb)).mean(axis=0)]
            [lat_lfrb_m,lat_rflb_m] = [np.ma.array((lat_lfrb_m,lat_lfrb)).mean(axis=0),np.ma.array((lat_rflb_m,lat_rflb)).mean(axis=0)]
            [alti_lfrb_m,alti_rflb_m] = [np.ma.array((alti_lfrb_m,alti_lfrb)).mean(axis=0),np.ma.array((alti_rflb_m,alti_rflb)).mean(axis=0)]

    Rc=np.zeros(np.shape(precip_lfrb))
    for iii in range (0,np.shape(Rc)[1]):
        Rc[:,iii]=np.concatenate((-R[::-1],R)) 
    fig = plt.figure(figsize = (10,10))
    plt.title('45 degrees eye-centered GPM rain profiles, '+date_t.strftime('%Y/%m/%d,%H:%M:%S'))
    if not np.nanmin(precip_lfrb_m) is np.ma.masked:
        ax = plt.subplot(211)
        plt.pcolormesh(Rc,alti_lfrb_m,precip_lfrb_m,cmap=cm.delta_r,norm=colors.LogNorm(vmin=np.min(precip_lfrb_m)+0.1, vmax=np.max(precip_lfrb_m)))
        plt.ylabel('Altitude (m)')
        cmap = plt.colorbar(extend='both')
        cmap.ax.set_ylabel('Precipitation Total Rate (mm/hr)')
        plt.xticks([-2,-1,0,1,2],["-2","-1\nRight Rear","0","1\nLeft Front","2"])
    if not np.nanmin(precip_rflb_m) is np.ma.masked:
        ax  = plt.subplot(212)
        plt.pcolormesh(Rc,alti_rflb_m,precip_rflb_m,cmap=cm.delta_r,norm=colors.LogNorm(vmin=np.min(precip_rflb_m)+0.1, vmax=np.max(precip_rflb_m)))
        plt.ylabel('Altitude (m)')
        cmap = plt.colorbar(extend='both')
        cmap.ax.set_ylabel('Precipitation Total Rate (mm/hr)')
        plt.xticks([-2,-1,0,1,2],["-2","-1\nLeft Rear","0","1\nRight Front","2"])
    plt.savefig('/home3/homedir7/perso/lvinour/Documents/these/GPM_track_matching/'+'crossview_GPM_precip_'+date_t.strftime('%Y%m%d_%H%M%S')+'.png')
    plt.close(fig)

    fig = plt.figure(figsize = (10,10))
    map = def_map(lons_trck,lats_trck,1,1)
    def_map_objects(map,6,6)

    xx_trck,yy_trck = map(lons_trck,lats_trck)
    xx_gpm,yy_gpm = map(lons,lats)
    xx_eye,yy_eye = map(lon_eye_GPM[1],lat_eye_GPM[1])
    xx_lfrb,yy_lfrb = map(lon_lfrb_m,lat_lfrb_m)
    xx_rflb,yy_rflb = map(lon_rflb_m,lat_rflb_m)

    plot_track(xx_trck,yy_trck,np.array(spd),map)
    plt.title('GPM diagonal profiles location on cyclone track, '+date_t.strftime('%Y/%m/%d,%H:%M:%S'))
    map.scatter(xx_gpm[0],yy_gpm[0],s=1,marker='o',c='b',alpha = 0.1,zorder=1,label='GPM swath')
    map.scatter(xx_gpm,yy_gpm,s=1,marker='o',c='b',alpha = 0.1,zorder=1)
    map.plot(xx_lfrb,yy_lfrb,'red',zorder=3,label='eye-crossing 45 degrees profiles')
    map.plot(xx_rflb,yy_rflb,'red',zorder=3)
    map.scatter(xx_eye,yy_eye,s=100,color='red',edgecolor='black',marker='8',zorder=4,label='cyclone position')
    plt.legend()
    plt.savefig('/home3/homedir7/perso/lvinour/Documents/these/GPM_track_matching/'+'profiles_loc_GPM_'+date_t.strftime('%Y%m%d_%H%M%S')+'.png')
    plt.close(fig)


    #-----------------------------------------------------------------------------------------------#
    #----------------------------------- Model data extraction -------------------------------------#
    #-----------------------------------------------------------------------------------------------#

    dates_wrf = []
    for file_i in file_list_wrf:
        date_i = file_i.split('/')[-1].split('_')[2]
        year_i = file_i.split('/')[-1].split('_')[1]
        dates_wrf.append(datetime.datetime.strptime(year_i+'_'+date_i,'%Y_%m-%d-%H'))
    
    dates_wrf = np.array(dates_wrf)
    
    file_wrf = file_list_wrf[np.where(np.abs(date_t-dates_wrf)==np.min(np.abs(date_t-dates_wrf)))[0]]
    
    ######### EDIT PARAMETERS ########
    
    #simu_suffix_sfc = '3doms_d03sfc_gdas'
    #simu_suffix_3dvars = '3doms_d02_PT_gdas'
    #simu_suffix_rain_ratios = '3doms_d02_rain_ratios_gdas'
    start_index_l = 20
    end_index_l = 162
    ixl = 1498
    jxl = 328

    ##################################

    " getting model data "

    date_query = date_t
#    path_model_outputs = '/export/home_leo/leo_data/these/models/outputs/'
    file_model_sfc = path_wrf + 'wrfout_ncrcat_3doms_d03_sfc_gdas.nc'
#    file_model_pt = path_model_outputs + 'wrfout_ncrcat_'+simu_suffix_3dvars+'.nc'
#    file_model_rain = path_model_outputs + 'wrfout_ncrcat_'+simu_suffix_rain_ratios+'.nc'
    variables_2D = ['Times','XLONG','XLAT','LANDMASK','PSFC','U10','V10']
    variables_3D = ['P','PB','T','PH','PHB','QRAIN']
    variables_3D_rain = ['QRAIN']
    [time_model,lon_model,lat_model,mask_model,psfc_model,u10_model,v10_model] = read_netcdf_wrf_2D(file_model_sfc,variables_2D)

    ind_query = np.where(np.abs(time_model-date_query) == np.min(np.abs(time_model-date_query)))[0]

    [P_model,PB_model,T_model,PH_model,PHB_model,Qrain_model] = read_netcdf_wrf_3D_inst(file_wrf,variables_3D,0)
    [PH_model,PHB_model] = regrid_3D_stagvars(['PH','PHB'],[PH_model,PHB_model],np.shape(P_model))

    P_model = P_model + PB_model
    Theta_model = T_model + 300
    T_model = Theta_model*(P_model/100000.)**(2./7.)


#    [Qrain_model] = read_netcdf_wrf_3D(file_wrf,variables_3D_rain,ind_query)

    U10_model = np.sqrt(u10_model**2+v10_model**2)
    dir10_model = np.arctan(v10_model/u10_model)

    g=9.81
    Z_model = (PH_model+PHB_model)/g

    mask_model = extend_mask(mask_model,psfc_model,5)

    [psfc_model,u10_model,v10_model,U10_model,dir10_model,P_model,T_model,Qrain_model,Z_model] = \
    mask_data_3D([psfc_model,u10_model,v10_model,U10_model,dir10_model,P_model,T_model,Qrain_model,Z_model],mask_model)

    precip_model = precip_WRF_3D(Z_model,P_model,T_model,Qrain_model)

    t_eye, lon_eye, lat_eye, Umax, pmin = track_eye(time_model,lon_model,lat_model,psfc_model,U10_model,start_index_l,end_index_l,ixl,jxl)
    
    theta_t = track_dir_s1(date_t,date_trck,lons_trck,lats_trck)
    
    " exctracting cross 45 degrees coordinates for each timestep "

    R_model,indi_rf,indj_rf,indi_lb,indj_lb,indi_lf,indj_lf,indi_rb,indj_rb = cross_45_GPM(lon_eye[ind_query-start_index_l],lat_eye[ind_query-start_index_l],theta_t,lon_model,lat_model,3)
    

    ########## EDIT PARAMETERS ###########

    variables_plot = [[precip_model, 'WRF precipitation (mm/hr)']]

    ######################################

    # -------------------------------------------------------------------------------- #
    # ------------------- Plot of all data - Cross-view comparison ------------------- #
    # -------------------------------------------------------------------------------- #


    i_nearest = ind_query[0]
    date_model = datetime.datetime.strftime(date_query,'%Y-%m-%d_%H:%M:%S')
    
    lon_rf = extract_cross_var(lon_model,indi_rf,indj_rf)
    
    lon_rf = lon_model[indi_rf,indj_rf]
    lat_rf = lat_model[indi_rf,indj_rf]
    lon_lb = lon_model[indi_lb,indj_lb]
    lat_lb = lat_model[indi_lb,indj_lb]
    lon_rb = lon_model[indi_rb,indj_rb]
    lat_rb = lat_model[indi_rb,indj_rb]
    lon_lf = lon_model[indi_lf,indj_lf]
    lat_lf = lat_model[indi_lf,indj_lf]
    Z_rf = np.squeeze(Z_model[:,indi_rf,indj_rf])
    Z_lb = np.squeeze(Z_model[:,indi_lb,indj_lb])
    Z_lf = np.squeeze(Z_model[:,indi_lf,indj_lf])
    Z_rb = np.squeeze(Z_model[:,indi_rb,indj_rb])
    Z_lb_rf = np.concatenate((Z_lb[:,::-1],Z_rf),axis=1)
    Z_rb_lf = np.concatenate((Z_rb[:,::-1],Z_lf),axis=1)
    U10_model_t = np.squeeze(U10_model[ind_query])
    u10_model_t = np.squeeze(u10_model[ind_query])
    v10_model_t = np.squeeze(v10_model[ind_query])
    precip_rf = np.squeeze(precip_model[:,indi_rf,indj_rf])
    precip_lb = np.squeeze(precip_model[:,indi_lb,indj_lb])
    precip_rb = np.squeeze(precip_model[:,indi_rb,indj_rb])
    precip_lf = np.squeeze(precip_model[:,indi_lf,indj_lf])

    # Single date - model only #

    fig = plt.figure(figsize = (10,10))
    map = def_map(lon_model,lat_model,0,0)
    def_map_objects(map,4,4)

    xx_trck,yy_trck = map(lons_trck,lats_trck)
    xx_rf,yy_rf = map(lon_rf,lat_rf)
    xx_lb,yy_lb = map(lon_lb,lat_lb)
    xx_lf,yy_lf = map(lon_lf,lat_lf)
    xx_rb,yy_rb = map(lon_rb,lat_rb)
    xx_eye,yy_eye = map(lon_eye,lat_eye)
    xx_model,yy_model = map(lon_model,lat_model)

    track = plot_track(xx_trck,yy_trck,np.array(spd),map)
    model = map.pcolormesh(xx_model,yy_model,U10_model_t,cmap = cwnd, vmin = 0, vmax = 60, zorder=0)
    map.quiver(xx_model[::30,::30], yy_model[::30,::30], u10_model_t[::30,::30]/np.sqrt(u10_model_t[::30,::30]**2+v10_model_t[::30,::30]**2), \
               v10_model_t[::30,::30]/np.sqrt(u10_model_t[::30,::30]**2+v10_model_t[::30,::30]**2), units = 'width', \
               scale_units = 'inches', color = 'grey', width=0.005, scale = 10, headwidth = 1, zorder = 1)  
    map.plot(xx_rf,yy_rf,'firebrick',label = 'Right Front')
    map.plot(xx_lb,yy_lb,'orange',label = 'Left Rear')
    map.plot(xx_lf,yy_lf,'g',label = 'Left Front')
    map.plot(xx_rb,yy_rb,'darkturquoise',label = 'Right Rear')
    map.plot(xx_eye,yy_eye,'y')
    plt.title('Location of cross-view profiles on SAR image')
    plt.legend()
    ax = plt.gca()
    cmap_trck(ax,track,model,[0,60,6],'WRF Wind Speed (m/s)')
    plt.savefig('/home3/homedir7/perso/lvinour/Documents/these/GPM_track_matching/'+'crossview_WRF_d03_'+date_model+'_profile_loc.png')
    plt.close(fig)

    for ix in range(0,len(variables_plot)):
        variable = variables_plot[ix][0]
        
        if not np.max(variable) is np.ma.masked:
        
            variable_name = variables_plot[ix][1]
            if np.shape(variable)[0]==len(time_model):
                variable_rf = np.squeeze(variable[:,indi_rf,indj_rf])
                variable_lb = np.squeeze(variable[:,indi_lb,indj_lb])
                variable_rb = np.squeeze(variable[:,indi_rb,indj_rb])
                variable_lf = np.squeeze(variable[:,indi_lf,indj_lf])
                fig = plt.figure(figsize = (10,10))
                ax = plt.subplot(211)
                plt.plot(-R_model,variable_lb,color='orange')
                plt.plot(R_model,variable_rf,color='firebrick')
                plt.ylabel(variable_name)
                plt.xticks([-2,-1,0,1,2],["-2","-1\nLeft Rear","0","1\nRight Front","2"])
                plt.subplot(212)
                plt.plot(-R_model,variable_rb,color='darkturquoise')
                plt.plot(R_model,variable_lf,color='g')
                plt.ylabel(variable_name)
                plt.xlabel('Radius from storm center (degrees)')
                plt.xticks([-2,-1,0,1,2],["-2","-1\nRight Rear","0","1\nLeft Front","2"])
                plt.savefig('/home3/homedir7/perso/lvinour/Documents/these/GPM_track_matching/'+'crossview_WRF_d03_'+date_model+'_'+variable_name.split(' ')[0]+'.png')
                plt.close(fig)
    
            else:
                variable_rf = np.squeeze(variable[:,indi_rf,indj_rf])
                variable_lb = np.squeeze(variable[:,indi_lb,indj_lb])
                variable_rb = np.squeeze(variable[:,indi_rb,indj_rb])
                variable_lf = np.squeeze(variable[:,indi_lf,indj_lf])
                variable_lb_rf = np.concatenate((variable_lb[:,::-1],variable_rf),axis=1)
                variable_rb_lf = np.concatenate((variable_rb[:,::-1],variable_lf),axis=1)
                Rc=np.zeros(np.shape(variable_lb_rf))
                for ir in range (0,np.shape(variable_rf)[0]):
                    Rc[ir,:]=np.concatenate((-R_model[::-1],R_model))
                fig = plt.figure(figsize = (10,10))
                ax = plt.subplot(211)
                plt.pcolormesh(Rc,Z_lb_rf,variable_lb_rf,cmap=cm.delta_r,norm=colors.LogNorm(vmin=np.min(precip_model)+0.1, vmax=np.max(precip_model)))
                plt.ylabel('Altitude (m)')
                cmap = plt.colorbar()
                cmap.ax.set_ylabel(variable_name)
                plt.xticks([-2,-1,0,1,2],["-2","-1\nLeft Rear","0","1\nRight Front","2"])
                ax  = plt.subplot(212)
                plt.pcolormesh(Rc,Z_rb_lf,variable_rb_lf,cmap=cm.delta_r,norm=colors.LogNorm(vmin=np.min(precip_model)+0.1, vmax=np.max(precip_model)))
                plt.ylabel('Altitude (m)')
                cmap = plt.colorbar()
                cmap.ax.set_ylabel(variable_name)
                plt.xticks([-2,-1,0,1,2],["-2","-1\nRight Rear","0","1\nLeft Front","2"])
                plt.savefig('/home3/homedir7/perso/lvinour/Documents/these/GPM_track_matching/'+'crossview_WRF_d03_'+date_model+'_'+variable_name.split(' ')[0]+'.png')
                plt.close(fig)

    