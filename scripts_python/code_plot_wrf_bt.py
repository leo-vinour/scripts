#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Tue Apr 26 19:17:47 2022

@author: lvinour
"""
import numpy as np
import datetime
import netCDF4 as nc4
import matplotlib.pyplot as plt
import matplotlib as mpl

def cmp_WRF_evolution(ncfile,date=[]):
    nc = nc4.Dataset(ncfile,'r')
    t_vect = np.array([datetime.datetime.strptime(''.join(ii),'%Y-%m-%d_%H:%M:%S') for ii in nc.variables['Times'][:]])
    if len(date)==1:
        i_dates = np.where(np.abs(t_vect-date)<datetime.timedelta(hours=12))[0]
    elif len(date)==2:
        i_dates = np.where((t_vect>=date[0])&(t_vect<date[1]))[0]
    else:
        i_dates = np.arange(0,len(t_vect))
    [times,lons_p,lats_p,lons_v,lats_v,spds,psfcs] = [[],[],[],[],[],[],[]]
    for i_date in i_dates:
        lon = nc.variables['XLONG'][i_date].squeeze()
        lat = nc.variables['XLAT'][i_date].squeeze()
        U10 = nc.variables['U10'][i_date].squeeze()
        V10 = nc.variables['V10'][i_date].squeeze()
        psfc = nc.variables['PSFC'][i_date].squeeze()
        mask = nc.variables['LANDMASK'][i_date].squeeze()
        psfc.mask = mask
        U10.mask = mask
        V10.mask = mask
        U = np.sqrt(U10**2+V10**2)
        U_dir = np.arctan(V10/U10)
        vort,div = vort_div_wrf(lon,lat,U10,V10)
        times.append(t_vect[i_date])
        lons_p.append(lon[np.ma.where(psfc==np.ma.min(psfc))[0][0],np.where(psfc==np.ma.min(psfc))[1][0]])
        lats_p.append(lat[np.ma.where(psfc==np.ma.min(psfc))[0][0],np.where(psfc==np.ma.min(psfc))[1][0]])
        lons_v.append(lon[np.ma.where(vort==np.ma.max(vort))[0][0],np.where(vort==np.ma.max(vort))[1][0]])
        lats_v.append(lat[np.ma.where(vort==np.ma.max(vort))[0][0],np.where(vort==np.ma.max(vort))[1][0]])
        spds.append(np.ma.max(U))
        psfcs.append(np.ma.min(psfc))    
        
    return np.array(times),np.array(lons_p),np.array(lats_p),np.array(lons_v),np.array(lats_v),np.array(spds),np.array(psfcs)
    
def comp_wrf_to_bt(file_wrf,file_bt_ibtracs,path_bt_atcf,time_limits,path_save_fig,plot=True):
    
    cycname = file_wrf.split('/')[-3]
    if plot:
        t_vect,lon_vect_p,lat_vect_p,lon_vect_v,lat_vect_v,spd_vect,psfc_vect = cmp_WRF_evolution(file_wrf,time_limits)
    else:
        nc = nc4.Dataset(file_wrf,'r','NETCDF4')
        time = nc.variables['Times'][:]
        nc.close()
        t_vect,lon_vect_p,lat_vect_p,lon_vect_v,lat_vect_v,spd_vect,psfc_vect = cmp_WRF_evolution(file_wrf,[datetime.datetime.strptime(''.join(time[0]),'%Y-%m-%d_%H:%M:%S')])
    
    nc = nc4.Dataset(file_bt_ibtracs,'r','NETCDF4')
    names = np.array([''.join(line[line.mask==False].data) for line in nc.variables['name'][:]])
    iso_time = nc.variables['iso_time'][:].data
    years = np.array([int(np.array([''.join(iso_time[iii][0])])[0][0:4]) for iii in range(0,len(iso_time))])
    #years = nc.variables['season'][:].data
    IDs = np.array([''.join(line[0][line[0].mask==False].data) for line in nc.variables['usa_atcf_id'][:]])
    IDs = np.array(['b'+ID.lower() for ID in IDs])
    
    if cycname[0]=='b':
        i_cyc = np.where(cycname==IDs)[0]
    else:
        i_cyc = np.where((cycname==names) & (t_vect[0].year==years))[0]
    if (len(i_cyc)==0) & (t_vect[0].month==12):
        i_cyc = np.where((cycname==names) & (t_vect[0].year+1==years))[0]
    if len(i_cyc)==0:
        i_cyc = np.where([cycname in ii for ii in names] & (t_vect[0].year==years))[0]
    
    basin,bt_infos = extract_infos_bt(cycname,t_vect[0],file_bt_ibtracs,nc,i_cyc,path_bt_atcf,type_bt='ibtracs')
    
    t_bt = bt_infos['TIME_VECT']
    spd_vect = np.interp([(ii-t_bt[0]).total_seconds() for ii in t_bt],[(ii-t_bt[0]).total_seconds() for ii in t_vect],spd_vect)
    lon_vect = np.interp([(ii-t_bt[0]).total_seconds() for ii in t_bt],[(ii-t_bt[0]).total_seconds() for ii in t_vect],lon_vect_p)
    lat_vect = np.interp([(ii-t_bt[0]).total_seconds() for ii in t_bt],[(ii-t_bt[0]).total_seconds() for ii in t_vect],lat_vect_p)
    t_vect_interp = np.array([t_vect[np.abs(t_vect-ii).argmin()] for ii in t_bt])
    
    cat = cat_saff_simp(np.max(bt_infos['INTENS_VECT']))

    if plot:
        fig,ax = plt.subplots(figsize=(12,4))
        plt.axis('off')
        gs = mpl.gridspec.GridSpec(nrows=2, ncols=6)
        ax1 = fig.add_subplot(gs[0:2,0:4])
        map = def_map(lon_vect,lat_vect,2,2)
        def_map_objects(map,5,5)
        xx_wrf,yy_wrf = map(lon_vect,lat_vect)
        xx_bt,yy_bt = map(bt_infos['XEYE_VECT'],bt_infos['YEYE_VECT'])
        track = plot_track(xx_wrf,yy_wrf,spd_vect,map,kwargs_for_plot={'label':'WRF','color':'red'})
        plot_track(xx_bt,yy_bt,bt_infos['INTENS_VECT'],map,kwargs_for_plot={'label':'best-track','color':'green'})
        for i in range(0,len(spd_vect)):
            map.plot([xx_wrf[i],xx_bt[i]],[yy_wrf[i],yy_bt[i]],'-',c='gray',lw=1)
        cmap_trck(ax1,track[0])
        ax1.legend()
        ax2 = fig.add_subplot(gs[0:1,4:6])
        ax2.plot(t_vect_interp,spd_vect,'-o',color='red',ms=2,label='WRF')
        ax2.plot(t_bt,bt_infos['INTENS_VECT'],'-o',color='green',ms=2,label='Best-track')
        ax2.set_ylabel('$V_{MAX} (m.s^{-1})$')
        plt.setp(ax2.get_xticklabels(), rotation=30, ha="right",
                 rotation_mode="anchor")
        ax2.legend()
        ax3 = fig.add_subplot(gs[1:2,4:6])
        ax3.plot(t_vect_interp,cmp_trspd(lon_vect,lat_vect,t_vect_interp),'-o',color='red',label='WRF',ms=2)
        ax3.plot(t_bt,cmp_trspd(bt_infos['XEYE_VECT'],bt_infos['YEYE_VECT'],\
                 t_bt),'-o',color='green',label='Best-track',ms=2)
        ax3.set_ylabel('$V_{T} (m.s^{-1})$')
        plt.setp(ax3.get_xticklabels(), rotation=30, ha="right",
                 rotation_mode="anchor")
        ax3.legend()
        plt.suptitle(cycname+' ('+basin+') , '+t_vect[0].strftime('%d/%m/%y'),fontsize=20)
        plt.tight_layout()
        plt.savefig(path_save_fig+cycname+'_comp_best_track.png',dpi=200)
        plt.close(fig)

    return basin,cat