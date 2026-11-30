#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Tue Jul  7 11:25:59 2020

@author: lvinour
"""
import os
import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
import numpy as np
import datetime
import copy
import subprocess
import netCDF4 as nc4
from fcts_sig_proc import haversine,smth_sig_expvar_pct
from fcts_file_proc import generate_output_file_netcdf

def extract_track(cycname,date=[],path_bt='/home/datawork-cersat-public/archive/provider/noaa/mirrors/ftp.emc.ncep.noaa.gov/wd20vxt/hwrf-init/decks/'):
    path = path_bt
    print(cycname+'; '+str(date)+'; '+path_bt)
    if cycname[0]=='b':
        track_file = path+cycname+'.dat'
    else:
        cmd = "bash -c 'comm -12 <(awk \"/"+cycname+ \
                "/{print FILENAME;nextfile}\" "+path+"*.dat"+" |sort)'"
        cmd1 = "awk '/"+cycname+"/{print FILENAME;nextfile}\'"+path+"*.dat"
        if date!=[]:
            cmd = cmd[0:-1]+"<(awk \"/"+ \
                str(date.year)+"%02d" %(date.month)+"%02d" %(date.day)+ \
                "/{print FILENAME;nextfile}\" "+path+"*.dat"+" |sort)'"
            cmd1 = "awk '/"+cycname+"/ && /"+str(date.year)+"%02d" %(date.month)+"%02d" %(date.day)+"/{print FILENAME;nextfile}\' "+path+"*.dat"
        print(cmd)
        try:
            track_file = subprocess.check_output(cmd,shell=True).decode().split('\n')[0]
        except:
            track_file = subprocess.check_output(cmd1,shell=True).decode().split('\n')[0]
            
        if track_file=='':
            cmd = "bash -c 'comm -12 <(awk \"/"+cycname+ \
                "/{print FILENAME;nextfile}\" "+path+"*.dat"+" |sort) <(awk \"/"+ \
                str(date.year)+ \
                "/{print FILENAME;nextfile}\" "+path+"*.dat"+" |sort)'"
            print(cmd)
            track_file = subprocess.check_output(cmd,shell=True).decode().split('\n')[0]
    
    if track_file!='':
        if_id = open(track_file,'r')
        records = if_id.readlines()
        if_id.close()
        records_u=[]
        for i in range(0,len(records)):
            if ((records[i].split(',')[11]=='  34')|(records[i].split(',')[11]=='   0')):
                records_u.append(records[i])
        records = records_u
        basin = ''
        time = []
        lat = []
        lon = []
        wind_spd = []
        pres = []
        RMW = []
        R34 = []
        R34_msk = []
        for rcd in records:
            strs = rcd.split(',')
            time_str = strs[2].strip(' ')
            lat_str = strs[6].strip()
            basin = strs[0].strip()
            q1 = strs[13].strip()
            q2 = strs[14].strip()
            q3 = strs[15].strip()
            q4 = strs[16].strip()
    
            r34 = [q1,q2,q3,q4]
            for ii in range(0,len(r34)):
                if r34[ii]!='':
                    r34[ii]=float(r34[ii])
            r34 = np.ma.array(r34)
            r34_msk = np.array([0,0,0,0])
            r34_msk[r34=='']=True
            if len(strs)>19:
                rmw = strs[19].strip()
            else:
                rmw = 0
            if lat_str[-1] == 'N':
                lat_t = float(lat_str[0:-1])*0.1
            else:
                lat_t = float(lat_str[0:-1])*-0.1
            lon_str = strs[7].strip()
            if lon_str[-1] == 'E':
                lon_t = float(lon_str[0:-1])*0.1
            else:
                lon_t = float(lon_str[0:-1])*-0.1
            ws_str = strs[8].strip()
            pmin = strs[9].strip()
            lat.append(copy.deepcopy(lat_t))
            lon.append(copy.deepcopy(lon_t))
            time.append(time_str)
            wind_spd.append(float(ws_str)/1.944)
            RMW.append(float(rmw)*1.852)
            pres.append(float(pmin))
            R34.append(r34)
            R34_msk.append(r34_msk)
        lon = np.array(lon)
        lon[lon>180]=lon[lon>180]-360
        lon = list(lon)
        track = [lon,lat]
        spd = np.ma.array(wind_spd,mask=np.zeros(len(wind_spd)))
        RMW = np.ma.array(RMW,mask=np.zeros(len(wind_spd)))
        pres = np.ma.array(pres,mask=np.zeros(len(wind_spd)))
        R34 = np.ma.asarray(R34)
        R34.mask = R34_msk
    else:
        print('no best track found')
        track = np.ma.array(np.zeros((2,10)),mask=np.zeros((2,10)))
        spd = np.ma.array(np.zeros(10),mask=np.zeros(10))
        pres = np.ma.array(np.zeros(10),mask=np.zeros(10))
        time = np.repeat('2000010100',10)
        basin = 'NONE'
        RMW = np.ma.array(np.zeros(10),mask=np.zeros(10))
        R34 = np.ma.array(np.zeros((10,4)),mask=np.zeros((10,4)))
        

    return np.array(track), spd, pres, time, basin, RMW, R34, track_file

def extract_track_ibtracs(cycname,date,file_bt_ibtracs,i_cyc,prefered_agency=None):

    nc = nc4.Dataset(file_bt_ibtracs,'r','NETCDF4')
    i_cyc=i_cyc[0]
    lon = nc.variables['lon'][i_cyc]
    i_data = np.where(lon.mask==False)
    lon = lon[i_data]
    lon[lon>180]=lon[lon>180]-360
    time_nc = nc.variables['iso_time'][i_cyc][i_data].astype('S20')
    time = np.array([''.join(''.join([ti.decode() for ti in tt])) for tt in time_nc])
    time_dt = np.array([datetime.datetime.strptime(tt,'%Y-%m-%d %H:%M:%S') for tt in time])
    lat = nc.variables['lat'][i_cyc][i_data]
    #    prop = nc.variables['usa_record'][i_cyc][i_data]
    prefs = np.array(['wmo','usa','tokyo','cma','hko','newdelhi','reunion','bom','nadi','wellington'])
    spds = np.ma.array([nc.variables[pref+'_wind'][i_cyc][i_data] for pref in prefs])
    lens = np.array([len(np.where(spd.mask==False)[0]) for spd in spds])
    mskd_t = np.array([spd.mask[np.abs(time_dt-date).argmin()] for spd in spds])
    if prefered_agency != None:
        pref=prefered_agency
    elif not mskd_t[prefs=='usa']:
        pref = 'usa'
    elif len(np.where(mskd_t==False)[0])==0:
        pref = prefs[lens.argmax()]
    else:
        pref = prefs[lens==np.max(lens[mskd_t==False])][0]
    print('extracting IBTrACs for '+pref+' center')
    spd = nc.variables[pref+'_wind'][i_cyc][i_data]/1.944
    pres = nc.variables[pref+'_pres'][i_cyc][i_data]
    basin = ''.join([bt.decode() for bt in nc.variables['basin'][i_cyc][i_data][0]])
    #    cat = nc.variables['usa_sshs'][i_cyc][i_data]
    R34 = nc.variables['usa_r34'][i_cyc][i_data]*1.852
    RMW = nc.variables['usa_rmw'][i_cyc][i_data]*1.852
    eye_diam = nc.variables['usa_eye'][i_cyc][i_data]*1.852
    trspd = nc.variables['storm_speed'][i_cyc][i_data]/1.944
    storm_dir = (90-nc.variables['storm_dir'][i_cyc][i_data]+360)*np.pi/180
    #basin = IDs[i_cyc][1:3].upper()
    track = [lon,lat]
    track_file = file_bt_ibtracs

    return track, spd, pres, time, basin, RMW, R34, eye_diam, trspd, storm_dir, track_file

def get_ibtracs_data(fl_ibtracs,var_names):
    nc = nc4.Dataset(fl_ibtracs,'r')
    variables = []
    for var_name in var_names:
        var = nc.variables[var_name][:]
        variables.append(var)
    return variables

def basin_code_name(code):
    if (code == 'AL') | (code == 'NA'):
        basin = 'Northern Atlantic'
    elif code == 'EP':
        basin = 'Eastern Pacific'
    elif code == 'CP':
        basin = 'Central Pacific'
    elif code == 'WP':
        basin = 'Western Pacific'
    elif code == 'SH':
        basin = 'Southern Hemisphere'
    elif code == 'SI':
        basin = 'Southern Indian'
    elif code == 'SP':
        basin = 'Southern Pacific'
    elif (code == 'IO') | (code == 'NI'):
        basin = 'Northern Indian'
    elif (code == 'LS') | (code == 'SA'):
        basin = 'Southern Atlantic'
    else:
        basin = 'Unknown'
    return basin

def basin_name_code(name):
    if name == 'Northern Atlantic':
        basin = 'NA'
    elif name == 'Eastern Pacific':
        basin = 'EP'
    elif name == 'Central Pacific':
        basin = 'CP'
    elif name == 'Western Pacific':
        basin = 'WP'
    elif name == 'Southern Hemisphere':
        basin = 'SH'
    elif name == 'Southern Indian':
        basin = 'SI'
    elif name == 'Southern Pacific':
        basin = 'SP'
    elif name == 'Northern Indian':
        basin = 'IO'
    elif name == 'Southern Atlantic':
        basin = 'SA'
    else:
        basin = 'Unknown'
    return basin

def cat_saff_simp(spd):
    spd_knt = spd*1.944
    if spd_knt < 34:
        cat='TD'
    elif ((spd_knt >=34) & (spd_knt < 65)):
        cat='TS'
    elif ((spd_knt >=65) & (spd_knt < 83)):
        cat=str(1)
    elif ((spd_knt >=83) & (spd_knt < 96)):
        cat=str(2)
    elif ((spd_knt >=96) & (spd_knt < 113)):
        cat=str(3)
    elif ((spd_knt >=113) & (spd_knt < 137)):
        cat=str(4)
    elif (spd_knt >=137):
        cat=str(5)
    return cat

def comp_dir_storm(slice_time,time_trck,lon_trck,lat_trck):
    """ This function computes TC track direction at a given time given eye positions and dates. Direction is returned in radians north from east (trigo circle convention)"""
    if slice_time==time_trck[0]:
        dates_be = np.array([0])
        dates_af = np.arange(1,len(time_trck))
    elif slice_time==time_trck[-1]:
        dates_be = np.arange(0,len(time_trck)-1)
        dates_af = np.array([len(time_trck)-1])
    else:
        dates_be = np.where(slice_time-np.asarray(time_trck)>datetime.timedelta(0,0,0))[0]
        dates_af = np.where(slice_time-np.asarray(time_trck)<=datetime.timedelta(0,0,0))[0]
    if time_trck[0]-slice_time > datetime.timedelta(0):
        trck_be = np.array([0])
        trck_af = np.array([1])
    elif slice_time-time_trck[-1] > datetime.timedelta(0):
        trck_be = np.array([len(time_trck)-2])
        trck_af = np.array([len(time_trck)-1])
    else:
        trck_be = dates_be[np.where(slice_time-np.asarray(time_trck[dates_be])==np.min(slice_time-np.asarray(time_trck[dates_be])))[0][0]]
        trck_af = dates_af[np.where(np.asarray(time_trck[dates_af]-slice_time)==np.min(np.asarray(time_trck[dates_af])-slice_time))[0][0]]
    if lon_trck[trck_af]==lon_trck[trck_be]:
        theta = np.sign(lat_trck[trck_af]-lat_trck[trck_be])*np.pi/2
    else:
        theta = np.arctan((lat_trck[trck_af]-lat_trck[trck_be])/(lon_trck[trck_af]-lon_trck[trck_be]))+(np.sign(lon_trck[trck_af]-lon_trck[trck_be])-1)*np.pi/2
    return theta


def extract_infos_bt(cycname,date,file_bt_ibtracs,i_cyc,path_atcf,type_bt='atcf',ibt_agency=None):

    if type_bt=='atcf':
        track, spd, pres, time, basin, RMW, R34, bt_file = extract_track(cycname,date,path_atcf)
        time_obj = np.array([datetime.datetime.strptime(i,'%Y%m%d%H') for i in time])
        storm_dir = np.array([comp_dir_storm(date_ii,time_obj,np.array(track[0]),np.array(track[1])) for date_ii in time_obj])
        eye_diam = np.ma.copy(RMW)
        eye_diam.mask = eye_diam*0+1
        trspd = haversine(track[0][0:-2],track[1][0:-2],track[0][2::],track[1][2::])/2*1000
        trspd = np.hstack((haversine(track[0][0],track[1][0],track[0][1],track[1][1]),trspd,haversine(track[0][-2], \
                           track[1][-2],track[0][-1],track[1][-1])))
        trspd = ((trspd/np.gradient([i.total_seconds() for i in (time_obj-time_obj[0])]))).tolist()
        time = np.array([datetime.datetime.strftime(i,'%Y-%m-%d %H:%M:%S') for i in time_obj])

    elif type_bt == 'ibtracs':
        track, spd, pres, time, basin, RMW, R34, eye_diam, trspd, storm_dir,bt_file = extract_track_ibtracs(cycname,date, \
                                                                                file_bt_ibtracs,i_cyc,prefered_agency=ibt_agency)

    " change data format when necessary and compute rates of desired variables "
    time = np.array([datetime.datetime.strptime(i,'%Y-%m-%d %H:%M:%S') for i in time])
    if (len(spd) > 6)&(len(np.where(spd>0)[0])>0):
        order=min(1,len(spd)/3-1)
        spd_smth = smth_sig_expvar_pct(spd,expvar_frac=0.8,order=order,per_bool=False)
    else:
        spd_smth=spd

    "Interpolate variables at acquisition time"
    vect_time_secs = np.array([(tt-time[0]).total_seconds() for tt in time])
    x_eye_t = np.interp((date-time[0]).total_seconds(), vect_time_secs, track[0])
    y_eye_t = np.interp((date-time[0]).total_seconds(), vect_time_secs, track[1])
    spd_t = np.interp((date-time[0]).total_seconds(), vect_time_secs[~spd.mask], spd[~spd.mask].data)
    spd_smth_t = np.interp((date-time[0]).total_seconds(), vect_time_secs, spd_smth)
    pres_t = np.interp((date-time[0]).total_seconds(), vect_time_secs[~pres.mask], pres[~pres.mask].data)
    RMW_t = np.interp((date-time[0]).total_seconds(), vect_time_secs[~RMW.mask], RMW[~RMW.mask].data)
    R34_t = np.zeros(len(R34[0]))
    for ii in range(0,len(R34[0])):
        #print 'interp. R34'+str(ii)
        R34_ii = R34[:,ii]
        try:
            R34_t[ii] = np.interp((date-time[0]).total_seconds(), vect_time_secs[~R34_ii.mask], R34_ii[~R34_ii.mask].data)
        except:
            print(R34_ii)
            R34_ii = np.ma.array(np.zeros(len(R34)),mask = np.zeros(len(R34)))
            R34_t[ii] = np.interp((date-time[0]).total_seconds(), vect_time_secs[~R34_ii.mask], R34_ii[~R34_ii.mask].data)
    #R34_t = [np.interp((date-time[0]).total_seconds(), vect_time_secs[~R34.mask[:,ii]], R34[:,ii][~R34.mask[:,ii]].data) for ii in range(0,np.shape(R34)[1])]
    storm_dir_t = np.interp((date-time[0]).total_seconds(), vect_time_secs, storm_dir)    
    trspd_t = np.interp((date-time[0]).total_seconds(), vect_time_secs, trspd)
    category = cat_saff_simp(spd_t)
    
    dict_out = {'X_EYE':x_eye_t,'Y_EYE':y_eye_t,'SPD':spd_t,'SPD_SMTH':spd_smth_t,'CAT':category,'PRES':pres_t,'RMW':RMW_t,'R34':R34_t,
                'TRSPD':trspd_t,'STORM_DIR':storm_dir_t,'BT_SCFILE':bt_file,'TIME_VECT':time,'XEYE_VECT':track[0],
                'YEYE_VECT':track[1],'INTENS_VECT':spd,'RMW_VECT':RMW,'TRSPD_VECT':trspd}
    
    return basin,dict_out

def match_sar_bt(list_sar,fl_ibt,path_atcf,cycnames,IDs,names,years,type_bt,path_bt_sar_match):

    dates = []
    cycnames_long = []
    basins = []
    infos_bt_all = []
    
    for i in range(0,len(list_sar)):
        fl_nc = list_sar[i]
        cycname = cycnames[i]
        date = datetime.datetime.strptime(fl_nc.split('/')[-2].split('_')[4],'%Y%m%dT%H%M%S')
        file_name,short_name = fl_nc.split('/')[-2],'bt_match'
        if not os.path.isfile(path_bt_sar_match+file_name+'/'+short_name+'_'+file_name+'.nc'):
            if cycname[0]=='b':
                i_cyc = np.where(cycname==IDs)[0]
            else:
                i_cyc = np.where((cycname==names) & (date.year==years))[0]
            if ((len(i_cyc)>0)&(type_bt=='ibtracs')):
                if (cycname != 'no'):
                    print(str(i)+' : ibtracs')
                    basincd,infos_bt = extract_infos_bt(cycname,date,fl_ibt,i_cyc,path_atcf,type_bt='ibtracs')
                    basin = basin_code_name(basincd)
                else:
                    basin = 'Unknown'
                    infos_bt = ['Unknown']
            else:
                if cycname != 'no':
                    basincd,infos_bt = extract_infos_bt(cycname,date,fl_ibt,i_cyc,path_atcf,type_bt='atcf')
                    print(str(i)+' : atcf')
                    basin = basin_code_name(basincd)
                else:
                    basin = 'Unknown'
                    infos_bt = ['Unknown']
            if infos_bt['PRES']<0 :
                if cycname != 'no':
                    basincd,infos_bt = extract_infos_bt(cycname,date,fl_ibt,i_cyc,path_atcf,type_bt='atcf')
                    print(str(i)+' : atcf')
                    basin = basin_code_name(basincd)
                else:
                    basin = 'Unknown'
                    infos_bt = ['Unknown']
            infos_bt_add = infos_bt
            infos_bt_add['BASIN']=basin
            infos_bt_add['BASINCD']=basincd
            infos_bt_add['DATE']=date
            infos_bt_add['CYCNAME']=cycname
            generate_output_file_netcdf(infos_bt_add,path_bt_sar_match,file_name,short_name)
        else:
            nc = nc4.Dataset(path_bt_sar_match+file_name+'/'+short_name+'_'+file_name+'.nc','r')
            infos_bt_add = dict([(list(nc.variables.keys())[k],nc.variables[list(nc.variables.keys())[k]][:][0]) for k in range(0,len(list(nc.variables.keys())))])
            for vname in infos_bt_add.keys():
                if (np.shape(infos_bt_add[vname])==1)|(np.shape(infos_bt_add[vname])==(1,)):
                    infos_bt_add[vname] = infos_bt_add[vname][0]  
            infos_bt_add['TIME_VECT'] = np.array([datetime.datetime.strptime(tt,'%Y-%m-%d %H:%M:%S') for tt in infos_bt_add['TIME_VECT']])
            infos_bt_add['DATE'] = datetime.datetime.strptime(infos_bt_add['DATE'],'%Y/%m/%d-%H:%M:%S')


        cycnames_long.append(infos_bt_add['CYCNAME']+'_'+infos_bt_add['BASINCD']+'_'+infos_bt_add['DATE'].strftime('%Y'))
        dates.append(infos_bt_add['DATE'])
        basins.append(infos_bt_add['BASIN'])
        infos_bt_all.append(infos_bt_add)
        
    return dates,cycnames,basins,infos_bt_all

def clear_inds_nobt(basins,lists):
    lists_out = []
    indexes_nobt = np.where(np.array(basins)=='Unknown')[0]
    for lst in lists:
        if len(indexes_nobt)>0:
            for ind in sorted(indexes_nobt, reverse=True):
                del lst[ind]
        lists_out.append(lst)
    return lists_out

