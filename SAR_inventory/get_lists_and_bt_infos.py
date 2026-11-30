#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Tue Jul  7 11:25:59 2020

@author: lvinour
"""
import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
import numpy as np
import subprocess
import netCDF4 as nc4
import datetime
import csv
from bt_lib import extract_infos_bt,basin_code_name

def get_lists_and_bt_infos(files_nc,file_bt_ibtracs,path_bt_atcf,type_bt='ibtracs'):
    s1_list = []
    cycnames_s1 = []
    years_s1 = []
    rs2_list = []
    cycnames_rs2 = []
    years_rs2 = []
    
    with open(files_nc[0]) as csvfile:
        spamreader = csv.reader(csvfile)
        line_count = 0
        for row in spamreader:
            if line_count==0:
                line_count = line_count+1
            else:
                line_count = line_count+1
                file_nc = row[0]
                year = int(file_nc.split('/')[-2].split('_')[4][0:4])
                cycname = row[1].split(' ')[0]
                if cycname[2] in np.array(['0','1','2','3','4','5','6','7','8','9']):
                    if len(cycname) < 8:
                        cycname = 'b'+cycname[0:2]+'0'+cycname[2::]
                    else :
                        cycname = 'b'+cycname
                if file_nc.split('/')[14][0:2]=='S1':
                    s1_list.append(file_nc)
                    cycnames_s1.append(cycname)
                    years_s1.append(year)
                elif file_nc.split('/')[11]=='RS2':
                    rs2_list.append(file_nc)
                    cycnames_rs2.append(cycname)
                    years_rs2.append(year)
             
    
    s1_l2m_list = []
    
    for fi in s1_list:
        try:
            cmd = """echo """ + fi + """ | sed 's/L2C/L2M/' | sed 's/CC/CM/' | xargs dirname | xargs -IPATH bash -c 'ls PATH/*-000003-*.nc'"""
            cmd = "ls "+'/'.join(fi.split('/')[0:-1])+'/post_processing/nclight_L2M/*000003*ll_gd.nc'
            fl = subprocess.check_output(cmd,shell=True).split('\n')[0]
            s1_l2m_list.append(fl)
        except :
            s1_l2m_list.append(fi)
        
    rs2_l2m_list = []
    
    for fi in rs2_list:
        try:
            cmd="""echo """ + fi + """ | sed 's/L2C/L2M/' | sed 's/CC/CM/' | xargs dirname | xargs -IPATH bash -c 'ls PATH/*-00003-*.nc'"""
            cmd = "ls "+'/'.join(fi.split('/')[0:-1])+'/post_processing/nclight_L2M/*00003*ll_gd.nc'
            fl = subprocess.check_output(cmd,shell=True).split('\n')[0]
            rs2_l2m_list.append(fl)
        except :
            rs2_l2m_list.append(fi)
    
    
    #%% --------------------------------------------------------------------------------------------- %%#
    ##  -----------------------  Best-track, SST and shear information ------------------------------  ##
    ##  ---------------------------------------------------------------------------------------------  ##
    
    
    nc = nc4.Dataset(file_bt_ibtracs,'r','NETCDF4')
    names = np.array([''.join(line[line.mask==False].data.astype('U16')) for line in nc.variables['name'][:]])
    iso_time = nc.variables['iso_time'][:].data
    years = np.array([int(np.array([''.join(iso_time[iii][0].astype('U16'))])[0][0:4]) for iii in range(0,len(iso_time))])
    #years = nc.variables['season'][:].data
    IDs = np.array([''.join(line[0][line[0].mask==False].data.astype('U16')) for line in nc.variables['usa_atcf_id'][:]])
    IDs = np.array(['b'+ID.lower() for ID in IDs])
    
    dates_s1 = []
    cycnames_long_s1 = []
    basins_s1 = []
    infos_bt_s1 = []
    
    for i in range(0,len(s1_list)):
        fl_nc = s1_list[i]
        cycname = cycnames_s1[i]
        date = datetime.datetime.strptime(fl_nc.split('/')[-2].split('_')[4],'%Y%m%dT%H%M%S')
        if cycname[0]=='b':
            i_cyc = np.where(cycname==IDs)[0]
        else:
            i_cyc = np.where((cycname==names) & (date.year==years))[0]
        if (len(i_cyc)==0) & (date.month==12):
            i_cyc = np.where((cycname==names) & (date.year+1==years))[0]
        if len(i_cyc)==0:
            i_cyc = np.where([cycname in ii for ii in names] & (date.year==years))[0]
        if ((len(i_cyc)>0)&(type_bt=='ibtracs')):
            if cycname != 'no':
                print(str(i)+' : ibtracs')
                basincd,infos_bt = extract_infos_bt(cycname,date,file_bt_ibtracs,nc,i_cyc,path_bt_atcf,type_bt='ibtracs')
                basin = basin_code_name(basincd)
            else:
                basin = 'Unknown'
                infos_bt = ['Unknown']
        else:
            if (cycname != 'no') & (not 'io' in cycname):
                basincd,infos_bt = extract_infos_bt(cycname,date,file_bt_ibtracs,nc,i_cyc,path_bt_atcf,type_bt='atcf')
                print(str(i)+' : atcf')
                basin = basin_code_name(basincd)
            else:
                basin = 'Unknown'
                infos_bt = ['Unknown']
        if infos_bt != ['Unknown']:
            if infos_bt['PRES']<0 :
                if cycname != 'no':
                    basincd,infos_bt = extract_infos_bt(cycname,date,file_bt_ibtracs,nc,i_cyc,path_bt_atcf,type_bt='atcf')
                    print(str(i)+' : atcf')
                    basin = basin_code_name(basincd)
                else:
                    basin = 'Unknown'
                    infos_bt = ['Unknown']
        cycnames_long_s1.append(cycname+'_'+basincd+'_'+str(date.year))
        dates_s1.append(datetime.datetime.strftime(date,'%Y/%m/%d, %H:%M:%S'))
        basins_s1.append(basin)
        infos_bt_s1.append(infos_bt)
    
    indexes_nobt = np.where(np.array(basins_s1)=='Unknown')[0]
    if len(indexes_nobt)>0:
        for ind in sorted(indexes_nobt, reverse=True):
            del s1_l2m_list[ind]
            del s1_list[ind]
            del cycnames_s1[ind]
            del cycnames_long_s1[ind]
            del dates_s1[ind]
            del basins_s1[ind]
            del infos_bt_s1[ind]
    
    
    dates_rs2 = []
    cycnames_long_rs2 = []
    basins_rs2 = []
    infos_bt_rs2 = []
    
    for i in range(0,len(rs2_list)):
        fl_nc = rs2_list[i]
        cycname = cycnames_rs2[i]
        date = datetime.datetime.strptime(fl_nc.split('/')[-2].split('_')[4],'%Y%m%dT%H%M%S')
        if cycname[0]=='b':
            i_cyc = np.where(cycname==IDs)[0]
        else:
            i_cyc = np.where((cycname==names) & (date.year==years))[0]
        if ((len(i_cyc)>0)&(type_bt=='ibtracs')):
            if (cycname != 'no'):
                print(str(i)+' : ibtracs')
                basincd,infos_bt = extract_infos_bt(cycname,date,file_bt_ibtracs,nc,i_cyc,path_bt_atcf,type_bt='ibtracs')
                basin = basin_code_name(basincd)
            else:
                basin = 'Unknown'
                infos_bt = ['Unknown']
        else:
            if cycname != 'no':
                basincd,infos_bt = extract_infos_bt(cycname,date,file_bt_ibtracs,nc,i_cyc,path_bt_atcf,type_bt='atcf')
                print(str(i)+' : atcf')
                basin = basin_code_name(basincd)
            else:
                basin = 'Unknown'
                infos_bt = ['Unknown']
        if infos_bt['PRES']<0 :
            if cycname != 'no':
                basincd,infos_bt = extract_infos_bt(cycname,date,file_bt_ibtracs,nc,i_cyc,path_bt_atcf,type_bt='atcf')
                print(str(i)+' : atcf')
                basin = basin_code_name(basincd)
            else:
                basin = 'Unknown'
                infos_bt = ['Unknown']   
        cycnames_long_rs2.append(cycname+'_'+basincd+'_'+str(date.year))
        dates_rs2.append(datetime.datetime.strftime(date,'%Y/%m/%d, %H:%M:%S'))
        basins_rs2.append(basin)
        infos_bt_rs2.append(infos_bt)
    
    indexes_nobt = np.where(np.array(basins_rs2)=='Unknown')[0]
    if len(indexes_nobt)>0:
        for ind in sorted(indexes_nobt, reverse=True):
            del rs2_l2m_list[ind]
            del rs2_list[ind]
            del cycnames_rs2[ind]
            del cycnames_long_rs2[ind]
            del dates_rs2[ind]
            del basins_rs2[ind]
            del infos_bt_rs2[ind]
    
    nc.close() 
    return [s1_list,rs2_list],[s1_l2m_list,rs2_l2m_list],[cycnames_s1,cycnames_rs2],[cycnames_long_s1,cycnames_long_rs2],\
            [dates_s1,dates_rs2],[basins_s1,basins_rs2],[infos_bt_s1,infos_bt_rs2]