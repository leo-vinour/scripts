#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Thu Feb  7 12:38:20 2019

@author: lvinour
"""

import datetime
import subprocess
import os

def query_GDAS(date_beg,date_end,dir_download):
    
    list_gdas_files = []
    date_beg_b = date_beg - datetime.timedelta(days=1)
    d = date_beg
    d_b = d - datetime.timedelta(days=1)
    i = (date_beg-datetime.datetime(date_beg.year,1,1)).days
    i_b = (date_beg_b-datetime.datetime(date_beg_b.year,1,1)).days
    while d <= date_end:
        print 'Downloading GDAS files, '+d.strftime('%Y/%m/%d')+'\n'
        day = '%03d' %((i+1)%365)
        day_b = '%03d' %((i_b+1)%365)
        if not os.path.isfile(dir_download+str(d.year)+'/gdas1.PGrbF00.'+d.strftime('%y%m%d')+'.00z'):
            print '00:00\n'
            subprocess.check_call('wget '+'https://ladsweb.modaps.eosdis.nasa.gov/archive/allData/6/GDAS_0ZF/'+str(d_b.year)+'/'+day_b+'/gdas1.PGrbF00.'+d.strftime('%y%m%d')+'.00z -P '+dir_download+str(d.year),shell=True)
        list_gdas_files.append(dir_download+str(d.year)+'/gdas1.PGrbF00.'+d.strftime('%y%m%d')+'.00z')
        if not os.path.isfile(dir_download+str(d.year)+'/gdas1.PGrbF00.'+d.strftime('%y%m%d')+'.06z'):
            print '06:00\n'
            subprocess.check_call('wget '+'https://ladsweb.modaps.eosdis.nasa.gov/archive/allData/6/GDAS_0ZF/'+str(d.year)+'/'+day+'/gdas1.PGrbF00.'+d.strftime('%y%m%d')+'.06z -P '+dir_download+str(d.year),shell=True)
        list_gdas_files.append(dir_download+str(d.year)+'/gdas1.PGrbF00.'+d.strftime('%y%m%d')+'.06z')
        if not os.path.isfile(dir_download+str(d.year)+'/gdas1.PGrbF00.'+d.strftime('%y%m%d')+'.12z'):
            print '12:00\n'
            subprocess.check_call('wget '+'https://ladsweb.modaps.eosdis.nasa.gov/archive/allData/6/GDAS_0ZF/'+str(d.year)+'/'+day+'/gdas1.PGrbF00.'+d.strftime('%y%m%d')+'.12z -P '+dir_download+str(d.year),shell=True)
        list_gdas_files.append(dir_download+str(d.year)+'/gdas1.PGrbF00.'+d.strftime('%y%m%d')+'.12z')
        if not os.path.isfile(dir_download+str(d.year)+'/gdas1.PGrbF00.'+d.strftime('%y%m%d')+'.18z'):
            print '18:00\n'
            subprocess.check_call('wget '+'https://ladsweb.modaps.eosdis.nasa.gov/archive/allData/6/GDAS_0ZF/'+str(d.year)+'/'+day+'/gdas1.PGrbF00.'+d.strftime('%y%m%d')+'.18z -P '+dir_download+str(d.year),shell=True)
        list_gdas_files.append(dir_download+str(d.year)+'/gdas1.PGrbF00.'+d.strftime('%y%m%d')+'.18z')
        d += datetime.timedelta(days=1)
        d_b += datetime.timedelta(days=1)
        i += 1
        i_b += 1
    return list_gdas_files
