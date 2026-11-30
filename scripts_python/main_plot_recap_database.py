#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Tue Jul  7 11:38:55 2020

@author: lvinour
"""
import os
import numpy as np
from fonctions_plot_database import get_lists,plot_recap_sar_database


path_bt_atcf = '/home/datawork-cersat-public/archive/provider/noaa/mirrors/ftp.emc.ncep.noaa.gov/wd20vxt/hwrf-init/decks/'

update_ibtracs = False
if update_ibtracs:
    """ update IBTRACS file """
    os.system('rm /home/datawork-cersat-public/project/shoc/best_tracks/IBTrACS.ALL.v04r00.nc*')
    os.system('wget -q -P /home/datawork-cersat-public/project/shoc/best_tracks/ https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r00/access/netcdf/IBTrACS.ALL.v04r00.nc')

file_bt_ibtracs = '/home/datawork-cersat-public/project/shoc/best_tracks/IBTrACS.ALL.v04r00.nc'
fls_all_stored = ['/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/6bc9df9/default/reports/shoc_dailyupdate_names/sarwingL2X/ConcatprocessOk_cases.csv']


[s1_list,rs2_list],[s1_l2m_list,rs2_l2m_list] = get_lists(fls_all_stored,file_bt_ibtracs,path_bt_atcf)



make_plot_recap_database = True

if make_plot_recap_database == True:

    image_list = np.concatenate((s1_l2m_list,rs2_l2m_list))
    plot_recap_sar_database(image_list,file_bt_ibtracs,'/home/datawork-cersat-public/project/shoc/plots/')
