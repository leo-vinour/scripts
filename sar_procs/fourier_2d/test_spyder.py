#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Wed Jun 15 15:54:03 2022

@author: lvinour
"""

import os
import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/sar_procs/fcts/')
from fcts_sar_proc import get_lists_and_bt_infos

# list of SAR L2 files #
lst_SAR_acq = '/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/c39e79a/default/reports/shoc_dailyupdate_names/sarwingL2X/ConcatprocessOk.csv'
# path for storage of masked images #
path_storage = '/home/datawork-cersat-public/project/shoc/data/rainband_detection/rainband_masks/'

path_bt_atcf = '/home/datawork-cersat-public/archive/provider/noaa/mirrors/ftp.emc.ncep.noaa.gov/wd20vxt/hwrf-init/decks/'

update_ibtracs = False
if update_ibtracs:
    """ update IBTRACS file """
    os.system('rm /home/datawork-cersat-public/project/shoc/best_tracks/IBTrACS.ALL.v04r00.nc*')
    os.system('wget -q -P /home/datawork-cersat-public/project/shoc/best_tracks/ https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r00/access/netcdf/IBTrACS.ALL.v04r00.nc')

file_bt_ibtracs = '/home/datawork-cersat-public/project/shoc/best_tracks/IBTrACS.ALL.v04r00.nc'
fls_all_stored = '/home/datawork-cersat-public/cache/public/ftp/project/sarwing/processings/c39e79a/default/reports/shoc_dailyupdate_names/sarwingL2X/ConcatprocessOk.csv'
proc_name_all = 'proc_bessel_rbds'

[s1_list,rs2_list],[s1_l2m_list,rs2_l2m_list],[cycnames_s1,cycnames_rs2],[cycnames_long_s1,cycnames_long_rs2],\
[dates_s1,dates_rs2],[basins_s1,basins_rs2],[infos_bt_s1,infos_bt_rs2] = \
get_lists_and_bt_infos(fls_all_stored,file_bt_ibtracs,path_bt_atcf)
