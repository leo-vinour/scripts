import xarray as xr
import os
import glob
import numpy as np
#import netCDF4 as nc4
import datetime
import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/OROWSHI/')
import fcts_hwrf_proc as phwrf

path_gen = '/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/HWRF/'
#path_gen= "C:\\Users\\leo.vinour\\OneDrive - FRANCE ENERGIES MARINES\\Documents\\Work\\DATA\\HWRF\\"
list_metafiles = np.array(glob.glob(os.path.join(path_gen,'PARAM_PROFILES','*','*','*','*.nc')))

# donwload if necessary by setting update_ibtracs=True #    

update_ibtracs = True
if update_ibtracs:
    """ update IBTRACS file """
    os.system('rm /home/datawork-cersat-public/project/shoc/best_tracks/IBTrACS.ALL.v04r00.nc*')
    os.system('wget -q -P /home/datawork-cersat-public/project/shoc/best_tracks/ https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r00/access/netcdf/IBTrACS.ALL.v04r00.nc')

# Generate  grouped files list #

set_events = np.sort(np.array(list(set([fl.split(os.path.sep)[-1].split('_')[2] for fl in list_metafiles]))))
events = np.array([fl.split(os.path.sep)[-1].split('_')[2] for fl in list_metafiles])
fls_ev = []

for kev in range(0,len(set_events)):
    fls_ev.append(np.array(list_metafiles)[events==set_events[kev]].astype('U'))
list_groups = open(os.path.join(path_gen,'listings','list_groups.txt'),'w')
list_groups.writelines([','.join(fls)+'\n' for fls in fls_ev])
list_groups.close()
