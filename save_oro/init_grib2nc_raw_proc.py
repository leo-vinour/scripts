import os
import glob
import numpy as np

path_ref_files = '/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/HWRF/GRIB_METADATA/'
fls_ref = np.array(glob.glob(os.path.join(path_ref_files,'*.nc')))

list_groups = open('/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/HWRF/listings/list_ref_files_raw.txt','w')
list_groups.writelines([fl+'\n' for fl in fls_ref])
list_groups.close()
