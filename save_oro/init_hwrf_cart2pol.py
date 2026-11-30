import os
import glob
import numpy as np

path_gen = '/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/HWRF/'
path_cart = os.path.join(path_gen,"SURFACE_CARTESIAN_REF")

fls_ref = np.array(glob.glob(os.path.join(path_cart,'*.nc')))

list_groups = open('/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/HWRF/listings/list_cartesian_files.txt','w')
list_groups.writelines([fl+'\n' for fl in fls_ref])
list_groups.close()
