import glob 
import numpy as np
import os
path_data = '/home/datawork-cersat-public/provider/noaa/model/hwrf/from_noaa_hwrf/'
#(à updater)
path_save = '/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/HWRF/listings/'
#(à updater)

files_grb_core_000 = np.array(glob.glob(os.path.join(path_data,'*','*','*hwrfprs.core.*.f000.grb2')))
files_grb_core_003 = np.array(glob.glob(os.path.join(path_data,'*','*','*hwrfprs.core.*.f003.grb2')))
files_grb_core_006 = np.array(glob.glob(os.path.join(path_data,'*','*','*hwrfprs.core.*.f006.grb2')))
files_grb_storm_000 = np.array(glob.glob(os.path.join(path_data,'*','*','*hwrfprs.storm.*.f000.grb2')))
files_grb_storm_003 = np.array(glob.glob(os.path.join(path_data,'*','*','*hwrfprs.storm.*.f003.grb2')))
files_grb_storm_006 = np.array(glob.glob(os.path.join(path_data,'*','*','*hwrfprs.storm.*.f006.grb2')))

files_grb_core = np.concatenate((files_grb_core_000,files_grb_core_003,files_grb_core_006))
files_grb_storm = np.concatenate((files_grb_storm_000,files_grb_storm_003,files_grb_storm_006))

files_proc = np.copy(files_grb_core)

ids_core = np.array(['_'.join(flev.split('/')[-1].split('.')[0:2]) for flev in files_grb_core])
ids_storm = np.array(['_'.join(flev.split('/')[-1].split('.')[0:2]) for flev in files_grb_storm])
for id_st in ids_storm:
    files_proc[ids_core==id_st] = files_grb_storm[ids_storm==id_st]

fl = open(path_save+'list_core_grib_files.txt','w')
fl.writelines(list(np.array([flk+'\n' for flk in files_proc])))
fl.close()

