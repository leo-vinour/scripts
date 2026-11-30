import glob
import numpy as np
import os

### Define path for GRIB files (path_data), output polar files (path_out), and listings (path_save) ###

path_data = '/home/datawork-cersat-public/provider/noaa/model/hwrf/from_noaa_hwrf/'
path_out = '/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/HWRF/SURFACE_POLAR_CNT/'

path_save = '/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/HWRF/listings/'

# list already generated output files #

files_out = np.array(glob.glob(os.path.join(path_out,'*','*','*','*.nc')))
ids_out = np.array(['_'.join(np.array([fl.split('/')[-1].split('_')[2],\
                                       fl.split('/')[-1].split('_')[3]+\
                                       fl.split('/')[-1].split('_')[4][0:2],\
                                       fl.split('/')[-1].split('_')[5]])) for fl in files_out])

### Setup required forecast timesteps (f000,f006,f012,...f024) ###

fcsts = ['f000','f003','f006','f009','f012','f015','f018','f021','f024']

# list input files #

files_grb_syno = np.concatenate([np.array(glob.glob(os.path.join(path_data,'*','*','*hwrfprs.synoptic.*.'+fk+'.grb2'))) for fk in fcsts])

# remove files that were already processed #

ids_syno = np.array(['_'.join(np.array(flev.split('/')[-1].split('.'))[[0,1,5]]) for flev in files_grb_syno])
imatch = np.where(np.array([not IDk in ids_out for IDk in ids_syno]))[0]

# keep STORM files instead of CORE files when doublons are found #

ids_syno = ids_syno[imatch]
files_grb_syno = files_grb_syno[imatch]
files_proc = np.copy(files_grb_syno)

# Generate listing file #

fl = open(path_save+'list_syno_grib_files.txt','w')
fl.writelines(list(np.array([flk+'\n' for flk in files_proc])))
fl.close()

