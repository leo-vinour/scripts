import subprocess
import glob
import os

ncrcat = "/appli/conda-env/2.7/nco//bin/ncrcat"
ncks = "/appli/conda-env/2.7/nco//bin/ncks"

#path_sar = '/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/SAR/PARAM_PROFILES/'
path_wrf = '/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/HWRF/PARAM_PROFILES_BTREF/'

#files_sar = glob.glob(os.path.join(path_sar,'*','*','*','*.nc'))

print("creating new dimension for SAR")
#for fl in files_sar:
#    subprocess.check_output(ncks+' -O --mk_rec_dmn t '+fl+' '+fl,shell=True)

#print("concatenanting SAR")
#subprocess.check_output(ncrcat+' -O '+os.path.join(path_sar,'*','*','*','*.nc')+' '+os.path.join(path_sar,'parametric_all_sar.nc'),shell=True)

files_hwrf = glob.glob(os.path.join(path_wrf,'*','*','*','*.nc'))

#print("creating new dimension for WRF")
#for fl in files_hwrf:
#    subprocess.check_output(ncks+' -O --mk_rec_dmn t '+fl+' '+fl,shell=True)

print("concatenating WRF")
list_f00s = ["f003","f006","f009","f012","f015","f018","f021","f024"]
for fk in range(0,len(list_f00s)):
	subprocess.check_output(ncrcat+' -O '+os.path.join(path_wrf,'*','*','*','*'+list_f00s[fk]+'*.nc')+' '+os.path.join(path_wrf,'parametric_'+list_f00s[fk]+'_wrf.nc'),shell=True)
