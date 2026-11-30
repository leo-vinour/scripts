import subprocess
import os
import glob

fls_more = glob.glob(os.path.join("/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/HWRF_syno_201709/SURFACE_POLAR_CNT","*","*","*","*.nc"))

for fl in fls_more:
	if os.path.isfile(fl):
		if not os.path.isdir("/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/HWRF/SURFACE_POLAR_CNT/"+'/'.join(fl.split('/')[-4:-1])):
			os.makedirs("/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/HWRF/SURFACE_POLAR_CNT/"+'/'.join(fl.split('/')[-4:-1]))
		subprocess.check_output("mv "+fl+" /home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/HWRF/SURFACE_POLAR_CNT/"+'/'.join(fl.split('/')[-4:-1])+"/.",shell=True)

