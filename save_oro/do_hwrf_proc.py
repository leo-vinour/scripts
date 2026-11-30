import os
import fcts_grib_proc as proc
import argparse

def proc_steps(fl,path_gen,nstp=4,zsel=0,rep=[True,True,True,True]):
    path_save_meta = os.path.join(path_gen,"GRIB_METADATA")
    path_save_nc = os.path.join(path_gen,"SURFACE_NETCDF_RAW")
    path_save_cnt = os.path.join(path_gen,"SURFACE_CARTESIAN_CNT")
    path_save_pol = os.path.join(path_gen,"SURFACE_POLAR_CNT")
    
    print ("Computing Metadata...")
    fl_meta = proc.gen_metadata(fl,path_save_meta,rep=rep[0])
    if nstp>=1:
        print ("Converting to NetCDF...")
        fl_nc = proc.grib2netcdf(fl_meta,path_save_nc,zsel=zsel,rep=rep[1])
    if nstp>=2:
        print ("Computing Center position...")
        fl_cnt = proc.cmp_cnt(fl_nc,path_save_cnt,rep=rep[2])
    if nstp>=3:
        print ("Computing Polar Projection...")
        fl_pol = proc.proj2polar(fl_cnt,path_save_pol,rep=rep[3])
        print('saved to '+fl_pol)
    print("Procedure Complete, OK")
    
if __name__ =='__main__':

    parser = argparse.ArgumentParser(description='Program for complete HWRF GRIB files processing')
    parser.add_argument('--verbose',action='store_true',default=False)
    parser.add_argument('--input',default=None,required=True)

    args = parser.parse_args()
    
    ### SELECT PATH TO STORE ALL OUTPUT DATA ###
    path_gen = '/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/HWRF_syno_201709/'
    
    ### SELECT VERTICAL LEVEL OF INTEREST ###
    # if integer (zsel=0,1,2,...NLEV), procedure will extract the correpsonding z index; if loat (z=0., 1000., 2000., ... zmax), will extract the closest level in meters #
    zsel = 0
    
    ### SELECT NUMBER OF STEPS ###
    # nstp = (1 : metadata only; 2 : GRIB->NETCDF conversion, 3 :  CENTER LOCATION, 4 : POLAR PROJECTION) #
    nstp = 4
    
    ### SELECT REPROCESSING OPTION ###
    # True = erase all old files and generate new outputs; False = only generate files that are not yet processed #
    reprocess = [False,False,False,False]
    
    proc_steps(args.input,path_gen,nstp=nstp,zsel=zsel,rep=reprocess)