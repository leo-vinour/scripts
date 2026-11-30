import os
import cv2
import numpy as np
import scipy.interpolate as interp
import fcts_sar_proc as sarproc
import fcts_image_proc as imgproc
import fcts_sig_proc as sigproc
import fcts_file_proc as flproc
import scipy.signal
import scipy.fftpack
import xarray as xr
import datetime


def proc_spiral_inflow(img,path_store_output_files,path_figs):
    
    date,dsx,outname,cndqual = flproc.get_dspol_wrf(img)
    outpath = path_store_output_files
    dsx['date'] = ('info',[datetime.datetime.strptime(date,'%Y%m%d_%H%M%S')])
    nb_comps_rq=180
    radiusnorm,powers_rad,angles_rad,windspd_pol_cmpnts,diff_windmax_rl = imgproc.extract_waveN_fields(dsx.r.data,dsx.az.data,dsx.lon.data,dsx.lat.data,dsx.wind.to_masked_array(),dsx.lon_eye.data,dsx.lat_eye.data,dsx.rimw.data,dsx.dir_trck.data,outpath,outname,nb_comps_rq=nb_comps_rq)

    dscmp = xr.Dataset()
    dscmp['A'] = (('r','n'),powers_rad,{'long_name':'Amplitude of Bessel components'})
    dscmp['phi'] = (('r','n'),angles_rad,{'long_name':'Phase of Bessel components'})
    dscmp['WN'] = (('n','r','az'),windspd_pol_cmpnts,{'long_name':'Bessel components'})
    dsx = xr.merge((dsx,dscmp))

    WN_a = 5
    WN_b = 20
    wns = np.arange(WN_a,WN_b)
    dsx['RAD'] = (('r','az'),sigproc.haversine(dsx.lon_eye,dsx.lat_eye,dsx.lon,dsx.lat).data.squeeze(),{'long_name':'Radius'})
    rlim = int(dsx.RAD.where(~np.isnan(dsx.WN.isel(n=0))).max())
    dsx['AZ'] = (('r','az'),np.tile(dsx.az,(dsx.dims['r'],1)).data,{'long_name':'Azimuth'})


    if cndqual:
        rlim_fg = dsx.dist_eye_border/dsx.wind.mean(dim='az').argmax()
        if rlim_fg>2.:
            if (rlim/dsx.wind.mean(dim='az').argmax(dim='r')>2.):
                dsx = dsx.isel(r=np.arange(0,rlim))
                dsx['var_rng'] = (('r'),dsx.A.isel(n=wns).sum(dim='n').data,{'long_name':'Variance of WNs '+str(WN_a)+'-'+str(WN_b)})
                dsx['varexp_rng'] = (('r'),(dsx.var_rng/dsx.A.sum(dim='n')).data,{'long_name':'% of variance of WNs'+str(WN_a)+'-'+str(WN_b)})
                dsx['rimw'] = ('az',dsx.RAD.isel(r=int(dsx.WN.isel(n=0).argmax(dim='r').mean(dim='az').data)).data,{'long_name':'RMW distribution'})
                dsx['RAD_star'] = (('r','az'),(dsx.RAD/dsx.rimw).data,{'long_name':'r/RMW'})
                dsx['x_ct'] = (('r','az'),(dsx.RAD/dsx.rimw*np.cos(dsx.AZ*np.pi/180.)).data,{'long_name':'centered x (r/RMW)'})
                dsx['y_ct'] = (('r','az'),(dsx.RAD/dsx.rimw*np.sin(dsx.AZ*np.pi/180.)).data,{'long_name':'centered y (r/RMW)'})
                dsx['dist_deg'] = (('r','az'),np.sqrt((dsx.lon-dsx.lon_eye)**2+(dsx.lat-dsx.lat_eye)**2).data.squeeze(),{'unit':'degrees','long_name':'distance from center'})
                dsx['lon_ct'] = (('r','az'),(dsx.dist_deg*np.cos(dsx.AZ*np.pi/180.)).data,{'unit':'degrees','long_name':'centered longitude'})
                dsx['lat_ct'] = (('r','az'),(dsx.dist_deg*np.sin(dsx.AZ*np.pi/180.)).data,{'unit':'degrees','long_name':'centered latitude'})
                dsx['rads_shp'] = ('az',sarproc.shape_eye(dsx.r.data,dsx.az.data,dsx.wind.to_masked_array()).data)

                dsx['rads_shp'] = ('az',sigproc.smth_sig_expvar_pct(dsx.rads_shp,expvar_frac=0.4,per_bool=True).data,{'unit':'km','long_name':'Eye shape radius'})
                dsx['RAD_SHP'] = (('r','az'),(dsx.RAD-dsx.rads_shp).data,{'long_name':'radius normalized by eye shape radius'})
                dsx['WN_rng'] = (('r','az'),(dsx.WN.isel(n=wns).mean(dim='n')).data,{'long_name':'WNs '+str(WN_a)+'-'+str(WN_b)})
                thr_spir = 5.

                dsx['Vbin'] = (('r','az'),dsx.WN_rng.data,{'long_name':'Binary contours of WNs '+str(WN_a)+'-'+str(WN_b)})
                dsx['Vbin'] = dsx.Vbin.where(dsx.Vbin<=0,1.)
                dsx['Vbin'] = dsx.Vbin.where(dsx.Vbin>0,0)
                dsx['Vbin'] = dsx.Vbin.where(dsx.RAD_SHP>=thr_spir,0.)
                dsx['Vbin'] = dsx.Vbin.where(dsx.RAD_SHP>=2,1.)
                dsx['Vbin'] = dsx.Vbin.where(dsx.RAD_SHP>-1,0.)

                dirs_corr_sp,dirs_theta_sign,clmps_sparse,rs_clmp,azs_clmp = imgproc.get_dirs(dsx,label_bin="Vbin")

                dsx,U,V,Ustr,Vstr,dirs,dirs_str,alpha = imgproc.cmp_uv_interp(dsx,dirs_corr_sp,dirs_theta_sign,clmps_sparse,rs_clmp,azs_clmp)

                dscrt = imgproc.proj_crt(dsx,U,V,Ustr,Vstr,dirs,dirs_str,WN_a,WN_b)

                ### compute radius of separation between inner and outer inflow ###

                rads = dsx.RAD_star.mean(dim='az')
                meandirs = dsx.dirs.mean(dim='az')
                infgrad = np.gradient(sigproc.smth_sig_expvar_pct(meandirs,expvar_frac=0.8),axis=0)
                meandirs = meandirs.where((dsx.r<len(infgrad)-10)&(rads>1.))

                ##### compute radially fitted spiral based on radial distrib. of inflow angle #####

                dsx['dirs_av'] = (('r','az'),np.tile(dsx.dirs.mean(dim='az'),(dsx.dims['az'],1)).transpose(),{'long_name':'radially averaged wind direction'})
                U_av,V_av = -dsx.signs*np.sin((dsx.AZ+alpha)*np.pi/180.+dsx.signs*dsx.dirs_av),dsx.signs*np.cos((dsx.AZ+alpha)*np.pi/180.+dsx.signs*dsx.dirs_av)
                [U_avc,V_avc,dirs_avc] = imgproc.interp_field_list(dsx.lon.data,dsx.lat.data,[U_av.data,V_av.data,dsx.dirs_av.data],dscrt.X.data,dscrt.Y.data)

                #### compute W contours and associated directional field ###
                dswrf = xr.open_dataset(img)
                dswrf = dswrf.expand_dims('t')
                dswrf['t'] = dswrf.dates
                dsx['W'] = (('r','az'),dswrf.W_pol.isel(t=0).sel(r=dsx.r.data).data,{"long_name":"Vertical velocity"})
                dsw = dsx[['RAD','AZ','lon','lat','rads_shp','RAD_SHP','wind','uu','vv','WN_rng']]
                dsx['Ws'] = dsx.W.rolling(r=5,az=6).mean()
                dsw['Wbin'] = (('r','az'),dsx.Ws.where(np.abs(dsx.Ws)>np.nanmedian(np.abs(dsx.Ws)),0.).where(np.abs(dsx.Ws)<=np.nanmedian(np.abs(dsx.Ws)),1.).data,{"long_name":"Binary contours of vertical velocity"})
                dsw['Wbin'] = dsw.Wbin.where(dsx.RAD_SHP>=thr_spir,0.)
                dsw['Wbin'] = dsw.Wbin.where(dsx.RAD_SHP>=2,1.)
                dsw['Wbin'] = dsw.Wbin.where(dsx.RAD_SHP>-1,0.)
                dirs_corr_sp_w,dirs_theta_sign_w,clmps_sparse_w,rs_clmp_w,azs_clmp_w = imgproc.get_dirs(dsw,label_bin="Wbin")
                dsw,U_w,V_w,Ustr_w,Vstr_w,dirs_w,dirs_str_w,alpha_w = imgproc.cmp_uv_interp(dsw,dirs_corr_sp_w,dirs_theta_sign_w,clmps_sparse_w,rs_clmp_w,azs_clmp_w)
                dswcrt = imgproc.proj_crt(dsw,U_w,V_w,Ustr_w,Vstr_w,dirs_w,dirs_str_w,WN_a,WN_b)
                dsx["Wbin"] = (('r','az'),dsw.Wbin.data,{"long_name":"Binary mask for vertical velocity"})
                dsx["dirsw"] = (('r','az'),dsw.dirs.data,{"long_name":"Interpolated directions from vertical velocity contours"})
                dsx["dirsw_sparse"] = (('r','az'),dsw.dirs_sparse.data,{"long_name":"Directions from vertical velocity contours"})
                dsx["dirsw_sparse"] = (('r','az'),dsw.dirs_sparse.data,{"long_name":"Directions from vertical velocity contours"})
                dscrt["Uw"] = (('x','y'),dswcrt.Uc.data,{"long_name":"Zonal wind component (from vertical velocity)"})
                dscrt["Vw"] = (('x','y'),dswcrt.Vc.data,{"long_name":"Meridional wind component (from vertical velocity)"})
                dscrt["dirswc"] = (('x','y'),dswcrt.dirsc.data,{"long_name":"Interpolated directions (from vertical velocity)"})

                dsout = xr.merge((dsx,dscrt))
                dsout['ID'] = os.path.split(img)[-1].split('_cyclone')[0]
                dsout = dsout.expand_dims({'t':dsout.date.data})
                dsout = dsout.pad({'r':(0,500-dsout.dims['r']),'x':(0,1000-dsout.dims['x']),'y':(0,1000-dsout.dims['y'])})
                dsout['r'] = np.arange(0,500)
                dsout.to_netcdf(os.path.join(path_store_output_files,os.path.split(img)[-1].split('.nc')[0]+'_directions_from_wns.nc'))
                #subprocess.check_output('ncks -O --mk_rec_dmn t '+flout+' '+flout,shell=True)
                print("OK, saved to : "+os.path.join(path_store_output_files,os.path.split(img)[-1].split('.nc')[0]+'_directions_from_wns.nc'))
            else:
                print ('radius limit too small')
        else:
            print('radius limit too small')
    else:
        print('metadata not met')

if __name__ =='__main__':
    
    import argparse

    parser = argparse.ArgumentParser(description='Program for computing spiral inflow')
    parser.add_argument('--verbose',action='store_true',default=False)
    parser.add_argument('--input',default=None,required=True)
    path_store_output_files = "/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_SPIRAL_INFLOW/WRF/files/"
    path_figs = "/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_SPIRAL_INFLOW/WRF/figures/"

    args = parser.parse_args()
    proc_spiral_inflow(args.input,path_store_output_files,path_figs)

