import netCDF4 as nc4
import numpy as np
import sys
import os
import xarray as xr
import glob
import matplotlib.pyplot as plt
import scipy as scp
import fcts_param_models as parmod
import fcts_hwrf_proc as prhwrf
import fcts_vickery_model as vic
import fcts_smith_model as smi

def proc_meanprofiles(fl,path_save):
    ds_sf = xr.open_dataset(fl,engine='netcdf4')
    ds_meanpro = xr.Dataset()
    ds_meanpro['Event'] = ('t',ds_sf.id_core.data)
    ds_meanpro['W'] = (('t','r'),ds_sf.W.mean('az').data)
    ds_meanpro['Vr'] = (('t','r'), np.sqrt(ds_sf.U**2+ds_sf.V**2).mean('az').data)
    ds_meanpro['lonc'] = ('t',ds_sf.lonc.data)
    ds_meanpro['latc'] = ('t',ds_sf.latc.data)
    ds_meanpro['Lat'] = (('t','r'), ds_sf.LAT.mean('az').data)
    ds_meanpro['Rad'] = (('r'), ds_sf['r'].data)
    ds_meanpro['Time'] = ('t',ds_sf.dates.data)
    ds_meanpro['Vmax'] = ('t',ds_sf.vmaxs.data)
    ds_meanpro['IntRate'] = ('t',ds_sf.intrate.data)
    # ds_meanpro = ds_meanpro.dropna(dim='t')
    ds_meanpro['Rmax'] = ds_meanpro['Rad'].isel(r=ds_meanpro['Vr'].argmax(dim='r'))
    ds_meanpro['dtype'] = ('t',np.repeat('WRF',ds_meanpro.dims['t']))
    ds_meanpro = ds_meanpro.where((ds_meanpro.Vr.argmax(dim='r')>3)&(ds_meanpro.Rmax<250),drop=True)
    ds_meanpro['Radn'] = ds_meanpro.Rad/ds_meanpro.Rmax
    Rvect = np.arange(0,8,0.005)
    ds_meanpro['dtype'] = ('t',np.repeat('SAR',ds_meanpro.dims['t']))

    dss = []
    for tt in range(0,ds_meanpro.dims['t']):
        ds_tt = ds_meanpro.isel(t=tt)
        ds_tt['r']=ds_tt.Radn
        ds_tt_n = ds_tt.interp(r=Rvect)
        dss.append(ds_tt_n)
    ds_meanpro_n = xr.concat(dss,dim='t')
    ds_meanpro_n['Vr_norm'] = ds_meanpro_n.Vr/ds_meanpro_n.Vr.max(dim='r')

    params_sets = []
    params_sets_fit = []
    profiles_nofit = []
    profiles_fit = []
    trange = np.arange(0,ds_meanpro_n.dims['t'])
    dofit=0
    fred = 0.78
    trange = np.arange(0,ds_meanpro_n.dims['t'])
    dofit=False
    fct_red = vic.U
    tt=0
    V = ds_meanpro_n.isel(t=tt).Vr
    V = V.where(~np.isnan(V),V.where(V>0,drop=True).isel(r=0))
    r = ds_meanpro_n.isel(t=tt).Rad
    rs = ds_meanpro_n.isel(t=tt).Radn
    Lat = np.abs(ds_meanpro_n.Lat.isel(t=tt).mean().data)
    Vmax = float(V.max())
    Rmax = float(r[V.argmax()])
    rew_min = V.where((r>0.01*Rmax)&(r<Rmax)).rolling(r=10).mean().differentiate('r').rolling(r=10).mean().differentiate('r').argmax(dim='r')
    rew_max = V.where((r>0.01*Rmax)&(r<Rmax)).rolling(r=10).mean().differentiate('r').rolling(r=10).mean().differentiate('r').argmin(dim='r')
    dVew = (V.differentiate('r')/r.differentiate('r')).isel(r=np.arange(rew_min,rew_max)).mean()
    V0_corr=V.isel(r=rew_max)-r.isel(r=rew_max)*dVew
    Vmin = xr.concat((V0_corr,V[0],V[0]*0+0.),dim='r').max()

    short_labels = ['rk','sl','ho','hovmin','de','wi','wo','ch','lo']
    labels = ['Rankine','SLOSH, 1973 (mod. exponent)','Holland, 1980','Holland, 1980 with Vmin','DeMaria et al., 1987','Willoughby et al., 2006','Wood et al., 2013','Emanuel and Rotunno, 2011','Loridan et al., 2015']
    fcts = [parmod.rankine,parmod.slosh1973,parmod.holland1980,parmod.holland1980_vmin,parmod.demaria1987,parmod.willoughby2006,parmod.wood2013,parmod.chavas2015,parmod.loridan2015]

    blreduc = [False,True,True,True,True,False,False,False,False]

    prfs = []
    prfs_fit = []
    param_set = []
    param_set_fit = []
    for k in range(0,len(fcts)):
        print("Fitting "+labels[k]+" model...")
        if blreduc[k]:

            Vred = V/fred
            Vmaxred = Vmax/fred
            Rmaxred = Rmax
            param_names,params,bounds,bfs = parmod.get_params_bounds(labels[k],Rmaxred,Vmaxred,Vmin,Lat,Vred)
            params_fitted = parmod.get_best_fit(r,Vred,fcts[k],params,bfs)
            prfs.append(fct_red(r,10.,fcts[k](r,*params),Lat,fred))
            param_set.append(xr.Dataset(dict(zip([short_labels[k]+'_'+p for p in param_names],params))))
            prfs_fit.append(fct_red(r,10.,fcts[k](r,*params_fitted),Lat,fred))
            param_set_fit.append(xr.Dataset(dict(zip([short_labels[k]+'_'+p+'_fit' for p in param_names],params_fitted))))

        else:

            param_names,params,bounds,bfs = parmod.get_params_bounds(labels[k],Rmax,Vmax,Vmin,Lat,V)
            params_fitted = parmod.get_best_fit(r,V,fcts[k],params,bfs)
            prfs.append(fcts[k](r,*params))
            param_set.append(xr.Dataset(dict(zip([short_labels[k]+'_'+p for p in param_names],params))))
            prfs_fit.append(fcts[k](r,*params_fitted))
            param_set_fit.append(xr.Dataset(dict(zip([short_labels[k]+'_'+p+'_fit' for p in param_names],params_fitted))))

    profiles_nofit = xr.concat(prfs,dim='m').expand_dims('t')
    params_sets = xr.merge(param_set).expand_dims('t')
    profiles_fit = xr.concat(prfs_fit,dim='m').expand_dims('t')
    params_sets_fit = xr.merge(param_set_fit).expand_dims('t')

    ds_meanpro_n['modID'] = ('m', short_labels)
    ds_meanpro_n['Param_profiles_nofit'] = profiles_nofit
    ds_meanpro_n['Param_profiles_fit'] = profiles_fit
    ds_meanpro_n['Model_names'] = ('m', labels)
    ds_meanpro_fitted = xr.merge((ds_meanpro_n,params_sets,params_sets_fit))
    print(fl.split('.nc')[1])
    flname = os.path.split(fl)[-1].split('hwrf_pol')[0]
    flout = os.path.sep.join(np.concatenate(([path_save],fl.split(os.path.sep)[-4:]))).split('_param_profiles_fitted.nc')[0].split('_hwrf_pol_surface_cnt.nc')[0]+'_param_profiles.nc'
    if not os.path.isdir(os.path.split(flout)[0]):
        os.makedirs(os.path.split(flout)[0])
    ds_meanpro_fitted.to_netcdf(path=flout)
    print(flout+' : OK')

if __name__ =='__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Program for computing parametric profiles')
    parser.add_argument('--verbose',action='store_true',default=False)
    parser.add_argument('--input',default=None,required=True)
    
    args = parser.parse_args()
    
    path_save = '/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/HWRF/PARAM_PROFILES/'
    
    proc_meanprofiles(args.input,path_save)
