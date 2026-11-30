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

path_data = "/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/HWRF/SURFACE_BY_EVENT/"
path_save = "/home/datawork-cersat-public/project/shoc/parametric_models/HWRF/nofit/"

files_hwrf = glob.glob(path_data+'hwrf_polar_*.nc')

for kfl in range(0,len(files_hwrf)):
    fl = files_hwrf[kfl]
    if not os.path.isfile('hwrf_param_profiles_'.join(fl.split('.nc')[0].split('hwrf_polar_'))+'.nc'):
        print(fl)
        ds_sf = xr.open_dataset(fl,engine='netcdf4')
        ds_meanpro = xr.Dataset()
        ds_meanpro = xr.Dataset()
        ds_meanpro['Event'] = ('t',ds_sf.ID_IBTRACS.data)
        ds_meanpro['W'] = (('t','r'),ds_sf.W.mean('az').data)
        ds_meanpro['Vmax_bt'] = ('t',ds_sf.VMAX_IBTRACS.data)
        ds_meanpro['Rmax_bt'] = ('t',ds_sf.RMW_IBTRACS.data)
        ds_meanpro['lonc'] = ('t',ds_sf.lonc.data)
        ds_meanpro['latc'] = ('t',ds_sf.latc.data)
        ds_meanpro['Vr'] = (('t','r'), np.sqrt(ds_sf.U**2+ds_sf.V**2).mean('az').data)
        ds_meanpro['Lon'] = (('t','r'), ds_sf.LON.mean('az').data)
        ds_meanpro['Lat'] = (('t','r'), ds_sf.LAT.mean('az').data)
        ds_meanpro['Rad'] = (('r'), ds_sf['r'].data*1000.)
        ds_meanpro['Time'] = ('t',ds_sf.dates.data)
        ds_meanpro['Vmax'] = ('t',np.sqrt(ds_sf.U**2+ds_sf.V**2).max(dim='r').max(dim='az').data)
        ds_meanpro = ds_meanpro.dropna(dim='t')
        ds_meanpro['Rmax'] = ds_meanpro['Rad'].isel(r=ds_meanpro['Vr'].argmax(dim='r'))
        ds_meanpro['dtype'] = ('t',np.repeat('WRF',ds_meanpro.dims['t']))
        ds_meanpro = ds_meanpro.where((ds_meanpro.Vr.argmax(dim='r')>3)&(ds_meanpro.Rmax<250000),drop=True)
        
        ds_meanpro['Radn'] = ds_meanpro.Rad/ds_meanpro.Rad.isel(r=ds_meanpro.Vr.argmax(dim='r')).transpose()
        Rvect = np.arange(0,8,0.005)
        if ds_meanpro.dims['t']>0:
            dss = []
            for tt in range(0,ds_meanpro.dims['t']):
                ds_tt = ds_meanpro.isel(t=tt)
                ds_tt['r']=ds_tt.Radn
                ds_tt_n = ds_tt.interp(r=Rvect)
                dss.append(ds_tt_n)
            ds_meanpro_n = xr.concat(dss,dim='t')
            ds_meanpro_n['Vr_norm'] = ds_meanpro_n.Vr/ds_meanpro_n.Vr.max(dim='r')
            
            params_sets = []
            profiles_nofit = []
            fred = 0.77
            trange = np.arange(0,ds_meanpro_n.dims['t'])
            dofit=False
            fct_red = vic.U
            
            for tt in trange:
                
                lbi = str(tt)
                V = ds_meanpro_n.isel(t=tt).Vr
                V = V.where(~np.isnan(V),V.where(V>0,drop=True).isel(r=0))
                r = ds_meanpro_n.isel(t=tt).Rad
                rs = ds_meanpro_n.isel(t=tt).Radn
                
                Lat = np.abs(ds_meanpro_n.Lat.isel(t=tt).mean().data)
                Vmin = V[0]
                Vmin = 0.
                Vmax = float(V.max())
                Rmax = float(r[V.argmax()])
                
                short_labels = ['rk','sl','ho','hovmin','de','wi','wo','ch','lo']
                labels = ['Rankine','SLOSH, 1973 (mod. exponent)','Holland, 1980','Holland, 1980 with Vmin','DeMaria et al., 1987','Willoughby et al., 2006','Wood et al., 2013','Emanuel and Rotunno, 2011','Loridan et al., 2015']
                fcts = [parmod.rankine,parmod.slosh1973,parmod.holland1980,parmod.holland1980_vmin,parmod.demaria1987,parmod.willoughby2006,parmod.wood2013,parmod.chavas2015,parmod.loridan2015]
                
                blreduc = [False,True,True,True,True,False,False,False,False]
                
                prfs = []
                param_set = []
                for k in range(0,len(fcts)):
                    
                    if blreduc[k]:
                        
                        Vred = V/fred
                        Vmaxred = Vmax/fred
                        Rmaxred = Rmax
                        param_names,params,bounds = parmod.get_params_bounds(labels[k],Rmaxred,Vmaxred,Vmin,Lat,Vred)
                        if dofit:
                            ds_fitted = Vred.curvefit('r',fcts[k],p0=dict(zip(param_names,params)),bounds=dict(zip(param_names,bounds.transpose())))
                            params = ds_fitted.curvefit_coefficients.data
                        prfs.append(fct_red(r,10.,fcts[k](r,*params),Lat,fred))
                        param_set.append(xr.Dataset(dict(zip([short_labels[k]+'_'+p for p in param_names],params))))
                        
                    else:
                        
                        param_names,params,bounds = parmod.get_params_bounds(labels[k],Rmax,Vmax,Vmin,Lat,V)
                        if dofit:
                            ds_fitted = V.curvefit('r',fcts[k],p0=dict(zip(param_names,params)),bounds=dict(zip(param_names,bounds.transpose())))
                            params = ds_fitted.curvefit_coefficients.data
                        prfs.append(fcts[k](r,*params))
                        param_set.append(xr.Dataset(dict(zip([short_labels[k]+'_'+p for p in param_names],params))))
                        
                prfs = xr.concat(prfs,dim='m')
                params_set = xr.merge(param_set)
                profiles_nofit.append(prfs)
                params_sets.append(params_set)
                
            profiles_nofit = xr.concat(profiles_nofit,dim='t')
            params_sets = xr.concat(params_sets,dim='t')
            
            ds_meanpro_n['modID'] = ('m', short_labels)
            ds_meanpro_n['Param_profiles_nofit'] = profiles_nofit
            ds_meanpro_n['Model_names'] = ('m', labels)
            ds_meanpro_fitted = xr.merge((ds_meanpro_n,params_sets))
            print(fl.split('.nc')[1])
            flname = os.path.split(fl)[-1]
            if ':' in flname:
                flname = '-'.join(flname.split(':'))
            print('Generating output '+os.path.join(path_save,'param_profiles_'+flname))
            ds_meanpro_fitted.to_netcdf(os.path.join(path_save,'param_profiles_'+flname))
            
            fig,ax = plt.subplots(figsize=(8,4))
            ax.plot(r/1000.,V,'k',lw=6,alpha=0.5,label='HWRF')
            colors=['r','b','m','lightgreen','gold','darkred','k','pink','darkgreen','darkblue']
            for k in range(0,len(fcts)):
                ax.plot(r/1000.,prfs[k],c=colors[k],label=labels[k])
            ax.grid(True)
            ax.legend(loc='lower right',ncol=2)
            ax.set_xlabel('r')
            ax.set_ylabel('$V_{fit}(r)$')
            ax.set_title('_'.join(flname.split('.nc')[0].split('_')[2::])+', '+str(ds_meanpro_n.Time.isel(t=tt).data).split('.')[0])
            fig.savefig(path_save+'/plots/cmp_fits_profiles_'+flname.split('.nc')[0]+'_'+lbi+'.png',dpi=200)
            plt.close(fig)