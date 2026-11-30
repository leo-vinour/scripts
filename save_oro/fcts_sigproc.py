import numpy as np
import xarray as xr

def xr_standardize(y):
    y = y.where(np.isfinite(y))
    yn = y/y.std()
    ys = yn/np.abs(yn).max()
    return ys

def xr_lognorm(y,flog=10):
    return np.sign(y)*(np.log(np.abs(y)*flog+1)/np.log(flog+1))

def xr_lognorm_r(yl,flog=10):
    return np.sign(yl)*(np.exp(np.abs(yl)*np.log(flog+1))-1)/flog

def xr_flt_minmax(y):
    return y.where((y<y.max()-0.001*(y.max()-y.min()))&(y>y.min()+0.001*(y.max()-y.min())))

def correct_var(ds,v,dolog,doflt):
    ds[v+'_norm'] = xr_standardize(ds[v])
    if dolog:
        ds['log_'+v] = xr_lognorm(ds[v])
        ds['log_'+v+'_norm'] = xr_lognorm(ds[v+'_norm'])
    if doflt:
        ds[v+'_flt'] = xr_flt_minmax(ds[v])
        ds[v+'_flt_norm'] = xr_flt_minmax(ds[v+'_norm'])
        if dolog:
            ds['log_'+v+'_flt'] = xr_flt_minmax(ds['log_'+v])
            ds['log_'+v+'_flt_norm'] = xr_flt_minmax(ds['log_'+v+'_norm'])
    return ds