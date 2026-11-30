#!/usr/bin/env python
# coding: utf-8

# In[25]:


import xarray as xr
import datetime
import pandas as pd
import numpy as np

update_ibtracs = False
if update_ibtracs:
    """ update IBTRACS file """
    os.system('rm /home/datawork-cersat-public/project/shoc/best_tracks/IBTrACS.ALL.v04r00.nc*')
    os.system('wget -P /home/datawork-cersat-public/project/shoc/best_tracks/ https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r00/access/netcdf/IBTrACS.ALL.v04r00.nc')

file_bt_ibtracs = '/home/datawork-cersat-public/project/shoc/best_tracks/IBTrACS.ALL.v04r00.nc'

xbt = xr.open_dataset(file_bt_ibtracs,engine='netcdf4')

# Define IBTrACs ID = TCNAME_BASIN_YEAR #

xbt['ID_IBTRACS'] =  xbt.name.astype('U20').str.cat(xbt.basin.isel(date_time=0).astype('U2'),sep='_').str.cat(xbt.season.astype('U4'),sep='_')

# extract relevant data #

xbt = xbt[['name','time','ID_IBTRACS','lon','lat','usa_wind','usa_rmw','usa_pres']]

# Filter IBTrACs events that are unnamed or occur long before/after the HWRF simulations #

selected_period=pd.to_datetime(["2022-01-01","2022-01-01"],format="%Y-%m-%d")

xbt = xbt.isel(storm=(xbt.time.isel(date_time=0)>selected_period[0]-\
                        xr.DataArray(datetime.timedelta(days=60)))\
                 & (xbt.time.isel(date_time=0)<selected_period[1]+\
                        xr.DataArray(datetime.timedelta(days=60)))\
                 &(xbt.name.astype('U20')!='NOT_NAMED')==True)

ds_bt = xbt.stack(idbt=('storm','date_time'))
ds_bt = ds_bt.where(~np.isnan(ds_bt.lon),drop=True)

ds_bt['ID_IBTRACS'] = ('t',ds_bt.ID_IBTRACS.values,{"long_name":"IBTrACs ID = NAME_BASIN_YEAR"})
#ds_bt['BOOL_IBTRACS'] = ('t',ds_bt.BOOL_IBTRACS.values,{"units":"bool","long_name":"Match indicator : True if IBTrACs match was found"})
ds_bt['DATE_IBTRACS'] = ('t',ds_bt.time.dt.strftime('%Y%m%d%H%M%S').values,{"long_name":"IBTrACs date"})
ds_bt['LON_IBTRACS'] = ('t',ds_bt.lon.values,{"units":"degrees_east","long_name":"Center Longitude (IBTrACs)"})
ds_bt['LAT_IBTRACS'] = ('t',ds_bt.lat.values,{"units":"degrees_north","long_name":"Center Latitude (IBTrACs)"})
ds_bt['VMAX_IBTRACS'] = ('t',ds_bt.usa_wind.values,{"units":"m/s","long_name":"Maximum Wind Speed (IBTrACs)"})
ds_bt['PMIN_IBTRACS'] = ('t',ds_bt.usa_pres.values,{"units":"hPa","long_name":"Minimum Pressure (IBTrACs)"})
ds_bt['RMW_IBTRACS'] = ('t',ds_bt.usa_rmw.values,{"units":"km","long_name":"Radius of Maximum Wind (IBTrACs)"})
ds_bt['DIR_TRCK_IBTRACS'] = ('t',((np.arctan(ds_bt.LAT_IBTRACS.differentiate('t')/ds_bt.LON_IBTRACS.differentiate('t'))\
                                   +np.sign(ds_bt.LON_IBTRACS.differentiate('t'))*np.pi)*180./np.pi).data,{"units":"degrees_north_from_east","long_name":"IBTrACs track direction (trigonometric degrees)"})


# In[ ]:




