#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 26 14:03:25 2018

@author: stage-legos
"""

import sys
import glob
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
import gc
import numpy as np
import datetime
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import matplotlib.mlab as mlab
import os
import matplotlib as mpl
from matplotlib.offsetbox import (OffsetImage,
                                  AnnotationBbox)
from sklearn.preprocessing import MinMaxScaler
import seaborn as sb
import netCDF4 as nc4
from basic_functions import tonan_outliers
from data_process_lib import harmonize_orientation
from stats_functions import remove_nan_samples,do_pca,draw_vector,make_classes,make_classif
import pandas as pds
from data_plot_lib import set_limaxes

import dash
import dash_core_components as dcc
import dash_html_components as html
from dash.dependencies import Input, Output

import pandas as pd
import plotly.graph_objs as go

""" This is the main script for statistical processing of SAR image extracted data. \n \

1st section : definition of functions, reading the input file with image data and defining additional variables, \
making control plots of comparison with best-track data

"""


processing_name = 'mean_div_signal_for_fft'
file_list_SAR = '/home/datawork-cersat-public/project/shoc/SAR_stat_analysis/'+processing_name+'/recap_SAR_data_from_img_selected.nc'
outpath = '/home/datawork-cersat-public/project/shoc/SAR_stat_analysis/'+processing_name+'/'
path_out_proc = '/home/datawork-cersat-public/project/shoc/SAR_processing_leo/'+processing_name+'/'

nc = nc4.Dataset(file_list_SAR,'r')
imgIDs = np.squeeze(nc.variables['ID'][:])
cycnames = np.squeeze(nc.variables['cycname'][:])
dates = np.array([datetime.datetime.strptime(str(dt[0]),'%Y/%m/%d, %H:%M:%S') for dt in nc.variables['date'][:]])
years = np.array([date.year for date in dates])
basins = np.squeeze(nc.variables['basin'][:])
lons_eye_bt = np.squeeze(nc.variables['eye_lon_bt'][:])
lats_eye_bt = np.squeeze(nc.variables['eye_lat_bt'][:])
windmaxs_bt = np.squeeze(nc.variables['max_spd_bt'][:])
categories_bt = np.squeeze(nc.variables['cat_safsimp'][:])
pmins_bt = np.squeeze(nc.variables['min_pres_bt'][:])
rmws_bt = np.squeeze(nc.variables['rmw_bt'][:])
r34s_bt = np.squeeze(nc.variables['r34_bt'][:])
trspds_bt = np.squeeze(nc.variables['trspd'][:])
int_rate_bt = np.squeeze(nc.variables['int_rate'][:])
int_rate_b_bt = np.squeeze(nc.variables['atcp_int_rate'][:])
int_rate_smth_bt = np.squeeze(nc.variables['int_rate_smooth'][:])
pminslps_bt = np.squeeze(nc.variables['int_rate_pres'][:])
trspdslps_bt = np.squeeze(nc.variables['trspd_rate'][:])
int_phase_bt = np.squeeze(nc.variables['life_cycle_phase'][:])
dates_shear_allvalues = np.squeeze(nc.variables['shear_dates'][:])
shear_allvalues = np.squeeze(nc.variables['shear_values'][:])
sst_100s = np.squeeze(nc.variables['SST_R100km'][:])
sst_200s = np.squeeze(nc.variables['SST_R200km'][:])
cw_100s  = np.squeeze(nc.variables['CW_R100km'][:])
cw_200s = np.squeeze(nc.variables['CW_R200km'][:])
lons_eye = np.squeeze(nc.variables['lon_eye_img'][:])
lats_eye = np.squeeze(nc.variables['lat_eye_img'][:])
windmaxs_sar = np.squeeze(nc.variables['max_spd_img'][:])
rmw_sar = np.squeeze(nc.variables['rmw_img'][:])
yslp_mean = np.squeeze(nc.variables['mean_eyewall_slp'][:])
hetero_ratio = np.squeeze(nc.variables['hetero_ratio'][:])

ffts = nc.groups['Azimuthal_Analysis']
freqs = ffts.variables['frequencies'][:]
power_levels_sigs = ffts.variables['power_levels_WN_sigs'][:]
[el_shp,el_rmw,el_r34,el_mw,el_yslp] = np.transpose(power_levels_sigs,[1,0,2])
[int_shp,int_rmw,int_r34,int_mw,int_yslp] = np.transpose(ffts.variables['integral_value_sigs'][:])

ell = nc.groups['Ellipse_Fitting']
ell_wr_windval = ell.variables['ellipse_wr_values'][:]
ell_wr_angles = ell.variables['ellipse_angles_wr'][:]
ell_wr_npts = ell.variables['ellipse_npts_wr'][:]
ell_wr_errors = ell.variables['ellipse_errors_wr'][:]

bess = nc.groups['Bessel_Decomposition']
bess_powers = bess.variables['power_bessel_comp'][:]

ell_wr_angles = ell_wr_angles*180/np.pi
ell_wr_angles = [harmonize_orientation(tau) for tau in ell_wr_angles]
error_cumul_ell = (np.transpose([np.max(ell_wr_errors,1)])-ell_wr_errors)*(1-ell_wr_npts)
outl = np.array([np.where(np.isnan(tonan_outliers(error_cumul_ell_i,m=10))==True)[0] for error_cumul_ell_i in error_cumul_ell])
for i in range(0,len(error_cumul_ell)):
    ell_wr_angles[i].mask[outl[i]] = True

mean_rotation = [np.mean(np.gradient(diri)) for diri in ell_wr_angles]

vars_exp_mean = np.transpose(bess_powers,axes=(0,2,1))/np.transpose([np.ma.sum(bess_powers,axis=1)],(1,2,0))*100

var_exp_2D_wn1 = np.mean(vars_exp_mean[:,:,1],1)
var_exp_2D_wn2 = np.mean(vars_exp_mean[:,:,2],1)
var_exp_2D_wn3 = np.mean(vars_exp_mean[:,:,3],1)
var_exp_2D_wn4 = np.mean(vars_exp_mean[:,:,4],1)
var_exp_2D_wn5 = np.mean(vars_exp_mean[:,:,5],1)
var_exp_2D_wn6 = np.mean(vars_exp_mean[:,:,6],1)
var_exp_2D_wn7 = np.mean(vars_exp_mean[:,:,7],1)
var_exp_2D_wn8 = np.mean(vars_exp_mean[:,:,8],1)
var_exp_2D_wn9 = np.mean(vars_exp_mean[:,:,9],1)
var_exp_2D_wn10 = np.mean(vars_exp_mean[:,:,10],1)

wns_dom_rad = []
nbcomps_expvar = []

for i in range(0,len(vars_exp_mean)):
    var_exp_mean = vars_exp_mean[i]
    wn_dom_rad = [np.argmax(var_exp_mean[ii]) for ii in range(0,np.shape(var_exp_mean)[0])]
    wns_dom_rad.append(wn_dom_rad)
    wns_sorted = np.sort(var_exp_mean,1)
    wns_sums = [len(np.where((np.cumsum(wns_sorted[ii][::-1])>95)==False)[0]) for ii in range(0,len(wns_sorted))]
    nbcomps_expvar.append(wns_sums)

wns_dom_rad = np.ma.array(wns_dom_rad)
wns_dom_rad.mask = vars_exp_mean.mask[:,:,0]
mean_wn_2D = wns_dom_rad.mean(axis=1)
std_wn_2D = wns_dom_rad.std(axis=1)

nbcomps_expvar = np.ma.array(nbcomps_expvar)
nbcomps_expvar.mask = vars_exp_mean.mask[:,:,0]
mean_nbcomp_expvar = nbcomps_expvar.mean(axis=1)
std_nbcomp_expvar = nbcomps_expvar.std(axis=1)

shear_day = np.array([])
shear_1day = np.array([])
shear_2days = np.array([])
for i in range(0,len(dates)):
    date = dates[i]
    dates_shear_allvalues[i] = np.array([datetime.datetime.strptime(ii,'%Y/%m/%d, %H:%M:%S') for ii in dates_shear_allvalues[i]])
    i_day = np.abs(dates_shear_allvalues[i]-date).argmin()
    i_1day = np.abs(dates_shear_allvalues[i]-(date-datetime.timedelta(days=1.))).argmin()
    i_2days = np.abs(dates_shear_allvalues[i]-(date-datetime.timedelta(days=2.))).argmin()
    shear_day = np.hstack((shear_day,shear_allvalues[i][i_day]))
    shear_1day = np.hstack((shear_1day,shear_allvalues[i][i_1day]))
    shear_2days = np.hstack((shear_2days,shear_allvalues[i][i_2days]))

nb_wn = 10
epks_shp = []
epks_rmw = []
epks_r34 = []
epks_mw = []
for i in range(0,nb_wn+1):
    epks_shp.append([ii[i] for ii in el_shp])
    epks_rmw.append([ii[i] for ii in el_rmw])
    epks_r34.append([ii[i] for ii in el_r34])
    epks_mw.append([ii[i] for ii in el_mw])

variables = [imgIDs,cycnames,dates,years,basins,windmaxs_bt,lats_eye_bt,categories_bt,pmins_bt,rmws_bt,trspds_bt,int_rate_bt,\
             int_rate_b_bt,int_rate_smth_bt,np.abs(int_rate_b_bt),pminslps_bt,trspdslps_bt,int_phase_bt,sst_100s,sst_200s,cw_100s,cw_200s,lons_eye,lats_eye,windmaxs_sar, \
             rmw_sar,yslp_mean,hetero_ratio,int_shp,int_rmw,int_r34,int_mw,int_yslp,mean_rotation,np.abs(mean_rotation),var_exp_2D_wn1,var_exp_2D_wn2,var_exp_2D_wn3, \
             var_exp_2D_wn4,var_exp_2D_wn5,var_exp_2D_wn6,var_exp_2D_wn7,var_exp_2D_wn8,var_exp_2D_wn9,var_exp_2D_wn10,mean_wn_2D, \
             std_wn_2D,mean_nbcomp_expvar,std_nbcomp_expvar,shear_2days,shear_1day]
variable_names = ['ID','EVENT','DATE','YEAR','BASIN','MAXWND_BT','LAT_BT','CAT_BT','PMIN_BT','RMW_BT','TRSPD','INT_RATE',\
                  'INT_RATE_B','INT_RATE_SMTH','ABS_INT_RATE','PMIN_RATE','TRSPD_RATE','INT_PHASE','SST_100','SST_200','CW_100','CW_200','LON','LAT',\
                  'MAXWND','RMW','YSLP','HRATIO','INT_SHP','INT_RMW','INT_R34','INT_MW','INT_YSLP','MEAN_ROTATION','ABS_MEAN_ROTATION',\
                  'VAR_EXP_WN1','VAR_EXP_WN2',\
                  'VAR_EXP_WN3','VAR_EXP_WN4','VAR_EXP_WN5','VAR_EXP_WN6','VAR_EXP_WN7','VAR_EXP_WN8','VAR_EXP_WN9','VAR_EXP_WN10',\
                  'MEAN_WN_2D','STD_WN_2D','MEAN_NBCMP_EXPVAR','STD_NBCMP_EXPVAR','SHEAR_2DAYS','SHEAR_1DAY']
variable_long_names = ['Image ID','Event name','Event date','Year','Basin','Max. Wind Speed (m/s, from b.-t.)','Latitude (from b.t.)',\
                       'Category (Saffir-Simpson scale)','Minimum Pressure (hPa, from b.-t.)','Radius of Maximum Wind (km, from b.-t.)',\
                       'Translation speed (m/s, from b.-t.)','Intensification rate (m/s/day)',\
                       'Intensification rate at d-1 (m/s/day)','Smoothed intensification rate (m/s/day)','Absolute Intensification rate',\
                       'Pressure intensification rate (hPa/day)','Translation speed rate (m/s/day)','Fraction of life cycle',\
                       'SST (100 km radius)','SST (200 km radius)',\
                       'Cold Wake (100 km radius)','Cold Wake (200 km radius)','TC center longitude','TC center latitude',
                       'Maximum wind (m/s)','Radius of maximum wind (km)','Average inner-core wind radial gradient (dV/dR, m/s/km)',\
                       'Heterogeneity ratio'\
                       ,'Eye shape asymmetry coefficient','RMW asymmetry coefficient','R34 asymmetry coefficient',\
                       'Max. wind asymmetry coefficient',\
                       'dV/dR asymmetry coefficient','Average TC self-rotation','Absolute average self-rotation',\
                       'Wave-number 1 mean explained variance',\
                       'Wave-number 2 mean explained variance','Wave-number 3 mean explained variance',\
                       'Wave-number 4 mean explained variance','Wave-number 5 mean explained variance',\
                       'Wave-number 6 mean explained variance','Wave-number 7 mean explained variance',\
                       'Wave-number 8 mean explained variance','Wave-number 9 mean explained variance',\
                       'Wave-number 10 mean explained variance','Average dominant wave number on the wind field',\
                       'Standard deviation of dominant wavenumbers','Average number of components explaining 90% of the variance',\
                       'Standard deviation of number of components exp. 90% of the variance',\
                       'Vertical wind shear 2 days before TC passage','Vertical wind shear 1 day before TC passage'
                       ]

for var in variables:
    var = np.ma.array(var)
    var.mask = np.arange(0,len(var))*0
    var.mask[var==np.nan]=True

flattened_vars = []
for i in range(0,np.shape(variables)[1]):
    props_i = [[variable_names[j],variable_long_names[j],variables[0][i],variables[4][i],variables[3][i],variables[j][i]]\
               for j in range(0,len(variables))]
    flattened_vars.extend(props_i)

flattened_vars = np.array(flattened_vars)

dict_data = {'VAR_NAME':flattened_vars[:,0],'VAR_LONG_NAME':flattened_vars[:,1],'VAR_ID':flattened_vars[:,2],\
             'BASIN':flattened_vars[:,3],'YEAR':flattened_vars[:,4],'VAR_VALUE':flattened_vars[:,5]}
data = pds.DataFrame(data=dict_data)

var_slider = 'YEAR'


external_stylesheets = ['https://codepen.io/chriddyp/pen/bWLwgP.css']

app = dash.Dash(__name__, external_stylesheets=external_stylesheets)


available_indicators = data['VAR_LONG_NAME'].unique()

app.layout = html.Div([
    html.Div([

        html.Div([
            dcc.Dropdown(
                id='xaxis-column',
                options=[{'label': i, 'value': i} for i in available_indicators],
                value=data['VAR_LONG_NAME'][5]
            )
        ],
        style={'width': '48%', 'display': 'inline-block'}),

        html.Div([
            dcc.Dropdown(
                id='yaxis-column',
                options=[{'label': i, 'value': i} for i in available_indicators],
                value=data['VAR_LONG_NAME'][13]
            )
        ],style={'width': '48%', 'float': 'right', 'display': 'inline-block'})
    ]),

    dcc.Graph(id='indicator-graphic'),

    dcc.Slider(
        id='var--slider',
        min=data[var_slider].min(),
        max=data[var_slider].max(),
        value=data[var_slider].max(),
        marks={str(var): str(var) for var in data[var_slider].unique()},
        step=None
    )
])

@app.callback(
    Output('indicator-graphic', 'figure'),
    [Input('xaxis-column', 'value'),
     Input('yaxis-column', 'value'),
     Input('var--slider', 'value')])
def update_graph(xaxis_column_name, yaxis_column_name,
                 slider_value):
    dff = data[data[var_slider] <= slider_value]

    return {
        'data': [go.Scatter(
            x=dff[dff['VAR_LONG_NAME'] == xaxis_column_name]['VAR_VALUE'],
            y=dff[dff['VAR_LONG_NAME'] == yaxis_column_name]['VAR_VALUE'],
            text=dff[dff['VAR_LONG_NAME'] == yaxis_column_name]['VAR_ID'],
            mode='markers',
            marker={
                'size': 15,
                'opacity': 0.5,
                'line': {'width': 0.5, 'color': 'white'}
            }
        )],
        'layout': go.Layout(
            xaxis={
                'title': xaxis_column_name,
            },
            yaxis={
                'title': yaxis_column_name,
            },
            margin={'l': 40, 'b': 40, 't': 10, 'r': 0},
            hovermode='closest'
        )
    }


if __name__ == '__main__':
    app.run_server(debug=True)