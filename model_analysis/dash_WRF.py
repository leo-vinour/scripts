#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 26 14:03:25 2018

@author: stage-legos
"""

import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
import numpy as np
import matplotlib as mpl
import dash
import dash_core_components as dcc
import dash_html_components as html
from dash.dependencies import Input, Output
import base64
from data_plot_lib import make_cmap
from basic_functions import convert_str_array_to_num
import plotly.graph_objs as go
import scipy as scp
import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/SAR_inventory/')

from extract_statistical_dataset import extract_statistical_dataset

cm_cyc = make_cmap(['k','darkslategrey','teal','darkturquoise',
                    'turquoise','paleturquoise','lightcyan','azure','ivory','gold','darkorange','orangered','firebrick','m','magenta'])


""" 

This is the main script for statistical processing of SAR image extracted data. \n

1st section : definition of functions, reading the input file with image data and defining additional variables,
making control plots of comparison with best-track data

"""

processing_name = 'simus_moving_nest'
file_list_model = '/home/datawork-cersat-public/project/shoc/model_stat_analysis/'+processing_name+'/params_WRF_concat.nc'
outpath = '/home/datawork-cersat-public/project/shoc/model_stat_analysis/'+processing_name+'/'
path_out_proc = '/home/datawork-cersat-public/project/shoc/model_processing_leo/'+processing_name+'/'
path_save_figs = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/'

data,exclude_IDs,radius_scaled,radial_profiles_scaled,radial_profiles_scaled_radius_wind,radius_vectors_km_scaled,windmaxs_distrib,rmw_distrib,yslps_1,avg_eye_wind\
 = extract_statistical_dataset(file_list_model,path_out_proc,type_data='WRF',fct_smp=6)

var_slider = 'YEAR'


#%% Set up and run DASH interactive plot 


path_img_0 = path_out_proc+'WRF/plots/CEBILE_20180201_000000/polar_snap_CEBILE_20180201_000000.png'
img = base64.b64encode(open(path_img_0, 'rb').read())

RANGE=[0, 1]


external_stylesheets = ['https://codepen.io/chriddyp/pen/bWLwgP.css']

app = dash.Dash(__name__, external_stylesheets=external_stylesheets)

var_names = data['VAR_LONG_NAME'].unique()

app.layout = html.Div([
    html.Div([
        html.Div([

        html.Div([
            dcc.Dropdown(
                id='xaxis-column',
                options=[{'label': i, 'value': i} for i in var_names],
                value=data['VAR_LONG_NAME'][data.VAR_NAME=='MAXWIND'].tolist()[0]
            )
        ],
        style={'width': '25%', 'display': 'inline-block','textAlign':'left'}),

        html.Div([
            dcc.Dropdown(
                id='yaxis-column',
                options=[{'label': i, 'value': i} for i in var_names],
                value=data['VAR_LONG_NAME'][data.VAR_NAME=='RMW'].tolist()[0]
                )
            ],
            style={'width': '25%', 'display': 'inline-block','textAlign':'left'}
            ),
            
        html.Div([
            dcc.Dropdown(
                id='marker-color',
                options=[{'label':i, 'value':i} for i in var_names],
                value=data['VAR_LONG_NAME'][data.VAR_NAME=='ABS_LAT'].tolist()[0]
                )
                ],
                style={'width':'25%','display':'inline-block','textAlign':'right'}
            ),
            
        html.Div([
            dcc.Dropdown(
                id='marker-size',
                options=[{'label':i, 'value':i} for i in var_names],
                value=data['VAR_LONG_NAME'][data.VAR_NAME=='TRSPD'].tolist()[0]
                )
                ],
                style={'width':'25%','display':'inline-block','textAlign':'right'})
            ],
            style={'width':'75%','display':'inline-block','textAlign':'center'}),
        
        html.Div(id='img-snap-title',style={'width':'25%','display':'inline-block','textAlign':'center'})
    ]),

    html.Div([

        html.Div([dcc.Graph(id='main-graphic')],style={'width':'40%','height': '30em','display': 'inline-block'}),

        html.Div([dcc.Graph(id='image-snap')],style={'width':'30%','height': '30em','display':'inline-block'}),
        
        html.Div([dcc.Graph(id='bt-info')],style={'width':'30%','height': '30em','display':'inline-block'})

    ]),

    html.Div([dcc.Checklist(id='main--checklist',
                            options=[{'label':data.VAR_VALUE[data.VAR_NAME=='CAT'].unique()[ii],'value':ii} for ii in range(0,len(data.VAR_VALUE[data.VAR_NAME=='CAT'].unique()))],
                            value=np.arange(0,len(data.VAR_VALUE[data.VAR_NAME=='CAT'].unique())),labelStyle={'display':'inline-block'})]),
            
#            dcc.RangeSlider(
#        id='main--slider',
#        value=[0,len(data['BASIN'].unique())],
#        max=len(data['BASIN'].unique())-1,
#        marks={ii: data['BASIN'].unique()[ii] for ii in range(0,len(data['BASIN'].unique()))},
#        step=None,
#        updatemode='mouseup'
#    )],style={'width':'60%','height': '10em','display':'inline-block'}),
    
#    html.Div([html.Button(id='subplot-1-make',n_clicks=0,children='Make 1st subplot',style={'width':'50%'}),
#              html.Button(id='subplot-2-make',n_clicks=0,children='Make 2nd subplot',style={'width':'50%'})],
#    style={'display':'inline-block'}),

#    html.Div([
#        html.Div([dcc.Dropdown(
#                id='xaxis-column-sub1',options=[{'label': i,'value': i} for i in var_names],value=data['VAR_LONG_NAME'][0])],
#        style={'width':'25%','display':'inline-block'}),
#        html.Div([dcc.Dropdown(
#                id='yaxis-column-sub1',options=[{'label': i,'value': i} for i in var_names],value=data['VAR_LONG_NAME'][1])],
#        style={'width':'25%','display':'inline-block'}),
#        html.Div([dcc.Dropdown(
#                id='xaxis-column-sub2',options=[{'label': i,'value': i} for i in var_names],value=data['VAR_LONG_NAME'][0])],
#        style={'width':'25%','display':'inline-block'}),
#        html.Div([dcc.Dropdown(
#                id='yaxis-column-sub2',options=[{'label': i,'value': i} for i in var_names],value=data['VAR_LONG_NAME'][1])],
#        style={'width':'25%','display':'inline-block'})
#    ],style={'height': '10em'}),

    html.Div([
            html.Div([dcc.Graph(id='subplot-1')],style={'width':'48%','display':'inline-block'}),
            html.Div([dcc.Graph(id='subplot-2')],style={'width':'48%','display':'inline-block'})])

    ])

@app.callback(
    Output('main-graphic', 'figure'),
    [Input('xaxis-column', 'value'),
     Input('yaxis-column', 'value'),
     Input('marker-color', 'value'),
     Input('marker-size', 'value'),
     Input('main--checklist', 'value')])
def update_graph(xaxis_column_name, yaxis_column_name, marker_color, marker_size, checklist_values):

    cat_ids = data['CAT'].copy()

    for ii in range(0,len(data['CAT'].unique())):
        cat_ids[data['CAT']==data['CAT'].unique()[ii]] = ii

    dff = data[[i in checklist_values for i in cat_ids]]
    if marker_size == 'Neutral':
        marker_size_array = convert_str_array_to_num(np.array(dff[dff['VAR_LONG_NAME'] == marker_size]['VAR_VALUE'])*0+10).tolist()
    else:
        marker_size_array = convert_str_array_to_num(np.array(dff[dff['VAR_LONG_NAME'] == marker_size]['VAR_VALUE'])),
        marker_size_array = (18.*((marker_size_array-np.min(marker_size_array))/(np.max(marker_size_array)-np.min(marker_size_array)))+4.)[0].tolist()
    return {
        'data': [go.Scatter(
            x=dff[dff['VAR_LONG_NAME'] == xaxis_column_name]['VAR_VALUE'],
            y=dff[dff['VAR_LONG_NAME'] == yaxis_column_name]['VAR_VALUE'],
            text=dff[dff['VAR_LONG_NAME'] == yaxis_column_name]['VAR_ID'],
            customdata=dff[dff['VAR_LONG_NAME'] == yaxis_column_name]['VAR_ID'],
            mode='markers',
            marker={
                'color': convert_str_array_to_num(np.array(dff[dff['VAR_LONG_NAME'] == marker_color]['VAR_VALUE'])),
                'size': marker_size_array,
                'colorscale':'Jet',
                'opacity': 0.5,
                'line': {'width': 2, 'color': 'rgb('+','.join([str(i) for i in np.array(mpl.colors.to_rgb('k'))*255])+')'}
            }
        )],
        'layout': go.Layout(
            title='Covariance : '+str(scp.stats.pearsonr(dff[dff['VAR_LONG_NAME'] == xaxis_column_name]['VAR_VALUE'],dff[dff['VAR_LONG_NAME'] == yaxis_column_name]['VAR_VALUE'])[0]),
            xaxis={
                'title': xaxis_column_name,
            },
            yaxis={
                'title': yaxis_column_name,
            },
            margin={'l': 40, 'b': 40, 't': 10, 'r': 0},
            clickmode='event+select'
        )
    }


def create_snap(dff, path_out_proc):
    safe = dff.VAR_VALUE[dff['VAR_NAME']=='ID'].values[0]
    sat_img = safe[0:2]
    if sat_img == 'S1':
        sat_img = 'S1'
    elif sat_img == 'RS2':
        sat_img='RS2'
    else:
        sat_img = 'WRF'
    path_img = path_out_proc+sat_img+'/plots/'+safe+'/polar_snap_'+safe+'.png'
    img = base64.b64encode(open(path_img, 'rb').read())
    return {
            'data': [],
            'layout': go.Layout(
                
                xaxis = {
                    'showgrid': False,
                    'range': RANGE
                },
                yaxis = {
                    'showgrid': False,
                    'range': RANGE,
                    'scaleanchor': 'x',
                    'scaleratio': 1
                },
                height = 600,
                images = [{
                    'xref': 'x',
                    'yref': 'y',
                    'x': RANGE[0],
                    'y': RANGE[1],
                    'sizex': RANGE[1] - RANGE[0],
                    'sizey': RANGE[1] - RANGE[0],
                    'sizing': 'stretch',
                    'layer': 'below',
                    'source': 'data:image/png;base64,{}'.format(img)
                }],
            )
        }


def create_bt_recap(dff, path_out_proc):
    safe = dff.VAR_VALUE[dff['VAR_NAME']=='ID'].values[0]
    sat_img = safe[0:2]
    if sat_img == 'S1':
        sat_img = 'S1'
    elif sat_img == 'RS2':
        sat_img='RS2'
    else:
        sat_img = 'WRF'
    path_img = path_out_proc+sat_img+'/plots/'+safe+'/recap_life_cycle_'+safe+'.png'
    img = base64.b64encode(open(path_img, 'rb').read())
    return {
            'data': [],
            'layout': go.Layout(
                
                xaxis = {
                    'showgrid': False,
                    'range': RANGE
                },
                yaxis = {
                    'showgrid': False,
                    'range': RANGE,
                    'scaleanchor': 'x',
                    'scaleratio': 1
                },
                height = 600,
                images = [{
                    'xref': 'x',
                    'yref': 'y',
                    'x': RANGE[0],
                    'y': RANGE[1],
                    'sizex': RANGE[1] - RANGE[0],
                    'sizey': RANGE[1] - RANGE[0],
                    'layer': 'below',
                    'source': 'data:image/png;base64,{}'.format(img)
                }],
            )
        }


def modal_decomp(dff, path_out_proc):
    safe = dff.VAR_VALUE[dff['VAR_NAME']=='ID'].values[0]
    sat_img = safe[0:2]
    if sat_img == 'S1':
        sat_img = 'S1'
    elif sat_img == 'RS2':
        sat_img='RS2'
    else:
        sat_img = 'WRF'
    path_img = path_out_proc+sat_img+'/plots/'+safe+'/2D_field_decomp_wn_energy_'+safe+'.png'
    img_bess = base64.b64encode(open(path_img, 'rb').read())
    path_img = path_out_proc+sat_img+'/plots/'+safe+'/2D_field_decomp_wn_percent_'+safe+'.png'
    img_energ = base64.b64encode(open(path_img, 'rb').read())
    path_img = path_out_proc+sat_img+'/plots/'+safe+'/2D_field_decomp_wn_angle_'+safe+'.png'
    img_phase = base64.b64encode(open(path_img, 'rb').read())    
    return {
            'data': [],
            'layout': go.Layout(
                
                xaxis = {
                    'showgrid': False,
                    'range': RANGE
                },
                yaxis = {
                    'showgrid': False,
                    'range': RANGE,
                    'scaleanchor': 'x',
                    'scaleratio': 1
                },
                height = 600,
                images = [{
                    'xref': 'x',
                    'yref': 'y',
                    'x': RANGE[0],
                    'y': RANGE[1],
                    'sizex': RANGE[1] - RANGE[0],
                    'sizey': 0.5*(RANGE[1] - RANGE[0]),
                    'layer': 'below',
                    'source': 'data:image/png;base64,{}'.format(img_bess)
                },
                {
                    'xref': 'x',
                    'yref': 'y',
                    'x': RANGE[0],
                    'y': float(RANGE[1])/2,
                    'sizex': RANGE[1] - RANGE[0],
                    'sizey': 0.25*(RANGE[1] - RANGE[0]),
                    'layer': 'below',
                    'source': 'data:image/png;base64,{}'.format(img_energ)
                },
                {
                    'xref': 'x',
                    'yref': 'y',
                    'x': RANGE[0],
                    'y': float(RANGE[1])/4,
                    'sizex': RANGE[1] - RANGE[0],
                    'sizey': 0.25*(RANGE[1] - RANGE[0]),
                    'layer': 'below',
                    'source': 'data:image/png;base64,{}'.format(img_phase)
                }],
            )
        }
            

def recap_extract(dff, path_out_proc):
    safe = dff.VAR_VALUE[dff['VAR_NAME']=='ID'].values[0]
    sat_img = safe[0:2]
    if sat_img == 'S1':
        sat_img = 'S1'
    elif sat_img == 'RS2':
        sat_img='RS2'
    else:
        sat_img = 'WRF'
    path_img = path_out_proc+sat_img+'/plots/'+safe+'/recap_extractions_'+safe+'.png'
    img = base64.b64encode(open(path_img, 'rb').read())
    return {
            'data': [],
            'layout': go.Layout(
                
                xaxis = {
                    'showgrid': False,
                    'range': RANGE
                },
                yaxis = {
                    'showgrid': False,
                    'range': RANGE,
                    'scaleanchor': 'x',
                    'scaleratio': 1
                },
                height = 600,
                images = [{
                    'xref': 'x',
                    'yref': 'y',
                    'x': RANGE[0],
                    'y': RANGE[1],
                    'sizex': RANGE[1] - RANGE[0],
                    'sizey': RANGE[1] - RANGE[0],
                    'layer': 'below',
                    'source': 'data:image/png;base64,{}'.format(img)
                }],
            )
        }

def avg_profile(dff, path_out_proc):
    safe = dff.VAR_VALUE[dff['VAR_NAME']=='ID'].values[0]
    sat_img = safe[0:2]
    if sat_img == 'S1':
        sat_img = 'S1'
    elif sat_img == 'RS2':
        sat_img='RS2'
    else:
        sat_img = 'WRF'
    path_img = path_out_proc+sat_img+'/plots/'+safe+'/radial_profile_comp_chavas_'+safe+'.png'
    img = base64.b64encode(open(path_img, 'rb').read())
    return {
            'data': [],
            'layout': go.Layout(
                
                xaxis = {
                    'showgrid': False,
                    'range': RANGE
                },
                yaxis = {
                    'showgrid': False,
                    'range': RANGE,
                    'scaleanchor': 'x',
                    'scaleratio': 1
                },
                height = 600,
                images = [{
                    'xref': 'x',
                    'yref': 'y',
                    'x': RANGE[0],
                    'y': RANGE[1],
                    'sizex': RANGE[1] - RANGE[0],
                    'sizey': RANGE[1] - RANGE[0],
                    'layer': 'below',
                    'source': 'data:image/png;base64,{}'.format(img)
                }],
            )
        }

@app.callback(
    Output('image-snap','figure'),
    [Input('main-graphic', 'clickData')])
def update_snap(clickData):
    print clickData['points'][0]['customdata']
    dff = data[data['VAR_ID']==clickData['points'][0]['customdata']]
    return create_snap(dff,path_out_proc)

@app.callback(
    Output('bt-info','figure'),
    [Input('main-graphic', 'clickData')])
def update_bt(clickData):
    print clickData['points'][0]['customdata']
    dff = data[data['VAR_ID']==clickData['points'][0]['customdata']]
    return create_bt_recap(dff,path_out_proc)


@app.callback(
    Output('subplot-1','figure'),
    [Input('main-graphic', 'clickData')])
def update_decomp(clickData):
    print clickData['points'][0]['customdata']
    dff = data[data['VAR_ID']==clickData['points'][0]['customdata']]
    return avg_profile(dff,path_out_proc)

@app.callback(
    Output('subplot-2','figure'),
    [Input('main-graphic', 'clickData')])
def update_recap(clickData):
    print clickData['points'][0]['customdata']
    dff = data[data['VAR_ID']==clickData['points'][0]['customdata']]
    return recap_extract(dff,path_out_proc)


@app.callback(
    Output('img-snap-title','children'),
    [Input('main-graphic', 'clickData')])
def update_snap_title(clickData):
    print clickData['points'][0]['customdata']
    dff = data[data['VAR_ID']==clickData['points'][0]['customdata']]
    safe = dff.VAR_VALUE[dff['VAR_NAME']=='ID'].values[0]
    return safe
#
#def create_subscatter(dff,xaxislabel,yaxislabel):
#    return {
#        'data': [go.Scatter(
#            x=dff[dff['VAR_LONG_NAME'] == xaxislabel]['VAR_VALUE'],
#            y=dff[dff['VAR_LONG_NAME'] == yaxislabel]['VAR_VALUE'],
#            text=dff[dff['VAR_LONG_NAME'] == yaxislabel]['VAR_ID'],
#            customdata=dff[dff['VAR_LONG_NAME'] == yaxislabel]['VAR_ID'],
#            mode='markers',
#            marker={
#                'color': 'darkorange',
#                'size': 15,
#                'opacity': 0.5,
#                'line': {'width': 2, 'color': 'rgb('+','.join([str(i) for i in np.array(mpl.colors.to_rgb('maroon'))*255])+')'}
#            }
#        )],
#        'layout': go.Layout(
#            xaxis={
#                'title': xaxislabel,
#            },
#            yaxis={
#                'title': yaxislabel,
#            },
#            margin={'l': 40, 'b': 40, 't': 10, 'r': 0},
#        )
#    }
#
#
#@app.callback(
#    Output('subplot-1','figure'),
#    [Input('subplot-1-make','n_clicks'),
#     Input('xaxis-column-sub1','value'),
#     Input('yaxis-column-sub1','value')],
#    [State('main-graphic','selectedData')])
#def update_sub1(make,xaxislabel1,yaxislabel1,selectedData):
#    safes = [p['customdata'] for p in selectedData['points']]
#    dff = data.iloc[np.hstack([np.where([data['VAR_ID']==i]) for i in safes])[1]]
#    return create_subscatter(dff,xaxislabel1,yaxislabel1)
#
#@app.callback(
#    Output('subplot-2','figure'),
#    [Input('subplot-2-make','n_clicks'),
#     Input('xaxis-column-sub2','value'),
#     Input('yaxis-column-sub2','value')],
#    [State('main-graphic','selectedData'),])
#def update_sub2(make,xaxislabel2,yaxislabel2,selectedData):
#    safes = [p['customdata'] for p in selectedData['points']]
#    dff = data.iloc[np.hstack([np.where([data['VAR_ID']==i]) for i in safes])[1]]
#    return create_subscatter(dff,xaxislabel2,yaxislabel2)
#



#@app.callback(
#    Output('image-snap','figure'),
#    [Input('subplot-1', 'clickData')])
#def update_snap_s1(clickData):
#    print clickData['points'][0]['customdata']
#    dff = data[data['VAR_ID']==clickData['points'][0]['customdata']]
#    return create_snap(dff,path_out_proc)
#
#@app.callback(
#    Output('bt-info','figure'),
#    [Input('subplot-1', 'clickData')])
#def update_bt_s1(clickData):
#    print clickData['points'][0]['customdata']
#    dff = data[data['VAR_ID']==clickData['points'][0]['customdata']]
#    return create_bt_recap(dff,path_out_proc)
#
#@app.callback(
#    Output('img-snap-title','children'),
#    [Input('subplot-1', 'clickData')])
#def update_snap_title_s1(clickData):
#    print clickData['points'][0]['customdata']
#    dff = data[data['VAR_ID']==clickData['points'][0]['customdata']]
#    safe = dff.VAR_VALUE[dff['VAR_NAME']=='ID'].values[0]
#    
#    return safe
#
#
#
#@app.callback(
#    Output('image-snap','figure'),
#    [Input('subplot-2', 'clickData')])
#def update_snap_s2(clickData):
#    print clickData['points'][0]['customdata']
#    dff = data[data['VAR_ID']==clickData['points'][0]['customdata']]
#    return create_snap(dff,path_out_proc)
#
#@app.callback(
#    Output('bt-info','figure'),
#    [Input('subplot-2', 'clickData')])
#def update_bt_s2(clickData):
#    print clickData['points'][0]['customdata']
#    dff = data[data['VAR_ID']==clickData['points'][0]['customdata']]
#    return create_bt_recap(dff,path_out_proc)
#
#@app.callback(
#    Output('img-snap-title','children'),
#    [Input('subplot-2', 'clickData')])
#def update_snap_title_s2(clickData):
#    print clickData['points'][0]['customdata']
#    dff = data[data['VAR_ID']==clickData['points'][0]['customdata']]
#    safe = dff.VAR_VALUE[dff['VAR_NAME']=='ID'].values[0]
#    
#    return safe


if __name__ == '__main__':
    app.run_server(debug=True)
