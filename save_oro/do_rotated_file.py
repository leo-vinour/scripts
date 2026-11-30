import numpy as np
#import matplotlib.pyplot as plt
import pandas as pd
import xarray as xr
import pyproj
import re

import os
from tqdm.auto import tqdm

import sys
sys.path.append('/home1/datahome/amouche/PythonTool/atcf')
import atcf
import pdb

from cyclone_sar_v1 import *
from prep_dataframe import *


def do_rotated_file_func(cyclone_idx):

    # ================================================
    # Define Path
    # ================================================

    # data_path = "/home/amouche/data/cyclobs/ll_gd/"
    data_path = "/home/datawork-cersat-public/cache/public/ftp/project/sarwing/"
    # track_path = "/home/amouche/data/best-tracks-atcf-merge/"
    track_path = "/home/datawork-cersat-public/cache/project/hurricanes/analysis/best-tracks-atcf-merge/"
    # eyes_path = "/home/amouche/data/cyclobs/rotated_files/in/"
    eyes_path = "/home1/datahome/amouche/CyclObs/rotation/in/"
    # datalist_path = "/home/amouche/data/cyclobs/rotated_files/in/"
    datalist_path = "/home1/datahome/amouche/CyclObs/rotation/in/"
    # res_path = "/home/amouche/data/cyclobs/rotated_files/out/"
    res_path = "/home/datawork-cersat-public/project/shoc/CyclObs/rotation/out/rotated_files/"
    #res_path="/home/datawork-cersat-public/project/shoc/CyclObs/rotation/out/tmp/"
    #/home1/datahome/amouche/CyclObs/rotation/out/"

    # ===============================================
    # Build a dataframe for TC eye
    # ===============================================

    eye_file = "listing_eye_positions_S1+RS2.txt"
    #eye_file = "listing_eye_positions_S1+RS2_manual_update.txt"
    df_eye = pd.read_csv(os.path.join(eyes_path, eye_file), sep = "|", header=None)
    df_eye.columns = ["file", "name", "lon", "lat"]
    df_eye["lon"] = df_eye["lon"].map(lambda x: float(re.findall(r"[-+]?\d*\.\d+|\d+", x)[0]))
    df_eye["lat"] = df_eye["lat"].map(lambda x: float(re.findall(r"[-+]?\d*\.\d+|\d+", x)[0]))


    # ================================================
    # Build the dataframe based on CyclObs dataset
    # ================================================

    # Load CyclObs dataset
    df = pd.read_csv(datalist_path+'cyclones_SAR.csv', keep_default_na = False)
    #df = pd.read_csv(datalist_path+'surigae.csv', keep_default_na = False)
    n = df.shape[0]

    conditions = [
        ((df['vmax (m/s)'] >= 0) & (df['vmax (m/s)'] <= 17)),
        ((df['vmax (m/s)'] > 17) & (df['vmax (m/s)'] <= 32)),
        ((df['vmax (m/s)'] > 32) & (df['vmax (m/s)'] <= 42)),
        ((df['vmax (m/s)'] > 42) & (df['vmax (m/s)'] <= 49)),
        ((df['vmax (m/s)'] > 49) & (df['vmax (m/s)'] <= 58)),
        ((df['vmax (m/s)'] > 58) & (df['vmax (m/s)'] <= 69)),
        (df['vmax (m/s)'] > 69)]

    # Include the current TC category to the dataframe
    values = ['dep','storm', 'cat-1', 'cat-2', 'cat-3', 'cat-4', 'cat-5']
    df['current_category'] = np.select(conditions, values)

    # Include other information 
    df['sar_local_path'] = df['data_url'].map(lambda x : data_path + str.split(x,'sarwing_datarmor')[1])
    df['filename'] = df['data_url'].map(lambda x : os.path.basename(x))
    df['atcf_file'] = df['sid'].map(lambda x : os.path.join(track_path, 'b'+ x +'.dat'))
    df['reference'] = df['data_url'].map(lambda x: os.path.normpath(x).split(os.path.sep)[-4])
    df['cyclone_center'] = df.index.map(lambda x: cyclone_eye(df,df_eye,x))
    df['track_point'] = df['track_point'].map(lambda x: get_track_point(x))

    # Drop useless information
    n = df.shape[0]
    df = df.drop(columns = ["mission", "instrument", "instrument_short", "cyclone_start_date", "cyclone_stop_date"])
    #pdb.set_trace()


    # Processing Parameters
    size=500;step=1
    # cyclone_index=0

    save_netcdf(res_path, df, cyclone_idx, size, step, rotation_point = 'cyclone_center', interp_method =  'nearest')


if __name__ =='__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Program for rotating images')
    parser.add_argument('--verbose',action='store_true',default=False)
    parser.add_argument('--input',default=None,required=True,type=int)

    args = parser.parse_args()
    do_rotated_file_func(args.input)
