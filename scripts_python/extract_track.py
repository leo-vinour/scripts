import copy
import subprocess
import numpy as np
import datetime
import netCDF4 as nc4

def extract_track(cycname,date=[],path_bt='/home/datawork-cersat-public/archive/provider/noaa/mirrors/ftp.emc.ncep.noaa.gov/wd20vxt/hwrf-init/decks/'):
    path = path_bt
    print(cycname+'; '+str(date)+'; '+path_bt)
    if cycname[0]=='b':
        track_file = path+cycname+'.dat'
    else:
        cmd = "bash -c 'comm -12 <(awk \"/"+cycname+ \
                "/{print FILENAME;nextfile}\" "+path+"*.dat"+" |sort)'"
        cmd1 = "awk '/"+cycname+"/{print FILENAME;nextfile}\'"+path+"*.dat"
        if date!=[]:
            cmd = cmd[0:-1]+"<(awk \"/"+ \
                str(date.year)+"%02d" %(date.month)+"%02d" %(date.day)+ \
                "/{print FILENAME;nextfile}\" "+path+"*.dat"+" |sort)'"
            cmd1 = "awk '/"+cycname+"/ && /"+str(date.year)+"%02d" %(date.month)+"%02d" %(date.day)+"/{print FILENAME;nextfile}\' "+path+"*.dat"
        print(cmd)
        try:
            track_file = subprocess.check_output(cmd,shell=True).split('\n')[0]
        except:
            track_file = subprocess.check_output(cmd1,shell=True).split('\n')[0]
            
        if track_file=='':
            cmd = "bash -c 'comm -12 <(awk \"/"+cycname+ \
                "/{print FILENAME;nextfile}\" "+path+"*.dat"+" |sort) <(awk \"/"+ \
                str(date.year)+ \
                "/{print FILENAME;nextfile}\" "+path+"*.dat"+" |sort)'"
            print(cmd)
            track_file = subprocess.check_output(cmd,shell=True).split('\n')[0]
    
    if track_file!='':
        if_id = open(track_file,'r')
        records = if_id.readlines()
        if_id.close()
        records_u=[]
        for i in range(0,len(records)):
            if ((records[i].split(',')[11]=='  34')|(records[i].split(',')[11]=='   0')):
                records_u.append(records[i])
        records = records_u
        basin = ''
        time = []
        lat = []
        lon = []
        wind_spd = []
        pres = []
        RMW = []
        R34 = []
        R34_msk = []
        for rcd in records:
            strs = rcd.split(',')
            time_str = strs[2].strip(' ')
            lat_str = strs[6].strip()
            basin = strs[0].strip()
            q1 = strs[13].strip()
            q2 = strs[14].strip()
            q3 = strs[15].strip()
            q4 = strs[16].strip()
    
            r34 = [q1,q2,q3,q4]
            for ii in range(0,len(r34)):
                if r34[ii]!='':
                    r34[ii]=float(r34[ii])
            r34 = np.ma.array(r34)
            r34_msk = np.array([0,0,0,0])
            r34_msk[r34=='']=True
            if len(strs)>19:
                rmw = strs[19].strip()
            else:
                rmw = 0
            if lat_str[-1] == 'N':
                lat_t = float(lat_str[0:-1])*0.1
            else:
                lat_t = float(lat_str[0:-1])*-0.1
            lon_str = strs[7].strip()
            if lon_str[-1] == 'E':
                lon_t = float(lon_str[0:-1])*0.1
            else:
                lon_t = float(lon_str[0:-1])*-0.1
            ws_str = strs[8].strip()
            pmin = strs[9].strip()
            lat.append(copy.deepcopy(lat_t))
            lon.append(copy.deepcopy(lon_t))
            time.append(time_str)
            wind_spd.append(float(ws_str)/1.944)
            RMW.append(float(rmw)*1.852)
            pres.append(float(pmin))
            R34.append(r34)
            R34_msk.append(r34_msk)
        lon = np.array(lon)
        lon[lon>180]=lon[lon>180]-360
        lon = list(lon)
        track = [lon,lat]
        spd = np.ma.array(wind_spd,mask=np.zeros(len(wind_spd)))
        RMW = np.ma.array(RMW,mask=np.zeros(len(wind_spd)))
        pres = np.ma.array(pres,mask=np.zeros(len(wind_spd)))
        R34 = np.ma.asarray(R34)
        R34.mask = R34_msk
    else:
        print('no best track found')
        track = np.ma.array(np.zeros((2,10)),mask=np.zeros((2,10)))
        spd = np.ma.array(np.zeros(10),mask=np.zeros(10))
        pres = np.ma.array(np.zeros(10),mask=np.zeros(10))
        time = np.repeat('2000010100',10)
        basin = 'NONE'
        RMW = np.ma.array(np.zeros(10),mask=np.zeros(10))
        R34 = np.ma.array(np.zeros((10,4)),mask=np.zeros((10,4)))
        

    return np.array(track), spd, pres, time, basin, RMW, R34, track_file

def extract_track_ibtracs(cycname,date,file_bt_ibtracs,ncfl_ibtracs,i_cyc,prefered_agency=None):

    nc = ncfl_ibtracs
    i_cyc=i_cyc[0]
    lon = nc.variables['lon'][i_cyc]
    i_data = np.where(lon.mask==False)
    lon = lon[i_data]
    lon[lon>180]=lon[lon>180]-360
    time_nc = nc.variables['iso_time'][i_cyc][i_data]
    time = np.array([''.join(tt.astype('U16')) for tt in time_nc])
    time_dt = np.array([datetime.datetime.strptime(tt,'%Y-%m-%d %H:%M:%S') for tt in time])
    lat = nc.variables['lat'][i_cyc][i_data]
#    prop = nc.variables['usa_record'][i_cyc][i_data]
    prefs = np.array(['wmo','usa','tokyo','cma','hko','newdelhi','reunion','bom','nadi','wellington'])
    spds = np.ma.array([nc.variables[pref+'_wind'][i_cyc][i_data] for pref in prefs])
    lens = np.array([len(np.where(spd.mask==False)[0]) for spd in spds])
    mskd_t = np.array([spd.mask[np.abs(time_dt-date).argmin()] for spd in spds])
    if prefered_agency != None:
        pref=prefered_agency
    elif not mskd_t[prefs=='usa']:
        pref = 'usa'
    elif len(np.where(mskd_t==False)[0])==0:
        pref = prefs[lens.argmax()]
    else:
        pref = prefs[lens==np.max(lens[mskd_t==False])][0]
    print('extracting IBTrACs for '+pref+' center')
    spd = nc.variables[pref+'_wind'][i_cyc][i_data]/1.944
    pres = nc.variables[pref+'_pres'][i_cyc][i_data]
    basin = ''.join(nc.variables['basin'][i_cyc][i_data][0].astype('U16'))
#    cat = nc.variables['usa_sshs'][i_cyc][i_data]
    R34 = nc.variables['usa_r34'][i_cyc][i_data]*1.852
    RMW = nc.variables['usa_rmw'][i_cyc][i_data]*1.852
    eye_diam = nc.variables['usa_eye'][i_cyc][i_data]*1.852
    trspd = nc.variables['storm_speed'][i_cyc][i_data]/1.944
    storm_dir = (90-nc.variables['storm_dir'][i_cyc][i_data]+360)*np.pi/180
    #basin = IDs[i_cyc][1:3].upper()
    track = [lon,lat]
    track_file = file_bt_ibtracs

    return track, spd, pres, time, basin, RMW, R34, eye_diam, trspd, storm_dir, track_file

def get_ibtracs_data(fl_ibtracs,var_names):
    nc = nc4.Dataset(fl_ibtracs,'r')
    variables = []
    for var_name in var_names:
        var = nc.variables[var_name][:]
        variables.append(var)
    return variables