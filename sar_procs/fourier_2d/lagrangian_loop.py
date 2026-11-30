#!/usr/bin/env python
# coding: utf-8

# In[1]:


#!/usr/bin/env python
# coding: utf-8

# In[ ]:

import numpy as np
import subprocess
import os
import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/sar_procs/fcts/')
from fcts_wrf_proc import open_WRF_file
from fcts_file_proc import open_netcdf_to_dict,generate_output_file_netcdf
from fcts_image_proc import interp_field_list, tracer_tracking
from fcts_sig_proc import haversine
from fcts_plot import make_colorbar

import scipy.interpolate as interp
import matplotlib.pyplot as plt
import matplotlib as mpl
import datetime

path_wrf = '/home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/LANE/outputs_frc_wrf/'
fl_wrf = subprocess.check_output('ls '+path_wrf+'wrfout_d03_concat_*_all.nc',shell=True).decode().split('\n')[0]

path_wrf_pol = '/home/datawork-cersat-public/project/shoc/data/inflow_from_bessel/wrf/outputs/'
list_out = subprocess.check_output('ls '+path_wrf_pol+'*.nc',shell=True).decode().split('\n')[0:-1]


for t in range(20,len(list_out),5):
    img = list_out[t]
    
    dt_ch = datetime.datetime.strptime('20'+img.split('/')[-1].split('_')[-1].split('.nc')[0],'%Y%m%dt%H%M%S')
    
    wrf_dict = open_netcdf_to_dict(img,print_b=False)
    
    lon = wrf_dict['LON_POL']
    lat = wrf_dict['LAT_POL']
    alpha_wn = wrf_dict['INFLOW_ANGLE_POL']
    uu = wrf_dict['U_POL_from_streaks']
    vv = wrf_dict['V_POL_from_streaks']
    uu_sp = wrf_dict['U_POL']
    vv_sp = wrf_dict['V_POL']
    ws = wrf_dict['WINDSPD']
    
    uu_sp.mask = uu_sp*0
    vv_sp.mask = vv_sp*0
    
    uu.mask = ws.mask
    uu.mask[uu>1000] = 1
    vv.mask = ws.mask
    vv.mask[vv>1000] = 1
    
    x=np.arange(np.min(lon),np.max(lon),(np.max(lon)-np.min(lon))/(1000-1))
    y=np.arange(np.min(lat),np.max(lat),(np.max(lat)-np.min(lat))/(1000-1))
    
    radmax = np.array([np.max(np.where(ws[:,k].mask==False)[0]) for k in range(0,np.shape(ws)[1])]).min()
    
    [x , y]=np.meshgrid(x,y)
    
    [u,v,us,vs,wsc]=interp_field_list(lon,lat,[uu,vv,uu_sp,vv_sp,ws],x,y)        

    ID_r,ID_az = np.concatenate([np.array([0,20])+k for k in range(20,180,40)]),np.arange(0,360,45)
    ID_grps = np.array(np.meshgrid(np.concatenate([np.array([0,20])*0+k for k in range(0,len(range(20,180,40)))]),np.arange(0,360,45))).sum(axis=0)
    IDs_r,IDs_az = np.meshgrid(ID_r,ID_az)
    cluster = [lon[IDs_r,IDs_az],lat[IDs_r,IDs_az]]
    #np.meshgrid(np.linspace(-150.7,-150.5,5),np.linspace(14.5,14.7,5))
    xss = cluster[0].ravel()
    yss = cluster[1].ravel()
    xks,yks = IDs_r.ravel(),IDs_az.ravel()
    
    tracers = []
    dt = 10
    dh=3
    output_dir = '/'.join(path_wrf_pol.split('/')[0:-2])+'/'+img.split('/')[-1].split('_')[-1].split('.nc')[0]+'/'
    file_name = img.split('/')[-1].split('_')[-1].split('.nc')[0]
    short_name = 'trajs_lagrangien'
    fl = output_dir+short_name+'_'+file_name+'.nc'
    redo=1
    if (os.path.isfile(fl)&(redo==False)):
        dct_trajs = open_netcdf_to_dict(fl)
        time_vct,lons_trs,lats_trs = dct_trajs['t_vect'],dct_trajs['tra_x'],dct_trajs['tra_y']
    else:
        for k in range(0,len(xss)):
            print(k)
            tracers.append(tracer_tracking(x,y,lon,lat,u*wsc,v*wsc,ws,lon_start=xss[k],lat_start=yss[k],order=2,dt=dt,dh=dh))
    
        time_vct = np.arange(0,dh*3600,dt)
        lons_trs = np.array([tracers[k]['lons_tr'] for k in range(0,len(tracers))]).squeeze()
        lats_trs = np.array([tracers[k]['lats_tr'] for k in range(0,len(tracers))]).squeeze()
    
        dict_data = {'t_vect':time_vct,'tra_x':lons_trs,'tra_y':lats_trs,'ids_cls':ID_grps.ravel()}
    
        generate_output_file_netcdf(dict_data,output_dir,file_name,short_name)
    
    fig,ax = plt.subplots(figsize=(10,10))
    ax.pcolormesh(x,y,wsc,cmap='Greys')
    stp1=60
    stp2=30
    #st = ax.quiver(x[::stp1,::stp2],y[::stp1,::stp2],u[::stp1,::stp2],v[::stp1,::stp2],color='k',label='streaks')
    #sp = ax.quiver(x[::stp1,::stp2],y[::stp1,::stp2],us[::stp1,::stp2],vs[::stp1,::stp2],color='b',label='WN spiral')
    sps = ax.streamplot(x,y,us,vs,color='b',linewidth=2.,
                        start_points=np.array([lon[radmax,[0,90,180,270]],lat[radmax,[0,90,180,270]]]).transpose(),
                        zorder=10)
    sts = ax.streamplot(x,y,u,v,color=[0,0,0,0.4],zorder=10)
    
    cmap = mpl.cm.get_cmap('Reds')
    colors = [cmap(q) for q in np.linspace(0,1,len(lons_trs))]
    labels = [str(xx) for xx in xss]
    for tr in range(0,len(lons_trs)):
        tra = ax.plot(lons_trs[tr],lats_trs[tr],lw=2.,c=colors[tr])
        ax.plot(lons_trs[tr][::int(3600/dt)],lats_trs[tr][::int(3600/dt)],
                marker='o',mec='k',mew=0.5,ls='',c=colors[tr])
    
    ax.legend([sps.lines,sts.lines,tra],['WN spirals','WRF stream','tracers'],loc='upper left')
    ax.legend(loc='upper right')
    ax.set_xlim((lon.min(),lon.max()))
    ax.set_ylim((lat.min(),lat.max()))
    ax.grid(True)
    fig.savefig('/'.join(path_wrf_pol.split('/')[0:-2])+'/'+img.split('/')[-1].split('_')[-1].split('.nc')[0]+'/'+'cmp_dirs_tracers'+str(dt)+'.png',dpi=200)
    
    dtp=12
    for tt in range(0,len(lons_trs[0]),dtp):
        if len(np.where(np.isnan(np.array([lons_trs[tr][tt] for tr in range(0,len(lons_trs))]))==False)[0])>0:
            fig,ax = plt.subplots(figsize=(10,10))
            ax.set_title('t='+str(tt)+'s')
            ax.pcolormesh(x,y,wsc,cmap='Greys')
            stp1=60
            stp2=30
            #st = ax.quiver(x[::stp1,::stp2],y[::stp1,::stp2],u[::stp1,::stp2],v[::stp1,::stp2],color='k',label='streaks')
            #sp = ax.quiver(x[::stp1,::stp2],y[::stp1,::stp2],us[::stp1,::stp2],vs[::stp1,::stp2],color='b',label='WN spiral')
            sps = ax.streamplot(x,y,us,vs,color='b',linewidth=2.,
                                start_points=np.array([lon[radmax,[0,90,180,270]],lat[radmax,[0,90,180,270]]]).transpose(),
                                zorder=10)
            sts = ax.streamplot(x,y,u,v,color=[0,0,0,0.4],zorder=10)
    
            cmap = mpl.cm.get_cmap('Reds')
            colors = [cmap(q) for q in np.linspace(0,1,len(lons_trs))]
            labels = [str(xx) for xx in xss]
            for tr in range(0,len(lons_trs)):
                tra = ax.plot(lons_trs[tr][0:tt],lats_trs[tr][0:tt],lw=0.5,c=colors[tr])
                tra = ax.plot(lons_trs[tr][tt],lats_trs[tr][tt],'o',c=colors[tr])
            ax.legend([sps.lines,sts.lines,tra],['WN spirals','WRF stream','tracers'],loc='upper left')
            ax.legend(loc='upper right')
            ax.set_xlim((lon.min(),lon.max()))
            ax.set_ylim((lat.min(),lat.max()))
            ax.grid(True)
            path_fig = '/'.join(path_wrf_pol.split('/')[0:-2])+'/'+img.split('/')[-1].split('_')[-1].split('.nc')[0]+'/time_evol_tracers/'
            if not os.path.isdir(path_fig):
                os.system('mkdir -p '+path_fig)
            fig.savefig(path_fig+'%003d' %(tt/dtp)+'_cluster.png',dpi=50)
            plt.close(fig)
    
    lons_az = np.array([lons_trs[np.where(ID_grps.ravel()==idk)] for idk in list(set(ID_grps.ravel()))]).transpose((2,0,1))
    lats_az = np.array([lats_trs[np.where(ID_grps.ravel()==idk)] for idk in list(set(ID_grps.ravel()))]).transpose((2,0,1))
    
    lons_tt_az = lons_az [0,0]
    lats_tt_az = lats_az [0,0]
    
    tstp=60
    short_name = 'alphas_clusters'
    fl = output_dir+short_name+'_'+file_name+'.nc'
    redo=1
    if (os.path.isfile(fl)&(redo==False)):
        dct_trajs = open_netcdf_to_dict(fl)
        alphas_cls,alpha_wn_cls = dct_trajs['alpha_clusters'],dct_trajs['alpha_wn_clusters']
    else:
        alphas_cls = np.zeros((int(np.shape(lons_az)[0]/tstp),np.shape(lons_az)[1],np.shape(lons_az)[2]-1))
        alpha_wn_cls = np.zeros((int(np.shape(lons_az)[0]/tstp),np.shape(lons_az)[1],np.shape(lons_az)[2]-1))
        for tt in range(0,len(lons_az),tstp):
            if tt%100==0:
                print(tt)
            for cl in range(0,len(lons_az[0])):
                lns_k,lts_k = lons_az[tt,cl],lats_az[tt,cl]
                dists = np.array([(lon-lns_k[k])**2+(lat-lts_k[k])**2 for k in range(0,len(lns_k))])
                ik = np.array([np.unravel_index(dists[k].argmin(), dists[k].shape) for k in range(0,len(dists))])
                alpha_cls = np.arctan((ik[1::,0]-ik[0:-1,0])**2/(2*ik[1::,0]**2*(1-np.cos((ik[1::,1]-ik[0:-1,1])*np.pi/180.))))*180/np.pi
                alphas_cls[int(tt/tstp),cl] = alpha_cls
                alpha_wn_cls[int(tt/tstp),cl] = alpha_wn[ik[0:-1,0],ik[0:-1,1]]
        dct_alphas = {'alpha_clusters':alphas_cls,'alpha_wn_clusters':alpha_wn_cls}
        generate_output_file_netcdf(dct_alphas,output_dir,file_name,short_name)
    
    fig,ax = plt.subplots()
    ax.plot(time_vct[::tstp]/3600,np.nanmedian(np.nanmedian(alphas_cls,axis=1),axis=1)-np.nanmedian(np.nanmedian(alpha_wn_cls,axis=1),axis=1))
    [ax.plot(time_vct[::tstp]/3600,(np.nanmean(alphas_cls,axis=2)-np.nanmean(alpha_wn_cls,axis=2))[:,k],lw=0.5,alpha=0.5,c='k')for k in range(0,len(alphas_cls[0]))]
    ax.grid(True)
    ax.set_xlabel('Time (h)')
    ax.set_ylabel('$\\alpha_{clusters}-\\alpha_{WNs}$')
    
    alpha_diff = np.nanmean(alphas_cls,axis=2)-np.nanmean(alpha_wn_cls,axis=2)
    inds_mindiff = np.array([np.where((alpha_diff[1::,k]<0)&(alpha_diff[0:-1,k]>=0))[0] for k in range(0,len(alphas_cls[0]))])
    
    ID_r_i,ID_az_i = np.concatenate([np.arange(0,20,4) for k in range(20,180,40)]),np.arange(0,360,30)
    IDs_r_i,IDs_az_i = np.meshgrid(ID_r,ID_az)
    
    ik_mindiff = np.zeros(len(inds_mindiff))
    for ik in range(0,len(inds_mindiff)):
        if len(inds_mindiff[ik])>0:
            ik_mindiff[ik] = inds_mindiff[ik].min()
    ik_mindiff = ik_mindiff.astype(np.int)
    
    fig,ax = plt.subplots(figsize=(10,10))
    ax.pcolormesh(x,y,wsc,cmap='Greys')
    stp1=60
    stp2=30
    #st = ax.quiver(x[::stp1,::stp2],y[::stp1,::stp2],u[::stp1,::stp2],v[::stp1,::stp2],color='k',label='streaks')
    #sp = ax.quiver(x[::stp1,::stp2],y[::stp1,::stp2],us[::stp1,::stp2],vs[::stp1,::stp2],color='b',label='WN spiral')
    sps = ax.streamplot(x,y,us,vs,color='b',linewidth=2.,
                        start_points=np.array([lon[radmax,[0,90,180,270]],lat[radmax,[0,90,180,270]]]).transpose(),
                        zorder=10)
    sts = ax.streamplot(x,y,u,v,color=[0,0,0,0.4],zorder=10)
    
    cmap = mpl.cm.get_cmap('Reds')
    labels = [str(xx) for xx in xss]
    
    colors = [cmap(q) for q in np.linspace(0,1,len(ik_mindiff))]
    for ik in range(0,len(ik_mindiff)):
        [t0] = ax.plot(lons_az[0,ik],lats_az[0,ik],
                marker='o',mec='k',mew=0.5,ls='',c=colors[ik])
        [tf] = ax.plot(lons_az[::tstp][ik_mindiff[ik],ik],lats_az[::tstp][ik_mindiff[ik],ik],
                marker='^',mec='k',mew=0.5,ms=10,ls='',c=colors[ik])
        [ax.plot(lons_az[::tstp][0:ik_mindiff[ik],ik,kk],lats_az[::tstp][0:ik_mindiff[ik],ik,kk],
                lw=0.5,c=colors[ik]) for kk in range(0,len(lons_az[0,0]))]
    
    ax.legend([sps.lines,sts.lines,t0,tf],['WN spirals','WRF stream','t=0','t=$t_{fit}$'],loc='upper left')
    ax.set_xlim((lon.min(),lon.max()))
    ax.set_ylim((lat.min(),lat.max()))
    ax.grid(True)
    fig.savefig('/'.join(path_wrf_pol.split('/')[0:-2])+'/'+img.split('/')[-1].split('_')[-1].split('.nc')[0]+'/'+'tracers_fit_wns'+str(dt)+'.png',dpi=200)
    
    time_fit = np.array([(time_vct[::tstp]/3600)[ik] for ik in ik_mindiff])
    
    lons_fit,lats_fit,lons_0,lats_0 = np.zeros(len(time_fit)),np.zeros(len(time_fit)),np.zeros(len(time_fit)),np.zeros(len(time_fit))
    for ik in range(0,len(ik_mindiff)):
        lons_0[ik] = lons_az[::tstp][0,ik,0]
        lats_0[ik] = lats_az[::tstp][0,ik,0]
        lons_fit[ik] = lons_az[::tstp][ik_mindiff[ik],ik,0]
        lats_fit[ik] = lats_az[::tstp][ik_mindiff[ik],ik,0]
    rmax = haversine(lon[0,0],lat[0,0],lon[ws.mean(axis=1).argmax()],lat[ws.mean(axis=1).argmax()]).mean()
    radius,azim = wrf_dict['RADIUS'],wrf_dict['AZIMUTH']
    dists = np.array([(lon-lons_fit[k])**2+(lat-lats_fit[k])**2 for k in range(0,len(lons_fit))])
    ik = np.array([np.unravel_index(dists[k].argmin(), dists[k].shape) for k in range(0,len(dists))])
    rads_fit,azims_fit = radius[ik[:,0],ik[:,1]]/rmax,azim[ik[:,0],ik[:,1]]
    
    fig,ax = plt.subplots(figsize=(8,7))
    ax.pcolormesh(x,y,wsc,cmap='Greys')
    [ax.plot(lons_az[::tstp][0:ik_mindiff[ik]+1,ik,0],lats_az[::tstp][0:ik_mindiff[ik]+1,ik,0],'--k',lw=0.5) for ik in range(0,len(ik_mindiff))]
    sc = ax.scatter(lons_fit,lats_fit,c=time_fit,cmap='Reds')
    cbar = make_colorbar(sc,ax,label='$T_{fit}$ (h)')
    ax.set_xlim((lon.min(),lon.max()))
    ax.set_ylim((lat.min(),lat.max()))
    ax.grid(True)
    fig.tight_layout()
    fig.savefig('/'.join(path_wrf_pol.split('/')[0:-2])+'/'+img.split('/')[-1].split('_')[-1].split('.nc')[0]+'/'+'tracers_fit_traj'+str(dt)+'.png',dpi=200)
    plt.close(fig)
    
    dates = np.repeat(dt_ch.strftime('%Y%m%d_%H%M%S'),len(time_fit)).astype('S20')
    vmaxs = time_fit*0+wrf_dict['VMAX']
    rmaxs = time_fit*0+wrf_dict['RMAX']
    intrs = time_fit*0+wrf_dict['INT_RATE']
    vtrns = time_fit*0+wrf_dict['V_T']
    
    dct_out = {'dates': dates,'vmaxs':vmaxs,'rmaxs':rmaxs,'int_rates':intrs,'vtrns':vtrns,'fit_radii':rads_fit,\
               'fit_azims':azims_fit,'fit_times':time_fit}
    
    
    generate_output_file_netcdf(dct_out,output_dir,file_name,'fitting_times')

