#!/usr/bin/env python2
# -*- coding: utf-8 -*-

import numpy as np
import colormap
import matplotlib as mpl
import os
from fcts_sig_proc import haversine,harmonize_orientation
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable


#%% general functions


def add_subplot_axes(ax,rect,axisbg='w'):
    fig = plt.gcf()
#     box = ax.get_position()
#     width = box.width
#     height = box.height
#     inax_position  = ax.transAxes.transform(rect[0:2])
#     transFigure = fig.transFigure.inverted()
#     infig_position = transFigure.transform(inax_position)    
#     x = infig_position[0]
#     y = infig_position[1]
#     width *= rect[2]
#     height *= rect[3]  # <= Typo was here
#     #subax = fig.add_axes([x,y,width,height],facecolor=facecolor)  # matplotlib 2.0+
    subax = ax.inset_axes(rect)
    subax.patch.set_facecolor(axisbg)
    x_labelsize = subax.get_xticklabels()[0].get_size()
    y_labelsize = subax.get_yticklabels()[0].get_size()
    x_labelsize *= rect[2]**0.5
    y_labelsize *= rect[3]**0.5
    subax.xaxis.set_tick_params(labelsize=x_labelsize)
    subax.yaxis.set_tick_params(labelsize=y_labelsize)
    return subax

def make_cmap(color_names):
    R = []
    G = []
    B = []
    for col in color_names:
        R.append(mpl.colors.to_rgba(col)[0])
        G.append(mpl.colors.to_rgba(col)[1])
        B.append(mpl.colors.to_rgba(col)[2])
    dict_colors = {'red':R,'green':G,'blue':B}
    c = colormap.Colormap()
    cmap = c.cmap(dict_colors)
    return cmap

def make_colorbar(mappable,ax,label='',kwargs_for_cax={'side':'right','size':"2%",'pad':0.05},kwargs_for_cbar={'orientation':'vertical'}):
    last_axes = plt.gca()
    fig = ax.figure
    divider = make_axes_locatable(ax)
    cax = divider.append_axes(kwargs_for_cax['side'],size=kwargs_for_cax['size'],pad=kwargs_for_cax['pad'])
    cbar = fig.colorbar(mappable, cax=cax,**kwargs_for_cbar)
    if label!='':
        cbar.set_label(label)
    plt.sca(last_axes)
    return cbar

def plot_wns_fourier(lon_eye,lat_eye,lon_pol,lat_pol,windspd_pol_cmpnts,windspd_pol,powers_rad,angles_rad,radius,azim,outpath,outname,nb_comps_rq):
    cm_cyc = make_cmap(['k','darkslategrey','teal','darkturquoise', 'turquoise','paleturquoise','lightcyan','azure','ivory','gold','darkorange','orangered','firebrick','m','magenta'])


    i_rmaxwnd = np.mean(windspd_pol,axis=1).argmax()

    if not os.path.isdir(os.path.join(outpath,'plots')):
        os.makedirs(os.path.join(outpath,'plots'))
        
    windspd_pol_cmpnts_nomsk = []
    windspd_pol_cmpnts_msk = []
    for ii in range(0,len(windspd_pol_cmpnts)):
        windspd_pol_cmpnts_ii = np.ma.array(windspd_pol_cmpnts[ii].copy())
        windspd_pol_cmpnts_msk_ii = np.ma.array(windspd_pol_cmpnts[ii].copy())
        windspd_pol_cmpnts_msk_ii.mask = windspd_pol.mask
        windspd_pol_cmpnts_nomsk.append(np.real(windspd_pol_cmpnts_ii))
        windspd_pol_cmpnts_msk.append(np.real(windspd_pol_cmpnts_msk_ii))

    windspd_pol_cmpnts = 2*np.ma.array(windspd_pol_cmpnts_nomsk)[0:nb_comps_rq+1]

    RAD = haversine(lon_eye,lat_eye,lon_pol,lat_pol)
    AZ = np.tile(azim,(len(radius),1))-np.where(lon_pol==np.max(lon_pol))[1][0]
    rimw = RAD[int(np.mean(np.argmax(windspd_pol_cmpnts_nomsk[0],axis=0)))]
    x_ct = RAD/rimw*np.cos(AZ*np.pi/180.)
    y_ct = RAD/rimw*np.sin(AZ*np.pi/180.)

    lim_rad = 4
    if len(np.where((x_ct > lim_rad) & (y_ct > lim_rad))[0])>0:
        r_ext,a_ext = np.where((x_ct > lim_rad) & (y_ct > lim_rad))
        windspd_pol.mask[r_ext,a_ext]=True
        windspd_pol_cmpnts[:,r_ext,a_ext]=True
    fig, ax = plt.subplots(figsize=(20,10),sharex=True,sharey=True)
    plt.axis('off')
    gs = mpl.gridspec.GridSpec(nrows=2, ncols=4)
    ax0 = fig.add_subplot(gs[0:1,0:1])
    ax0.set_title('Original Wind Field')
    wndfield = ax0.contourf(x_ct,y_ct,windspd_pol,int(np.floor((np.max(windspd_pol)-np.min(windspd_pol)))),cmap=cm_cyc,zorder=1)
    ax0.contour(x_ct,y_ct,windspd_pol,10,colors='dimgrey',linewidths=0.2,zorder=2)
    ax0.arrow(0,0,x_ct[i_rmaxwnd,0],y_ct[i_rmaxwnd,0],head_width=0.4,head_length=1.,facecolor='k')
    circle = mpl.patches.Circle((0,0),1,ls='--',lw=2,color='k',fill=False)
    ax0.add_patch(circle)
    for i in range(1,lim_rad):
        circle = mpl.patches.Circle((0,0),i+1,ls='--',lw=1,color='k',fill=False)
        ax0.add_patch(circle)

    ax0.set_xlabel('Radius/RMW')
    ax0.set_ylabel('Radius/RMW')
    plt.axis('equal')
    divider = make_axes_locatable(ax0)
    cax = divider.append_axes("right", size = "2%", pad=0.1)
    ticks_cbar = np.linspace(np.min(windspd_pol),np.max(windspd_pol),5)
    cbar = mpl.colorbar.Colorbar(cax,wndfield,ticks=ticks_cbar)
    #cbar.set_ticklabels(['%.2f' %(ii) for ii in windvals])
    cbar.ax.set_ylabel('Wind Speed (m/s)')
    ax0.set_xlim(left=-lim_rad,right=lim_rad)
    ax0.set_ylim(bottom=-lim_rad,top=lim_rad)

    inds_plots = [1,2,3,4,5,6,7]
    for ii in [0,1,2,3,4,5,6]:
        ax = fig.add_subplot(gs[inds_plots[ii]])
        ax.set_title('Wave Number '+'%1d' %(ii))
        pcol = ax.pcolormesh(x_ct,y_ct,windspd_pol_cmpnts_nomsk[ii],cmap=cm_cyc,zorder=0)
        ax.contour(x_ct,y_ct,windspd_pol_cmpnts_nomsk[ii],10,colors='k',linewidths=0.2,zorder=2)
        if ii>0:
            ax.contour(x_ct,y_ct,windspd_pol_cmpnts_nomsk[ii],levels=[0.],colors='k',linewidths=1,zorder=3)
        ax.annotate('Mean percentage of \nexplained variance \nfor r>RMW : '+'%.2f' \
                    %(np.ma.mean([powers_rad[jj,ii]/np.ma.sum(powers_rad[jj])*100 for jj in range(0,len(powers_rad))])),xy=(0.96, 0.96), \
                    xycoords='axes fraction',ha='right',va='top',bbox=dict(fc='white',alpha=0.8))
        ax.arrow(0,0,x_ct[i_rmaxwnd,0],y_ct[i_rmaxwnd,0],head_width=0.4,head_length=1.,facecolor='k')
        circle = mpl.patches.Circle((0,0),1,ls='--',lw=2,color='k',fill=False)
        ax.add_patch(circle)
        for i in range(1,lim_rad):
            circle = mpl.patches.Circle((0,0),i+1,ls='--',lw=1,color='k',fill=False)
            ax.add_patch(circle)
        ax.set_xlabel('Radius/RMW')
        ax.set_ylabel('Radius/RMW')
        plt.axis('equal')
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size = "2%", pad=0.1)
        ticks_cbar = np.linspace(np.min(windspd_pol_cmpnts_nomsk[ii]),np.max(windspd_pol_cmpnts_nomsk[ii]),5)
        cbar = mpl.colorbar.Colorbar(cax, pcol, ticks = ticks_cbar)
        #cbar.set_ticklabels(['%.2f' %(ii) for ii in windvals])
        cbar.ax.set_ylabel('Amplitude (m/s)')
        ax.set_xlim(left=-lim_rad,right=lim_rad)
        ax.set_ylim(bottom=-lim_rad,top=lim_rad)

    fig.tight_layout()
    fig.savefig(os.path.join(outpath,'plots','2D_field_decomp_wn_percent_'+outname+'.png'))
    plt.close(fig)
    
    fig,ax = plt.subplots(figsize=(10,4))
    nb_cmp = 6
    for ii in range(0,nb_cmp):
        #ax = fig.add_subplot(gs[ii])                
        ax.plot(radius/radius[i_rmaxwnd],harmonize_orientation(angles_rad[:,ii+1],mode='previous'),lw = 3,c='k')#,alpha=1/float(ii+1),zorder=nb_cmp-i)
        ax.plot(radius/radius[i_rmaxwnd],harmonize_orientation(angles_rad[:,ii+1],mode='previous'),lw = 2.25, label = 'WN '+str(ii+1))#,alpha=1/float(ii+1),zorder=nb_cmp-i)
    #                ax.plot(radius/radius[i_rmaxwnd],harmonize_orientation(angles_rad[:,ii+1],mode='previous'),lw = 1.,c='w',ls='--')
    ax.set_title('Phase radial evolution for WNs 1-5')
    ax.set_xlabel('R/RMW')
    ax.set_ylabel('Phase (degrees)')
    ax.set_xlim(left=0,right=4)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(outpath,'plots','2D_field_decomp_wn_angle_'+outname+'.png'))
    plt.close(fig)

    fig,ax = plt.subplots(figsize=(10,4))
    for ii in range(0,nb_cmp):
        #ax = fig.add_subplot(gs[ii])                
        ax.plot(radius/radius[i_rmaxwnd],powers_rad[:,ii+1],lw = 3,c='k')
        ax.plot(radius/radius[i_rmaxwnd],powers_rad[:,ii+1],lw = 2.25, label = 'WN '+str(ii+1))
    #                ax.plot(radius/radius[i_rmaxwnd],harmonize_orientation(angles_rad[:,ii+1],mode='previous'),lw = 1.,c='w',ls='--')
    ax.set_title('Energy radial evolution for WNs 1-5')
    ax.set_xlabel('R/RMW')
    ax.set_ylabel('Energy ((m/s)^2)')
    ax.set_xlim(left=0,right=4)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(outpath,'plots','2D_field_decomp_wn_energy_'+outname+'.png'))
    plt.close(fig)