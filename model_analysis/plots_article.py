#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Tue Jun 11 15:38:51 2019

@author: lvinour
"""

import sys
import os
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
import numpy as np
from mpl_toolkits.basemap import Basemap
import matplotlib as mpl
import matplotlib.colors as cols
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.collections import PolyCollection
#import cmocean
import matplotlib
import matplotlib.cm as cm
import matplotlib.ticker as ticker
import netCDF4 as nc4
import manga_cm
import datetime
import cmocean
from basic_functions import haversine
from data_process_lib import harmonize_orientation
from data_plot_lib import def_map,def_map_objects,make_cmap,plot_colourline
mangacm = manga_cm.manga_cm()
import seaborn as sb
import shapely.geometry as shp
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection

mask_pixels = diffs_msk.mask
mask_columns = msk_test_2
msk_hetero_rad = msk_rad+msk_hetero
msk_lwind = windspd.copy()*0
msk_lwind[i_lwind,j_lwind]=True
msk_hwind = windspd.copy()*0
msk_hwind[i_hwind,j_hwind]=True
msk_radius_hwnd = spd*0
msk_radius_lwnd = spd*0
msk_radius_hwnd[np.ma.where(haversine(lon,lat,lon_eye_bt,lat_eye_bt)<=dist_search_1)]=1
msk_radius_lwnd[np.ma.where(haversine(lon,lat,lon_eye_hwnd,lat_eye_hwnd)<=dist_search_2)]=1

rshp_m = haversine(locs[0][0],locs[0][1],lon_eye,lat_eye)
rshp_m
rshp_m_smth = haversine(locs_smth[0][0],locs_smth[0][1],lon_eye,lat_eye)
rmw_m_smth = haversine(locs_smth[1][0],locs_smth[1][1],lon_eye,lat_eye)
rmw_m = haversine(locs[1][0],locs[1][1],lon_eye,lat_eye)
r34_m = haversine(locs[2][0],locs[2][1],lon_eye,lat_eye)
r34_m_smth = haversine(locs_smth[2][0],locs_smth[2][1],lon_eye,lat_eye)


cm_cyc = make_cmap(['dimgrey','dimgrey','silver','bisque','tan','darkgoldenrod','peru','goldenrod','y','olivedrab',\
                    'darkgreen','seagreen','c','darkcyan','teal','darkslategray','lavender','w'])

cm_cyc = make_cmap(['midnightblue','darkblue','darkslategrey','dimgray','steelblue','slategrey','slategray','lightskyblue','darkgrey','darkgray','lightblue','lightgrey','gainsboro','lavender','ghostwhite','ivory','gold','orangered','firebrick'])


cm_cyc = make_cmap(['navy','blue','darkslategrey','steelblue','cornflowerblue','darkgrey','lightsteelblue','lightskyblue','lightgrey','lightblue','powderblue','gainsboro','lavender','azure','ghostwhite','ivory','gold','orangered','firebrick'])

cm_cyc = make_cmap(['k','darkslategrey','teal','darkturquoise',
                    'turquoise','paleturquoise','lightcyan','azure','ivory','gold','darkorange','orangered','firebrick','m','magenta'])

lons_outl = lon[np.where(mask_pixels==True)]
lats_outl = lat[np.where(mask_pixels==True)]

#%%

fig,ax = plt.subplots(figsize=(20,10))

plt.axis('off')

gs = mpl.gridspec.GridSpec(nrows=1, ncols=2)
ax1 = fig.add_subplot(gs[0:1,0:1])
map = def_map(lon_eye,lat_eye,1.5,1.5)
def_map_objects(map,5,5,tickfontsize=10)
xx,yy = map(lon,lat)
xx_eye,yy_eye = map(lon_eye,lat_eye)
xx_eye_hwnd,yy_eye_hwnd = map(lon_eye_hwnd,lat_eye_hwnd)
xx_eye_bt,yy_eye_bt = map(lon_eye_bt,lat_eye_bt)
xx_outl,yy_outl = map(lons_outl,lats_outl)

wndfield = map.contourf(xx,yy,windspd,int(np.floor((np.max(windspd)-np.min(windspd)))),cmap=cm_cyc,zorder=1)
map.contour(xx,yy,windspd,10,colors='dimgrey',linewidths=0.2,zorder=2)
fltcol = map.contour(xx,yy,mask_columns,1,colors='indianred')
hetmsk = map.contour(xx,yy,msk_hetero_rad,1,colors='silver')
map.plot(xx_eye,yy_eye,'o',mec='k',mfc='g',ms=7,label='TC center retrieved position')
map.plot(xx_eye_hwnd,yy_eye_hwnd,'o',mec='k',mfc='darkorange',ms=7,label='High wind points barycenter')
map.plot(xx_eye_bt,yy_eye_bt,'o',mec='k',mfc='r',ms=7,label='Best-track TC center')
map.plot(xx_outl,yy_outl,'X',mec='k',mfc='w',markersize=10,label='Filtered pixels')
hwind = map.contour(xx,yy,msk_hwind,1,colors='darkorange')
cs1 = map.contourf(xx,yy,msk_hwind,1,hatches=[None,None,'////'],colors=['none'],extend='both')
hwind_rad = map.contour(xx,yy,msk_radius_hwnd,1,colors='red',linestyles='--')
lwind = map.contour(xx,yy,msk_lwind,1,colors='g')
cs2 = map.contourf(xx,yy,msk_lwind,1,hatches=[None,None,'\\\\\\\\'],colors=['none'],extend='both')
lwind_rad = map.contour(xx,yy,msk_radius_lwnd,1,colors='k',linestyles='--')


fltcol.collections[0].set_label('Filtered columns')
hetmsk.collections[0].set_label('modified heterogeneity mask')
hwind_rad.collections[0].set_label('High Wind research radius')
lwind_rad.collections[0].set_label('Low Wind research radius')

patch1 = mpl.patches.Patch(fill=False,edgecolor='darkorange',hatch='////')
patch2 = mpl.patches.Patch(fill=False,edgecolor='g',hatch='\\\\\\\\')
artists1, labels1 = cs1.legend_elements()
artists2, labels2 = cs2.legend_elements()

handles, labels = ax1.get_legend_handles_labels()

#plt.legend([handle for i,handle in enumerate(handles)]+[[artists1[1]+artists1[2]],[artists2[1]+artists2[2]]],
#          [label for i,label in enumerate(labels)]+['High Wind Area','Low Wind Area'])

divider = make_axes_locatable(ax1)
cax = divider.append_axes("right", size="2%", pad=0.02)
cbar=plt.colorbar(wndfield,cax=cax)
cbar.set_label('Wind Speed (m/s)',fontsize=22)

ax2 = fig.add_subplot(gs[0:1,1:2])

map = def_map(lon_eye,lat_eye,0.3,0.3)
def_map_objects(map,5,5,tickfontsize=10)
xx,yy = map(lon,lat)
xx_eye,yy_eye = map(lon_eye_old,lat_eye_old)
xx_eye_new,yy_eye_new = map(lon_eye,lat_eye)
xx_shp,yy_shp = map(lons_shp,lats_shp)

wndfield = map.contourf(xx,yy,windspd,int(np.floor((np.max(windspd)-np.min(windspd)))),cmap=cm_cyc,zorder=1)
map.contour(xx,yy,windspd,10,colors='dimgrey',linewidths=0.2,zorder=2)
map.plot(xx_eye,yy_eye,'8',mec='k',mfc='g',ms=10,label='TC center before re-centering')
map.plot(xx_eye_new,yy_eye_new,'8',mec='k',mfc='gold',ms=10,label='TC center final position')
map.plot(xx_shp,yy_shp,'c',linewidth=2.,label='Eye shape estimation for re-centering')
plt.legend()

divider = make_axes_locatable(ax2)
cax = divider.append_axes("right", size = "2%", pad=0.1)
cbar = mpl.colorbar.ColorbarBase(cax, cmap=cm_cyc, ticks = (np.arange(0,80,10)/float(70)),extend='both')
cbar.set_ticklabels(['%2d' %(ii) for ii in np.arange(0,80,10)])
cbar.ax.set_ylabel('Wind Speed (m/s)',fontsize=22)

plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/procedure_eye_loc.png',dpi=200)
#%%

fig,ax = plt.subplots(figsize=(7,7))
#gs = mpl.gridspec.GridSpec(nrows=4,ncols=4)
#plt.axis('off')
#ax1 = fig.add_subplot(gs[0:4,0:4])
map = def_map(locs_smth[2][0],locs_smth[2][1],0.1,0.1)
def_map_objects(map,5,5,tickfontsize=10)
xx,yy = map(lon_pol,lat_pol)
xx_eye,yy_eye = map(lon_eye,lat_eye)
xx_shp,yy_shp = map(locs[0][0],locs[0][1])
xx_rmw,yy_rmw = map(locs[1][0],locs[1][1])
xx_r34,yy_r34 = map(locs[2][0],locs[2][1])
xx_shp_sm,yy_shp_sm = map(locs_smth[0][0],locs_smth[0][1])
xx_rmw_sm,yy_rmw_sm = map(locs_smth[1][0],locs_smth[1][1])
xx_r34_sm,yy_r34_sm = map(locs_smth[2][0],locs_smth[2][1])

wndfield = map.contourf(xx,yy,windspd_pol,int(np.floor((np.max(windspd_pol)-np.min(windspd_pol)))),cmap=cm_cyc,zorder=1)
map.contour(xx,yy,windspd_pol,10,colors='dimgrey',linewidths=0.2,zorder=2)
map.plot(xx_eye,yy_eye,'X',mec='k',mfc='gold',ms=10,label='TC center')

map.plot(xx_shp,yy_shp,c='k',ls='--',lw=2,label = 'eye shape')
map.plot(xx_shp_sm,yy_shp_sm,c='k',lw=2,label='eye shape (smoothed)')
map.plot(xx_shp_sm,yy_shp_sm,c='fuchsia',lw=1.5)


map.plot(xx_rmw,yy_rmw,c='maroon',ls='--',lw=2,label='RMW')
map.plot(xx_rmw_sm,yy_rmw_sm,c='k',lw=2,label='RMW (smoothed)')
map.plot(xx_rmw_sm,yy_rmw_sm,c='yellow',lw=1.5)

map.plot(xx_r34,yy_r34,c='darkgreen',ls='--',lw=2,label='R34')
map.plot(xx_r34_sm,yy_r34_sm,c='k',lw=2.,label='R34 (smoothed)')
map.plot(xx_r34_sm,yy_r34_sm,c='lime',lw=1.5)

#plt.legend(fancybox=True,framealpha=0.4)

divider = make_axes_locatable(ax1)
cax = divider.append_axes("right", size = "2%", pad=0.1)
cbar = mpl.colorbar.ColorbarBase(cax, cmap=cm_cyc, ticks = (np.arange(0,80,10)/float(70)),extend='both')
cbar.set_ticklabels(['%2d' %(ii) for ii in np.arange(0,80,10)])
cbar.ax.set_ylabel('Wind Speed (m/s)',fontsize=22)
plt.savefig('/home/datawork-cersat-public/project/shoc/plots/plots_articles/shape_extract_nolegend.png',dpi=200)

fig,ax = plt.subplots(figsize=(10,10))
plt.axis('off')
gs = mpl.gridspec.GridSpec(nrows=4,ncols=4)
ax2 = fig.add_subplot(gs[0:1,0:2])
ax2.plot(azim,rshp_m,c='k',label='Azimuthal signal')
ax2.plot(azim,rshp_m_smth,c='lightgrey',label='Smoothed azimuthal signal')
ax2.set_xlabel('Azimuth value (degrees), north from east')
ax2.set_ylabel('Distance to TC center (km)')
#ax2.annotate('Radius of Max. Wind speed \nradial gradient (i.e. eye shape, km)',xy=(0.02, 0.96),xycoords='axes fraction',ha='left',va='top',bbox=dict(facecolor='w',alpha=0.6))
plt.grid(True)
plt.legend(loc=3)
ax3 = fig.add_subplot(gs[0:1,2:4])
ax3.stem(ffts[0][0][0:20],ffts[1][0][0:20],'k',basefmt=' ')
ax3.fill_between(ffts[0][0][0:20],ffts[1][0][0:20],color='k',alpha=0.3,label='area under curve = '+'%.3f' %(integrals[0][0]))
ax3.plot(ffts[0][0][0:20],ffts[1][0][0:20],'o',mec='k',mfc='r')
ax3.set_xticks(np.arange(0,20,2))
ax3.set_xlabel('Frequency (i.e. azimuthal wavenumber)')
ax3.set_ylabel('Module of FFT component')
plt.grid(True)
plt.legend()

ax4 = fig.add_subplot(gs[1:2,0:2])
ax4.plot(azim,rmw_m,c='darkolivegreen',label='Azimuthal signal')
ax4.plot(azim,rmw_m_smth,c='y',label='Smoothed azimuthal signal')
ax4.set_xlabel('Azimuth value (degrees), north from east')
ax4.set_ylabel('Distance to TC center (km)')
#ax4.annotate('RMW (km)',xy=(0.02, 0.96),xycoords='axes fraction',ha='left',va='top',bbox=dict(facecolor='w',alpha=0.6))
plt.grid(True)
plt.legend(loc=3)
ax5 = fig.add_subplot(gs[1:2,2:4])
ax5.stem(ffts[0][1][0:20],ffts[1][1][0:20],'darkolivegreen',basefmt=' ')
ax5.fill_between(ffts[0][1][0:20],ffts[1][1][0:20],color='darkolivegreen',alpha=0.3,label='area under curve = '+'%.3f' %(integrals[0][1]))
ax5.plot(ffts[0][1][0:20],ffts[1][1][0:20],'o',mec='k',mfc='r')
ax5.set_xticks(np.arange(0,20,2))
ax5.set_xlabel('Frequency (i.e. azimuthal wavenumber)')
ax5.set_ylabel('Module of FFT component')
plt.grid(True)
plt.legend()

ax6 = fig.add_subplot(gs[2:3,0:2])
ax6.plot(azim,r34_m,c='darkslateblue',label='Azimuthal signal')
ax6.plot(azim,r34_m_smth,c='lavender',label='Smoothed azimuthal signal')
ax6.set_xlabel('Azimuth value (degrees), north from east')
ax6.set_ylabel('Distance to TC center (km)')
#ax6.annotate('34-knots min. wind radius (km)',xy=(0.02, 0.96),xycoords='axes fraction',ha='left',va='top',bbox=dict(facecolor='w',alpha=0.6))
plt.grid(True)
plt.legend(loc=3)
ax7 = fig.add_subplot(gs[2:3,2:4])
ax7.stem(ffts[0][2][0:20],ffts[1][2][0:20],'darkslateblue',basefmt=' ')
ax7.fill_between(ffts[0][2][0:20],ffts[1][2][0:20],color='darkslateblue',alpha=0.3,label='area under curve = '+'%.3f' %(integrals[0][2]))
ax7.plot(ffts[0][2][0:20],ffts[1][2][0:20],'o',mec='k',mfc='r')
ax7.set_xticks(np.arange(0,20,2))
ax7.set_xlabel('Frequency (i.e. azimuthal wavenumber)')
ax7.set_ylabel('Module of FFT component')
plt.grid(True)
plt.legend()

ax8 = fig.add_subplot(gs[3:4,0:2])
ax8.plot(azim,rshp_m,c='darkred',label='Azimuthal signal')
ax8.plot(azim,rshp_m_smth,c='salmon',label='Smoothed azimuthal signal')
ax8.set_xlabel('Azimuth value (degrees), north from east')
ax8.set_ylabel('Distance to TC center (km)')
#ax8.annotate('Inner-core wind radial gradient (dV/dR, m/s/km)',xy=(0.02, 0.96),xycoords='axes fraction',ha='left',va='top',bbox=dict(facecolor='w',alpha=0.6))
plt.grid(True)
plt.legend(loc=3)
ax9 = fig.add_subplot(gs[3:4,2:4])
ax9.stem(ffts[0][4][0:20],ffts[1][4][0:20],'darkred',basefmt=' ')
ax9.fill_between(ffts[0][4][0:20],ffts[1][4][0:20],color='darkred',alpha=0.3,label='area under curve = '+'%.3f' %(integrals[0][4]))
ax9.plot(ffts[0][4][0:20],ffts[1][4][0:20],'o',mec='k',mfc='r')
ax9.set_xticks(np.arange(0,20,2))
ax9.set_xlabel('Frequency (i.e. azimuthal wavenumber)')
ax9.set_ylabel('Module of FFT component')
plt.grid(True)
plt.legend()


plt.subplots_adjust(hspace=0.5,wspace = 0.5)
plt.tight_layout()


#%%

fig,ax = plt.subplots(figsize=(10,10))
gs = mpl.gridspec.GridSpec(nrows=4,ncols=4)
plt.axis('off')
ax1 = fig.add_subplot(gs[0:4,0:4])
map = def_map(el_wr[0][0],el_wr[0][1],0.3,0.3)
def_map_objects(map,5,5,tickfontsize=10)

xx,yy = map(lon_pol,lat_pol)
xx_eye,yy_eye = map(lon_eye,lat_eye)
xx_shp,yy_shp = map(locs[0][0],locs[0][1])
xx_rmw,yy_rmw = map(locs[1][0],locs[1][1])
xx_eye_el,yy_eye_el = map(el_shp[2],el_shp[3])
windvals = [i[7][0] for i in el_wr]

wndfield = map.contourf(xx,yy,windspd_pol,int(np.floor((np.max(windspd_pol)-np.min(windspd_pol)))),cmap=cm_cyc,zorder=1)
cnts_f = map.contourf(xx,yy,windspd_pol,levels=windvals,cmap=cm_cyc,linewidths=0.2,vmin=np.min(windspd_pol),vmax = np.max(windspd_pol),zorder=0)
cnts = map.contour(xx,yy,windspd_pol,levels=windvals,cmap=cm_cyc,linewidths=0.2,vmin=np.min(windspd_pol),vmax = np.max(windspd_pol),zorder=0)
map.contour(xx,yy,windspd_pol,10,colors='dimgrey',linewidths=0.2,zorder=2)

colors = np.array([mpl.colors.rgb2hex(ii.get_color()[0]) for ii in cnts.collections])
for i in range(0,len(el_wr),2):
    color = colors[i]
    xx_sig,yy_sig = map(el_wr[i][0],el_wr[i][1])
    xx_el,yy_el = map(el_wr[i][2],el_wr[i][3])
    poly = Polygon(np.column_stack((xx_el,yy_el)),facecolor=color,alpha=0.3,zorder=i+2)
    a,b,h,k,tau = el_wr[i][5]
    xx_majax,yy_majax = map([h+a*np.cos(tau),h-a*np.cos(tau)],[k+a*np.sin(tau),k-a*np.sin(tau)])
    xx_elcen,yy_elcen = map(h,k)
    ax1.add_patch(poly)
    map.plot(xx_sig,yy_sig,'--',c='k',lw=0.5,zorder=i+2)
    map.plot(xx_sig[::15],yy_sig[::15],'o',markersize=4,mec='k',mfc=color,zorder=i+2)
    map.plot(xx_el,yy_el,lw=3,c='k',zorder=i+2)    
    map.plot(xx_el,yy_el,lw=2,c=color,zorder=i+2)
    map.plot(xx_majax,yy_majax,lw=3,c='k',zorder=i+2)
    map.plot(xx_majax,yy_majax,lw=2,c=color,zorder=i+2)
    map.plot(xx_elcen,yy_elcen,'o',mec='k',mfc=color,zorder=i+2)

divider = make_axes_locatable(ax1)
cax = divider.append_axes("right", size = "2%", pad=0.1)
cbar = mpl.colorbar.Colorbar(cax, cnts_f, ticks = windvals, boundaries=windvals)
cbar.set_ticklabels(['%.2f' %(ii) for ii in windvals])
cbar.ax.set_ylabel('Wind values for ellipse fitting (m/s)',fontsize=22)
plt.savefig('/home/datawork-cersat-public/project/shoc/scripts/figures_article/ellipse_fitting.png')


frac_pts_ell = np.array([i[6][0] for i in el_wr])
err_ell = np.array([i[4][0] for i in el_wr])
angle_ell = np.array([i[5][4] for i in el_wr])*180/np.pi
angle_ell = harmonize_orientation(angle_ell)
error_cumul_ell = (np.max(err_ell)-err_ell)*(1-frac_pts_ell)


fig,ax = plt.subplots(figsize=(10,10),sharex=True)
gs = mpl.gridspec.GridSpec(nrows=3,ncols=1)
plt.axis('off')
ax1 = fig.add_subplot(gs[0:1,0:1])
ax1.plot(windvals,angle_ell,'grey',zorder=1)
ax1.scatter(windvals,angle_ell,c=colors,edgecolors='k',zorder=2,s=60)
ax1.set_ylabel('Ellipse orientation\n(degrees north from east)')
ax1.set_yticklabels(['%.2f' %(ii) for ii in np.linspace(np.min(angle_ell),np.max(angle_ell),4)],fontsize=15)
ax1.set_xticklabels([])
plt.grid(True)
ax2 = fig.add_subplot(gs[1:2,0:1])
ax2.plot(windvals,frac_pts_ell,'grey',zorder=1)
ax2.scatter(windvals,frac_pts_ell,c=colors,edgecolors='k',zorder=2,s=60)
ax2.set_ylabel('Fraction of missing \npoints for the fitting (%)')
ax2.set_yticklabels(['%.2f' %(ii) for ii in np.linspace(np.min(frac_pts_ell),np.max(frac_pts_ell),4)],fontsize=15)
ax2.set_xticklabels([])
plt.grid(True)
ax3 = fig.add_subplot(gs[2:3,0:1])
ax3.plot(windvals,err_ell,'grey',zorder=1)
ax3.scatter(windvals,err_ell,c=colors,edgecolors='k',zorder=2,s=60)
ax3.set_ylabel('Mean distance between\nellipse and fitted signal (km)')
ax3.set_yticklabels(['%.2f' %(ii) for ii in np.linspace(np.min(err_ell),np.max(err_ell),4)],fontsize=15)
ax3.set_xticks(windvals)
ax3.set_xticklabels(['%.2f' %(ii) for ii in windvals],fontsize=15)
plt.grid(True)
plt.xlabel('Wind value for ellipse fitting (m/s)')


RAD = haversine(lon_eye,lat_eye,lon_pol,lat_pol)
AZ = np.tile(azim,(len(radius),1))
x_ct = RAD/rmw*np.cos(AZ*np.pi/180)
y_ct = RAD/rmw*np.sin(AZ*np.pi/180)

#        for ii in range(0,np.shape(windspd_pol_cmpnts_msk)[0]/2):
#            fig = plt.figure()
#            plt.pcolormesh(x_ct,y_ct,windspd_pol_cmpnts_msk[ii],cmap = cmocean.cm.speed)
#            plt.title('WN '+str(ii))
#            plt.savefig(outpath+'plots/'+ncfl.split('/')[-1]+'/2D_field_WN_'+str(ii)+'_'+safe+'.png')
#            plt.close(fig)
#        
#        
#        inds = [[0,10],[0,20],[0,30],[0,40],[0,80],[0,100],[100,180],[10,50]]
#        for ii in range(0,len(inds)):
#            fig = plt.figure()
#            plt.pcolormesh(x_ct,y_ct,np.sum(windspd_pol_cmpnts_msk[inds[ii][0]:inds[ii][1]],0),cmap = 'ocean')
#            plt.colorbar()
#            plt.title('WNs '+str(inds[ii][0])+' to '+str(inds[ii][1]))
#            plt.axis('equal')
#            plt.grid(True)
#            plt.savefig(outpath+'plots/'+ncfl.split('/')[-1]+'/2D_field_WNs_'+str(inds[ii][0])+'_'+str(inds[ii][1])+safe+'.png')
#            
#            plt.close(fig)

lim_rad = 4
if len(np.where((x_ct > lim_rad) & (y_ct > lim_rad))[0])>0:
    r_ext,a_ext = np.where((x_ct > lim_rad) & (y_ct > lim_rad))
    windspd_pol.mask[r_ext,a_ext]=True
    windspd_pol_cmpnts_msk[:,r_ext,a_ext]=True
fig, ax = plt.subplots(figsize=(20,10),sharex=True,sharey=True)
plt.axis('off')
gs = mpl.gridspec.GridSpec(nrows=2, ncols=4)
ax0 = fig.add_subplot(gs[0:1,0:1])
ax0.set_title('Original Wind Field')
wndfield = ax0.contourf(x_ct,y_ct,windspd_pol,int(np.floor((np.max(windspd_pol)-np.min(windspd_pol)))),cmap=cm_cyc,zorder=1)
ax0.contour(x_ct,y_ct,windspd_pol,10,colors='dimgrey',linewidths=0.2,zorder=2)
ax0.arrow(0,0,5*np.cos(dir_trck),5*np.sin(dir_trck),head_width=0.4,head_length=1.5,facecolor='k')
circle = mpl.patches.Circle((0,0),1,ls='--',lw=2,color='k',fill=False)
ax0.add_patch(circle)
ax0.set_xlim(left=-lim_rad,right=lim_rad)
ax0.set_ylim(bottom=-lim_rad,top=lim_rad)
ax0.set_xlabel('Radius/RMW')
ax0.set_ylabel('Radius/RMW')
divider = make_axes_locatable(ax0)
cax = divider.append_axes("right", size = "2%", pad=0.1)
ticks_cbar = np.linspace(np.min(windspd_pol),np.max(windspd_pol),5)
cbar = mpl.colorbar.Colorbar(cax,wndfield,ticks=ticks_cbar)
#cbar.set_ticklabels(['%.2f' %(ii) for ii in windvals])
cbar.ax.set_ylabel('Wind Speed (m/s)')
inds_plots = [1,2,3,4,5,6,7]
for ii in [0,1,2,3,4,5,6]:
    ax = fig.add_subplot(gs[inds_plots[ii]])
    ax.set_title('Wave Number '+'%1d' %(ii))
    pcol = ax.pcolormesh(x_ct,y_ct,windspd_pol_cmpnts_msk[ii],cmap=cm_cyc,zorder=0)
    ax.contour(x_ct,y_ct,windspd_pol_cmpnts_msk[ii],10,colors='dimgrey',linewidths=0.2,zorder=2)
    ax.annotate('Mean percentage of \nexplained variance \nfor r>RMW : '+'%.2f' \
                %(np.ma.mean([powers_rad[jj,ii]/np.ma.sum(powers_rad[jj])*100 for jj in range(0,len(powers_rad))])),xy=(0.96, 0.96), \
                xycoords='axes fraction',ha='right',va='top',bbox=dict(fc='white',alpha=0.8))
    ax.arrow(0,0,5*np.cos(dir_trck),5*np.sin(dir_trck),head_width=0.4,head_length=1.5,facecolor='k')
    circle = mpl.patches.Circle((0,0),1,ls='--',lw=2,color='k',fill=False)
    ax.add_patch(circle)
    ax.set_xlim(left=-lim_rad,right=lim_rad)
    ax.set_ylim(bottom=-lim_rad,top=lim_rad)
    ax.set_xlabel('Radius/RMW')
    ax.set_ylabel('Radius/RMW')
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size = "2%", pad=0.1)
    ticks_cbar = np.linspace(np.min(windspd_pol_cmpnts_msk[ii]),np.max(windspd_pol_cmpnts_msk[ii]),5)
    cbar = mpl.colorbar.Colorbar(cax, pcol, ticks = ticks_cbar)
    #cbar.set_ticklabels(['%.2f' %(ii) for ii in windvals])
    cbar.ax.set_ylabel('Amplitude (m/s)')
plt.tight_layout()
plt.savefig('/home/datawork-cersat-public/project/shoc/scripts/figures_article/wn2D.png')

#%%

windspd_pol_cmpnts = windspd_pol_cmpnts_msk[0:180]

left = -2
right = 2
bottom = -2
top = 2

fig, ax = plt.subplots(figsize=(20,10),sharex=True,sharey=True)
plt.axis('off')
gs = mpl.gridspec.GridSpec(nrows=2, ncols=4)
ax0 = fig.add_subplot(gs[0:1,0:1])
ax0.set_title('Original Wind Field')
wndfield = ax0.contourf(x_ct,y_ct,windspd_pol,int(np.floor((np.max(windspd_pol)-np.min(windspd_pol)))),cmap=cm_cyc,zorder=1)
ax0.contour(x_ct,y_ct,windspd_pol,10,colors='dimgrey',linewidths=0.2,zorder=2)
ax0.arrow(0,0,5*np.cos(dir_trck),5*np.sin(dir_trck),head_width=0.4,head_length=1.5,facecolor='k')
circle = mpl.patches.Circle((0,0),1,ls='--',lw=2,color='k',fill=False)
ax0.add_patch(circle)
ax0.set_xlim(left=left,right=right)
ax0.set_ylim(bottom=bottom,top=top)
ax0.set_xlabel('Radius/RMW')
ax0.set_ylabel('Radius/RMW')
divider = make_axes_locatable(ax0)
cax = divider.append_axes("right", size = "2%", pad=0.1)
ticks_cbar = np.linspace(np.min(windspd_pol),np.max(windspd_pol),5)
cbar = mpl.colorbar.Colorbar(cax,wndfield,ticks=ticks_cbar)
#cbar.set_ticklabels(['%.2f' %(ii) for ii in windvals])
cbar.ax.set_ylabel('Wind Speed (m/s)')
ax1 = fig.add_subplot(gs[0:1,1:2])
ax1.set_title('Wavenumbers 0-1')
wind = np.sum(windspd_pol_cmpnts[0:2],axis=0)
wndfield = ax1.contourf(x_ct,y_ct,wind,int(np.floor((np.max(wind)-np.min(wind)))),vmin=np.min(windspd_pol),vmax=np.max(windspd_pol),cmap=cm_cyc,zorder=1)
ax1.contour(x_ct,y_ct,wind,10,colors='dimgrey',linewidths=0.2,zorder=2)
ax1.arrow(0,0,5*np.cos(dir_trck),5*np.sin(dir_trck),head_width=0.4,head_length=1.5,facecolor='k')
circle = mpl.patches.Circle((0,0),1,ls='--',lw=2,color='k',fill=False)
ax1.add_patch(circle)
ax1.set_xlim(left=left,right=right)
ax1.set_ylim(bottom=bottom,top=top)
ax1.set_xlabel('Radius/RMW')
ax1.set_ylabel('Radius/RMW')
divider = make_axes_locatable(ax1)
cax = divider.append_axes("right", size = "2%", pad=0.1)
ticks_cbar = np.linspace(np.min(windspd_pol),np.max(windspd_pol),5)
cbar = mpl.colorbar.Colorbar(cax,wndfield,ticks=ticks_cbar)
#cbar.set_ticklabels(['%.2f' %(ii) for ii in windvals])
cbar.ax.set_ylabel('Wind Speed (m/s)')
ax2 = fig.add_subplot(gs[0:1,2:3])
ax2.set_title('Wavenumbers 0-2')
wind = np.sum(windspd_pol_cmpnts[0:3],axis=0)
maxval = max(np.abs(np.max(wind)),np.abs(np.min(wind)))
#wndfield = ax2.contourf(x_ct,y_ct,wind,int(np.floor((np.max(wind)-np.min(wind)))),cmap=cm_cyc,vmin=-maxval,vmax=maxval,zorder=1)
wndfield = ax2.contourf(x_ct,y_ct,wind,int(np.floor((np.max(wind)-np.min(wind)))),cmap=cm_cyc,vmin=np.min(windspd_pol),vmax=np.max(windspd_pol),zorder=1)
ax2.contour(x_ct,y_ct,wind,10,colors='dimgrey',linewidths=0.2,zorder=2)
ax2.arrow(0,0,5*np.cos(dir_trck),5*np.sin(dir_trck),head_width=0.4,head_length=1.5,facecolor='k')
circle = mpl.patches.Circle((0,0),1,ls='--',lw=2,color='k',fill=False)
ax2.add_patch(circle)
ax2.set_xlim(left=left,right=right)
ax2.set_ylim(bottom=bottom,top=top)
ax2.set_xlabel('Radius/RMW')
ax2.set_ylabel('Radius/RMW')
divider = make_axes_locatable(ax2)
cax = divider.append_axes("right", size = "2%", pad=0.1)
ticks_cbar = np.linspace(-np.floor(maxval),np.floor(maxval),5)
cbar = mpl.colorbar.Colorbar(cax,wndfield,ticks=ticks_cbar)
#cbar.set_ticklabels(['%.2f' %(ii) for ii in windvals])
cbar.ax.set_ylabel('Wind Speed (m/s)')
ax3 = fig.add_subplot(gs[1:2,0:1])
ax3.set_title('Wavenumbers 0-3')
wind = np.sum(windspd_pol_cmpnts[0:4],axis=0)
maxval = max(np.abs(np.max(wind)),np.abs(np.min(wind)))
#wndfield = ax3.contourf(x_ct,y_ct,wind,int(np.floor((np.max(wind)-np.min(wind)))),cmap=cm_cyc,vmin=-maxval,vmax=maxval,zorder=1)
wndfield = ax3.contourf(x_ct,y_ct,wind,int(np.floor((np.max(wind)-np.min(wind)))),cmap=cm_cyc,vmin=np.min(windspd_pol),vmax=np.max(windspd_pol),zorder=1)
ax3.contour(x_ct,y_ct,wind,10,colors='dimgrey',linewidths=0.2,zorder=2)
ax3.arrow(0,0,5*np.cos(dir_trck),5*np.sin(dir_trck),head_width=0.4,head_length=1.5,facecolor='k')
circle = mpl.patches.Circle((0,0),1,ls='--',lw=2,color='k',fill=False)
ax3.add_patch(circle)
ax3.set_xlim(left=left,right=right)
ax3.set_ylim(bottom=bottom,top=top)
ax3.set_xlabel('Radius/RMW')
ax3.set_ylabel('Radius/RMW')
divider = make_axes_locatable(ax3)
cax = divider.append_axes("right", size = "2%", pad=0.1)
ticks_cbar = np.linspace(-np.floor(maxval),np.floor(maxval),5)
cbar = mpl.colorbar.Colorbar(cax,wndfield,ticks=ticks_cbar)
#cbar.set_ticklabels(['%.2f' %(ii) for ii in windvals])
cbar.ax.set_ylabel('Wind Speed (m/s)')
ax4 = fig.add_subplot(gs[1:2,1:2])
ax4.set_title('Wavenumbers 0-10')
wind = np.sum(windspd_pol_cmpnts[0:11],axis=0)
maxval = max(np.abs(np.max(wind)),np.abs(np.min(wind)))
#wndfield = ax4.contourf(x_ct,y_ct,wind,int(np.floor((np.max(wind)-np.min(wind)))),cmap=cm_cyc,vmin=-maxval,vmax=maxval,zorder=1)
wndfield = ax4.contourf(x_ct,y_ct,wind,int(np.floor((np.max(wind)-np.min(wind)))),cmap=cm_cyc,vmin=np.min(windspd_pol),vmax=np.max(windspd_pol),zorder=1)
ax4.contour(x_ct,y_ct,wind,10,colors='dimgrey',linewidths=0.2,zorder=2)
ax4.arrow(0,0,5*np.cos(dir_trck),5*np.sin(dir_trck),head_width=0.4,head_length=1.5,facecolor='k')
circle = mpl.patches.Circle((0,0),1,ls='--',lw=2,color='k',fill=False)
ax4.add_patch(circle)
ax4.set_xlim(left=left,right=right)
ax4.set_ylim(bottom=bottom,top=top)
ax4.set_xlabel('Radius/RMW')
ax4.set_ylabel('Radius/RMW')
divider = make_axes_locatable(ax4)
cax = divider.append_axes("right", size = "2%", pad=0.1)
ticks_cbar = np.linspace(-np.floor(maxval),np.floor(maxval),5)
cbar = mpl.colorbar.Colorbar(cax,wndfield,ticks=ticks_cbar)
#cbar.set_ticklabels(['%.2f' %(ii) for ii in windvals])
cbar.ax.set_ylabel('Wind Speed (m/s)')
ax5 = fig.add_subplot(gs[1:2,2:3])
ax5.set_title('Asymmetric Wind Field (WN 1-180)')
wind = np.sum(windspd_pol_cmpnts[1::],axis=0)
maxval = max(np.abs(np.max(wind)),np.abs(np.min(wind)))
#wndfield = ax5.contourf(x_ct,y_ct,wind,int(np.floor((np.max(wind)-np.min(wind)))),cmap=cm_cyc,vmin=-maxval,vmax=maxval,zorder=1)
wndfield = ax5.contourf(x_ct,y_ct,wind,int(np.floor((np.max(wind)-np.min(wind)))),cmap=cm_cyc,vmin=-maxval,vmax=maxval,zorder=1)
ax5.contour(x_ct,y_ct,wind,10,colors='dimgrey',linewidths=0.2,zorder=2)
ax5.arrow(0,0,5*np.cos(dir_trck),5*np.sin(dir_trck),head_width=0.4,head_length=1.5,facecolor='k')
circle = mpl.patches.Circle((0,0),1,ls='--',lw=2,color='k',fill=False)
ax5.add_patch(circle)
ax5.set_xlim(left=left,right=right)
ax5.set_ylim(bottom=bottom,top=top)
ax5.set_xlabel('Radius/RMW')
ax5.set_ylabel('Radius/RMW')
divider = make_axes_locatable(ax5)
cax = divider.append_axes("right", size = "2%", pad=0.1)
ticks_cbar = np.linspace(-np.floor(maxval),np.floor(maxval),5)
cbar = mpl.colorbar.Colorbar(cax,wndfield,ticks=ticks_cbar)
#cbar.set_ticklabels(['%.2f' %(ii) for ii in windvals])
cbar.ax.set_ylabel('Wind Speed (m/s)')
plt.tight_layout()
#ax5 = fig.add_subplot(gs[1:2,2:3])
#ax5.set_title('Inner-core asymmetric wind field')
#wind = np.sum(windspd_pol_cmpnts[1::],axis=0)
#maxval = max(np.abs(np.max(wind)),np.abs(np.min(wind)))
##wndfield = ax5.contourf(x_ct,y_ct,wind,int(np.floor((np.max(wind)-np.min(wind)))),cmap=cm_cyc,vmin=-maxval,vmax=maxval,zorder=1)
#wndfield = ax5.contourf(x_ct,y_ct,wind,int(np.floor((np.max(wind)-np.min(wind)))),cmap=cm_cyc,vmin=-maxval,vmax=maxval,zorder=1)
#ax5.contour(x_ct,y_ct,wind,10,colors='dimgrey',linewidths=0.2,zorder=2)
#ax5.arrow(0,0,5*np.cos(dir_trck),5*np.sin(dir_trck),head_width=0.4,head_length=1.5,facecolor='k')
#circle = mpl.patches.Circle((0,0),1,ls='--',lw=2,color='k',fill=False)
#ax5.add_patch(circle)
#ax5.set_xlim(left=-1,right=1)
#ax5.set_ylim(bottom=-1,top=1)
#ax5.set_xlabel('Radius/RMW')
#ax5.set_ylabel('Radius/RMW')
#divider = make_axes_locatable(ax5)
#cax = divider.append_axes("right", size = "2%", pad=0.1)
#ticks_cbar = np.linspace(-np.floor(maxval),np.floor(maxval),5)
#cbar = mpl.colorbar.Colorbar(cax,wndfield,ticks=ticks_cbar)
##cbar.set_ticklabels(['%.2f' %(ii) for ii in windvals])
#cbar.ax.set_ylabel('Wind Speed (m/s)')
#plt.tight_layout()
plt.savefig('/home/datawork-cersat-public/project/shoc/scripts/figures_article/wn2D_apps.png')




