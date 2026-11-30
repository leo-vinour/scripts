fig,ax = plt.subplots()
ax.set_title('Wave Numbers '+'%1d'%(WN_a)+'-'+'%1d'%(WN_b)+' ('+date+')')
pcol = ax.pcolormesh(dsx.x_ct,dsx.y_ct,dsx.WN_rng,vmin = dsx.WN_rng.min(),vmax = dsx.WN_rng.max(),cmap=cm_cyc,zorder=0)
ax.contour(dsx.x_ct,dsx.y_ct,dsx.WN_rng,10,colors='k',linewidths=0.2,zorder=2)
ax.annotate('Mean percentage of \nexplained variance : '+'%.2f' %((dsx.A.isel(n=wns).sum(dim='n')/dsx.A.sum(dim='n')*100).mean()),\
            xy=(0.96, 0.96),xycoords='axes fraction',ha='right',va='top',bbox=dict(fc='white',alpha=0.8))
circle = mpl.patches.Circle((0,0),1,ls='--',lw=1,color='k',fill=False)
ax.add_patch(circle)
for i in range(1,lim_rad):
    circle = mpl.patches.Circle((0,0),i+1,ls='--',lw=0.5,color='k',fill=False)
    ax.add_patch(circle)
ax.set_xlabel('Radius/RMW')
ax.set_ylabel('Radius/RMW')
plt.axis('equal')
divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size = "2%", pad=0.1)
ticks_cbar = np.linspace(np.min(dsx.WN_rng),np.max(dsx.WN_rng),5)
cbar = mpl.colorbar.Colorbar(cax, pcol, ticks = ticks_cbar)
cbar.ax.set_ylabel('Amplitude (m/s)')
ax.set_xlim(left=-lim_rad,right=lim_rad)
ax.set_ylim(bottom=-lim_rad,top=lim_rad)
fig.savefig(os.path.join(path_figs,os.path.split(img)[-1].split('.nc')[0]+'_WNs_polar.png'),dpi=300)
plt.close(fig)
fig,ax = plt.subplots()
ax.set_title('Wind Field'+' ('+date+')')
pcol = ax.pcolormesh(dsx.x_ct,dsx.y_ct,dsx.wind,vmin = dsx.wind.min(),vmax = dsx.wind.max(),cmap=cm_cyc,zorder=0)
ax.contour(dsx.x_ct,dsx.y_ct,dsx.wind,10,colors='k',linewidths=0.2,zorder=2)
circle = mpl.patches.Circle((0,0),1,ls='--',lw=1,color='k',fill=False)
ax.add_patch(circle)
for i in range(1,lim_rad):
    circle = mpl.patches.Circle((0,0),i+1,ls='--',lw=0.5,color='k',fill=False)
    ax.add_patch(circle)
ax.set_xlabel('Radius/RMW')
ax.set_ylabel('Radius/RMW')
plt.axis('equal')
divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size = "2%", pad=0.1)
ticks_cbar = np.linspace(np.min(dsx.WN_rng),np.max(dsx.WN_rng),5)
cbar = mpl.colorbar.Colorbar(cax, pcol, ticks = ticks_cbar)
cbar.ax.set_ylabel('Wind Speed (m/s)')
ax.set_xlim(left=-lim_rad,right=lim_rad)
ax.set_ylim(bottom=-lim_rad,top=lim_rad)
fig.savefig(os.path.join(path_figs,os.path.split(img)[-1].split('.nc')[0]+'_wind_polar.png'),dpi=300)
plt.close(fig)
fig,ax = plt.subplots()
ax.set_title('Wave Numbers '+'%1d'%(WN_a)+'-'+'%1d'%(WN_b)+' ('+date+')')
pcol = ax.pcolormesh(dsx.AZ,dsx.RAD,dsx.WN_rng,vmin = dsx.WN_rng.min(),vmax = dsx.WN_rng.max(),cmap=cm_cyc,zorder=0)
ax.contour(dsx.AZ,dsx.RAD,dsx.WN_rng,levels=[0.],colors='k',linewidths=0.2,zorder=3)
ax.annotate('Mean percentage of \nexplained variance : '+'%.2f' %((dsx.A.isel(n=wns).sum(dim='n')/dsx.A.sum(dim='n')*100).mean()),\
            xy=(0.96, 0.96),xycoords='axes fraction',ha='right',va='top',bbox=dict(fc='white',alpha=0.8))
ax.set_xlabel('Azimuth')
ax.set_ylabel('Radius')
plt.axis('equal')
xlims = ax.get_xlim()
divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size = "2%", pad=0.1)
ticks_cbar = np.linspace(np.min(dsx.WN_rng),np.max(dsx.WN_rng),5)
cbar = mpl.colorbar.Colorbar(cax, pcol, ticks = ticks_cbar)
cbar.ax.set_ylabel('Amplitude (m/s)')
ax.hlines(y=dsx.WN.isel(n=0,az=0).argmax(),xmin=xlims[0],xmax = xlims[1],ls='-.',colors='darkred',label='RMW')
ax.legend(loc='upper left')
ax.set_xlim(xlims)
ax.set_ylim((0,(dsx.RAD.where(dsx.WN.isel(n=0)!=np.nan)).max()))
fig.savefig(os.path.join(path_figs,os.path.split(img)[-1].split('.nc')[0]+'_WNs_rad_az.png'),dpi=300)
plt.close(fig)
fig,ax = plt.subplots()
ax.set_title('Wind Field'+' ('+date+')')
pcol = ax.pcolormesh(dsx.AZ,dsx.RAD,dsx.wind,vmin = dsx.wind.min(),vmax = dsx.wind.max(),cmap=cm_cyc,zorder=0)
ax.contour(dsx.AZ,dsx.RAD,dsx.wind,10,colors='k',linewidths=0.2,zorder=2)
ax.contour(dsx.AZ,dsx.RAD,dsx.wind,levels=[0.],colors='k',linewidths=0.2,zorder=3)
ax.set_xlabel('Azimuth')
ax.set_ylabel('Radius')
plt.axis('equal')
xlims = ax.get_xlim()
divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size = "2%", pad=0.1)
ticks_cbar = np.linspace(np.min(dsx.wind),np.max(dsx.wind),5)
cbar = mpl.colorbar.Colorbar(cax, pcol, ticks = ticks_cbar)
cbar.ax.set_ylabel('Amplitude (m/s)')
ax.hlines(y=dsx.WN.isel(n=0,az=0).argmax(),xmin=xlims[0],xmax = xlims[1],ls='-.',colors='darkred',label='RMW')
ax.legend(loc='upper left')
ax.set_xlim(xlims)
ax.set_ylim((0,(dsx.RAD.where(dsx.WN.isel(n=0)!=np.nan)).max()))

fig.savefig(os.path.join(path_figs,os.path.split(img)[-1].split('.nc')[0]+'_wind_rad_az.png'),dpi=300)
plt.close(fig)
fig,ax = plt.subplots()
ax.set_title('Mask from WNs '+'%1d'%(WN_a)+'-'+'%1d'%(WN_b)+' ('+date+')')
ax.pcolormesh(dsx.AZ,dsx.RAD,dsx.Vbin,cmap='Greys')
for cl in range(0,len(rs_clmp)):
    ax.plot(smth_sig_expvar_pct(azs_clmp[cl],per_bool=False),smth_sig_expvar_pct(rs_clmp[cl],per_bool=False,expvar_frac=frac_smth),lw=2.)
ax.set_xlabel('Azimuth')
ax.set_ylabel('Radius')
xlims = [dsx.AZ.min(),dsx.AZ.max()]
ax.hlines(y=dsx.WN.isel(n=0,az=0).argmax(),xmin=xlims[0],xmax = xlims[1],ls='-.',colors='red',label='RMW')
ax.legend(loc='upper left')
ax.set_xlim(xlims)
ax.set_ylim([dsx.RAD.min(),dsx.RAD.max()])
fig.savefig(os.path.join(path_figs,os.path.split(img)[-1].split('.nc')[0]+'_mask_contours.png'),dpi=300)
plt.close(fig)

fig,ax = plt.subplots(figsize=(10,6))
ax.set_title('Interpolated WNs directions'+' ('+date+')')
ax.contourf(dsx.AZ,dsx.RAD,dsx.WN_rng,100,cmap=cm_cyc)
for cl in range(0,len(rs_clmp)):
    ax.plot(smth_sig_expvar_pct(azs_clmp[cl],per_bool=False),smth_sig_expvar_pct(rs_clmp[cl],per_bool=False),lw=2.)
stp=5
subset_r,subset_az = np.arange(0,dsx.dims['r'],stp),np.arange(0,dsx.dims['az'],stp)
ax.quiver(dsx.AZ.isel(r=subset_r,az=subset_az),\
          dsx.RAD.isel(r=subset_r,az=subset_az),\
          dsx.u_theta.isel(r=subset_r,az=subset_az),\
          dsx.u_r.isel(r=subset_r,az=subset_az),\
          headwidth=1.,zorder=10)
ax.set_xlabel('Azimuth')
ax.set_ylabel('Radius')
xlims = [dsx.AZ.min(),dsx.AZ.max()]
ax.hlines(y=dsx.WN.isel(n=0,az=0).argmax(),xmin=xlims[0],xmax = xlims[1],ls='-.',colors='red',label='RMW')
ax.legend(loc='upper left')
ax.set_xlim(xlims)
ax.set_ylim([dsx.RAD.min(),dsx.RAD.max()])
fig.savefig(os.path.join(path_figs,os.path.split(img)[-1].split('.nc')[0]+'_wns_streaks_rad_az.png'),dpi=300)
#plt.close(fig)

fig,ax = plt.subplots(figsize=(8,5))
ax.plot(rstar[inds],np.nanmedian(dirs,axis=1)[inds]*180./np.pi,'darkviolet',label='$\\alpha_{INFLOW}$')
ax.plot(rstar[inds],np.nanmedian(dirs_sparse,axis=1)[inds]*180./np.pi,'--.k',label='$\\alpha_{INFLOW}$ (sparse)')
ylims=ax.get_ylim()
ax.vlines(rstar[rc],ymin=ylims[0],ymax=ylims[1],color='g',label='$R_{crit}$')
ax.legend(loc='lower left')
ax.grid(True)
ax1 = ax.twinx()
ax1.plot(rstar[inds],vortpol.mean(axis=1)[inds],c='gold',label='$\\bar{\\zeta}$ (from rainbands)')
ax1.plot(rstar[inds],vortpol_str.mean(axis=1)[inds],c='r',label='$\\bar{\\zeta}$ (from streaks)')
ax1.legend(loc='lower right')
ax.set_xlim(xlims)
ax.set_ylim(ylims)
ax.set_xlabel('R*')
ax.set_ylabel('Inflow angle (°)')
ax1.set_ylabel('Vorticity')
fig.savefig(os.path.join(path_figs,os.path.split(img)[-1].split('.nc')[0]+'_inflow_vort_radial.png'),dpi=300)

fig,ax = plt.subplots(figsize=(8,8))
ax.set_title('Interpolated WNs directions'+' ('+date+')')
Xct,Yct = dscrt.X-dsx.lon_eye,dscrt.Y-dsx.lat_eye
Xstar,Ystar = (Xct/rmax_deg).squeeze(),(Yct/rmax_deg).squeeze()
ax.contourf(Xstar,Ystar,windspd_crt,100,cmap='Greys_r')
stp=10
dirs_crt_norm = dirs_crt.copy()
dirs_crt_norm = dirs_crt_norm/50.
dirs_crt_norm[dirs_crt_norm<0.] = 0.

st_sp = ax.streamplot(Xstar.data,Ystar.data,U_crt,V_crt,color=[0,1,0,0.4],zorder=10)
st_str = ax.streamplot(Xstar.data,Ystar.data,U_str_crt,V_str_crt,color=[1,0,0,0.4],zorder=10)

start_points = np.array([[Xstar[np.abs(Ystar)[0].argmin()].min()+0.5,0],
                                [Xstar[np.abs(Ystar)[0].argmin()].max()-0.5,0],
                                [0,Ystar[:,np.abs(Xstar)[0].argmin()].min()+0.5],
                                [0,Ystar[:,np.abs(Xstar)[0].argmin()].max()-0.5]])
r_max = int(Xstar.max())
dirs_avc_norm = dirs_avc.copy()*180./np.pi
dirs_avc_norm[dirs_avc_norm<20] = 20
dirs_avc_norm[dirs_avc_norm>40] = 40
spm = ax.streamplot(Xstar.data,Ystar.data,U_avc.data,V_avc.data,color=dirs_avc_norm.data,start_points=start_points,
              cmap='jet',linewidth=4.,zorder=11)
ax.set_xlabel('R*')
ax.set_ylabel('R*')
ax.grid(True)
plt.axis('equal')
ax.legend([st_sp.lines,st_str.lines,spm.lines],['SB streamlines','Streaks streamlines','Vortex-averaged SB streamlines'],loc='upper left')
xlims = ax.get_xlim()
lim_rad = 6.
for rad in range(1,int(lim_rad)):
    circle=plt.Circle((0,0),rad,edgecolor='k',fill=False,linestyle='--',linewidth=1.)
    ax.add_patch(circle)
ax.set_xlim(left=-lim_rad,right=lim_rad)
ax.set_ylim((-lim_rad,lim_rad))
fig.savefig(os.path.join(path_figs,os.path.split(img)[-1].split('.nc')[0]+'_spiral_fit.png'),dpi=300)
plt.close(fig)

fig,ax = plt.subplots(figsize=(10,10))
ax.set_title('Interpolated WNs directions'+' ('+date+')')
ax.contourf(dsout.X,dsout.Y,dsout.WN_rng_crt,100,cmap=cm_cyc)
for cl in range(0,len(rs_clmp)):
    xclmps_smth = smth_sig_expvar_pct(dsout.lon.data[rs_clmp[cl].astype(int),azs_clmp[cl].astype(int)],per_bool=False)
    yclmps_smth = smth_sig_expvar_pct(dsout.lat.data[rs_clmp[cl].astype(int),azs_clmp[cl].astype(int)],per_bool=False)
    ax.plot(xclmps_smth,yclmps_smth,lw=1.)
stp=10
subset_r,subset_az = np.arange(0,dsout.dims['x'],stp),np.arange(0,dsout.dims['y'],stp)
ax.quiver(dsout.X.isel(x=subset_r,y=subset_az),\
          dsout.Y.isel(x=subset_r,y=subset_az),\
          dsout.Uc.isel(x=subset_r,y=subset_az),\
          dsout.Vc.isel(x=subset_r,y=subset_az),\
          headwidth=1.,alpha=0.7,zorder=10)
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.grid(True)
plt.axis('equal')
xlims = ax.get_xlim()
ax.set_xlim(xlims)
fig.savefig(os.path.join(path_figs,os.path.split(img)[-1].split('.nc')[0]+'_wns_streaks_cart.png'),dpi=300)
plt.close(fig)
fig,ax = plt.subplots(figsize=(10,10))
ax.set_title('Interpolated WNs directions'+' ('+date+')')
ax.contourf(dsout.X,dsout.Y,dsout.wind_crt,100,cmap=cm_cyc)
for cl in range(0,len(rs_clmp)):
    xclmps_smth = smth_sig_expvar_pct(dsout.lon.data[rs_clmp[cl].astype(int),azs_clmp[cl].astype(int)],per_bool=False)
    yclmps_smth = smth_sig_expvar_pct(dsout.lat.data[rs_clmp[cl].astype(int),azs_clmp[cl].astype(int)],per_bool=False)
    ax.plot(xclmps_smth,yclmps_smth,lw=1.)
stp=10
subset_r,subset_az = np.arange(0,dsout.dims['x'],stp),np.arange(0,dsout.dims['y'],stp)
ax.quiver(dsout.X.isel(x=subset_r,y=subset_az),\
          dsout.Y.isel(x=subset_r,y=subset_az),\
          dsout.Uc.isel(x=subset_r,y=subset_az),\
          dsout.Vc.isel(x=subset_r,y=subset_az),\
          headwidth=1.,alpha=0.7,zorder=10)
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.grid(True)
plt.axis('equal')
xlims = ax.get_xlim()
ax.set_xlim(xlims)
fig.savefig(os.path.join(path_figs,os.path.split(img)[-1].split('.nc')[0]+'_wind_streaks_cart.png'),dpi=300)
plt.close(fig)

fig,ax = plt.subplots(figsize=(10,10))
ax.set_title('Interpolated WNs directions'+' ('+date+')')
ax.contourf(dsout.X,dsout.Y,dsout.wind_crt,100,cmap=cm_cyc,alpha=0.8)
nb_clmps = list(set(clmps_sparse[~np.isnan(clmps_sparse)]))
[plt.plot(dsout.lon.data[clmps_sparse==k],dsx.lat.data[clmps_sparse==k],'.',alpha=0.5) for k in nb_clmps]
stp=10
subset_r,subset_az = np.arange(0,dsout.dims['x'],stp),np.arange(0,dsout.dims['y'],stp)
ax.quiver(dsout.X.isel(x=subset_r,y=subset_az),\
          dsout.Y.isel(x=subset_r,y=subset_az),\
          dsout.Usc.isel(x=subset_r,y=subset_az),\
          dsout.Vsc.isel(x=subset_r,y=subset_az),\
          headwidth=1.,alpha=0.7,zorder=10,color='purple',label='streaks')
ax.quiver(dsout.X.isel(x=subset_r,y=subset_az),\
          dsout.Y.isel(x=subset_r,y=subset_az),\
          dsout.Uc.isel(x=subset_r,y=subset_az),\
          dsout.Vc.isel(x=subset_r,y=subset_az),\
          headwidth=1.,alpha=0.7,zorder=10,color='orange',label='WNs')
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.grid(True)
ax.legend(loc='upper right')
plt.axis('equal')
xlims = ax.get_xlim()
ax.set_xlim(xlims)
fig.savefig(os.path.join(path_figs,os.path.split(img)[-1].split('.nc')[0]+'_wind_streaks_comp.png'),dpi=300)
plt.close(fig)