import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import colormap

from mpl_toolkits.basemap import Basemap

def def_map(lon,lat,lon_spc,lat_spc,ax=None):
    map = Basemap(projection = 'merc',llcrnrlon = np.nanmin(lon)-lon_spc,llcrnrlat = np.nanmin(lat)-lat_spc,urcrnrlon = np.nanmax(lon)+lon_spc,urcrnrlat \
                  = np.nanmax(lat)+lat_spc,resolution='l',ax=ax)
    return map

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

def def_map_objects(map, nb_par, nb_mer, par_spacing=None, mer_spacing=None, tickfontsize=10, bmbl=False, etopo=False, rotate_labels=0.):
    map.drawcoastlines()
    map.drawcountries()
    if (bmbl==False) & (etopo==False):
        map.drawmapboundary(fill_color='azure')
        map.fillcontinents(color='#ddaa66',lake_color='azure')
    elif bmbl != False:
        map.bluemarble()
    elif etopo!=False:
        map.etopo()
    map.drawcountries()
    if par_spacing==None:
        parallels = np.arange(np.floor(map.llcrnrlat*10+1)/10.,np.floor(map.urcrnrlat*10+1)/10.,(np.floor(map.urcrnrlat*10+1)/10.-np.floor(map.llcrnrlat*10+1)/10.)/nb_par)
    else:
        parallels = np.arange(np.floor(map.llcrnrlat)+1,np.floor(map.urcrnrlat)+1,par_spacing)
    if mer_spacing==None:
        meridians = np.arange(np.floor(map.llcrnrlon*10+1)/10.,np.floor(map.urcrnrlon*10+1)/10.,(np.floor(map.urcrnrlon*10+1)/10.-np.floor(map.llcrnrlon*10+1)/10.)/nb_mer)
    else:
        meridians = np.arange(np.floor(map.llcrnrlon)+1,np.floor(map.urcrnrlon)+1,mer_spacing)

    par_objects = map.drawparallels(parallels,labels = [1,0,0,0],fontsize = tickfontsize)
    mer_objects = map.drawmeridians(meridians,labels = [0,0,0,1],fontsize = tickfontsize)
    if rotate_labels!=0:
        for m in mer_objects:
            try:
                mer_objects[m][1][0].set_rotation(rotate_labels)
            except:
                pass
        for p in par_objects:
            try:
                par_objects[p][1][0].set_rotation(rotate_labels)
            except:
                pass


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
