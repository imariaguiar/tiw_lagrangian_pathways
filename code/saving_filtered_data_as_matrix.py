# -*- coding: utf-8 -*-
"""
Script  to save the data filtered for each
latitude in one single file as consistent
matrix.

Created on Fri Oct 11 17:10 2024
@author: anaclarabmariani
"""


def get_aux():
    '''
    Function that read auxiliary data (lat,lon,time) from one of 
    the netcdf files.
    '''
    #path from the data
    fn = '/data/anamariani/Data/MGLORYS_analysis/ssh_new/psy4v3r1-SSH-lat4.12.nc'

    #read the file
    f = xr.open_dataset(fn)

    #get variables
    lon = f.lon.values
    l1 = f.lat.values[0]
    lat = np.arange(l1,6.86,0.083)[::2] ## data was filtered for each two latitudes
    time = f.time_counter.values
    faket = np.arange(0,len(time),1)
 
    return time, faket, lat, lon


import numpy as np
import xarray as xr
import glob 
import ffmpeg
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import datetime as dt
import matplotlib.pyplot as plt
import cmocean as cmo
from scipy.interpolate import griddata

print('Reading variables...')
g = glob.glob('/data/anamariani/resultados_lagrangian_TIW/filter_waves/*.nc')

time, faket, lat, lon = get_aux()
time2 = [dt.date(2007, 1, 1) + dt.timedelta(days=int(tt)) for tt in faket]
jtime = [dt.date.toordinal(time2[j]) for j in range(len(time))]

print(time)

fil = np.ones((len(time), len(lat), len(lon)))*np.nan

comp = {'z_R_30':fil.copy(),}
dk = list(comp.keys())

print('Begin loop for construct the main matrix for TIW component...')

for i, gg in enumerate(g):
	#reading filtered latitude file
	f = xr.open_dataset(gg)

	#finding the latitude and longitude limits positions
	ny = np.where(lat == f.lat.values) [0][0]
	nx1 = np.where(lon == f.lon.values[0])[0][0]
	nx2 = np.where(lon == f.lon.values[-1])[0][0]

	#Selecting the component with period from 20 to 55 days 
	keys = np.array(list(f.keys()))
	x = np.arange(20,55)
	range_c30 = ['z_R_{}'.format(i) for i in x]
	key = np.intersect1d(range_c30,keys)

	#allocating the filtered component in the new matrix 
	comp[dk[0]][:,ny,nx1:nx2+1] = f[key[0]].values

print('Matrix ready')

print(comp['z_R_30'])

plt.figure()
cb_1 = plt.pcolormesh(lon,lat,comp['z_R_30'][-1,:,:],cmap=cmo.cm.balance)
plt.colorbar(cb_1)

#Saving the data
ds = xr.Dataset(
		data_vars=dict(ssh_alt=(['time', 'latitude', 'longitude'], comp['z_R_30'])),
		coords=dict(latitude=(['latitude'], lat), longitude=(['longitude'], lon), time=time)
		)
ds.to_netcdf('/data/anamariani/resultados_lagrangian_TIW/filter_waves/single_data_regular_grid/dados_GLO_all_filtered_regular_grid.nc')