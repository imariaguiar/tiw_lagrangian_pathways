# -*- coding: utf-8 -*-
"""
Cass that uses QG formulation calculate the geostrophic and ageostrophic components of the velocity
obtained from the sea surface high values.

The grid used is a curvilinear grid from GLO12 model.

Created on Mon Jan 18 09:26:44 2021
@author: polito

Modified to use SSH GLORYS data and converted into a class on Fri Oct 4 15:02 2024
@coauthor: anaclarabmariani
"""

def rho_mean(T, S, lat, lon, depth):
	'''
	Calculates a mean density based on
	a mean density profile, that is estimated
	using a given Salinity and Temperature profiles.
	Input:
	- T: temperature profile [np.array]
	- S: salinity profile [np.array]
	- lat: mean latitude for the area [float]
	- lon: mean longitude for the area [float]
	- depth: depth from the temperature and salinity profiles
	'''
	p = gsw.conversions.p_from_z(depth, lat, geo_strf_dyn_height=0, sea_surface_geopotential=0)

	#Calculate the absolute salinity, conservative temperature and density
	SA = gsw.SA_from_SP(S, p, lon, lat)
	CT = gsw.CT_from_t(SA, T, p)
	rho = gsw.density.rho(SA, CT, p)

	#calculate the mean density from the profile
	rho_0 = np.nanmean(rho)

	return rho_0

#importing packages
import numpy as np
import gsw
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeLocator as lol
from cartopy.mpl.ticker import LongitudeFormatter as lof
from cartopy.mpl.ticker import LatitudeLocator as lal
from cartopy.mpl.ticker import LatitudeFormatter as laf
from matplotlib import rc, rcParams


class qg_velocities:
	def __init__ (self, eta, lat, lon, time, dt, T, S, depth, grid='regular'):
		'''
		Input:
		- eta: SSH data from the altimeter, model or reanalysis [np.array - mm]
		- lat: latitude values for each grid point of the dataset [np.array - °]
		- lon: longitude values for each grid point of the dataset [np.array - °]
		- time: time values for each time step from the model [datetime64[ns]] 
		- dt: time step from the model [days]
		- T and S: mean temperature in situ [°C] and salinity [PSU] profile [np.array]
		- depth: depth from the T and S profiles [np.array]
		- grid: grid format ('curvilinear' or 'regular'). Default: 'regular'
		'''

		#constants and conversions used in the velocity calculations
		d2r = np.deg2rad # ° to rad
		d2m = 111195 # ° to m
		d2s = 86400 # day to s
		self.g = 9.81 # gravity [m/s²]
		a = 6371000 # Earth's radius in m
		Omega = 2*np.pi/d2s # Earth's angular velocity

		lat_mean = np.nanmean(lat) # mean latitude
		lon_mean = np.nanmean(lon) # mean longitude

		#compute a mean density from the given climatological T and S profiles
		self.rho_0 = rho_mean(T, S, lat_mean, lat_mean, depth) #mean rho [kg/m³]

		#calculate useful parameters (Corioli parameter, Rossby radius of deformation, beta parameter,etc)
		self.f = 2*Omega*np.sin(d2r(lat)) ## Corioli parameter [1/s]
		self.beta =  2*Omega*np.sin(d2r(lat))/a ## beta parameter [1/s*m]

		# grid in meters
		self.lon_m, self.lat_m = (lon-np.nanmax(lon))*d2m, (lat-np.nanmin(lat))*d2m
		self.lon_m = self.lon_m*np.cos(d2r(lat))

		#saving variables in the class
		self.grid = grid
		self.lat = lat
		self.lon = lon
		self.time = time
		self.eta = eta/1000 #mm to m
		self.dt = dt*d2s #delta t in seconds [s]

		# use hydrostatic to get pressure and its time derivative
		self.p = self.rho_0*self.g*self.eta


	def velocities_3Dregular_grid(self):
		'''
		Calculate the spacial derivatives for
		the geostrophic and ageostrophic velocity
		in a 3D regular grid
		Output:
		- u_g: zonal component from geostrophic velocity u_g(t,y,x) [np.array]
		- v_g: meridional component from geostrophic velocity v_g(t,y,x) [np.array]
		- u_a: zonal component from ageostrophic velocity u_a(t,y,x) [np.array]
		- v_a: meridional component from ageostrophic velocity v_a(t,y,x) [np.array]
		'''

		u_g, v_g, u_a, v_a = np.ones(self.eta.shape)*np.nan, np.ones(self.eta.shape)*np.nan, np.ones(self.eta.shape)*np.nan, np.ones(self.eta.shape)*np.nan

		_, dx = np.gradient(self.lon_m, edge_order=2)
		dy,_ = np.gradient(self.lat_m, edge_order=2)

		for i,tt in enumerate(self.time):

			# calculate the eta and pressure temporal derivatives
			if i == 0: #edges of the derivative
				detadt = (self.eta[i+1,:,:] - self.eta[i,:,:])/(self.dt)
			elif i == len(self.time)-1:
				detadt = (self.eta[i,:,:] - self.eta[i-1,:,:])/(self.dt)
			else: #numerical decomposition with central differences
				detadt = (self.eta[i+1,:,:] - self.eta[i-1,:,:])/(2*self.dt)

			dpdt = self.rho_0*self.g*detadt

			#meridional and zonal pressure gradients for each time
			dpdy, dpdx = np.gradient(self.p[i,:,:], edge_order=2)
			dpdx = dpdx/dx
			dpdy = dpdy/dy

			#meridional and zonal gradients from the time derivatime pressure gradient
			d2pdtdy, d2pdtdx = np.gradient(dpdt, edge_order=2)
			d2pdtdx = d2pdtdx/dx
			d2pdtdy = d2pdtdy/dy

			#calculate geostrophic velocities
			u_g[i,:,:] = -(1/(self.rho_0*self.f))*dpdy
			v_g[i,:,:] =  (1/(self.rho_0*self.f))*dpdx
			# ...and its time derivative
			dugdt = -(1/(self.rho_0*self.f))*d2pdtdy
			dvgdt =  (1/(self.rho_0*self.f))*d2pdtdx

			# We will need the 4 strain rates for QGPV conservation
			dugdy, dugdx = np.gradient(u_g[i,:,:], edge_order=2)
			dvgdy, dvgdx = np.gradient(v_g[i,:,:], edge_order=2)
			dugdy = dugdy/dy
			dugdx = dugdx/dx
			dvgdy = dvgdy/dy
			dvgdx = dvgdx/dx

			#ageostrophic v:             beta term                           d/dt term                  non-linear terms
			u_a[i,:,:] = -(1/self.f)*self.beta*(self.lat_m*u_g[i,:,:]) - (1/self.f)*dvgdt - (1/self.f)*u_g[i,:,:]*dvgdx - (1/self.f)*v_g[i,:,:]*dvgdy
			v_a[i,:,:] = -(1/self.f)*self.beta*(self.lat_m*v_g[i,:,:]) + (1/self.f)*dvgdt + (1/self.f)*u_g[i,:,:]*dugdx + (1/self.f)*v_g[i,:,:]*dugdy

		return u_g, v_g, u_a, v_a

	def velocities(self):
		'''
		Return geostrophic and ageostrophic velocities
		if the grid is a 3D regular grid
		'''
		if self.grid == 'regular':
			u_g, v_g, u_a, v_a = self.velocities_3Dregular_grid()
			return u_g, v_g, u_a, v_a
		else:
			print('This grid is not regular')

	def plot_eta_and_v(self, dd, u_g=None, v_g=None, u_a=None, v_a=None):
		'''
		Plotting the ssh data from
		the dataset in the third time
		step, and the geostrophic and
		ageostrophic velocities
		dd = time step index to plot [int]
		'''
		if (u_g is None) or (v_g is None) or (u_a is None) or (v_a is None):
			#velcitiy calculations if the velocities were not previusly calculated
			u_g, v_g, u_a, v_a = self.velocities()

		#Image source details
		rc('font', family={'family': 'serif', 'serif': ['Times']})
		rc('text', usetex=True)

		#cartopy features
		tr = ccrs.PlateCarree()
		land_resolution = '50m'
		land_poly = cfeature.NaturalEarthFeature('physical', 'land', land_resolution, edgecolor='k', zorder=1, facecolor=cfeature.COLORS['land'])

		#plt.ion()
		plt.close()
		plt.clf()

		#figure plot
		fig, ax = plt.subplots(1, 1, subplot_kw={'projection': tr}, figsize=(23, 3))

		#colormap 
		cmap = plt.cm.RdBu_r

		m = np.nanmean(self.eta[:,:,:]*1000)
		s = np.nanstd(self.eta[:,:,:]*1000)
		vmax = m + 3*s
		vmin = -vmax

		#plotting eta
		pc = ax.pcolormesh(self.lon, self.lat, self.eta[dd,:,:]*1000, cmap=cmap, transform=tr, shading='nearest', vmax=vmax, vmin=vmin)
		fig.colorbar(pc, ax=ax, label=r'$\eta$ (mm)', extend='both', pad=0.004, fraction=0.0046, format='%d', ticks=np.linspace(vmin, vmax, 5))

		#axis title
		ax.set_title(str(self.time[dd])[8:10]+'/'+str(self.time[dd])[5:7]+'/'+str(self.time[dd])[:4])

		#grid configurations
		ag = ax.gridlines(crs=tr, draw_labels=True,
                  xlim=(self.lon[0,0], self.lon[0,-1]), ylim=(self.lat[0,0], self.lat[-1,0]),
                  linewidth=0.7, linestyle=':')
		ag.xlocator = lol(min_n_ticks=9)
		ag.ylocator = lal(min_n_ticks=5)
		ag.yformatter = laf()
		ag.top_labels = False
		ag.right_labels = False

		#congiguring velocity vectors
		i = 60
		mu = np.nanmean(np.sqrt(u_g*u_g + v_g*v_g))
		ma = np.nanmean(np.sqrt(u_a*u_a + v_a*v_a))
		s = 5e-3*i*(self.lon[0,1]-self.lon[0,0])/mu
		sa= s*ma/mu
		rmu = np.round(mu, 2)
		#rma = np.round(ma*1000, 2)
		rma = np.round(ma, 2)

		u_g, v_g, u_a, v_a = u_g[dd,:,:].squeeze(), v_g[dd,:,:].squeeze(), u_a[dd,:,:].squeeze(), v_a[dd,:,:].squeeze()

		#plotting velocity vectors
		q1 = ax.quiver(self.lon[::5,::5], self.lat[::5,::5], u_g[::5,::5], v_g[::5,::5],
						scale_units='x', scale=s, width=2e-3, zorder=3)
		qs1 = r'$\vec u_g=$'+f'{rmu}'+ r' m/s'
		qk1 = ax.quiverkey(q1, 0.65, 1.07, rmu, qs1, labelpos='E', coordinates='axes')
		q2 = ax.quiver(self.lon[::5,::5], self.lat[::5,::5], u_a[::5,::5], v_a[::5,::5],
			scale_units='x', scale=sa, width=2e-3, alpha=0.7, color='w', zorder=2)
		qs2 = r'$\vec u_a =$'+f'{rma}'#+ r'$\times10^{-3}$ m/s'
		qk2 = ax.quiverkey(q2, 0.80, 1.07, rma, qs2, labelpos='E',
			coordinates='axes', color='#666666')

		#adjusting the projection
		ax.coastlines(resolution=land_resolution, color='black', linewidth=1)
		ax.add_feature(land_poly)
		#ax.set_aspect('auto')
		
		plt.subplots_adjust(left=0.05, right=0.95, bottom=0.1, top=0.9)

		return fig, ax


















