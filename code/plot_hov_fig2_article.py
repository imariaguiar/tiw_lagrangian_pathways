#!/home/ana/anaconda3/bin/python3
# *- coding: utf-8 -*-
"""
Created on Mon Jun 31 13:26 2024

@author: anamariani - adaptado de @polito

Programa que filtra e substitui a componente filtrada de cerca de 30 dias
no arquivo.
"""

def plot_hovs(ttime, year, f, ax0,ax1):
	'''
	Plots the Hovmollers, variables are specific to this program
	'''

	index = [i for i, data in enumerate(ttime) if data.year == year]
	time = ttime[index]
	z_ori = f['z_ori'].values
	z_ori = z_ori[index,:]


	pc = ax0.contourf(lon, date2num(time), z_ori, levels = levels_ori, extend='both')
	plt.colorbar(pc, ax=ax0, orientation='horizontal',
					extend='both', pad=0.095, fraction=0.03, format='%d',
					ticks=np.linspace(levels_ori.min(), levels_ori.max(), 5))
	ax0.set_title('{} original'.format(year))
	ax0.xaxis.set_major_locator(plt.MultipleLocator(int((lon[-1]-lon[0])/20)*10))
	ax0.xaxis.set_minor_locator(plt.MultipleLocator(int((lon[-1]-lon[0])/20)*5))
	ax0.xaxis.set_major_formatter(StrMethodFormatter(r"{x:.0f}$^\circ$W"))


	iyea = MonthLocator()
	years_fmt = DateFormatter('%m')
	ax0.yaxis.set_major_locator(iyea)
	ax0.yaxis.set_major_formatter(years_fmt)
	ax0.yaxis.grid(alpha=0.5)
	ax0.xaxis.grid(alpha=0.5)

	z_30 = f[comp].values
	z_30 = z_30[index,:]

	pc = ax1.contourf(lon, date2num(time), z_30, levels = levels_30, extend='both')
	plt.colorbar(pc, ax=ax1, orientation='horizontal',
					extend='both', pad=0.095, fraction=0.03, format='%d',
					ticks=np.linspace(levels_30.min(), levels_30.max(), 5))
	ax1.set_title('{} filtered'.format(year))
	ax1.xaxis.set_major_locator(plt.MultipleLocator(int((lon[-1]-lon[0])/20)*10))
	ax1.xaxis.set_minor_locator(plt.MultipleLocator(int((lon[-1]-lon[0])/20)*5))
	ax1.xaxis.set_major_formatter(StrMethodFormatter(r"{x:.0f}$^\circ$W"))

	ax1.yaxis.grid(alpha=0.5)
	ax1.xaxis.grid(alpha=0.5)

	ax1.tick_params(axis='y', which='both', left=False, labelleft=False)

	#plt.tight_layout(w_pad=0, h_pad=1)
	return ax0,ax1
# -----------------------------------------------------------------------------



import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib import rc
from matplotlib.dates import MonthLocator, DateFormatter, date2num
from matplotlib.ticker import (StrMethodFormatter, MultipleLocator)
import cmocean.cm as cmo
import datetime as dt
from matplotlib.gridspec import GridSpec

lat = 5.11

f = xr.open_dataset('/media/ana/ana_mariani_dados/Documentos/Formacao_Educacao/Instituto_Oceanografico_USP/Mestrado/DADOS_MESTRADO/resultados_lagrangian_TIW/filter_waves/hovs_filt_{}_filtro_semi-auto_1.nc'.format(lat))

#componente de 20 a 55 dias
x = np.arange(20,55)
c30 = np.array(['z_R_{}'.format(i) for i in x])

keys = np.array(list(f.keys()))
comp = np.intersect1d(keys, c30)
comp = comp[0]

time = f.time.values
lon = f.lon.values

rc('image', cmap='RdBu_r')
rc('font', family={'family': 'serif', 'serif': ['Times'], 'size': 12})
rc('text', usetex=True)

ttime = np.array([dt.date.fromordinal(tt) for tt in time])

years = np.array([2009,2011,2016,2022])

fig = plt.figure(figsize=(7, 7))

gs = GridSpec(2, 5,
    width_ratios=[1, 1, 0.3, 1, 1],
    hspace=0.2)

mo = f['z_ori'].mean()
so = f['z_ori'].std()
levels_ori = np.linspace(mo-2*so,mo+2*so,30)

mf = np.nanmean(f[comp].values)
sf = np.nanstd(f[comp].values)
levels_30 = np.linspace(mf-3*sf,mf+3*sf,30)


ax0 = fig.add_subplot(gs[0, 0])
ax1 = fig.add_subplot(gs[0, 1], sharex=ax0, sharey=ax0)

ax0,ax1 = plot_hovs(ttime, years[0], f, ax0,ax1)

ax2 = fig.add_subplot(gs[0, 3], sharex=ax0)
ax3 = fig.add_subplot(gs[0, 4], sharex=ax0, sharey=ax2)

ax2,ax3 = plot_hovs(ttime, years[1], f, ax2,ax3)

ax4 = fig.add_subplot(gs[1, 0], sharex=ax0)
ax5 = fig.add_subplot(gs[1, 1], sharex=ax0, sharey=ax4)

ax4,ax5 = plot_hovs(ttime, years[2], f, ax4,ax5)

ax6 = fig.add_subplot(gs[1, 3], sharex=ax0)
ax7 = fig.add_subplot(gs[1, 4], sharex=ax0, sharey=ax6)

ax6,ax7 = plot_hovs(ttime, years[3], f, ax6,ax7)

axes = np.array([ax0,ax1,ax2,ax3,ax4,ax5,ax6,ax7])
letters = np.array(['a)','b)','c)','d)','e)','f)','g)','h)'])

bbox=dict(facecolor='white', alpha=0.8, edgecolor='none')

for i, ax in enumerate(axes):
	ax.text(0.20, 0.9, letters[i],transform=ax.transAxes, ha='right', va='bottom',
        fontsize=12, fontweight='bold',
        bbox=bbox)


plt.show()

print('Salvando a figura...')
fig.savefig('/home/ana/Documentos/instituto_oceanografico/lagrangian_article_figures/hovs_latitude{:.2f}_selected_years.png'.format(lat), dpi=300, bbox_inches='tight')
print('Salvo <3')