#!/home/ana/anaconda3/bin/python3
# *- coding: utf-8 -*-
"""
Created on Wed May 27 09:00:04 2020

@author: paulo
and modified by: anaclarabmariani

Apply automated filter to altimeter data from the Tropical Atlantic region, 
between 6°N and 6°S
"""


import numpy as np
import pandas as pd
from fir import maxvar, varexp, f_longterm, f_annual, f_semiannual,\
    get_zg, get_cLTA, get_aux, get_basin,\
    get_gparms, f_eddies, d2r
from class_fft import FFT
from class_filter import filter_wave, manual_filter
from collections import OrderedDict as od
from xarray import Dataset
from scipy.interpolate import interp1d, griddata
from scipy.fft import fft, fftfreq, fftshift
from scipy.signal import detrend, find_peaks
from scipy.stats import mode
import matplotlib.pyplot as plt
from matplotlib import rc
from matplotlib.dates import YearLocator, DateFormatter, date2num
from matplotlib.ticker import (StrMethodFormatter, MultipleLocator)
import glob


def save_nc():
    '''
    Saves the output file, variables are specific to this program
    '''
    outfile = '/data/anamariani/resultados_lagrangian_TIW/filter_waves/hovs_filt_{:.2f}_filtro_semi-auto_1.nc'.format(lat)
    print('[save_nc] Saving {:}'.format(outfile))
    ddout = {}  # clean ddout just in case
    ddout = {'time': {'dims': 'time', 'data': jtime, 'attrs': {'units': 'd'}},
             'lat': {'dims': [], 'data': lat, 'attrs': {'units': 'deg N/S'}},
             'lon': {'dims': 'lon', 'data': xio, 'attrs': {'units': 'deg E/W'}}}
    encoding = {}

    for key in z_c.keys():
        ddout.update({'z_'+key: {'dims': ('time', 'lon'), 'data': z_c[key],
                                 'attrs': {'units': 'mm', 'descr': 'sea level anomaly filtered'}}})
        encoding.update({'z_'+key: {'dtype': 'int16', 'scale_factor': 0.01, 'zlib': True,
                                    '_FillValue': -9999}})
        ddout.update({'A_'+key: {'dims': [], 'data': A[key],
                                 'attrs': {'units': 'mm', 'descr': 'amplitude'}}})
        encoding.update({'A_'+key: {'dtype': 'int16', 'scale_factor': 0.01,
                                    'zlib': True, '_FillValue': -9999}})
        ddout.update({'vx_'+key: {'dims': [], 'data': vx[key],
                                  'attrs': {'units': 'unitless', 'descr': 'variância explicada em relação ao sinal original'}}})
        encoding.update({'vx_'+key: {'dtype': 'int16', 'scale_factor': 0.01,
                                     'zlib': True, '_FillValue': -9999}})
    for key in L.keys():
        ddout.update({'L_'+key: {'dims': [], 'data': L[key], 'attrs': {'units': 'km',
            'descr': 'comprimento de onda'}}})
        encoding.update({'L_'+key: {'dtype': 'int16', 'scale_factor': 1.0,
                                    'zlib': True, '_FillValue': -9999}})
        ddout.update({'Le_'+key: {'dims': [], 'data': Le[key], 'attrs': {'units': 'km',
            'descr': 'erro associado à estimativa do comprimento de onda'}}})
        encoding.update({'Le_'+key: {'dtype': 'int16', 'scale_factor': 1.0,
                                     'zlib': True, '_FillValue': -9999}})
        ddout.update({'T_'+key: {'dims': [], 'data': T[key], 'attrs': {'units': 'km', 
            'descr': 'período da onda'}}})
        encoding.update({'T_'+key: {'dtype': 'int16', 'scale_factor': 0.01,
                                    'zlib': True, '_FillValue': -9999}})
        ddout.update({'Te_'+key: {'dims': [], 'data': Te[key], 'attrs': {'units': 'd', 
            'descr': 'erro associado ao período da onda'}}})
        encoding.update({'Te_'+key: {'dtype': 'int16', 'scale_factor': 0.01,
                                     'zlib': True, '_FillValue': -9999}})
        ddout.update({'cp_'+key: {'dims': [], 'data': cp[key], 'attrs': {'units': 'km', 
            'descr': 'velocidade de fase'}}})
        encoding.update({'cp_'+key: {'dtype': 'int16', 'scale_factor': 0.01,
                                     'zlib': True, '_FillValue': -9999}})
        ddout.update({'cpe_'+key: {'dims': [], 'data': cpe[key], 'attrs': {'units': 'km', 
            'descr': 'erro associado à velocidade de fase'}}})
        encoding.update({'cpe_'+key: {'dtype': 'int16', 'scale_factor': 0.01,
                                      'zlib': True, '_FillValue': -9999}})
    ds = Dataset.from_dict(ddout)
    ds.to_netcdf(outfile, format='NETCDF4', encoding=encoding)
    return ds
# -----------------------------------------------------------------------------



def write_report():
    '''
    Write a little report, variables are specific to this program
    '''
    for key in z_c.keys():
        print('------------------------ write_report -----------------------------')
        if key[0:2] == 'R_':
            print('{:} -> cp=({:5.1f} +- {:5.1f})km/d,'.format(key, cp[key], cpe[key]))
            print('L=({:.0f} +- {:.0f})km,'.format(L[key], Le[key]))
            print('T=({:.0f} +- {:.0f})d,'.format(T[key], Te[key]))
            print('A={:.0f}mm'.format(A[key]))
        else:
            print('{:} -> A={:5.1f}mm'.format(key, A[key]))
        print('vx={:.0f}%'.format(vx[key]))
        print('--------------------------------------------------------------------')
# -----------------------------------------------------------------------------


def plot_hovs():
    '''
    Plots the Hovmollers, variables are specific to this program
    Output:
        - figure and axes elements [matplotlib objects]
    '''
    rc('image', cmap='RdBu_r')
    rc('font', family={'family': 'serif', 'serif': ['Times'],
                  'size': 10})
    rc('text', usetex=True)

    fig, ax = plt.subplots(nrows=1, ncols=len(z_c), num=3, clear=True, sharey=True,
                           figsize=(16, 10))
    ax0 = np.ravel(ax) #(?) Porque unidimensionalizar o eixo? - acho que não precisa disso aqui

    for a, key in enumerate(z_c.keys()):
        zm = z_c[key].mean()
        zs = z_c[key].std()
        if a <= 1:
            vmin = zm - 2*zs
            vmax = zm + 2*zs
        else:
            vmin = -3*zs
            vmax = 3*zs
        pc = ax0[a].pcolormesh(xio, date2num(time), z_c[key],
                               vmin=vmin, vmax=vmax,
                               shading='auto')
        plt.colorbar(pc, ax=ax0[a], orientation='horizontal',
                     extend='both', pad=0.04, fraction=0.03, format='%d',
                     ticks=np.linspace(vmin, vmax, 5))
# format the ticks etc.
        mkey = key.replace('_', ' ')
        ax0[a].set_title(r'{:}, $\sigma^2_p$={:.0f}'.format(
            mkey.capitalize(), vx[key]))
        ax0[a].xaxis.set_major_locator(plt.MultipleLocator(
            int((xio[-1]-xio[0])/20)*10))
        ax0[a].xaxis.set_minor_locator(plt.MultipleLocator(
            int((xio[-1]-xio[0])/20)*5))
        if a == 0:
            iyea = YearLocator()
            years_fmt = DateFormatter('%Y')
        ax0[a].xaxis.set_major_formatter(StrMethodFormatter(r"{x:.0f}$^\circ$W"))
        ax0[a].yaxis.set_major_locator(iyea)
        ax0[a].yaxis.set_major_formatter(years_fmt)
        ax0[a].yaxis.grid(alpha=0.5)
        ax0[a].xaxis.grid(alpha=0.5)
    plt.tight_layout(w_pad=0, h_pad=1)
    return fig, ax0
# -----------------------------------------------------------------------------

def select_basin(lat, zg):
    '''
    Crop the edges of the data where the continents are present
    and where is no valid data to be analysed.
    Input:
        - lat: latitude of the Hovmoller [float]
        - zg: array of sea level high (SSH) values for each 
            grid point (lon,time) in the Hovmoller [numpy array]
    Output:
        - z: array of SSH values croped in the edges [numpy array]
        - xio: longitudes of z [numpy array/vector]
    '''
    xio = x
    nxio = len(xio)
    z = zg[:, :].filled()
    # fix mismatch between continental mask and cmems data
    zm0 = z.mean(axis=0)
    mm0 = np.where(zm0 != zg.fill_value)[0] #pontos em que tem dado (não é continente)
    # check if enough data remains to be processed
    if len(mm0) <= minxlen:
        print('[select_basin] 2 - Narrow basin ({:}), nothing to do.'.format(lat))
        return ([-99999], 0)
    # crop the empty edges
    i0 = np.min(mm0)
    i1 = 1 + np.max(np.where(zm0 != zg.fill_value))
    if (i0 != 0) or (i1 != nxio): #conferindo se os indices dos continentes na mascara corresponde aos do dado real e corrigindo
        z = z[:, i0:i1]
        xio = xio[i0:i1]
        nxio = len(xio)
    # check if enough data remains to be processed
    if nxio <= minxlen:
        print('[select_basin] 3 - Narrow basin ({:}), nothing to do.'.format(lat))
        return ([-99999], 0)
    return (z, xio)

# -----------------------------------------------------------------------------


def filter_z(z):
    '''
    Applies a chain of convolution filters to decompose
    the original SSH matrix into different components (annual signal, 
    semiannual signal, and propagating Rossby waves).
    
    Input:
        - z: SSH (Sea Surface Height) matrix to be filtered [numpy array].
        
    Output:
        - z_c: Filtered components [ordered dict].
        - L, Le: Mean and standard deviation of the wavelength 
                 for each filtered component [ordered dict].
        - T, Te: Mean and standard deviation of the period 
                 for each filtered component [ordered dict].
        - cp, cpe: Mean and standard deviation of the phase velocity 
                   for each filtered component [ordered dict].
        - A: Amplitude of each filtered component [ordered dict].
        - vx: Percentage of variance from the original data 
              explained by each filtered component [ordered dict].
    '''

    tn = np.arange(len(time))*delt
    xn = np.arange(len(xio))*delx

    # Initialize all outputs as ordered dictionaries
    z_c, L, Le, T, Te, cp, cpe, A, vx = od(), od(), od(), od(), od(), od(), od(), od(), od()

     # Test data: replace real data with sinusoidal waves or random data for testing purposes
    just_for_test = False # Set to True to test if the filter works
    if just_for_test is True:
        xx, tt = np.meshgrid(111*xio-xio[0], np.arange(len(time)))
        #AA = 100
        #z = AA*np.sin((2*np.pi/2000)*xx + (2*np.pi/66)*tt)
        a = np.random.randn(z.shape[0], z.shape[1])
        m = z.mean()
        s = z.std()
        print('Z: Media - {:.2f}, Std - {:.2f}'.format(m,s))
        z = a*s + m
        print('Z: Media - {:.2f}, Std - {:.2f}'.format(z.mean(),z.std()))

    # Save original SSH matrix
    z_c['ori'] = z.copy()

    # Assume sinusoidal signal; calculate amplitude as sqrt(2)*std(
    A['ori'] = np.sqrt(2)*np.std(z_c['ori'])

    # Extract trend and very low-frequency, non-propagating signal
    z_c['longterm'] = f_longterm(z, ny=7, delt=delt) # 7 years - Maximum interval between two Atlantic Niño events
    z_c['longterm'] = maxvar(z_c['longterm'], z)*z_c['longterm'] # Compensate for smoothing introduced by filter
    A['longterm'] = np.sqrt(2)*np.std(z_c['longterm'])
    z = z_c['ori'] - z_c['longterm'] # Subtract long-term component from the original data
    print('[filter_z] Long term signal extracted.')

    # Extract annual signal (basin-wide signal with an annual frequency)
    z_c['annual'] = f_annual(z, delt)
    z_c['annual'] = maxvar(z_c['annual'], z)*z_c['annual']
    A['annual'] = np.sqrt(2)*np.std(z_c['annual'])
    z = z - z_c['annual']
    print('[filter_z] Annual signal extracted.')

    # Further filtering loop based on FFT and user input
    z_exp = z.copy()
    keep_filtering = True
    while keep_filtering:
        ## Apply Fast Fourier Transform (FFT) along longitudinal (for each time) and time (for each longitude) axes
        fft = FFT(z, delt, delx, lat)
        n = int(input('How many peaks do you want to identify in the Fast Fourrier Transform?'))
        # Plot mean FFT for time and longitudinal axes
        fig, ax, mft, mfx = fft.show_FFT_mean(n)

        print('Do you want to:')
        print('- select a component with one of the following specific periods (peaks in the FFT mean) [press "p"]?')
        for ii in range(n):
            print('{} - {:.0f} days \n'.format(ii, 1/mft[ii]))
        print('- select the waves manually in the Hovmoller [press "m"]?')
        print('- use pre-filtered data [press "c"]?')
        print('- Or stop filtering [press "s"]? \n')
        # Collect the user's choice for the next action
        s = str(input('[p/m/c/s]'))
        
        if s == 'p':
            # User chose to filter based on the FFT peaks
            # Fixing the period
            T1 = float(input('Which period (in days) do you want to select? '))

            keep_tryng = True
            while keep_tryng:
                # Allow the user to test different wavelengths (L) for the selected period
                Test = str(input('Do you want to test different wavelengths (L)? [y/n]:'))
                if Test == 'y':
                    L1 = float(input('Enter the first wavelength to test (in km): \n'))*(-1)
                    L2 = float(input('Enter the first wavelength to test (in km): \n'))*(-1)
                    I = int(input('Enter the interval between wavelengths to test (in km): \n'))*(-1)
                    L_t = np.arange(L1,L2,I)
                    var_teste = np.zeros(len(L_t))

                    for u, ll in enumerate(L_t):
                        # For each wavelength, filter and calculate the explained variance 
                        # for the possible filtered component
                        fwave = filter_wave(delx, delt, lat, z, T1, ll, z_c['ori'])
                        var_teste[u] = fwave.vari_expl()
                    
                    # Display the explained variance and corresponding wavelengths
                    print('Explained Variance')
                    print(var_teste)
                    print('Wavelengths (L)')
                    print(L_t)

                    # Plot the explained variance vs. wavelength for visual analysis
                    plt.figure()
                    plt.plot(L_t, var_teste)
                    plt.pause(10)

                    # Suggest the best wavelength based on maximum explained variance
                    print('The wavelength (L) with maximum explained variance for the period {} days was: {}'.format(T1,L_t[var_teste == var_teste.max()]))
                
                # Ask the user to choose the final wavelength (L) for filtering
                L1 = float(input('Enter the wavelength (L) to use: \n'))*(-1)

                # Apply the wave filter with the selected period (T1) and wavelength (L1)
                fwave = filter_wave(delx, delt, lat, z, T1, L1, z_c['ori'])

                # Display the original SSH (before apply the filter), filtered component (selected period and wavelength) 
                # and the residual (after subtract the filtered component) 
                fig3, ax3 = fwave.show_hovs(tn, xn)
                res = z - fwave.matriz_filtro()

                # Show FFT of the residual to verify if the selected signal was correctly filtered
                fft_r = FFT(res, delt, delx, lat)
                fig4, ax4, mft2, mfx2 = fft_r.show_FFT_mean(n)
                print('Remaining peak periods (in days):')
                print(1/mft2)
                print('Remaining peak wavelengths (in km):')
                print(1/mfx2)

                # Ask the user if the filtering result is satisfactory
                bom = input('Was the filtering result satisfactory? Can we proceed to the next component? [y/n]: ')
                
                # If yes, save the filtered component and update the residual data
                if bom == 'y':
                    if L1 < 0:
                        Rc = 'R_' + str(int(T1))
                    else:
                        Rc = 'K_' + str(int(T1))
                    z_c[Rc] = fwave.matriz_filtro()
                    cp[Rc], cpe[Rc], L[Rc], Le[Rc], T[Rc], Te[Rc], A[Rc] = fwave.get_param()
                    z = z - z_c[Rc]
                    keep_tryng = False
        elif s == 'm':
            # User opted to manually select waves from the Hovmöller diagram 
            # in order to estimate the period (P) and wavelength (L) to filter
            fwave_m = manual_filter(delx, delt, lat, z, z_c['ori'], tn, xn)

            # Display the result from the manual selection in the Hovmöller diagram
            fig, ax = fwave_m.show_hovs(tn, xn)

             # Ask if the manual selection was good
            bom = input('Was the manual filtering result satisfactory? Can we proceed to the next component? [y/n]: ')
            
            if bom == 'y':
                # Get phase velocity and period from the manually selected waves
                cp1, T1 = fwave_m.retn_cp() 
                Rc = 'R_' + str(int(T1)) if cp1 < 0 else 'K_' + str(int(T1))

                # Apply the convolution filter based on the selected parameters
                z_c[Rc] = fwave_m.matriz_filtro()
                z = z - z_c[Rc]
                cp[Rc], cpe[Rc], L[Rc], Le[Rc], T[Rc], Te[Rc], A[Rc] = fwave_m.get_param()

                # Save the filtering parameters for further analysis
                df = fwave_m.df_selected()
                df.to_csv('/data/anamariani/resultados_lagrangian_TIW/filter_waves/param/periods_lat{:.2f}_componet_{}.csv'.format(lat,Rc))
                T0, L0, cp0_npz, temp_m, lon_m, temps, lons = fwave_m.save_param('/data/anamariani/resultados_lagrangian_TIW/filter_waves/param/ondas_selecionadas_lat{:.2f}_componet_{}.npz'.format(lat,Rc))
        elif s == 'c':
            # User opted to continue with pre-filtered data

            #Read the file with the parameters from a previusly selected waves
            arq = input('Enter the file name for pre-filtered parameters:\n')
            par = pd.read_csv('/data/anamariani/Documents/resultados_lagrangian_TIW/filter_waves/param/'+arq)
            
            # Extract pre-selected period (T1) and wavelength (L1)
            T1 = par['T filter'][0]
            L1 = par['L filter'][0]
            print('[filter_z] --- supervised parameters ---')
            print('[filter_z] T1=({:.1f}) days'.format(T1))
            print('[filter_z] L1=({:.0f}) km\n'.format(L1))

            # Name the component based on the phase velocity
            Rc = 'R_' + str(int(T1)) if par['Cp selected'].mean() < 0 else 'K_' + str(int(T1))

            # Apply the wave filter using pre-filtered parameters
            fwave = filter_wave(delx, delt, lat, z, T1, L1, z_exp)
            z_c[Rc] = fwave.matriz_filtro()
            cp[Rc], cpe[Rc], L[Rc], Le[Rc], T[Rc], Te[Rc], A[Rc] = fwave.get_param()

            # Print the results
            print('[filter_z] --- unsupervised parameters ---\n',
            '[filter_z] Equatorial wave component ',
            '[{:}] found, T0 = {:.0f} days,\n'.format(Rc, T[Rc]),
            '[filter_z] L0={:.0f} km, and cp={:.1f} km/d.'.format(L[Rc], cp[Rc]))

            # Calculate and display explained variance
            fvar = 100*varexp(z_exp, z_c[Rc])
            print('[filter_z] z[{:}] explains {:.0f} % of the input variance.'.format(Rc, fvar))
            
            #Subtract the filtered component
            z = z - z_c[Rc]

        elif s == 's':
            # User opted to stop the filtering process
            keep_filtering = False

        else:
            # Invalid input
            print('Invalid option. Please, try again.')
    
    # Save residual component after filtering
    z_c['residual'] = z.copy()
    A['residual'] = np.sqrt(2)*np.std(z_c['residual'])

    # Calculate variance explained by each component
    for key in z_c.keys():
        vx[key] = 100*varexp(z_c['ori'], z_c[key])

    return z_c, L, Le, T, Te, cp, cpe, A, vx
            
    # ==================================================================================

# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------




#Path of the altimeter data files divided by latitude
path = '/data/anamariani/Data/MGLORYS_analysis/ssh_new/'
files = glob.glob(path + '*.nc')

#List with all the latitudes to be processed
lats = [6.78, ]

# minimum number of points in the longitudinal direction worth processing
minxlen = 25

delt = 1     # temporal grid spacing in days
delx = 0.083  # longitudinal grid spacng in degrees

# -----------------------------------------------------------------------------

for lat in lats:
    # read coordinates and shapes
    nx, nt, x, lat, time, jtime = get_aux(path + 'psy4v3r1-SSH-lat{:.2f}.nc'.format(lat))
    # Parameters
    f0, beta, Omega, Re = get_gparms(lat)
    
    plt.close('all')
    # load global data 2D array to be filtered (SSH data in meters that is converted in mm)
    zg = get_zg(lat, path)
    print('[main] Processing lat={:}'.format(lat))
    #Crop the edges of the basin
    (z, xio) = select_basin(lat, zg)
    if np.isnan(z).any():
        print(np.where(np.isnan(z)==True))
# =============================================================================
    #Filter components
    z_c, L, Le, T, Te, cp, cpe, A, vx = filter_z(z)


    # print the parameters
    write_report()
#
    # Saving the data filtered
    ds = save_nc()
#
    # Plotting the Hovmollers
    fig, ax0 = plot_hovs()
    print('Salvando a figura...')
    fig.savefig('/home/anamariani/Documents/Extra_curriculares/Artigo_TIW_lagrangianas/Resultados/figuras_teste/teste_hovs_latitude{:.2f}_filtro_semi-auto_1.png'.format(lat), dpi=300)
    print('Salvo <3')
#
# =============================================================================
