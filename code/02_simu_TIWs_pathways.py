"""
script to run TIWs paper lagrangian simulations

@author: marina aguiar
"""

import warnings
import datetime as datetime
from datetime import timedelta as delta
from glob import glob
import matplotlib.pyplot as plt
import xarray as xr
import parcels
import random
import os
import numpy as np
from parcels import FileWarning
import netCDF4 as nc

# function to delete particles that exit the domain and particle velocity output
def CheckOutOfBounds(particle, fieldset, time):
    if particle.state == StatusCode.ErrorOutOfBounds:
        particle.delete()
        
SampleParticle = parcels.JITParticle.add_variables(
    [
        parcels.Variable("U", dtype=np.float32, initial=np.nan),
        parcels.Variable("V", dtype=np.float32, initial=np.nan),
    ]
)
def SampleVel(particle, fieldset, time):
    # samples particle velocity in units of the mesh (deg/s or m/s)
    particle.U, particle.V = fieldset.UV[
        time, particle.depth, particle.lat, particle.lon, particle
    ]

# reading coords file
coords = nc.Dataset('/home/marina/Documents/tiw_nsec/release_coords.nc')
coords = coords.variables['__xarray_dataarray_variable__'][:]

# FIELDSET
# loading velocity data
data_path = '/data0/marina/glorys_data_filt_grid/'
mesh_mask = data_path + 'mask.nc'

ufiles = sorted(glob(data_path+'GLO12-U-*.nc'))
vfiles = sorted(glob(data_path+'GLO12-V-*.nc'))
wfiles = sorted(glob(data_path+'GLO12-W-*.nc'))

filenames = {'U': {'lon': mesh_mask, 'lat': mesh_mask, 'depth': wfiles[0],'data': ufiles},
             'V': {'lon': mesh_mask, 'lat': mesh_mask, 'depth': wfiles[0],'data': vfiles},
             'W': {'lon': mesh_mask, 'lat': mesh_mask, 'depth': wfiles[0],'data': wfiles}}

variables = {'U': 'vozocrtx', 'V': 'vomecrty', 'W':'vovecrtz'}

dimensions = {'U': {'lon': 'glamf', 'lat': 'gphif','depth': 'depthw', 'time': 'time_counter'},
              'V': {'lon': 'glamf', 'lat': 'gphif','depth': 'depthw', 'time': 'time_counter'},
              'W': {'lon': 'glamf', 'lat': 'gphif', 'depth': 'depthw', 'time': 'time_counter'}}

fieldset = parcels.FieldSet.from_nemo(filenames, variables, dimensions, allow_time_extrapolation=True)

# simulation
years = range(2007,2025)

for i in years:
    start_date = datetime.datetime(i, 6, 1)

    pset = parcels.ParticleSet(fieldset=fieldset,
                            pclass=SampleParticle,
                            lon=coords[:,1],
                            lat=coords[:,0],
                            time=start_date)

    output_file_name = f'nsec_JJA_{i}_filtered.zarr'
    output_file_path = os.path.join('/home/marina/Documents/tiw_nsec/traj_filtered', output_file_name)
    output_file = pset.ParticleFile(name=output_file_path, outputdt=delta(hours=24))

    pset.execute([parcels.AdvectionRK4, SampleVel, CheckOutOfBounds],
                runtime=delta(days=120),
                dt=delta(hours=1),
                output_file=output_file)

