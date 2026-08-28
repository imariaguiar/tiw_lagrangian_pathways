import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.patches as mpatches
from matplotlib import rc
from matplotlib.ticker import FormatStrFormatter

# settings
anos = np.arange(2007, 2025)

lon_min, lon_max = -55, 7
lat_min, lat_max = -7, 10

dl = 0.1
lon_bins = np.arange(lon_min, lon_max + dl, dl)
lat_bins = np.arange(lat_min, lat_max + dl, dl)

H_orig = np.zeros((len(lon_bins) - 1, len(lat_bins) - 1))
H_filt = np.zeros((len(lon_bins) - 1, len(lat_bins) - 1))

# functions
def get_positions(ds, lon_min, lon_max, lat_min, lat_max):
    lon = ds['lon'].values.flatten()
    lat = ds['lat'].values.flatten()

    mask = (
        ~np.isnan(lon) &
        ~np.isnan(lat) &
        (lon >= lon_min) & (lon <= lon_max) &
        (lat >= lat_min) & (lat <= lat_max)
    )

    return lon[mask], lat[mask]

# looping trajectories files
for ano in anos:
    path = f'/Users/marina/Documents/gemini/tiw_nsec/traj_original/nsec_JJA_{ano}.zarr'

    try:
        ds = xr.open_zarr(path)

        lon, lat = get_positions(ds, lon_min, lon_max, lat_min, lat_max)

        H, _, _ = np.histogram2d(lon, lat, bins=[lon_bins, lat_bins])
        H_orig += H

        ds.close()

    except Exception as e:
        print(f'Erro original {ano}: {e}')

# loop filt trajectories
for ano in anos:
    path = f'/Users/marina/Documents/gemini/tiw_nsec/traj_filtered/nsec_JJA_{ano}_filtered.zarr'

    try:
        ds = xr.open_zarr(path)

        lon, lat = get_positions(ds, lon_min, lon_max, lat_min, lat_max)

        H, _, _ = np.histogram2d(lon, lat, bins=[lon_bins, lat_bins])
        H_filt += H

        ds.close()

    except Exception as e:
        print(f'Erro filtrado {ano}: {e}')

# contour
lon_centers = (lon_bins[:-1] + lon_bins[1:]) / 2
lat_centers = (lat_bins[:-1] + lat_bins[1:]) / 2
LON, LAT = np.meshgrid(lon_centers, lat_centers)

# levels
levels = np.linspace(0, 300, 15)
H_orig[H_orig < 1] = np.nan
H_filt[H_filt < 1] = np.nan

# plot
rc('font', family='serif', serif=['Times New Roman'], size=15)
rc('text', usetex=True)

fig, axs = plt.subplots(
    2, 1,
    figsize=(12, 7),
    subplot_kw={'projection': ccrs.PlateCarree()},
    sharex=True,
    sharey=True
)

cmap = plt.get_cmap('turbo')
cmap.set_under('white')

labels = ['a', 'b']
titles = ['All trajectories (original)', 'Filtered trajectories']
datasets = [H_orig.T, H_filt.T]

for i, (ax, H, title, lab) in enumerate(zip(axs, datasets, titles, labels)):

    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())

    # contourf 
    cf = ax.contourf(
        LON, LAT, H,
        levels=levels,
        cmap=cmap,
        extend='max',
        transform=ccrs.PlateCarree()
    )

    # contour lines
    ax.contour(
        LON, LAT, H,
        levels=levels,
        colors='black',
        linewidths=0.3,
        alpha=0.4,
        transform=ccrs.PlateCarree()
    )

    ax.add_feature(
        cfeature.LAND,
        facecolor='gainsboro',
        edgecolor='k',
        zorder=2
    )

    gl = ax.gridlines(
        draw_labels=True,
        linewidth=0.4,
        color='gray',
        linestyle='--',
        alpha=0.5
    )

    gl.top_labels = False
    gl.right_labels = False
    if i == 0:
        gl.bottom_labels = False

    ax.text(
        0.02, 0.05, lab,
        transform=ax.transAxes,
        fontsize=14,
        bbox=dict(boxstyle='square', fc='white', ec='black')
    )

    release_box = mpatches.Rectangle(
        (-20, 0.5),
        1.0,
        1.0,
        fill=False,
        edgecolor='black',
        linewidth=2.,
        transform=ccrs.PlateCarree(),
        zorder=4
    )

    ax.add_patch(release_box)

# colorbar
cax = fig.add_axes([0.91, 0.20, 0.013, 0.56])
cb = fig.colorbar(cf, cax=cax)
cb.ax.yaxis.set_major_formatter(FormatStrFormatter('%.0f'))

cb.set_label(
    r'Number of particle passages per grid cell',
    fontsize=16
)
cb.ax.tick_params(labelsize=14)

plt.tight_layout(rect=[0.01, 0.02, 0.91, 0.98])

plt.savefig(
    '/Users/marina/Documents/gemini/tiw_nsec/plots/density_waves.png',
    dpi=300
)

plt.show()