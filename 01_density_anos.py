import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.patches as mpatches
from matplotlib import rc
from matplotlib.ticker import FormatStrFormatter

# text settings
rc('font', family='serif', serif=['Times New Roman'], size=15)
rc('text', usetex=True)

# open files
traj_2009 = xr.open_zarr(
    '/Users/marina/Documents/gemini/tiw_nsec/traj_original/nsec_JJA_2009.zarr'
)

traj_2016 = xr.open_zarr(
    '/Users/marina/Documents/gemini/tiw_nsec/traj_original/nsec_JJA_2016.zarr'
)

# functions
def get_positions(ds):
    lon = ds['lon'].values.flatten()
    lat = ds['lat'].values.flatten()
    mask = ~np.isnan(lon) & ~np.isnan(lat)
    return lon[mask], lat[mask]

lon_2009, lat_2009 = get_positions(traj_2009)
lon_2016, lat_2016 = get_positions(traj_2016)

# domain
lon_min, lon_max = -47, 5
lat_min, lat_max = -5, 10

dl = 0.1
lon_bins = np.arange(lon_min, lon_max + dl, dl)
lat_bins = np.arange(lat_min, lat_max + dl, dl)

# hist
H2009, _, _ = np.histogram2d(lon_2009, lat_2009, bins=[lon_bins, lat_bins])
H2016, _, _ = np.histogram2d(lon_2016, lat_2016, bins=[lon_bins, lat_bins])

# pre contour

lon_centers = (lon_bins[:-1] + lon_bins[1:]) / 2
lat_centers = (lat_bins[:-1] + lat_bins[1:]) / 2
LON, LAT = np.meshgrid(lon_centers, lat_centers)

# levels 
levels = np.linspace(1, 100, 20)
H2009[H2009 < 1] = np.nan
H2016[H2016 < 1] = np.nan

# FIGURE
fig, axs = plt.subplots(
    2, 1,
    figsize=(12, 7),
    subplot_kw={'projection': ccrs.PlateCarree()},
    sharex=True,
    sharey=True
)

fig.subplots_adjust(
    left=0.07,
    right=0.88,
    bottom=0.07,
    top=0.97,
    hspace=0.04
)

cmap = plt.get_cmap('turbo')
cmap.set_under('white')

# plots
for i, (ax, H, label) in enumerate(
    zip(axs, [H2009.T, H2016.T], ['a', 'b'])
):

    ax.set_extent([lon_min, lon_max, lat_min, lat_max])

    # contourf (principal)
    cf = ax.contourf(
        LON, LAT, H,
        levels=levels,
        cmap=cmap,
        extend='max',
        transform=ccrs.PlateCarree()
    )

    # linhas de contorno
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
        edgecolor='black',
        zorder=2
    )

    gl = ax.gridlines(draw_labels=True, linewidth= 0.4, color = 'gray', linestyle= '--', alpha=0.6)
    gl.top_labels = False
    gl.right_labels = False

    if i == 0:
        gl.bottom_labels = False

    ax.text(
        0.02, 0.05, label,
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
        linewidth=2.4,
        transform=ccrs.PlateCarree(),
        zorder=4
    )

    ax.add_patch(release_box)

# colorbar
cax = fig.add_axes([0.90, 0.20, 0.013, 0.56])
cb = fig.colorbar(cf, cax=cax)
cb.ax.yaxis.set_major_formatter(FormatStrFormatter('%.0f'))

cb.set_label(
    r'Number of particle passages per grid cell',
    fontsize=16
)
cb.ax.tick_params(labelsize=14)

# saving
plt.tight_layout(rect=[0.01, 0.02, 0.91, 0.98])

plt.savefig(
    '/Users/marina/Documents/gemini/tiw_nsec/plots/density_anos.png',
    dpi=300
)

plt.show()