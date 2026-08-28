import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import matplotlib.patches as patches
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# years to process and number of simulation days per year
anos = range(2007, 2025)
dias_simulacao = 120

# defining the areas used to count particle concentrations
areas = {
    '(1) Gulf of Guinea': {'lon_min': -5, 'lon_max': -2, 'lat_min': 2, 'lat_max': 5},
    '(2) Northeast TA': {'lon_min': -17.5, 'lon_max': -14.5, 'lat_min': 6.5, 'lat_max': 9.5},
    '(3) North TA': {'lon_min': -33, 'lon_max': -30, 'lat_min': 6.5, 'lat_max': 9.5},
    '(4) West TA': {'lon_min': -40, 'lon_max': -37, 'lat_min': 2.5, 'lat_max': 5.5}
}

# creating count dictionaries for the original and filtered datasets
# each area maps to an array with one counter per simulation day
contagem_original = {chave: np.zeros(dias_simulacao) for chave in areas.keys()}
contagem_filtrado = {chave: np.zeros(dias_simulacao) for chave in areas.keys()}

# function that counts, for each day, how many particles fall inside each area
def processar_conjunto(prefixo_caminho, contagem_destino, sufixo=""):
    for ano in tqdm(anos, desc=f'Processando {prefixo_caminho}{sufixo}'):
        # build the file path for this year and open the zarr dataset
        caminho = f"{prefixo_caminho}_{ano}{sufixo}.zarr"
        ds = xr.open_zarr(caminho)

        # extract latitude and longitude arrays (particles x days)
        lats = ds['lat'].values
        lons = ds['lon'].values

        for dia in range(dias_simulacao):
            # positions of all particles on this specific day
            lat_dia = lats[:, dia]
            lon_dia = lons[:, dia]

            for nome_area, lim in areas.items():
                # boolean mask: True for particles inside the area's bounding box
                dentro = (
                    (lon_dia >= lim['lon_min']) & (lon_dia <= lim['lon_max']) &
                    (lat_dia >= lim['lat_min']) & (lat_dia <= lim['lat_max'])
                )
                # accumulate the count of particles inside the area for this day
                contagem_destino[nome_area][dia] += np.sum(dentro)

# processing both datasets: original trajectories and filtered trajectories
processar_conjunto("/Users/marina/Documents/gemini/tiw_nsec/traj_original/nsec_JJA", contagem_original)
processar_conjunto("/Users/marina/Documents/gemini/tiw_nsec/traj_filtered/nsec_JJA", contagem_filtrado, sufixo="_filtered")

# global font settings (LaTeX-style serif font)
rc('font', family='serif', serif=['Times New Roman'], size=17)
rc('text', usetex=True)

# creating a figure with two stacked subplots, sharing the x-axis
fig, axs = plt.subplots(2, 1, figsize=(14, 6), sharex=True)

dias = np.arange(1, dias_simulacao + 1)

# top subplot: particle counts for the original trajectories
for nome_area, dados in contagem_original.items():
    axs[0].plot(dias, dados, label=f'{nome_area}')
axs[0].grid(True, linestyle='--')
axs[0].legend(facecolor='lightgrey', fontsize=12)
axs[0].set_ylim(0, 1200)
axs[0].set_xlim(0, 120)
#axs[0].set_ylabel('Particle count', fontsize=12)

# bottom subplot: particle counts for the filtered trajectories
for nome_area, dados in contagem_filtrado.items():
    axs[1].plot(dias, dados, label=f'{nome_area}')
axs[1].set_xlabel('Days', fontsize=20)
axs[1].grid(True, linestyle='--')
axs[1].set_ylim(0, 1200)
axs[1].set_xlim(0, 120)
#axs[1].set_ylabel('Particle count', fontsize=12)
#axs[1].legend()

# tick label font size for both subplots
tick_fontsize = 15

for ax in axs:
    ax.tick_params(axis='both', which='major', labelsize=tick_fontsize)

# panel label "a" for the top subplot
fig.text(0.07, 0.61,
         'a',
         fontsize = 16,
         bbox=dict(facecolor='none', edgecolor='black', boxstyle='square'))

# panel label "b" for the bottom subplot
fig.text(0.07, 0.16,
         'b',
         fontsize = 16,
         bbox=dict(facecolor='none', edgecolor='black', boxstyle='square'))

# adding a small map as an inset axis overlaid on the figure
map_ax = fig.add_axes([0.065, 0.70, 0.30, 0.35], projection=ccrs.PlateCarree())

# colors assigned to each area, used both on the map and matching the line plots
colors = {'(1) Gulf of Guinea': 'royalblue', '(2) Northeast TA': 'darkorange',
          '(3) North TA': 'green', '(4) West TA': 'crimson'}

for key, val in areas.items():
    # draw each area as a colored rectangle on the map
    rect = patches.Rectangle(
        (val['lon_min'], val['lat_min']),
        val['lon_max'] - val['lon_min'],
        val['lat_max'] - val['lat_min'],
        linewidth=1.5,
        edgecolor=colors[key],
        facecolor=colors[key],
        alpha=0.5,
        transform=ccrs.PlateCarree(),
        zorder=3
    )
    map_ax.add_patch(rect)

    # add a letter label at the center of each area
    lon_center = (val['lon_min'] + val['lon_max']) / 2
    lat_center = (val['lat_min'] + val['lat_max']) / 2
    letter = key[1]  # or use fixed letters: A, B, C, D
    map_ax.text(lon_center, lat_center, letter, fontsize=8, fontweight='bold',
                ha='center', va='center', transform=ccrs.PlateCarree(), zorder=4)

# setting the map extent and adding basic geographic features
map_ax.set_extent([-60, 20, -7.5, 7.5])
map_ax.add_feature(cfeature.LAND, facecolor='gainsboro', edgecolor='black', zorder=0)
map_ax.add_feature(cfeature.OCEAN, facecolor='aliceblue')
map_ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
map_ax.set_xticks([])
map_ax.set_yticks([])

# shared vertical y-axis label for both subplots
fig.text(0.01, 0.52,
         'Particle Count',
         fontsize=20,
         rotation=90,          # make it vertical
         va='center',          # vertically centered
         ha='center')          # better horizontal alignment

# adjusting layout and saving the figure to a file
plt.tight_layout()
plt.savefig('/Users/marina/Documents/gemini/tiw_nsec/plots/grafico_areas.png', dpi=300)
plt.show()