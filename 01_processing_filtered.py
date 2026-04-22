"""
This script interpolates filtered velocity anomalies onto the native GLORYS curvilinear grid and subtracts them from the original velocity fields 
to generate wave-free ocean circulation datasets. 
The output is saved as NetCDF files and can be used to isolate the impact of mesoscale features (e.g., TIWs) on Lagrangian transport.

@author: marina aguiar
"""
import xarray as xr
import numpy as np
from scipy.interpolate import griddata
import os

def interp_2d_curv(x_src, y_src, data_src, x_tgt, y_tgt):
    nt = data_src.shape[0]
    interp_data = np.empty((nt, *x_tgt.shape))
    for t in range(nt):
        interp_data[t] = griddata(
            (x_src.ravel(), y_src.ravel()),
            data_src[t].ravel(),
            (x_tgt, y_tgt),
            method='linear'
        )
    return interp_data


def processar_e_salvar(nome_comp, caminho_filtrado, caminho_original, var_filt, var_orig,
                       anos, meses, pasta_saida):

    os.makedirs(pasta_saida, exist_ok=True)

    for ano in anos:
        for mes in meses:
            print(f"Processando {nome_comp} - {ano}-{mes}")

            # --- filtered data ---
            ds_filt = xr.open_dataset(caminho_filtrado.format(ano=ano, mes=mes))
            da_filt = ds_filt[var_filt]
            da_filt = da_filt.interpolate_na(dim='y', method='linear', fill_value="extrapolate")
            da_filt = da_filt.interpolate_na(dim='x', method='linear', fill_value="extrapolate")
            lon_filt = ds_filt.longitude.values
            lat_filt = ds_filt.latitude.values
            ds_filt.close()

            # --- original data ---
            ds_orig = xr.open_dataset(caminho_original.format(ano=ano, mes=mes))
            da_orig = ds_orig[var_orig].isel(deptht=0)
            lon = ds_orig.nav_lon.values
            lat = ds_orig.nav_lat.values
            tempo = ds_orig.time_counter
            ds_orig.close()

            # --- interp ---
            interp_filt = interp_2d_curv(lon_filt, lat_filt, da_filt.values, lon, lat)

            # --- subtracting TIWs ---
            da_final = np.where(
                np.isnan(interp_filt),
                da_orig.values,
                da_orig.values - interp_filt
            )

            # 
            da_corrigida = xr.DataArray(
                data=da_final,
                dims=["time_counter", "y", "x"],
                coords={
                    "time_counter": tempo,
                    "y": np.arange(lat.shape[0]),
                    "x": np.arange(lat.shape[1])
                },
                attrs={
                    "long_name": f"{nome_comp} field with filtered component subtracted",
                    "units": da_orig.attrs.get("units", "")
                }
            )

            # --- creating final dataset ---
            ds_corrigido = xr.Dataset(
                {f"{var_orig}": da_corrigida},
                coords={
                    "nav_lat": (("y", "x"), lat),
                    "nav_lon": (("y", "x"), lon),
                    "time_counter": tempo
                },
                attrs={
                    "description": f" {nome_comp} field with filtered component subtracted",
                    "source": "GLORYS + interp filtered field",
                    "year": ano,
                    "month": mes
                }
            )

            # --- save file ---
            arquivo_saida = os.path.join(pasta_saida, f"GLO12-{nome_comp}-processed-{ano}-{mes}.nc")
            ds_corrigido.to_netcdf(arquivo_saida)
            ds_corrigido.close()

            print(f"✔ file saved: {arquivo_saida}\n")


# execute
if __name__ == "__main__":
    anos = list(range(2007, 2025))
    meses = [f"{m:02d}" for m in range(1, 13)]

    # --- U ---
    caminho_filtrado_u = '/data1/marina/glorys_data_filtered/GLO12_QGVel_U_CurvGrid_{ano}-{mes}.nc'
    caminho_original_u = '/data1/marina/glorys_data/GLO12-U-{ano}-{mes}.nc'
    saida_u = '/data0/marina/glorys_data_filt_grid'

    processar_e_salvar(
        nome_comp='U',
        caminho_filtrado=caminho_filtrado_u,
        caminho_original=caminho_original_u,
        var_filt='u_alt',
        var_orig='vozocrtx',
        anos=anos,
        meses=meses,
        pasta_saida=saida_u
    )

    # --- V ---
    caminho_filtrado_v = '/data1/marina/glorys_data_filtered/GLO12_QGVel_V_CurvGrid_{ano}-{mes}.nc'
    caminho_original_v = '/data1/marina/glorys_data/GLO12-V-{ano}-{mes}.nc'
    saida_v = '/data0/marina/glorys_data_filt_grid'

    processar_e_salvar(
        nome_comp='V',
        caminho_filtrado=caminho_filtrado_v,
        caminho_original=caminho_original_v,
        var_filt='v_alt',
        var_orig='vomecrty',
        anos=anos,
        meses=meses,
        pasta_saida=saida_v
    )
