import xarray as xr
import numpy as np
from scipy.interpolate import griddata
import os

def interp_2d_curvilinear(x_src, y_src, data_src, x_tgt, y_tgt):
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


def process_and_save(component_name, filtered_path, original_path,
                     var_filtered, var_original, years, months, output_folder):

    os.makedirs(output_folder, exist_ok=True)

    for year in years:
        for month in months:
            print(f"Processing {component_name} - {year}-{month}")

            # --- filtered data ---
            ds_filt = xr.open_dataset(filtered_path.format(ano=year, mes=month))
            da_filt = ds_filt[var_filtered]

            da_filt = da_filt.interpolate_na(dim='y', method='linear', fill_value="extrapolate")
            da_filt = da_filt.interpolate_na(dim='x', method='linear', fill_value="extrapolate")

            lon_filt = ds_filt.longitude.values
            lat_filt = ds_filt.latitude.values
            time_filt = ds_filt.time.values

            ds_filt.close()

            # --- original data ---
            ds_orig = xr.open_dataset(original_path.format(ano=year, mes=month))
            da_orig = ds_orig[var_original].isel(deptht=0)

            lon = ds_orig.nav_lon.values
            lat = ds_orig.nav_lat.values
            time_orig = ds_orig.time_counter.values
            time_coord = ds_orig.time_counter

            ds_orig.close()

            # --- time consistency check ---
            assert np.array_equal(time_filt, time_orig), \
                f"time mismatch detected for {component_name} {year}-{month}"

            # --- spatial interpolation ---
            interp_filt = interp_2d_curvilinear(
                lon_filt, lat_filt, da_filt.values, lon, lat
            )

            # --- subtract filtered component ---
            da_final = np.where(
                np.isnan(interp_filt),
                da_orig.values,
                da_orig.values - interp_filt
            )

            da_corrected = xr.DataArray(
                data=da_final,
                dims=["time_counter", "y", "x"],
                coords={
                    "time_counter": time_coord,
                    "y": np.arange(lat.shape[0]),
                    "x": np.arange(lat.shape[1])
                },
                attrs={
                    "long_name": f"{component_name} field with filtered component subtracted",
                    "units": da_orig.attrs.get("units", "")
                }
            )

            # --- final dataset ---
            ds_corrected = xr.Dataset(
                {var_original: da_corrected},
                coords={
                    "nav_lat": (("y", "x"), lat),
                    "nav_lon": (("y", "x"), lon),
                    "time_counter": time_coord
                },
                attrs={
                    "description": f"{component_name} field with filtered component subtracted",
                    "source": "GLORYS + interpolated filtered field",
                    "year": year,
                    "month": month
                }
            )

            # --- save file ---
            output_file = os.path.join(
                output_folder,
                f"GLO12-{component_name}-processed-{year}-{month}.nc"
            )

            ds_corrected.to_netcdf(output_file)
            ds_corrected.close()

            print(f"✔ file saved: {output_file}\n")


# --- execution ---
if __name__ == "__main__":
    years = list(range(2007, 2025))
    months = [f"{m:02d}" for m in range(1, 13)]

    # --- U component ---
    filtered_path_u = '/data1/marina/glorys_data_filtered/GLO12_QGVel_U_CurvGrid_{ano}-{mes}.nc'
    original_path_u = '/data1/marina/glorys_data/GLO12-U-{ano}-{mes}.nc'
    output_u = '/data0/marina/glorys_data_filt_grid'

    process_and_save(
        component_name='U',
        filtered_path=filtered_path_u,
        original_path=original_path_u,
        var_filtered='u_alt',
        var_original='vozocrtx',
        years=years,
        months=months,
        output_folder=output_u
    )

    # --- V component ---
    filtered_path_v = '/data1/marina/glorys_data_filtered/GLO12_QGVel_V_CurvGrid_{ano}-{mes}.nc'
    original_path_v = '/data1/marina/glorys_data/GLO12-V-{ano}-{mes}.nc'
    output_v = '/data0/marina/glorys_data_filt_grid'

    process_and_save(
        component_name='V',
        filtered_path=filtered_path_v,
        original_path=original_path_v,
        var_filtered='v_alt',
        var_original='vomecrty',
        years=years,
        months=months,
        output_folder=output_v
    )
