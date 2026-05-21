# %%
import numpy as np
import xarray as xr
import os
import earthcarekit as eck

# %%
path = "/home/anqil/arts_ir_simulation/data/temp_files/202604/"
filelist = os.listdir(path)
n = len(filelist)
print(f"Number of files: {n}")
save = True
path_output = "/scratch/li/combined_retrieval_qrnn/arts_simulation/"

for i in range(n):

    print(f'{i}/{n}')
    filename_arts = filelist[i]

    # check if output file already exists, if yes, skip
    if os.path.exists(path_output + filename_arts):
        print(f'{filename_arts} already exists, skipping...')
        continue

    with xr.open_dataset(path + filename_arts) as ds_arts:

        # find xmet path with given filenames listed in arts result
        for dirpath, _, filenames in os.walk(
            "/data/s13/EarthCare/Meteo_Supporting_Files/AUX_MET_1D/"
        ):
            for filename in filenames:
                if filename == ds_arts.attrs["XMET_source"]:
                    filepath_xmet = dirpath + "/" + filename
                    break

        # read xmet file in xarray
        with eck.read_product(filepath_xmet) as ds_xmet:
            ds_xmet_rebinned = eck.rebin_xmet_to_vertical_track(
                ds_xmet=ds_xmet[
                    [
                        "latitude",
                        "longitude",
                        "geometrical_height",
                        "temperature_kelvin",
                    ]
                ],
                ds_vert=ds_arts,
            )

        # adding temperature and height to original arts file
        ds_result = ds_arts.assign(
            temperature=ds_xmet_rebinned["temperature_kelvin"],
            geometrical_height=ds_xmet_rebinned["geometrical_height"],
        )

        # save data
        if save:
            ds_result.to_netcdf(path_output + filename_arts)
