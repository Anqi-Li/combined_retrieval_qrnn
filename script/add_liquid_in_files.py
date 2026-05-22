# %%
# this script adds the liquid water content from ACM_CAP_2B to the original ARTS simulation files, 
# and calculates the cloud top height and temperature based on the combined liquid and ice water content. 
# also applies the log-linear transformation to ice water path as a new variable 'ice_water_path_transformed'.
# The new files are saved in a new folder "/scratch/li/combined_retrieval_qrnn/arts_simulation_w_liquid".

#%%
import numpy as np
import xarray as xr
import os
import earthcarekit as eck
import sys
sys.path.append("../script")
from qrnn_ec_arts import add_cloud_top_variables, log_linear_transformation

#%%
path_input = "/scratch/li/combined_retrieval_qrnn/arts_simulation/"
filelist = os.listdir(path_input)
n = len(filelist)
print(f"Number of files: {n}")
save = True
path_output = "/scratch/li/combined_retrieval_qrnn/arts_simulation_w_liquid/"

#%%
for i in range(n):

    print(f'{i}/{n}')
    filename_arts = filelist[i]

    # check if output file already exists, if yes, skip
    if os.path.exists(path_output + filename_arts):
        print(f'{filename_arts} already exists, skipping...')
        continue
    
    # read ARTS file in xarray
    with xr.open_dataset(path_input + filename_arts) as ds_arts:
        filename_acm = ds_arts.attrs['ACMCAP_source']

        for dirpath, _, filenames in os.walk('/data/s13/EarthCare/L2b/ACM_CAP_2B/'):
            for filename in filenames:
                if filename == filename_acm:
                    filepath_acm = dirpath + "/" + filename
                    break
        # read ACM_CAP_2B file in xarray
        with eck.read_product(filepath_acm) as ds_acm:            

            # adding cloud liquid water path to original arts file
            ds_result = xr.merge(
                [ds_arts, ds_acm['liquid_water_content'].isel(along_track=ds_arts.along_track)],
                combine_attrs='override',
                join='inner',
            )
        
            #%% calculate cloud top height and temperature based on the combined liquid and ice water content, and add them to the dataset
            ds_result['liquid_and_ice_water_content'] = ds_result['liquid_water_content'] + ds_result['ice_water_content']
            ds_result = add_cloud_top_variables(ds_result, water_content_var="liquid_and_ice_water_content", water_path_threshold=10e-3)
            
            #%% scale ice_water_path
            ds_result['ice_water_path_transformed'] = xr.DataArray(
                ds_result['ice_water_path'].pipe(log_linear_transformation), 
                dims=ds_result['ice_water_path'].dims, 
                coords=ds_result['ice_water_path'].coords,
            )
        

        #%% save data
        if save:
            ds_result.to_netcdf(path_output + filename_arts)