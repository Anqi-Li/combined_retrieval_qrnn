#%%
import xarray as xr
import os
import numpy as np
import sys
sys.path.append("../script")
from qrnn_ec_arts import log_linear_transformation, add_cloud_top_variables
save = True
#%% read the file lists from text files
for x in ['train','val', 'test']:
    print(f"Processing {x} dataset...")
    #%%
    data_dir = '/home/anqil/combined_retrieval_qrnn/data/qrnn_data'
    with open(f'{data_dir}/without_liquid/filelist_{x}.txt', 'r') as f:
        filelist = f.read().splitlines()

    # Load ARTS simulation data
    def preprocess(ds, add_cloud_top=False, iwp_transformation=False):
        ds['vertical'] = np.arange(ds.sizes['vertical'])
        ds = ds.reindex(vertical=np.arange(242))

        if add_cloud_top:
            # add cloud top height and cloud top temperature variables to the datasets
            ds = add_cloud_top_variables(ds, water_content_var='ice_water_content', water_path_threshold=10e-3)
        
        if iwp_transformation:    
            # scale ice_water_path
            ds['ice_water_path_transformed'] = xr.DataArray(
                ds['ice_water_path'].pipe(log_linear_transformation), 
                dims=ds['ice_water_path'].dims, 
                coords=ds['ice_water_path'].coords,
            )
        return ds

    arts_sim_path = '/scratch/li/combined_retrieval_qrnn/arts_simulation_w_liquid/'
    print(f"Number of files: {len(filelist)}")
    ds_arts = xr.open_mfdataset(
        [arts_sim_path + f for f in filelist], 
        combine='nested', 
        concat_dim='along_track', 
        preprocess=preprocess,
        join='outer',
    ).sortby('time')
    
    print("files combined and loaded")

#%%
    if save:
        ds_arts.to_netcdf(f'{data_dir}/qrnn_w_liquid_{x}.nc')
        print(f"Saved {x} dataset to netCDF file.")