# %%
import os
import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
import torch
import quantnn as q
from scipy.integrate import cumulative_trapezoid
import argparse

def initialise_model(
    n_inputs: int,
    n_outputs: int = 1,
    n_quantiles: int = 10,
    n_neurons: int = 128,
    n_layers: int = 5,
):

    activation = torch.nn.ReLU
    layers = [torch.nn.Linear(n_inputs, n_neurons), activation()]  # input layer
    layers += [
        torch.nn.Linear(n_neurons, n_neurons),
        activation(),
    ] * n_layers  # hidden layers
    layers += [torch.nn.Linear(n_neurons, n_outputs * n_quantiles)]  # output layer
    layers += [
        torch.nn.Unflatten(1, (n_quantiles, n_outputs))
    ]  # reshape output to (batch_size, n_quantiles, n_outputs)
    model = torch.nn.Sequential(*layers)  # create the model

    return model



def add_cloud_top_variables(ds_arts, water_content_var="ice_water_content", water_path_threshold=5e-3):
    def run_2d_cum_integral(dependent_arr, independent_arr):
        """
        Applies SciPy's cumulative integration along the LAST axis.
        We pass initial=0 so that the output shape matches the input shape.
        """
        return cumulative_trapezoid(dependent_arr, x=independent_arr, axis=-1, initial=0)

    # define the cloud mask based on the integrated IWC (IWC integrated from the top of the atmosphere to each layer) threshold
    ds_arts[water_content_var+'_integrated'] = xr.apply_ufunc(
        run_2d_cum_integral,
        ds_arts[water_content_var],                   
        ds_arts['height'],                   
        input_core_dims=[["vertical"], ["vertical"]], # The dim you want to integrate along
        output_core_dims=[["vertical"]],             # Keeps the integrated dimension
        vectorize=True,                             
        dask="parallelized",                        # Optional: Use if working with Dask chunks
        output_dtypes=[float],
        dask_gufunc_kwargs=dict(allow_rechunk=True),
        ).pipe(lambda x: -x)
    mask_cloud = ds_arts[water_content_var+'_integrated'] > water_path_threshold
    
    # define cloud top height as the height of the first layer where the cloud mask is True, and cloud top temperature as the temperature of that layer.
    idx = (
        mask_cloud.argmax(dim="vertical")
        .where(mask_cloud.any(dim="vertical"), other=ds_arts.sizes["vertical"] - 1)
        .compute()
    )
    ds_arts["cloud_top_height"] = ds_arts["height"].isel(vertical=idx)
    ds_arts["cloud_top_K"] = ds_arts["temperature"].isel(vertical=idx)

    return ds_arts


def log_linear_transformation(
    data, inverse=False, minimum=10 ** (-4), bounds=[10 ** (-6), 10 ** (-4)]
) -> np.ndarray | xr.DataArray:
    """
    Log linear transformation used on both IWP and IWC data prior to training.
    """
    if inverse == False:
        # replace all cases with small IWP with small random number
        low = np.log10(bounds[0])
        high = np.log10(bounds[1])
        indices = np.where(data < minimum)
        random_values = 10 ** np.random.uniform(low, high, size=indices[0].size)
        data[indices] = random_values
        # transform all IWP < 1 into natural log space
        data = np.where(data > 1, data - 1.0, np.log(data))
    else:
        data = np.where(data > 0, data + 1.0, np.exp(data))

    return data


def compile_xy(ds_arts):
    """
    compile the input features (x) and target variables (y) for training the QRNN. 
    The input features are the brightness temperatures from the 8 AWS channels and 1 cloud top temperature, 
    while the target variables are the ice water path and cloud top temperature. 
    Only samples over ocean (where land_flag is False) and with non-nan values are included.

    """
    mask_notland = ~ds_arts.land_flag.data.astype(bool)
    x = np.concatenate(
        [
            ds_arts["ARTS_AWS_brightness_temperature"]
            .isel(psd=0, habit_mw=0)
            .load()
            .data,
            ds_arts["ARTS_MSI_brightness_temperature"]
            .isel(psd=0, habit_ir=0)
            .load()
            .data,
        ],
        axis=1,
    )[mask_notland]

    y = np.stack(
        [
            ds_arts["ice_water_path_transformed"].load().data,
            ds_arts["cloud_top_K"].load().data * 1e-2,
        ],
        axis=1,
    )[mask_notland]

    other_variables = [
        "cloud_top_height",
        "ice_water_content",
        "temperature",
        "height",
        "time",
        "latitude",
        "longitude",
    ]

    # remove any sample with a nan
    mask_notnull = ~np.isnan(np.concatenate([x, y], axis=1)).any(axis=1)

    others = (
        ds_arts[other_variables]
        .where(xr.DataArray(mask_notland, dims="along_track"), drop=True)
        .where(xr.DataArray(mask_notnull, dims="along_track"), drop=True)
    )

    return x[mask_notnull], y[mask_notnull], others


#%%
if __name__ == "__main__":

    repo_dir = '/cephyr/users/anqil/Vera/combined_retrieval_qrnn'
    # add input argument for repo_dir to make it more flexible
    parser = argparse.ArgumentParser(description='Evaluate QRNN model on test set')
    parser.add_argument('--repo_dir', type=str, default=repo_dir, help='Directory containing the repository files')
    
    # make command line argument to specify which set to evaluate (default is one larger than the largest existing set number)
    model_dir = f"{repo_dir}/models"
    existing_sets = [int(d.split("_")[1]) for d in os.listdir(model_dir) if d.startswith("set_")]
    set_default = max(existing_sets) + 1 if existing_sets else 0
    
    parser.add_argument('--set', type=int, default=set_default, help='Which set to evaluate (1, 2, or 3 ...)')
    args = parser.parse_args()
    repo_dir = args.repo_dir
    set = args.set

    print(f"Training set number: {set}")

    #%% load the preprocessed datasets with cloud top variables and transformed IWP
    ds_arts_train = xr.open_dataset(f"{repo_dir}/data/qrnn_w_liquid_train.nc")
    ds_arts_val = xr.open_dataset(f"{repo_dir}/data/qrnn_w_liquid_val.nc")
    print(f"Training set size: {len(ds_arts_train.along_track)}")
    print(f"Validation set size: {len(ds_arts_val.along_track)}")

    # add cloud top variables to the datasets
    threshold = 100e-3
    ds_arts_train = add_cloud_top_variables(ds_arts_train, water_content_var='liquid_and_ice_water_content', water_path_threshold=threshold)
    ds_arts_val = add_cloud_top_variables(ds_arts_val, water_content_var='liquid_and_ice_water_content', water_path_threshold=threshold)
    print(f"Cloud top variables added to training and validation sets with threshold {threshold}")

    # %% compile training set
    x_training, y_training, _ = compile_xy(ds_arts_train)
    x_val, y_val, _ = compile_xy(ds_arts_val)

    # %% train QRNN models with different input variable combinations
    for n_inputs in [1, 8, 9]:
        # %%
        quantiles = np.linspace(0.05, 0.95, 10)

        if n_inputs == 9:
            print_str = "Inputs: AWS + IR"
            print(print_str)
            feature_idx = list(range(9))
        elif n_inputs == 8:
            print_str = "Inputs: AWS only"
            print(print_str)
            feature_idx = list(range(8))
        elif n_inputs == 1:
            print_str = "Inputs: IR only"
            print(print_str)
            feature_idx = [-1]

        model = initialise_model(n_inputs=n_inputs, n_outputs=2, n_quantiles=len(quantiles))
        
        if False: # continue from the last trained model
            model.load_state_dict(torch.load(f"{model_dir}/set_{set-1}/qrnn_{n_inputs}_inputs.pkl"))
        
        qrnn = q.QRNN(quantiles=quantiles, model=model)

        # numpy arrays 
        training_data = (x_training[:, feature_idx].reshape(-1, n_inputs), y_training)
        validation_data = (x_val[:, feature_idx].reshape(-1, n_inputs), y_val)
        
        # train nn
        n_epochs = 1000
        optimizer = torch.optim.SGD(qrnn.model.parameters(), lr=0.001, momentum=0.9)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, n_epochs)
        results = qrnn.train(
            training_data=training_data,
            validation_data=validation_data,
            n_epochs=n_epochs,
            scheduler=scheduler,
            optimizer=optimizer,
            batch_size=1000,
            device='cuda',
        )

        # %% save the trained model
        # make the directory if it doesn't exist
        save_dir = f"{model_dir}/set_{set}"
        os.makedirs(save_dir, exist_ok=True)
        
        # if the model is on GPU, move it to CPU before saving
        # if next(qrnn.model.parameters()).is_cuda:
        #     model_cpu = qrnn.model.to("cpu")

        # if file already exists, overwrite it
        if os.path.exists(f"{save_dir}/qrnn_{n_inputs}_inputs.pkl"):
            os.remove(f"{save_dir}/qrnn_{n_inputs}_inputs.pkl")
        torch.save(model.state_dict(), f"{save_dir}/qrnn_{n_inputs}_inputs.pkl")

        # %% plot the training history
        fig, ax = plt.subplots()
        qrnn.training_history.training_loss.plot(ax=ax, label="Training Loss", alpha=0.5)
        qrnn.training_history.validation_loss.plot(
            ax=ax, label="Validation Loss", alpha=0.5
        )
        ax.legend()
        ax.text(
            0.1,
            0.9,
            f"N_train = {len(x_training)}\nN_val = {len(x_val)}\n{print_str}",
            ha="left",
            va="top",
            transform=ax.transAxes,
        )

        save_dir = f"{repo_dir}/figs/set_{set}"
        os.makedirs(save_dir, exist_ok=True)
        # if file already exists, overwrite it
        if os.path.exists(f"{save_dir}/training_history_{n_inputs}.png"):
            os.remove(f"{save_dir}/training_history_{n_inputs}.png")
        fig.savefig(
            f"{save_dir}/training_history_{n_inputs}.png"
        )
        plt.close(fig)

        