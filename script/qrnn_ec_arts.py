# %%
import xarray as xr
from xhistogram.xarray import histogram

import os
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import torch
import quantnn as q

torch.set_num_threads(10)  # limit CPU usage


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


def add_cloud_top_variables(ds_arts):
    # define cloud top height as the height of the first layer with non-zero ice water content
    cond_cloud = ds_arts["ice_water_content"] > 1e-4
    idx = (
        cond_cloud.argmax(dim="vertical")
        .where(cond_cloud.any(dim="vertical"), other=ds_arts.sizes["vertical"] - 1)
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
        .where(xr.DataArray(mask_notland.compute(), dims="along_track"), drop=True)
        .where(xr.DataArray(mask_notnull, dims="along_track"), drop=True)
    )

    return x[mask_notnull], y[mask_notnull], others


#%%
if __name__ == "__main__":
    # %% read the file lists from text files
    with open('/home/anqil/combined_retrieval_qrnn/data/filelist_train.txt', 'r') as f:
        filelist_train = f.read().splitlines()
    with open('/home/anqil/combined_retrieval_qrnn/data/filelist_val.txt', 'r') as f:
        filelist_val = f.read().splitlines()
    with open('/home/anqil/combined_retrieval_qrnn/data/filelist_test.txt', 'r') as f:
        filelist_test = f.read().splitlines()

    # %%
    # Load ARTS simulation data
    def preprocess(ds):
        ds["vertical"] = np.arange(ds.sizes["vertical"])
        return ds.reindex(vertical=np.arange(242))

    arts_sim_path = '/scratch/li/combined_retrieval_qrnn/arts_simulation/'
    ds_list = []
    for filelist in [filelist_train, filelist_val, filelist_test]:
        print(f"Number of files: {len(filelist)}")
        ds_list.append(
            xr.open_mfdataset(
                [arts_sim_path + f for f in filelist],
                combine="nested",
                concat_dim="along_track",
                preprocess=preprocess,
            ).sortby("time")
        )
    ds_arts_train, ds_arts_val, ds_arts_test = ds_list

    # %%
    # add cloud top height and temperature variables to each dataset
    for ds_arts in ds_list:
        ds_arts = add_cloud_top_variables(ds_arts)


    # %%
    # scale ice_water_path
    for ds_arts in ds_list:
        ds_arts["ice_water_path_transformed"] = xr.DataArray(
            ds_arts["ice_water_path"].pipe(log_linear_transformation),
            dims=ds_arts["ice_water_path"].dims,
            coords=ds_arts["ice_water_path"].coords,
        )


    # %%
    # compile training set
    x_training, y_training, _ = compile_xy(ds_arts_train)
    x_val, y_val, _ = compile_xy(ds_arts_val)
    x_test, y_test, o_test = compile_xy(ds_arts_test)


    # %%
    for n_inputs in [9, 8, 1]:
        # %%
        # n_inputs = 9 # number of input variables (8 AWS channels + 1 cloud top temperature)
        quantiles = np.linspace(0.05, 0.95, 10)

        if n_inputs == 9:
            print("Using all 9 input variables")
            feature_idx = list(range(9))
        elif n_inputs == 8:
            print("Using 8 AWS channels (excluding the last one IR)")
            feature_idx = list(range(8))
        elif n_inputs == 1:
            print("Using only IR channel (last one)")
            feature_idx = [-1]

        model = initialise_model(n_inputs=n_inputs, n_outputs=2, n_quantiles=len(quantiles))
        qrnn = q.QRNN(quantiles=quantiles, model=model)

        # make training and validation data
        training_data = (x_training[:, feature_idx].reshape(-1, n_inputs), y_training)
        validation_data = (x_val[:, feature_idx].reshape(-1, n_inputs), y_val)

        # train nn
        n_epochs = 500
        optimizer = torch.optim.SGD(qrnn.model.parameters(), lr=0.01, momentum=0.9)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, n_epochs)
        results = qrnn.train(
            training_data=training_data,
            validation_data=validation_data,
            n_epochs=n_epochs,
            scheduler=scheduler,
            optimizer=optimizer,
            batch_size=1000,
        )

        # %% save the trained model
        torch.save(model.state_dict(), f"/home/anqil/combined_retrieval_qrnn/models/qrnn_{n_inputs}_inputs.pkl")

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
            f"N_train = {len(x_training)}\nN_val = {len(x_val)}\nN_test = {len(x_test)}\nn_features = {training_data[0].shape[1]}",
            ha="left",
            va="top",
            transform=ax.transAxes,
        )
        fig.savefig(
            f"/home/anqil/combined_retrieval_qrnn/figs/training_history_{n_inputs}.png"
        )
        plt.close(fig)

        # %% evaluate the model on the testing data
        predictions = xr.DataArray(
            qrnn.predict(x_test[:, feature_idx].reshape(-1, n_inputs)),
            dims=["n", "quantile", "output"],
            coords={"quantile": quantiles, "output": ["IWP_t", "CT_t"]},
        )
        trues = xr.DataArray(
            y_test,
            dims=["n", "output"],
            coords={"output": ["IWP_t", "CT_t"]},
        )
        y = xr.Dataset({"y_pred": predictions, "y_true": trues})

        # revert the log-linear transformation on the predicted IWP
        # set definition of error as the width of the 68% confidence interval (84th percentile - 16th percentile)
        predicted_iwp_quantile = xr.DataArray(
            y["y_pred"]
            .sel(output="IWP_t")
            .pipe(log_linear_transformation, inverse=True)
            .copy(),
            dims=["n", "quantile"],
            coords={"quantile": quantiles},
            name="predicted_iwp",
            attrs={"units": "kg/m^2", "long_name": "predicted ice water path"},
        )
        predicted_iwp_mean = xr.DataArray(
            qrnn.posterior_mean(
                y_pred=torch.from_numpy(
                    y["y_pred"]
                    .sel(output="IWP_t")
                    .pipe(log_linear_transformation, inverse=True)
                    .copy()
                )
            ),
            dims=["n"],
            name="predicted_iwp_mean",
            attrs={"units": "kg/m^2", "long_name": "predicted mean ice water path"},
        )
        error_iwp = (
            predicted_iwp_quantile.sel(quantile=0.84, method="nearest")
            - predicted_iwp_quantile.sel(quantile=0.16, method="nearest")
        ).rename("error_iwp")
        true_iwp = xr.DataArray(
            log_linear_transformation(
                y["y_true"].sel(output="IWP_t").data.copy(), inverse=True
            ).copy(),
            dims=["n"],
            name="true_iwp",
            attrs={"units": "kg/m^2", "long_name": "true ice water path"},
        )

        # predicted_cloud_top
        predicted_cloud_top_quantile = xr.DataArray(
            y["y_pred"].sel(output="CT_t").data.copy() * 1e2,
            dims=["n", "quantile"],
            coords={"quantile": quantiles},
            name="predicted_cloud_top",
            attrs={"units": "K", "long_name": "predicted cloud top temperature"},
        )
        predicted_cloud_top_mean = xr.DataArray(
            qrnn.posterior_mean(
                y_pred=torch.from_numpy(y["y_pred"].sel(output="CT_t").data.copy() * 1e2)
            ),
            dims=["n"],
            name="predicted_cloud_top_mean",
            attrs={"units": "K", "long_name": "predicted mean cloud top temperature"},
        )
        error_cloud_top = (
            predicted_cloud_top_quantile.sel(quantile=0.84, method="nearest")
            - predicted_cloud_top_quantile.sel(quantile=0.16, method="nearest")
        ).rename("error_cloud_top")
        true_cloud_top = xr.DataArray(
            y["y_true"].sel(output="CT_t").data.copy() * 1e2,
            dims=["n"],
            name="true_cloud_top",
            attrs={"units": "K", "long_name": "true cloud top temperature"},
        )

        result = xr.merge(
            [
                predicted_iwp_mean,
                predicted_iwp_quantile,
                true_iwp,
                error_iwp,
                predicted_cloud_top_mean,
                predicted_cloud_top_quantile,
                true_cloud_top,
                error_cloud_top,
            ]
        )

        # %% analyze the relative error as a function of the predicted value
        ref = result["predicted_iwp"].isel(quantile=5)
        # ref = result['predicted_iwp_mean']
        mask = ref > 4e-2
        bin_relative_error_iwp = np.linspace(0, 20, 50)
        error_relative_iwp = (
            (result["error_iwp"] / ref)
            .rename("relative_error_iwp")
            .assign_attrs(units="1", long_name="relative error of IWP")
        )
        hist1d_iwp_error = histogram(
            error_relative_iwp.where(mask),
            bins=bin_relative_error_iwp,
            dim=["n"],
        )

        hist2d_iwp_error = histogram(
            error_relative_iwp,
            ref,
            bins=[bin_relative_error_iwp, np.logspace(-3, 1, 50)],
            dim=["n"],
        )

        ref = result["predicted_cloud_top"].isel(quantile=5)
        # ref = result['predicted_cloud_top_mean']
        bin_relative_error_cloud_top = np.linspace(-0.1, 0.3, 50)
        error_relative_cloud_top = (
            (result["error_cloud_top"] / ref)
            .rename("relative_error_cloud_top")
            .assign_attrs(units="1", long_name="relative error of cloud top temperature")
        )
        hist1d_cloud_top_error = histogram(
            error_relative_cloud_top,
            bins=bin_relative_error_cloud_top,
            dim=["n"],
        )

        hist2d_cloud_top_error = histogram(
            error_relative_cloud_top,
            ref,
            bins=[bin_relative_error_cloud_top, np.linspace(200, 350, 50)],
            dim=["n"],
        )

        fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
        hist1d_iwp_error.plot(ax=axes[0, 0], x="relative_error_iwp_bin", yscale="linear")
        axes[0, 0].set_title("removed low IWP")
        axes[0, 0].grid(True)
        hist2d_iwp_error.plot(
            ax=axes[1, 0],
            x="relative_error_iwp_bin",
            norm=LogNorm(vmin=1),
            xscale="linear",
            yscale="log",
        )
        axes[0, 1].text(
            0.1,
            0.9,
            f"N_train = {len(x_training)}\nN_val = {len(x_val)}\nN_test = {len(x_test)}\nn_features = {training_data[0].shape[1]}",
            ha="left",
            va="top",
            transform=axes[0, 1].transAxes,
        )

        axes[1, 0].axhline(
            4e-2, color="black", linestyle="--", label="AWS claimed sensitivity"
        )
        axes[1, 0].axhline(1e-4, color="grey", linestyle="--", label="Randomise")
        axes[1, 0].legend(loc="lower right")
        axes[1, 0].set_ylim(1e-6, 1e2)

        hist1d_cloud_top_error.plot(
            ax=axes[0, 1], x="relative_error_cloud_top_bin", yscale="linear"
        )
        hist2d_cloud_top_error.plot(
            ax=axes[1, 1],
            x="relative_error_cloud_top_bin",
            norm=LogNorm(vmin=1),
            xscale="linear",
            yscale="linear",
        )
        axes[0, 1].grid(True)
        fig.savefig(
            f"/home/anqil/combined_retrieval_qrnn/figs/error_analysis_{n_inputs}.png"
        )
        plt.close(fig)

        # %%
        # histogram of true vs predicted IWP and cloud top height
        bins_iwp = np.logspace(-6, 1, 50)
        bins_cloud_top = np.linspace(200, 300, 50)
        hist_iwp_quantile = (
            histogram(
                true_iwp,
                predicted_iwp_quantile,
                bins=[bins_iwp, bins_iwp],
                density=True,
                dim=["n"],
            )
            / histogram(
                true_iwp,
                bins=[bins_iwp],
                density=True,
                dim=["n"],
            )
        ).assign_coords({"quantile": quantiles})

        hist_cloud_top_quantile = (
            histogram(
                true_cloud_top,
                predicted_cloud_top_quantile,
                bins=[bins_cloud_top, bins_cloud_top],
                density=True,
                dim=["n"],
            )
            / histogram(
                true_cloud_top,
                bins=[bins_cloud_top],
                density=True,
                dim=["n"],
            )
        ).assign_coords({"quantile": quantiles})

        hist_iwp_mean = histogram(
            true_iwp,
            predicted_iwp_mean,
            bins=[bins_iwp, bins_iwp],
            density=True,
            dim=["n"],
        ) / histogram(
            true_iwp,
            bins=[bins_iwp],
            density=True,
            dim=["n"],
        )
        hist_cloud_top_mean = histogram(
            true_cloud_top,
            predicted_cloud_top_mean,
            bins=[bins_cloud_top, bins_cloud_top],
            density=True,
            dim=["n"],
        ) / histogram(
            true_cloud_top,
            bins=[bins_cloud_top],
            density=True,
            dim=["n"],
        )

        # %%
        cond_mean_iwp_quantile = (
            (hist_iwp_quantile * hist_iwp_quantile["predicted_iwp_bin"])
            .integrate(coord="predicted_iwp_bin")
            .assign_attrs(
                units="kg/m^2",
                long_name="conditional mean of predicted IWP per true IWP bin",
            )
        )
        cond_mean_iwp_mean = (
            (hist_iwp_mean * hist_iwp_mean["predicted_iwp_mean_bin"])
            .integrate(coord="predicted_iwp_mean_bin")
            .assign_attrs(
                units="kg/m^2",
                long_name="conditional mean of predicted IWP mean per true IWP bin",
            )
        )

        cond_mean_cloud_top_quantile = (
            (hist_cloud_top_quantile * hist_cloud_top_quantile["predicted_cloud_top_bin"])
            .integrate(coord="predicted_cloud_top_bin")
            .assign_attrs(
                units="K",
                long_name="conditional mean of predicted cloud top temperature per true cloud top temperature bin",
            )
        )
        cond_mean_cloud_top_mean = (
            (hist_cloud_top_mean * hist_cloud_top_mean["predicted_cloud_top_mean_bin"])
            .integrate(coord="predicted_cloud_top_mean_bin")
            .assign_attrs(
                units="K",
                long_name="conditional mean of predicted cloud top temperature mean per true cloud top temperature bin",
            )
        )

        quantiles_to_plot = [0.16, 0.5, 0.84]
        colors = ["grey", "black", "grey"]
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))

        for quantile, color in zip(quantiles_to_plot, colors):
            cond_mean_iwp_quantile.interp(quantile=quantile).plot(
                x="true_iwp_bin",
                label=f"quantile={quantile:.2f}",
                xscale="log",
                yscale="log",
                ax=ax[0],
                color=color,
            )
        cond_mean_iwp_mean.plot(
            x="true_iwp_bin",
            label="mean",
            xscale="log",
            yscale="log",
            ax=ax[0],
            color="blue",
        )
        # helper lines
        ax[0].plot(bins_iwp, bins_iwp, "r--", lw=2, label="1:1")
        ax[0].axvline(x=1e-4, color="gray", ls="--", lw=1, label="randomise threshold")
        ax[0].axvline(x=4e-2, color="k", ls="--", lw=1, label="AWS claimed sensitivity")
        ax[0].legend(loc="upper left")
        ax[0].set_title("IWP")
        ax[0].text(
            0.9,
            0.1,
            f"N_train = {len(x_training)}\nN_val = {len(x_val)}\nN_test = {len(x_test)}\nn_features = {training_data[0].shape[1]}",
            ha="right",
            va="bottom",
            transform=ax[0].transAxes,
        )

        for quantile, color in zip(quantiles_to_plot, colors):
            cond_mean_cloud_top_quantile.interp(quantile=quantile).plot(
                x="true_cloud_top_bin",
                label=f"quantile={quantile:.2f}",
                xscale="linear",
                yscale="linear",
                ax=ax[1],
                color=color,
            )
        cond_mean_cloud_top_mean.plot(
            x="true_cloud_top_bin",
            label="mean",
            xscale="linear",
            yscale="linear",
            ax=ax[1],
            color="blue",
        )
        # helper lines
        ax[1].plot(bins_cloud_top, bins_cloud_top, "r--", lw=2, label="1:1")
        ax[1].legend(loc="lower right")
        ax[1].set_title("Cloud Top Temperature")
        ax[1].set_ylim([150, 350])

        fig.suptitle("Conditional mean of predicted vs true")
        plt.tight_layout()
        fig.savefig(
            f"/home/anqil/combined_retrieval_qrnn/figs/conditional_mean_{n_inputs}.png"
        )
        plt.close(fig)
