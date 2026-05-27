import xarray as xr
from xhistogram.xarray import histogram

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import torch
import quantnn as q
from scipy.stats import binned_statistic


from qrnn_ec_arts import initialise_model, compile_xy, log_linear_transformation

repo_dir = '/cephyr/users/anqil/Vera/combined_retrieval_qrnn'
fig_dir = f"{repo_dir}/figs"
ds_arts_test = xr.open_dataset(f'{repo_dir}/data/qrnn_test.nc')
print("Test set data loaded")

x_test, y_test, o_test = compile_xy(ds_arts_test)
print("Test set compiled")

#########################
set = 1
print(f"Evaluating model trained on set {set}")
quantiles = np.linspace(0.05, 0.95, 10)
n_quantiles = len(quantiles)

def predict_and_evaluate(qrnn, x_test, y_test, feature_idx, quantiles):
    # evaluate the model on the testing data 
    predictions = xr.DataArray(qrnn.predict(x_test[:, feature_idx].reshape(-1, n_inputs)), dims=['n', 'quantile', 'output'], coords={'quantile':quantiles, 'output': ['IWP_t', 'CT_t']})
    trues = xr.DataArray(y_test, dims=['n', 'output'], coords={'output': ['IWP_t', 'CT_t']},)
    y = xr.Dataset({'y_pred': predictions, 'y_true': trues})

    # revert the log-linear transformation on the predicted IWP
    # set definition of error as the width of the 68% confidence interval (84th percentile - 16th percentile)
    predicted_iwp_quantile = xr.DataArray(
        y['y_pred'].sel(output='IWP_t').pipe(log_linear_transformation, inverse=True).copy(), 
        dims=['n', 'quantile'], 
        coords={'quantile':quantiles},
        name='predicted_iwp_quantile',
        attrs={'units': 'kg/m^2', 'long_name': 'predicted ice water path' },
    )
    predicted_iwp_mean = xr.DataArray(
        qrnn.posterior_mean(
            y_pred=torch.from_numpy(
                y['y_pred'].sel(output='IWP_t').pipe(log_linear_transformation, inverse=True).copy()
            )
        ),
        dims=['n'],
        name='predicted_iwp_mean',
        attrs={'units': 'kg/m^2', 'long_name': 'predicted mean ice water path' },
    )
    error_iwp = (predicted_iwp_quantile.sel(quantile=.84, method='nearest') - predicted_iwp_quantile.sel(quantile=.16, method='nearest')).rename('error_iwp')
    true_iwp = xr.DataArray(
        log_linear_transformation(y['y_true'].sel(output='IWP_t').data.copy(), inverse=True).copy(),
        dims=['n'],
        name='true_iwp',
        attrs={'units': 'kg/m^2', 'long_name': 'true ice water path' },
    )

    # predicted_cloud_top
    predicted_cloud_top_quantile = xr.DataArray(
        y['y_pred'].sel(output='CT_t').data.copy()*1e2,
        dims=['n', 'quantile'], 
        coords={'quantile':quantiles},
        name='predicted_cloud_top_quantile',
        attrs={'units': 'K', 'long_name': 'predicted cloud top temperature' },
    )
    predicted_cloud_top_mean = xr.DataArray(
        qrnn.posterior_mean(
            y_pred=torch.from_numpy(
                y['y_pred'].sel(output='CT_t').data.copy()*1e2
            )
        ),
        dims=['n'],
        name='predicted_cloud_top_mean',
        attrs={'units': 'K', 'long_name': 'predicted mean cloud top temperature' },
    )
    error_cloud_top = (predicted_cloud_top_quantile.sel(quantile=.84, method='nearest') - predicted_cloud_top_quantile.sel(quantile=.16, method='nearest')).rename('error_cloud_top')
    true_cloud_top = xr.DataArray(
        y['y_true'].sel(output='CT_t').data.copy()*1e2,
        dims=['n'],
        name='true_cloud_top',
        attrs={'units': 'K', 'long_name': 'true cloud top temperature' },
    )

    result = xr.merge(
        [
            predicted_iwp_mean, predicted_iwp_quantile, true_iwp, error_iwp,
            predicted_cloud_top_mean, predicted_cloud_top_quantile, true_cloud_top, error_cloud_top,
        ]
    )
    return result

for n_inputs in [1, 8, 9]:
    print(f"Evaluating model with {n_inputs} inputs")

    if n_inputs == 9:
        print("Using all 9 input variables")
        feature_idx = list(range(9))
    elif n_inputs == 8:
        print("Using 8 AWS channels (excluding the last one IR)")
        feature_idx = list(range(8))
    elif n_inputs == 1:
        print("Using only IR channel (last one)")
        feature_idx = [-1]

    model = initialise_model(n_inputs=n_inputs, n_outputs=2, n_quantiles=n_quantiles, n_neurons=128, n_layers=5)
    model.load_state_dict(torch.load(f"{repo_dir}/models/set_{set}/qrnn_{n_inputs}_inputs.pkl", map_location=torch.device('cpu')))

    qrnn = q.QRNN(
        quantiles=quantiles, 
        model=model,
    )

    result = predict_and_evaluate(qrnn, x_test, y_test, feature_idx, quantiles)

    #####################
    # plot individual predictions for a subset of the test set

    start_idx = 200
    n = 200
    fig, axes = plt.subplots(3,1, sharex=True, constrained_layout=True, figsize=(10, 6))
    clipped_aux = o_test.isel(along_track=slice(start_idx, start_idx+n)).copy()
    clipped_aux['along_track'] = np.arange(n)
    clipped_aux = clipped_aux.rename({'along_track': 'n'})
    clipped_pred = result.isel(n=slice(start_idx, start_idx+n)).copy()

    c = axes[0].pcolormesh(
        clipped_aux['n'].broadcast_like(clipped_aux['height']), 
        clipped_aux['height'], 
        np.where(clipped_aux['ice_water_content']>1e-5, clipped_aux['ice_water_content'], np.nan),
        norm=LogNorm(vmin=1e-6, vmax=1e-1)
    )
    plt.colorbar(c, ax=axes[0], label='Ice Water Content (kg/m^3)')
    clipped_aux['cloud_top_height'].plot(x='n', ax=axes[0], color='r', label='Cloud Top Height')

    clipped_pred['true_cloud_top'].plot(x='n', ax=axes[1], color='k', ls=':', label='True')
    clipped_pred['predicted_cloud_top_quantile'].isel(quantile=slice(None, None, 2)).plot(x='n', hue='quantile', ax=axes[1], label='Predicted Quantiles', alpha=0.5)

    clipped_pred['true_iwp'].plot(x='n', ax=axes[2], color='k', ls=':', label='True')
    clipped_pred['predicted_iwp_quantile'].isel( quantile=slice(None, None, 2)).plot(x='n', hue='quantile', ax=axes[2], label='Predicted Quantiles', yscale='log', alpha=0.5)
    axes[2].axhline(y=40e-3, color='k', ls='--', label='40 g/m^2')

    axes[0].set_title('Ice Water Content and Cloud Top Height')
    axes[0].set_ylabel('Height (m)')
    axes[0].legend()
    axes[1].set_title('Cloud Top Temperature')
    axes[1].set_xlabel('Along Track Index')
    axes[1].set_ylabel('Temperature (K)')
    axes[1].legend(loc='upper left', bbox_to_anchor=(1.05, 1))
    axes[2].legend(loc='upper left', bbox_to_anchor=(1.05, 1))
    axes[2].set_title('Ice Water Path')
    axes[2].set_xlabel('Along Track Index')
    axes[2].set_ylabel('Ice Water Path (kg/m^2)')

    fig.savefig(f'{fig_dir}/set_{set}/individual_predictions_{n_inputs}.png')
    print(f"Saved individual predictions plot")

    #########################

    # histogram of true vs predicted IWP and cloud top height 
    bins_iwp = np.logspace(-6, 1, 50)
    bins_cloud_top = np.linspace(200, 310, 50)
    hist_iwp_quantile = (
        histogram(
            result['true_iwp'],
            result['predicted_iwp_quantile'],
            bins=[bins_iwp, bins_iwp],
            density=True,
            dim=['n'],
        ) / histogram(
            result['true_iwp'],
            bins=[bins_iwp],
            density=True,
            dim=['n'],
        )
    ).assign_coords({'quantile': quantiles})

    hist_cloud_top_quantile = (
        histogram(
            result['true_cloud_top'],
            result['predicted_cloud_top_quantile'],
            bins=[bins_cloud_top, bins_cloud_top],
            density=True,
            dim=['n'],
        ) / histogram(
            result['true_cloud_top'],
            bins=[bins_cloud_top],
            density=True,
            dim=['n'],
        )
    ).assign_coords({'quantile': quantiles})

    hist_iwp_mean = (
            histogram(
                result['true_iwp'],
                result['predicted_iwp_mean'],
                bins=[bins_iwp, bins_iwp],
                density=True,
                dim=['n'],
            ) / histogram(
                result['true_iwp'],
                bins=[bins_iwp],
                density=True,
                dim=['n'],
            )
    )
    hist_cloud_top_mean = (
            histogram(
                result['true_cloud_top'],
                result['predicted_cloud_top_mean'],
                bins=[bins_cloud_top, bins_cloud_top],
                density=True,
                dim=['n'],
            ) / histogram(
                result['true_cloud_top'],
                bins=[bins_cloud_top],
                density=True,
                dim=['n'],
            )
    )

    # conditioned histogram of predicted vs true (posterior mean)
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    hist_iwp_mean.plot(ax=ax[0], x='true_iwp_bin', xscale='log', yscale='log', cmap='Blues', norm=LogNorm(vmin=1e-2))
    cond_mean_iwp, _, _ = binned_statistic(result['true_iwp'], result['predicted_iwp_mean'], bins=bins_iwp, statistic='mean')
    ax[0].plot(hist_iwp_mean['true_iwp_bin'], cond_mean_iwp, color='orange', lw=5, alpha=0.7, label='Conditional mean')
    ax[0].set_xlabel('True IWP (kg/m^2)')
    ax[0].set_ylabel(f'Predicted IWP (kg/m^2)')
    ax[0].set_title('IWP')
    # helper lines
    ax[0].plot(bins_iwp, bins_iwp, 'r--', lw=2, label='1:1')
    ax[0].axvline(x=1e-4, color='gray', ls='--', lw=1, label='randomise threshold')
    ax[0].axvline(x=4e-2, color='k', ls='--', lw=1, label='AWS claimed sensitivity')
    ax[0].legend()


    hist_cloud_top_mean.plot(ax=ax[1], x='true_cloud_top_bin', cmap='Blues', norm=LogNorm(vmin=1e-2))
    cond_mean_cloud_top, _, _ = binned_statistic(result['true_cloud_top'], result['predicted_cloud_top_mean'], bins=bins_cloud_top, statistic='mean')
    ax[1].plot(hist_cloud_top_mean['true_cloud_top_bin'], cond_mean_cloud_top, color='orange', lw=5, alpha=0.7, label='Conditional mean')
    ax[1].set_xlabel('True Cloud Top T [K]')
    ax[1].set_ylabel('Predicted Cloud Top T [K]')
    ax[1].set_title('Cloud Top Temperature')
    # helper lines
    ax[1].plot(bins_cloud_top, bins_cloud_top, 'r--', lw=2, label='1:1')
    ax[1].axvline(x=273.15, color='gray', ls='--', lw=1, label='freezing point')
    ax[1].legend()

    plt.suptitle('Conditioned histogram of predicted values (posterior mean)', fontsize=16)
    plt.tight_layout()

    fig.savefig(f'{fig_dir}/set_{set}/conditioned_histograms_{n_inputs}.png')
    print(f"Saved conditioned histograms plot")

    #########################
    # conditional mean of predicted vs true (for different quantiles and mean)

    quantiles_to_plot = [.16, .5, .84]
    colors = ['grey', 'black', 'grey']
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    for quantile, color in zip(quantiles_to_plot, colors):
        cond_mean_iwp, _, _ = binned_statistic(result['true_iwp'], result['predicted_iwp_quantile'].interp(quantile=quantile), bins=bins_iwp, statistic='mean')
        ax[0].plot(hist_iwp_quantile['true_iwp_bin'], cond_mean_iwp, color=color, label=f'Quantile={quantile:.2f}')

    cond_mean_iwp_mean, _, _ = binned_statistic(result['true_iwp'], result['predicted_iwp_mean'], bins=bins_iwp, statistic='mean')
    ax[0].plot(hist_iwp_mean['true_iwp_bin'], cond_mean_iwp_mean, color='blue', label='Mean')
    ax[0].set_xlabel('True IWP (kg/m^2)')
    ax[0].set_ylabel(f'Predicted IWP (kg/m^2)')
    ax[0].set_xscale('log')
    ax[0].set_yscale('log')

    # helper lines
    ax[0].plot(bins_iwp, bins_iwp, 'r--', lw=2, label='1:1')
    ax[0].axvline(x=1e-4, color='gray', ls='--', lw=1, label='randomise threshold')
    ax[0].axvline(x=4e-2, color='k', ls='--', lw=1, label='AWS claimed sensitivity')
    ax[0].legend(loc='upper left')
    ax[0].set_title('IWP')

    for quantile, color in zip(quantiles_to_plot, colors):
        cond_mean_cloud_top, _, _ = binned_statistic(result['true_cloud_top'], result['predicted_cloud_top_quantile'].interp(quantile=quantile), bins=bins_cloud_top, statistic='mean')
        ax[1].plot(hist_cloud_top_quantile['true_cloud_top_bin'], cond_mean_cloud_top, color=color, label=f'Quantile={quantile:.2f}')

    cond_mean_cloud_top_mean, _, _ = binned_statistic(result['true_cloud_top'], result['predicted_cloud_top_mean'], bins=bins_cloud_top, statistic='mean')
    ax[1].plot(hist_cloud_top_mean['true_cloud_top_bin'], cond_mean_cloud_top_mean, color='blue', label='Mean')
    ax[1].set_xlabel('True Cloud Top T [K]')
    ax[1].set_ylabel(f'Predicted Cloud Top T [K]')
    ax[1].set_xscale('linear')
    ax[1].set_yscale('linear')

    # helper lines
    ax[1].plot(bins_cloud_top, bins_cloud_top, 'r--', lw=2, label='1:1')
    ax[1].axvline(x=273.15, color='gray', ls='--', lw=1, label='freezing point')
    ax[1].legend(loc='lower right')
    ax[1].set_title('Cloud Top Temperature')

    fig.suptitle('Conditional mean of predicted vs true')
    plt.tight_layout()

    fig.savefig(f'{fig_dir}/set_{set}/conditional_means_{n_inputs}.png')
    print(f"Saved conditional means plot")