import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

from config import FEATURES, OUTPUT_DIR, S
from data import load_data

#doc: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html

BASE_PARAMETERS = {
    'n_estimators': 100,
    'min_samples_leaf': 5,
    'max_features': 1.0,
}
PARAMETER_VALUES = {
    'n_estimators': [10, 50, 75, 100, 200],
    'min_samples_leaf': [1, 3, 5, 7, 10],
    'max_features': [0.5, 1.0],
}


def evaluate_parameters(dfs, parameters):
    rmses = []
    for left_out, test_df in dfs.items():
        train_df = pd.concat(
            [df for case, df in dfs.items() if case != left_out]
        )
        model = RandomForestRegressor(
            **parameters,
            n_jobs = -1,
            random_state = 223,
        )
        model.fit(train_df[FEATURES], train_df[S])
        error = test_df[S].to_numpy() - model.predict(test_df[FEATURES])
        rmses.append(np.sqrt(np.mean(error**2)))
    return np.array(rmses)


def run_sensitivity_test():
    dfs = load_data()
    baseline_rmses = evaluate_parameters(dfs, BASE_PARAMETERS)
    baseline_mean = np.mean(baseline_rmses)
    results = {parameter: [] for parameter in PARAMETER_VALUES}

    print(f'Baseline mean RMSE = {baseline_mean:.4f} g/L')
    for parameter, values in PARAMETER_VALUES.items():
        print(f'\n{parameter}:')
        for value in values:
            parameters = {**BASE_PARAMETERS, parameter: value}
            rmses = (
                baseline_rmses
                if value == BASE_PARAMETERS[parameter]
                else evaluate_parameters(dfs, parameters)
            )
            mean_rmse = np.mean(rmses)
            change = mean_rmse - baseline_mean
            results[parameter].append((value, mean_rmse, np.std(rmses)))
            print(
                f'  {value}: RMSE = {mean_rmse:.4f} +/- '
                f'{np.std(rmses):.4f} g/L '
                f'(change from baseline = {change:+.4f} g/L)'
            )

    fig, axes = plt.subplots(
        1, len(results), figsize = (12, 4), layout = 'constrained'
    )
    for ax, (parameter, values) in zip(axes, results.items()):
        x_values, mean_rmses, std_rmses = zip(*values)
        ax.errorbar(x_values, mean_rmses, marker = 'o', capsize = 4, yerr = std_rmses)
        ax.axhline(
            baseline_mean,
            color = 'gray',
            linestyle = '--',
            label = 'Current baseline',
        )
        ax.set_title(parameter)
        ax.set_xlabel('Parameter value')
        ax.set_xticks(x_values)
        ax.legend()

    axes[0].set_ylabel('Mean held-out RMSE (g/L)')
    fig.savefig(OUTPUT_DIR / 'rf_parameter_sensitivity_wstd.png', dpi = 300)
    plt.close(fig)
    print(f'\nPlot saved to {OUTPUT_DIR / "rf_parameter_sensitivity_wstd.png"}')


if __name__ == '__main__':
    run_sensitivity_test()
