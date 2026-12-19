##TO RUN: python3 evaluate.py
import numpy as np
import matplotlib.pyplot as plt

from config import OUTPUT_DIR, X, Z, S, CASES, TEST_CASE, LIMIT
from data import load_data
from preprocessing import make_grid, to_grid
from train import train_model
from predict import predict_case, save_matrix


def print_metrics(case, true, pred):
    error = pred - true
    rmse = np.sqrt(np.mean(error**2))
    print(f'case{case:03d}: RMSE = {rmse:.3f} g/L, '
          f'points over {LIMIT} g/L: true {np.mean(true > LIMIT):.0%}, '
          f'predicted {np.mean(pred > LIMIT):.0%}')
    return rmse


def plot_case(case, df, pred):
    true = df[S].to_numpy()
    diff = pred - true
    Xg, Zg, above_ground = make_grid(df)

    fig, axes = plt.subplots(3, 1, figsize = (8, 11), sharex = True, layout = 'constrained')
    for ax, values, title, label in zip(
            axes, [true, pred, diff],
            ["True salinity", "Predicted salinity", "Prediction error"],
            ["g/L", "g/L", "predicted - true (g/L)"]):
        Dg = to_grid(df, values, Xg, Zg, above_ground)

        if title == "Prediction error":
            #center colors around 0 for the error plot, better vis.
            m = np.abs(diff).max() or 1 
            levels = np.linspace(-m, m, 31)
        else:
            top = max(true.max(), pred.max())    # same colour scale for true and predicted
            levels = np.linspace(min(true.min(), pred.min()), top, 31)

        image = ax.contourf(Xg, Zg, Dg, levels = levels, cmap = "coolwarm")
        ax.scatter(df[X], df[Z], c = values, s = 8, edgecolors = "black", linewidths = 0.3,
                   cmap = "coolwarm", vmin = levels[0], vmax = levels[-1])
        fig.colorbar(image, ax = ax, label = label)
        ax.set_title(f"case{case:03d}: {title}")
        ax.set_ylabel("z")
    axes[-1].set_xlabel("x")

    plt.savefig(OUTPUT_DIR /f'case{case:03d}_salinity.png', dpi = 300)
    plt.show()


#run for all sims
if __name__ == "__main__":
    #dfs is loading all the dataframes for each case into a dictionary
    dfs = load_data()
    #preds is from the model predictions for each case, where the model is trained on all other cases
    preds = {}
    rmses = []

    #for all cases, train the model on all other cases and predict the left-out case
    for i in CASES:
        model = train_model(dfs, left_out=i)
        preds[i] = predict_case(model, dfs[i])
        rmses.append(print_metrics(i, dfs[i][S], preds[i]))

    fig, ax = plt.subplots()
    ax.bar(CASES, rmses)
    ax.set_xlabel('Simulation case')
    ax.set_ylabel('RMSE (g/L)')
    ax.set_title('RMSE for each held-out simulation')
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / 'rmse_by_case.png', dpi = 300)

    save_matrix(dfs[TEST_CASE], preds[TEST_CASE], TEST_CASE)
    plot_case(TEST_CASE, dfs[TEST_CASE], preds[TEST_CASE])
