import argparse
import sys
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import FEATURES, S
from data import load_data
from model import build_rf_model
from predict import predict_case
from preprocessing import add_features, make_grid, to_grid

NEW_CASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = NEW_CASE_DIR / 'outputs'


def main():
    start_time = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        'input_csv',
        type = Path,
        nargs = '?',
        default = NEW_CASE_DIR / 'new_case.csv',
    )
    input_file = parser.parse_args().input_csv

    new_case = add_features(pd.read_csv(input_file))
    training = pd.concat(load_data().values(), ignore_index = True)

    model = build_rf_model()
    model.fit(training[FEATURES], training[S])
    predictions = predict_case(model, new_case)

    OUTPUT_DIR.mkdir(parents = True, exist_ok = True)
    point_output = OUTPUT_DIR / f'{input_file.stem}_predicted_points.csv'
    matrix_output = OUTPUT_DIR / f'{input_file.stem}_predicted_matrix.csv'
    plot_output = OUTPUT_DIR / f'{input_file.stem}_predicted_salinity.png'

    point_predictions = new_case.copy()
    point_predictions['predicted_salinity'] = predictions
    point_predictions.to_csv(point_output, index = False)

    Xg, Zg, above_ground = make_grid(new_case)
    matrix = to_grid(new_case, predictions, Xg, Zg, above_ground)
    np.savetxt(matrix_output, matrix, delimiter = ',')

    fig, ax = plt.subplots()
    image = ax.contourf(Xg, Zg, matrix, levels = 30)
    fig.colorbar(image, ax = ax, label = 'Predicted salinity (g/L)')
    ax.set_xlabel('x')
    ax.set_ylabel('z')
    ax.set_title('Predicted salinity')
    fig.savefig(plot_output, dpi = 300)
    #plt.show()

    print(f'Point predictions saved to: {point_output}')
    print(f'Interpolated salinity matrix saved to: {matrix_output}')
    print(f'Salinity chart saved to: {plot_output}')

    #print runtime
    print(f'Runtime: {time.time() - start_time:.2f} seconds')


if __name__ == '__main__':
    main()
