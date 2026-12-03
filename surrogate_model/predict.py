import numpy as np

from config import OUTPUT_DIR, FEATURES, OUTPUT_DIR
from preprocessing import make_grid, to_grid


def predict_case(model, df):
    return model.predict(df[FEATURES])


# the predicted salinity matrix (rows = z, columns = x)
def save_matrix(df, pred, case):
    Xg, Zg, above_ground = make_grid(df)
    matrix = to_grid(df, pred, Xg, Zg, above_ground)
    np.savetxt(OUTPUT_DIR / f"case{case:03d}_predicted_salinity.csv", matrix, delimiter=",")
    return matrix
