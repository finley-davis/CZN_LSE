import numpy as np

<<<<<<< HEAD
from .data import load_data
from .model import make_model


from .preprocessing import profile_to_features

def predict_salt_front(model, lse_profile):
    features = profile_to_features(lse_profile)
    expected_columns = list(model.feature_names_in_)
    if list(features.columns) != expected_columns:
        raise ValueError("LSE profile must use the same x coordinates as the training data")
    return float(model.predict(features)[0])


print(predict_salt_front(model, lse_profile))
=======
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
>>>>>>> 4de6ab037c8c5f5f483b3f79b872a6c54328f28f
