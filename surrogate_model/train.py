import pandas as pd

from config import S, FEATURES
#add the models I want to build
from model import build_rf_model, build_gpr_model


#train on every sim except the one left out
def train_model(dfs, left_out):
    #combine data from all sims except one that I'm leaving out for testing 
    train_dfs = []
    for i, df in dfs.items():
        if i != left_out:
            train_dfs.append(df)

    #add train dfs to one big df and train the model on it
    train = pd.concat(train_dfs)

    #NOTE: Base is random forest, but can switch to GPR or other models by changing the build_model function in model.py
    model = build_rf_model()


    model.fit(train[FEATURES], train[S])
    return model
