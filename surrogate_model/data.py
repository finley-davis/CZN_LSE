import pandas as pd

#load config data
from config import DATA_DIR, FILE, X, Z, S, CASES
from preprocessing import add_features


# load all dfs
def load_data():
    dfs = {}
    for i in CASES:
        #load the csv file for each case and add features
        #i dont need to clean data bc it is syntehtically generated and has no missing values
        df = pd.read_csv(DATA_DIR / FILE.format(i))
        #add features to the dataframe
        dfs[i] = add_features(df)
    return dfs
