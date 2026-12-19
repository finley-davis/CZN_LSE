import pandas as pd

#load config data
from config import DATA_DIR, FILE, X, Z, S, CASES
from preprocessing import add_features


<<<<<<< HEAD
    #init. frames list
    frames = []
    #for loop to load all files
    for file in files:
        #add to frame
        frame = pd.read_csv(file)

        #file.stem is the filename without the  
        frame["case_id"] = file.stem
        #add frame to frames list
        frames.append(frame)

    #return my list 
    return pd.concat(frames, ignore_index = True)
=======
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
>>>>>>> 4de6ab037c8c5f5f483b3f79b872a6c54328f28f
