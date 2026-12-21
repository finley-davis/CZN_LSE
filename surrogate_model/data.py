import pandas as pd

#load config data
from config import DATA_DIR, FILE, X, Z, S, CASES
from preprocessing import add_features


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
