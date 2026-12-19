# joblib allows me to save the model to a file so I can load it later without retraining
from joblib import dump

#other impors
from config import DATA_DIR, TEST_CASE
from data import load_data
from train import train_model

dfs = load_data()
model = train_model(dfs, left_out = TEST_CASE)

#save the model to a file in the data directory; I got this from the Claude query: 'How can I save a trained model in python so that I can load it later without retraining?'
dump(model, DATA_DIR / "gpr_model.joblib")


#NOTE: I'm not using this now, it's deprecated for this project. Could implement later