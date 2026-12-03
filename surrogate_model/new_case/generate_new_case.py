import sys
from pathlib import Path

import numpy as np
import pandas as pd

# I had help from Claude to get this path setup right.
# This adds the project folder (one level above new_case) to Python's module
# search path, so this script can import config.py and the other project files.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DATA_DIR, TRANSITION_NODE_X, UPLAND_NODE_X


TEMPLATE_CASE = 0 #this is where mesh values come from, jut adding the unchanging data
TRANSITION_LSE = 0.967 #placeholder from now
UPLAND_LSE = 0.992 #placeholder for now

df = pd.read_csv(DATA_DIR / 'fields' / f'case_{TEMPLATE_CASE:03d}.csv')
transition_old = df.loc[
    df['x'] == TRANSITION_NODE_X, 'land_surface_elevation'
].iloc[0]
upland_old = df.loc[
    df['x'] == UPLAND_NODE_X, 'land_surface_elevation'
].iloc[0]

adjustment = np.interp(
    df['x'],
    [TRANSITION_NODE_X, UPLAND_NODE_X],
    [TRANSITION_LSE - transition_old, UPLAND_LSE - upland_old],
)
df['land_surface_elevation'] += adjustment
df[['x', 'z', 'land_surface_elevation']].to_csv(
    Path(__file__).resolve().parent / 'new_case.csv',
    index = False,
)
