from pathlib import Path

# folder w the case files, this makes it easy to run the code from any directory
DATA_DIR = Path(__file__).parent 
OUTPUT_DIR = DATA_DIR / 'outputs'

# case001.csv thru case019.csv
FILE = 'fields/case_{:03d}.csv'

# column names, salinity in g/L
X, Z, S = 'x', 'z', 'salinity'
LSE = 'land_surface_elevation'

TRANSITION_NODE_X = 100
UPLAND_NODE_X = 200

LSE_DIFFERENCE = 'lse_difference'

CASES = range(0, 20)

#which sim should I plot? (0-19)
TEST_CASE = 0

# plant salinity limit, g/L
LIMIT = 2.0                       

FEATURES = [X, Z, LSE, LSE_DIFFERENCE]
