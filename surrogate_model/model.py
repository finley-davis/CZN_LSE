#rf model
from sklearn.ensemble import RandomForestRegressor

#gpr load
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C

#simple rf model
def build_rf_model():
    return RandomForestRegressor(n_estimators = 100, min_samples_leaf = 5, n_jobs = -1, random_state = 223)

#gpr takes much longer to train
def build_gpr_model():

    # Define the kernel with a constant term and an RBF term
    kernel = C(1.0, (1e-3, 1e3)) * RBF(length_scale = 1.0, length_scale_bounds = (1e-2, 1e2))
    
    # Create the Gaussian Process model
    gpr = GaussianProcessRegressor(kernel = kernel, n_restarts_optimizer = 10, random_state = 223)
    
    return gpr