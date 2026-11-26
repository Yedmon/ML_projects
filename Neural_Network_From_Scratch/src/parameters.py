import numpy as np
def initialize_parameters(layer_dims):
    parameters = {}
    for i in range(1, len(layer_dims)):
        w = np.random.randn(layer_dims[i], layer_dims[i-1])*0.01
        b = np.zeros((layer_dims[i], 1))
        parameters[f"w{i}"] = w
        parameters[f"b{i}"] = b
    return parameters

