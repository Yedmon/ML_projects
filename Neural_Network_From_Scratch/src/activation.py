import numpy as np
def activation_forward(z, activation):
    if activation == "relu":
        A = np.maximum(0, z)

    elif activation == "sigmoid":
        A = 1/(1+np.exp(-z))

    else:
        print("unexpected activation")
    cache = (z, activation)
    return A, cache

