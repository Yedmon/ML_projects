import numpy as np
def linear_forward(A_prev, w, b):
    z = w@A_prev + b
    cache = (A_prev, w, b)
    return z, cache
