from src.forward import linear_forward
from src.activation import activation_forward

def linear_activation_forward(A_prev, w, b, activation):
    z, linear_cache = linear_forward(A_prev, w, b)
    A, activation_cache = activation_forward(z, activation)
    cache = (linear_cache, activation_cache)
    return A, cache
