from src.parameters import initialize_parameters
from src.forward import linear_forward
from src.activation import activation_forward
import numpy as np

'''paras = initialize_parameters(2,4,1)

for key,value in paras.items():
    print(key)
    print(value)
    print(value.shape)
    print("----------------------")

A_prev = np.array([
    [1 ,2],
    [3, 4]
])
w = np.array([
    [2, -1],
    [0.5, 3]
])
b = np.array([[1], [-2]])
z, cache = linear_forward(A_prev, w, b)
print(z)
print(cache)

Z = np.array([
    [-2, 0,3],
    [4, -1, -5]
])
A, cache = activation_forward((Z), "relu")
print(A)
print(cache)'''
from src.linear_activation_forward import linear_activation_forward
A, cache = linear_activation_forward(np.array([
    [1, 2],
    [3, 4]
]), np.array([
    [2, -1],
    [0.5, 3]
]), np.array([
    [-3],
    [-2]
]), "relu")
print(A)
print(cache)