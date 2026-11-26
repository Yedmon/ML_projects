from src.linear_activation_forward import linear_activation_forward

def L_model_forward(X, parameters):

    A = X
    L = len(parameters.keys())//2
    caches = []
    for i in range(1, L):
        w = parameters[f"w{i}"]
        b = parameters[f"b{i}"]

        A, cache = linear_activation_forward(
            A, w, b, activation="relu"
        )

        caches.append(cache)

    w = parameters[f"w{L}"]
    b = parameters[f"b{L}"]

    AL, cache = linear_activation_forward(
        A, w, b, activation="sigmoid"
    )

    caches.append(cache)

    return AL, caches