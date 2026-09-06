# ============================================================
# Imports
# ============================================================

import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras import Sequential, Input
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from tensorflow.keras.metrics import SparseCategoricalAccuracy


# ============================================================
# 1. Load the Fashion-MNIST dataset
# ============================================================

(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()


# ============================================================
# 2. Normalize pixel values
#    Original range: 0–255
#    New range:      0–1
# ============================================================

x_train_normalized = x_train.astype("float32") / 255.0
x_test_normalized = x_test.astype("float32") / 255.0


# ============================================================
# 3. Build the neural network
# ============================================================

model = Sequential([
    Input(shape=(28, 28)),
    Flatten(),

    Dense(80, activation="relu"),
    Dense(40, activation="relu"),

    Dense(10, activation="softmax")
])


# ============================================================
# 4. Compile the model
# ============================================================

model.compile(
    optimizer="Adam",
    loss=SparseCategoricalCrossentropy(),
    metrics=[SparseCategoricalAccuracy()]
)


# ============================================================
# 5. Train the model
# ============================================================

history = model.fit(
    x_train_normalized,
    y_train,
    batch_size=32,
    epochs=80,
    validation_split=0.2
)


# ============================================================
# 6. Determine the actual number of epochs recorded
# ============================================================

epochs = np.arange(1, len(history.history["loss"]) + 1)


# ============================================================
# 7. Plot training and validation loss
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    epochs,
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    epochs,
    history.history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# ============================================================
# 8. Plot training and validation accuracy
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    epochs,
    history.history["sparse_categorical_accuracy"],
    label="Training Accuracy"
)

plt.plot(
    epochs,
    history.history["val_sparse_categorical_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# ============================================================
# 9. Final evaluation on the TEST dataset
# ============================================================

test_loss, test_accuracy = model.evaluate(
    x_test_normalized,
    y_test,
    verbose=0
)

print("\nTest Results:")
print(f"Test Loss:     {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")