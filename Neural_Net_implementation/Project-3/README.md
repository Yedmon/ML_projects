# Fashion-MNIST Neural Network Classification

A feedforward neural network built with **TensorFlow/Keras** to classify images from the **Fashion-MNIST** dataset into one of 10 clothing categories.

This project demonstrates the fundamental workflow of a neural-network-based multiclass classification problem:

**Dataset → Preprocessing → Neural Network → Compilation → Training → Validation → Visualization → Test Evaluation**

---

## 📌 Project Overview

The goal of this project is to build a neural network capable of recognizing different types of clothing from grayscale images.

The model uses a **fully connected feedforward neural network (Multilayer Perceptron)** with:

* An input layer for `28 × 28` grayscale images
* A `Flatten` layer
* Two hidden `Dense` layers using **ReLU**
* A 10-neuron output layer using **Softmax**
* **Adam** optimization
* **Sparse Categorical Cross-Entropy** loss
* **Sparse Categorical Accuracy** as the evaluation metric

The model is trained for **80 epochs** with a batch size of **32**, while 20% of the training data is reserved for validation.

---

# 🧠 Concepts Demonstrated

This project covers several important deep learning concepts:

* Supervised learning
* Multiclass classification
* Image classification
* Feature normalization
* Neural network architecture
* Dense/Fully Connected layers
* Forward propagation
* Activation functions
* ReLU
* Softmax
* Loss functions
* Sparse categorical cross-entropy
* Gradient-based optimization
* Adam optimizer
* Backpropagation
* Epochs
* Mini-batch gradient descent
* Training vs. validation data
* Model evaluation
* Overfitting
* Learning curves
* Generalization

---

# 📊 Dataset: Fashion-MNIST

**Fashion-MNIST** is a dataset containing grayscale images of clothing items.

Each image has:

```text
28 × 28 pixels
```

Therefore, each image contains:

```text
28 × 28 = 784 pixels
```

Each pixel originally has an intensity value between:

```text
0 → 255
```

where:

* `0` represents black
* `255` represents white
* values between them represent different shades of gray

The dataset contains:

* **60,000 training images**
* **10,000 test images**
* **10 classes**

### Classes

| Label | Category    |
| ----: | ----------- |
|     0 | T-shirt/top |
|     1 | Trouser     |
|     2 | Pullover    |
|     3 | Dress       |
|     4 | Coat        |
|     5 | Sandal      |
|     6 | Shirt       |
|     7 | Sneaker     |
|     8 | Bag         |
|     9 | Ankle boot  |

The problem is therefore a **10-class multiclass classification problem**.

---

# 🏗️ Neural Network Architecture

The model is defined as:

```python
model = Sequential([
    Input(shape=(28, 28)),
    Flatten(),

    Dense(80, activation="relu"),
    Dense(40, activation="relu"),

    Dense(10, activation="softmax")
])
```

The architecture can be represented as:

```text
28 × 28 Image
      │
      ▼
   Flatten
      │
      ▼
   784 values
      │
      ▼
 Dense(80)
 ReLU
      │
      ▼
 Dense(40)
 ReLU
      │
      ▼
 Dense(10)
 Softmax
      │
      ▼
10 Class Probabilities
```

---

# 1. Input Layer

```python
Input(shape=(28, 28))
```

The input layer tells Keras that each example has dimensions:

```text
28 × 28
```

This corresponds to the original Fashion-MNIST image dimensions.

The input is not yet a one-dimensional vector. It is still represented as a two-dimensional image.

---

# 2. Flatten Layer

```python
Flatten()
```

A dense neural network expects its input to be represented as a vector.

The `Flatten` layer converts:

```text
28 × 28
```

into:

```text
784
```

Mathematically:

$$
28 \times 28 = 784
$$

For example:

```text
Before:

[[pixel, pixel, ..., pixel],
 [pixel, pixel, ..., pixel],
 ...
 [pixel, pixel, ..., pixel]]

After:

[pixel₁, pixel₂, pixel₃, ..., pixel₇₈₄]
```

### Important

`Flatten()` does **not** learn anything.

It simply changes the representation of the data.

---

# 3. First Hidden Layer

```python
Dense(80, activation="relu")
```

This is a fully connected layer containing **80 neurons**.

Each neuron receives information from all 784 values coming from the flattened image.

A neuron performs approximately:

$$
z = w^Tx + b
$$

followed by an activation function:

$$
a = f(z)
$$

For this layer:

$$
f(z) = ReLU(z)
$$

---

# 🔥 ReLU Activation Function

ReLU stands for **Rectified Linear Unit**.

Its mathematical definition is:

$$
ReLU(z) = \max(0,z)
$$

Therefore:

```text
z < 0  →  0
z > 0  →  z
```

For example:

```text
Input:   [-3, -1, 0, 2, 5]

ReLU:    [ 0,  0, 0, 2, 5]
```

ReLU is commonly used in hidden layers because it introduces **nonlinearity** into the neural network.

Without nonlinear activation functions, stacking multiple dense layers would effectively behave like a single linear transformation.

---

# 4. Second Hidden Layer

```python
Dense(40, activation="relu")
```

The second hidden layer contains **40 neurons**.

It receives the 80 activations from the previous layer and transforms them into a new representation.

The network therefore progressively transforms the input:

```text
Raw pixels
   ↓
784-dimensional representation
   ↓
80 learned features
   ↓
40 higher-level features
   ↓
10 class probabilities
```

The weights of these layers are learned automatically during training.

---

# 5. Output Layer

```python
Dense(10, activation="softmax")
```

The output layer contains **10 neurons**, corresponding to the 10 Fashion-MNIST classes.

The activation function is **Softmax**.

For logits:

$$
z_1,z_2,\dots,z_{10}
$$

Softmax calculates:

$$
P(y=i|x)
=
\frac{e^{z_i}}
{\sum_{j=1}^{10}e^{z_j}}
$$

The resulting values have two important properties:

$$
0 \leq P_i \leq 1
$$

and

$$
\sum_{i=1}^{10}P_i=1
$$

Therefore, the output can be interpreted as a probability distribution over the 10 classes.

Example:

```text
T-shirt/top    0.02
Trouser        0.01
Pullover       0.05
Dress          0.03
Coat           0.02
Sandal         0.01
Shirt          0.04
Sneaker        0.03
Bag            0.76  ← highest probability
Ankle boot     0.03
```

The predicted class would therefore be:

```text
Bag
```

---

# ⚙️ Data Preprocessing

The original pixel values range from:

```text
0 → 255
```

The code performs normalization:

```python
x_train_normalized = x_train.astype("float32") / 255.0
x_test_normalized = x_test.astype("float32") / 255.0
```

This converts the range to approximately:

```text
0 → 1
```

For a pixel value $p$:

$$
p_{normalized} = \frac{p}{255}
$$

For example:

```text
0     → 0.0
128   → 0.502
255   → 1.0
```

### Why normalize?

Neural networks generally train more effectively when numerical inputs are kept within a relatively small, consistent range.

Normalization can:

* Improve numerical stability
* Make optimization easier
* Help gradient-based algorithms converge more efficiently
* Prevent large input values from dominating calculations

---

# 🧮 Loss Function

The model uses:

```python
SparseCategoricalCrossentropy()
```

This is appropriate because the problem has **multiple classes** and the labels are represented as integer class IDs.

For example:

```text
0
1
2
...
9
```

rather than one-hot encoded vectors.

For a correct class $k$, the categorical cross-entropy is:

$$
L = -\log(p_k)
$$

where $p_k$ is the probability assigned to the correct class.

### Example

Suppose the correct class is:

```text
Bag
```

and the model predicts:

```text
P(Bag) = 0.90
```

Then:

$$
L=-\log(0.90)
$$

which gives a relatively small loss.

If the model predicts:

```text
P(Bag) = 0.01
```

then:

$$
L=-\log(0.01)
$$

which produces a much larger loss.

### Key idea

The loss function penalizes the model when it assigns low probability to the correct class.

---

# 🎯 Why Sparse Categorical Cross-Entropy?

There are two common versions:

### `SparseCategoricalCrossentropy`

Labels:

```text
[0, 3, 9, 1, ...]
```

### `CategoricalCrossentropy`

Labels are one-hot encoded:

```text
[1,0,0,0,0,0,0,0,0,0]
```

Because Fashion-MNIST provides integer labels, `SparseCategoricalCrossentropy` is convenient and appropriate.

---

# 🚀 Optimizer: Adam

The model uses:

```python
optimizer="Adam"
```

Adam stands for:

**Adaptive Moment Estimation**

It is a gradient-based optimization algorithm that updates the neural network's weights to minimize the loss.

Conceptually:

```text
Prediction
    ↓
Calculate Loss
    ↓
Backpropagation
    ↓
Calculate Gradients
    ↓
Adam
    ↓
Update Weights
    ↓
Improved Model
```

Adam maintains estimates related to:

* The first moment of the gradients
* The second moment of the gradients

This allows it to adapt the effective learning rate for different parameters.

Adam is widely used because it often provides fast and stable training without requiring extensive manual learning-rate tuning.

---

# 🔄 Forward Propagation

During forward propagation, information flows from the input toward the output.

Conceptually:

$$
X
\rightarrow
Dense_{80}
\rightarrow
Dense_{40}
\rightarrow
Dense_{10}
\rightarrow
\hat{y}
$$

Each layer calculates its activations based on the previous layer.

The final output is:

$$
\hat{y}
=
[\hat{y}_1,\hat{y}_2,\dots,\hat{y}_{10}]
$$

where each value represents the predicted probability for one class.

---

# 🔙 Backpropagation

After the forward pass, the model calculates the loss.

The training algorithm then determines how each weight contributed to that loss.

Using the chain rule of calculus, gradients are propagated backward through the network.

Conceptually:

```text
Forward Pass
     ↓
Prediction
     ↓
Loss
     ↓
Backward Pass
     ↓
Gradients
     ↓
Weight Updates
```

The optimizer then uses these gradients to update the model's parameters.

This process is repeated many times.

---

# 📦 Batch Size

The training code uses:

```python
batch_size=32
```

This means the model processes **32 training examples at a time** before updating its parameters.

Instead of calculating one update using the entire dataset:

```text
60,000 images → one update
```

the dataset is divided into mini-batches:

```text
32 images → update
32 images → update
32 images → update
...
```

This approach is called **mini-batch gradient descent**.

It provides a practical compromise between:

* Computational efficiency
* Memory usage
* Gradient stability

---

# 🔁 Epochs

The model is trained using:

```python
epochs=80
```

An **epoch** represents one complete pass through the training dataset.

Therefore:

```text
Epoch 1 → entire training set
Epoch 2 → entire training set
...
Epoch 80 → entire training set
```

More epochs give the model more opportunities to learn, but training for too long can lead to **overfitting**.

---

# 🧪 Training and Validation Data

The training code contains:

```python
validation_split=0.2
```

This means **20% of the provided training data is used for validation**.

Conceptually:

```text
60,000 original training images
           │
           ├── 80% → Training
           │
           └── 20% → Validation
```

The model learns its weights using the training portion.

The validation portion is used to monitor how well the model performs on data that was not used for updating the weights.

---

# 🧠 Training vs Validation

These two curves provide important information.

### Training Loss

Measures the loss on the training data.

Ideally:

```text
Training loss ↓
```

### Validation Loss

Measures the loss on the validation data.

Ideally:

```text
Validation loss ↓
```

A healthy training process often looks approximately like:

```text
Loss
 │\
 │ \
 │  \
 │   \________
 │
 └──────────────── Epoch
```

---

# ⚠️ Detecting Overfitting

The training and validation curves can also reveal overfitting.

For example:

```text
Training loss      ↓↓↓↓↓
Validation loss    ↓↓↓ then ↑↑↑
```

This suggests that the model continues improving on the training data while becoming worse at generalizing to unseen data.

That is a classic sign of **overfitting**.

Similarly, if:

```text
Training accuracy   ↑↑↑↑
Validation accuracy ↑↑ then stagnates/decreases
```

the model may be memorizing training examples instead of learning features that generalize well.

The plots generated by this project allow these behaviors to be visually inspected.

---

# 📈 Learning Curves

The project generates two sets of plots.

## Training vs Validation Loss

```python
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
```

This allows us to observe how the model's error changes throughout training.

---

## Training vs Validation Accuracy

```python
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
```

This shows how classification performance changes during training.

These plots are useful for answering questions such as:

* Is the model learning?
* Has training converged?
* Is the model overfitting?
* Is the validation performance improving?
* Should training continue?
* Would regularization be useful?

---

# 🧾 Why `history.history`?

The following line stores the result of training:

```python
history = model.fit(...)
```

Keras returns a `History` object containing values recorded during each epoch.

For example:

```python
history.history["loss"]
```

contains the training loss.

Similarly:

```python
history.history["val_loss"]
```

contains validation loss.

The accuracy values are stored under:

```python
history.history["sparse_categorical_accuracy"]
```

and:

```python
history.history["val_sparse_categorical_accuracy"]
```

The code determines the actual number of recorded epochs using:

```python
epochs = np.arange(
    1,
    len(history.history["loss"]) + 1
)
```

This is preferable to assuming that exactly 80 epochs were recorded.

---

# 🧪 Final Test Evaluation

After training, the model is evaluated using:

```python
test_loss, test_accuracy = model.evaluate(
    x_test_normalized,
    y_test,
    verbose=0
)
```

The test dataset is completely separate from the training and validation data.

Conceptually:

```text
                 Dataset
                    │
          ┌─────────┴─────────┐
          │                   │
      Training             Test
          │
     ┌────┴────┐
     │         │
  Training  Validation
```

The test set provides the final estimate of how well the trained model generalizes to unseen data.

---

# 🎯 Accuracy

Accuracy measures the proportion of correctly classified examples.

$$
Accuracy =
\frac{\text{Correct Predictions}}
{\text{Total Predictions}}
$$

For example, if:

```text
9,000 / 10,000
```

test images are correctly classified:

$$
Accuracy = \frac{9000}{10000}=0.90
$$

or:

```text
90%
```

---

# 📉 Test Loss

The test loss measures the model's cross-entropy loss on the unseen test dataset.

A lower test loss generally indicates that the model assigns higher probability to the correct classes.

However, loss and accuracy measure different things.

### Accuracy

Focuses on whether the predicted class is correct.

### Cross-Entropy Loss

Also considers **how confident** the model is.

For example, these predictions may have the same accuracy:

```text
Prediction A:
Correct class probability = 0.51

Prediction B:
Correct class probability = 0.99
```

Both are correct, so both contribute equally to accuracy.

But Prediction B produces a smaller cross-entropy loss.

---

# 🔢 Number of Trainable Parameters

The model contains trainable weights and biases.

### First Dense Layer

Input:

```text
784
```

Neurons:

```text
80
```

Parameters:

$$
784\times80+80
$$

$$
=62,800
$$

### Second Dense Layer

$$
80\times40+40
$$

$$
=3,240
$$

### Output Layer

$$
40\times10+10
$$

$$
=410
$$

### Total

$$
62,800+3,240+410
=
66,450
$$

Therefore, the network contains:

**66,450 trainable parameters.**

These parameters are the weights and biases learned during training.

---

# 🧩 Complete Machine Learning Pipeline

This project demonstrates the standard supervised learning workflow:

```text
1. Load Dataset
       ↓
2. Normalize Features
       ↓
3. Build Neural Network
       ↓
4. Select Loss Function
       ↓
5. Select Optimizer
       ↓
6. Train Model
       ↓
7. Validate During Training
       ↓
8. Visualize Learning Curves
       ↓
9. Evaluate on Unseen Test Data
```

---

# 🛠️ Technologies Used

* **Python**
* **NumPy**
* **Matplotlib**
* **TensorFlow**
* **Keras**
* **Fashion-MNIST**

---

# 🔬 Possible Experiments

One of the main purposes of this project is to provide a baseline model that can be modified and experimented with.

Try changing:

### Number of neurons

```python
Dense(80, activation="relu")
Dense(40, activation="relu")
```

For example:

```python
Dense(128, activation="relu")
Dense(64, activation="relu")
```

Observe how this affects:

* Training accuracy
* Validation accuracy
* Test accuracy
* Training time
* Overfitting

---

### Batch size

Try:

```python
batch_size=16
batch_size=64
batch_size=128
```

Compare the learning curves and final performance.

---

### Number of epochs

Try:

```python
epochs=20
epochs=40
epochs=80
epochs=120
```

Investigate whether additional training improves generalization or causes overfitting.

---

### Learning rate

Instead of using the default Adam configuration:

```python
from tensorflow.keras.optimizers import Adam

optimizer=Adam(learning_rate=0.001)
```

Experiment with different values:

```text
0.0001
0.001
0.01
```

Observe how the learning rate affects convergence.

---

### Network depth

Compare:

```text
Input → 80 → 40 → 10
```

against:

```text
Input → 128 → 64 → 32 → 10
```

This allows you to investigate the effect of network depth.

---

### Activation functions

Compare ReLU with other activation functions supported by Keras.

For example:

```python
Dense(80, activation="sigmoid")
```

and compare the resulting learning behavior.

---

# 💡 Key Takeaways

This project demonstrates that a relatively small fully connected neural network can learn useful representations directly from image pixels.

The most important concepts demonstrated are:

### 1. Normalization

Scaling pixel values from:

$$
0-255
$$

to:

$$
0-1
$$

helps gradient-based optimization.

### 2. Hidden Layers

Hidden layers learn progressively useful representations from the raw input.

### 3. ReLU

ReLU introduces nonlinearity and allows neural networks to model complex relationships.

### 4. Softmax

Softmax converts the final logits into a probability distribution over the 10 classes.

### 5. Cross-Entropy

Cross-entropy measures how well the predicted probability distribution matches the true class.

### 6. Adam

Adam updates the network's parameters using gradient information.

### 7. Validation

Validation data helps monitor generalization during training.

### 8. Test Data

The test dataset provides a final evaluation on unseen examples.

### 9. Learning Curves

Training and validation curves provide insight into convergence and overfitting.

---

# 📚 Summary

This project implements a complete **multiclass image-classification pipeline** using a fully connected neural network.

The model receives a `28 × 28` grayscale Fashion-MNIST image, normalizes its pixel values, flattens the image into 784 features, and processes those features through two ReLU-activated hidden layers.

The final Softmax layer produces probabilities for the 10 clothing classes.

During training, **backpropagation** calculates gradients of the cross-entropy loss, while the **Adam optimizer** updates the network's parameters.

Training and validation curves are then used to analyze the model's learning behavior, and the final model is evaluated on the unseen test dataset.

The project therefore serves as a practical introduction to the core concepts behind **feedforward neural networks, multiclass classification, optimization, validation, generalization, and deep learning experimentation**.
