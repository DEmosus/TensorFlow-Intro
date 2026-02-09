# 📘 SIGNS Hand Gesture Classification

This repository contains an **in-depth, study-oriented implementation** of a
**3-layer fully connected neural network** for classifying hand sign images
representing digits **0–5**.

The project is designed as **long-term reference material**, not just runnable
code.  
Every step emphasizes **data shapes, mathematical intuition, and training flow**
using **TensorFlow 2.x** and **manual forward/backward propagation**.

---

## 📂 Project Overview

**Task**  
Multi-class image classification (6 classes)

**Dataset**

- RGB images of hand signs
- Image size: `64 × 64 × 3`
- Classes: `{0, 1, 2, 3, 4, 5}`

**Model Architecture**

INPUT (12288)
↓
Dense (25) + ReLU
↓
Dense (12) + ReLU
↓
Dense (6) → Softmax

---

## 🧠 Learning Objectives

This project is intended to help you:

- Understand **end-to-end neural network pipelines**
- Track **tensor shapes** at every stage
- Implement:
  - Xavier (Glorot) initialization
  - Forward propagation
  - Softmax cross-entropy loss
  - Backpropagation using `tf.GradientTape`
- Transition cleanly from **theory → TensorFlow 2.x practice**
- Build intuition beyond high-level `model.fit()` abstractions

---

## 🗂️ Dataset Description

| Split | Samples | Shape               |
| ----- | ------- | ------------------- |
| Train | 1080    | `(1080, 64, 64, 3)` |
| Test  | 120     | `(120, 64, 64, 3)`  |

Labels are integers in the range `[0, 5]`.

---

## 🔄 Data Preprocessing Pipeline

### 1️⃣ Flattening

Each image is reshaped from:

`(64, 64, 3)` → `(12288, 1)`

Final matrix shape:

X_train: `(12288, 1080)`
X_test: `(12288, 120)`

### 2️⃣ Normalization

Pixel values are scaled:

X = X / 255

This improves:

- Numerical stability
- Convergence speed

### 3️⃣ One-Hot Encoding

Labels are converted to one-hot vectors:

Y_train: `(6, 1080)`
Y_test: `(6, 120)`

---

## 🧮 Mathematical Model

### Forward Propagation

Let `X ∈ ℝ^(12288 × m)`

Z¹ = W¹X + b¹
A¹ = ReLU(Z¹)

Z² = W²A¹ + b²
A² = ReLU(Z²)

Z³ = W³A² + b³

- `Z³` contains **logits**
- Softmax is applied **inside the loss function**

---

### Loss Function

**Softmax Cross-Entropy Loss**

L = − Σ yᵢ log(softmax(zᵢ))

Implemented using:

tf.nn.softmax_cross_entropy_with_logits

---

## ⚙️ Parameter Initialization

**Xavier (Glorot) Initialization**

Used to maintain variance across layers and avoid:

- Vanishing gradients
- Exploding gradients

| Parameter | Shape       |
| --------- | ----------- |
| W1        | (25, 12288) |
| b1        | (25, 1)     |
| W2        | (12, 25)    |
| b2        | (12, 1)     |
| W3        | (6, 12)     |
| b3        | (6, 1)      |

---

## 🔁 Training Strategy

- Optimizer: **Adam**
- Learning rate: `0.0001`
- Epochs: `1500`
- Mini-batch size: `32`
- Backpropagation: `tf.GradientTape`

### Training Loop

For each epoch:

1. Generate mini-batches
2. Forward propagation
3. Compute loss
4. Compute gradients
5. Update parameters

---

## 📊 Model Performance (Typical)

| Metric   | Accuracy |
| -------- | -------- |
| Training | ~99%     |
| Test     | ~70–72%  |

📌 **Note:**  
The gap indicates **overfitting**, which is expected given:

- Small dataset
- No regularization
- Fully connected architecture

---

## 🧪 Why This Implementation Matters

Unlike high-level Keras models, this project:

- Exposes **every mathematical step**
- Makes **tensor shapes explicit**
- Bridges:
  Theory → NumPy → TensorFlow 2.x
- Is ideal for:
- Exams
- Interviews
- Deep conceptual understanding

---

## 🛠️ Technologies Used

- Python 3
- TensorFlow 2.x
- NumPy
- Matplotlib
- h5py

---

## 📌 Intended Use

This repository is best used as:

- 📖 Study notes
- 🧠 Concept reinforcement
- 🧪 Experimentation base
- 🔄 Reference when learning CNNs later

---

## 🚀 Next Possible Extensions

- Add L2 regularization or Dropout
- Convert to `tf.keras.Model`
- Replace FC layers with CNNs
- Add confusion matrix and error analysis

---

## ✅ Final Note

This project prioritizes **clarity, correctness, and depth** over brevity.
It is meant to be **read, studied, and revisited**, not just executed.

Happy learning 🚀
