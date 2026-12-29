# Explanatory text of the original notebook, verbatim

Every markdown cell of `legacy/anomaly_detection.ipynb`, unedited. **It contains claims that the refactor found to be wrong** (see `VALIDATION.md`); it is kept so that nothing is lost.

---

<!-- cell 0 -->

# Anomaly Detection in Equipment Monitoring: A Comprehensive Study

## Overview
This notebook demonstrates advanced machine learning and deep learning techniques for detecting anomalies and predicting equipment degradation. We explore supervised ensemble methods (Random Forest), recurrent neural networks (LSTM/GRU), and modern architectures (TCN, Transformer) for remaining useful life (RUL) prediction.

---

# Part 1: Random Forest for Anomaly Detection

## Introduction
Random Forest is a supervised ensemble learning algorithm that constructs multiple decision trees on bootstrapped samples and aggregates predictions to improve robustness and accuracy.

### Primary Application
Classifying equipment health states:
- **Healthy**: Normal operating conditions
- **Degraded**: Intermediate wear or reduced performance
- **Failure**: Critical failure imminent or occurred

This approach excels when labeled historical data exists from sensors, maintenance logs, or diagnostic systems.

## Key Strengths

- **Robust to Noisy Data**: Each tree sees a different subset of features and samples, preventing outliers from dominating
- **Feature Interpretability**: Identifies which sensor signals (e.g., vibration RMS, temperature variance, harmonics) contribute most to failure prediction
- **Nonlinear Decision Boundaries**: Captures complex degradation patterns that are not linearly separable
- **Heterogeneous Data Handling**: Naturally combines continuous sensor readings, categorical states, and engineered features

## Practical Example: Motor Bearing Failure Prediction

**Input Features:**
- Vibration metrics: RMS, kurtosis, spectral peaks
- Temperature logs and gradients
- Load and rotational speed measurements
- Temporal features: rolling averages, deltas, FFT components

**Learnable Patterns:**
- Rising temperature + increasing vibration kurtosis $\implies$ early-stage bearing wear
- Sudden vibration amplitude spike $\implies$ imminent failure

## Mathematical Foundation

### Problem Setup

Given a dataset of sensor readings:
$$X = \{x_1, x_2, \ldots, x_n\}, \quad y = \{y_1, y_2, \ldots, y_n\}$$

where $x_i \in \mathbb{R}^d$ is a feature vector and $y_i \in \{0, 1, 2\}$ represents the health state (healthy, degraded, failure).

### Step 1: Bootstrap Sampling

For each tree $k$ in the forest, we sample $n$ observations with replacement:
$$X^{(k)}, y^{(k)} \sim \text{Bootstrap}(X, y)$$

This introduces variance across trees, preventing identical models that would not improve robustness.

### Step 2: Tree Construction

At each node, the algorithm:

1. Randomly selects a feature subset: $F^{(k)} \subseteq \{1, 2, \ldots, d\}$
2. Evaluates split points $s$ for each candidate feature $f$
3. Chooses the split minimizing the **Gini impurity**

**Gini Impurity Definition:**

For a node with samples from classes $C$:
$$G = 1 - \sum_{c \in C} p(c)^2$$

where $p(c)$ is the class frequency. Extremes:
- $G = 0$: perfectly pure (single class)
- $G \approx 0.5$: maximally mixed

**Impurity Reduction (Information Gain):**
$$\Delta G = G_{\text{parent}} - \left( \frac{n_L}{n} G_L + \frac{n_R}{n} G_R \right)$$

where $n_L$, $n_R$ are sample counts in left and right child nodes.

The tree continues splitting until reaching maximum depth, minimum node size, or pure/near-pure nodes.

### Step 3: Single Tree Prediction

Each tree outputs a class label:
$$\hat{y}^{(k)} = T_k(x)$$

### Step 4: Forest Aggregation (Majority Vote)

With $K$ trees, the ensemble prediction is:
$$\hat{y} = \text{mode}(T_1(x), T_2(x), \ldots, T_K(x))$$

**Key Insight**: Combining weak, noisy learners produces a strong, stable model.

### Step 5: Feature Importance

When a feature splits a node, it contributes to impurity reduction:
$$\text{Importance}(f) = \sum_{\text{splits on } f} \Delta G$$

Features achieving consistent impurity reduction across trees receive higher importance scores, revealing which sensor signals drive health predictions.

## Anomaly Detection Mechanism

### Principle: Anomalies in Rare Paths

Normal equipment follows common, high-traffic decision paths; anomalies deviate into rare branches:
- Unusual sensor combinations route samples to deep, infrequently visited leaves
- Samples land in leaves with few training examples
- Trees disagree on the class assignment

### Detection Scores

**1. Tree Disagreement Score:**

For normal samples, most trees agree:
$$T_1(x) = \text{healthy}, \quad T_2(x) = \text{healthy}, \quad \ldots$$

For anomalies, predictions diverge significantly. The disagreement score is:
$$S_{\text{disagreement}}(x) = 1 - \frac{\text{count}_{\text{majority}}(x)}{K}$$

where:
- $S \approx 0$ indicates normal behavior
- $S \approx 1$ indicates strong anomaly

**2. Leaf Purity Score:**

Each leaf maintains a class distribution:
$$p(c) = \frac{\text{samples of class } c}{\text{total leaf samples}}$$

If a sample lands in a leaf with low purity:
$$S_{\text{purity}}(x) = 1 - \max_c p(c)$$

High score signals that the sample doesn't match the leaf's dominant class.

**3. Out-of-Bag (OOB) Error Score:**

Since each tree trains on ~67% of data (bootstrap), the remaining ~33% is out-of-bag. Consistent misclassification by OOB trees indicates deviation:
$$S_{\text{OOB}}(x) = \frac{\text{OOB misclassifications}}{\text{OOB tree count}}$$

High OOB error detects mislabeled or drifting states.

## Case Study: Bearing Failure Detection

**Scenario**: Vibration RMS and temperature appear normal, but kurtosis spikes suddenly.

**Forest Behavior:**
- Routes sample into deep, rarely traversed branches
- Tree predictions diverge (some healthy, some degraded/failure)
- Leaf purity decreases
- OOB error increases
- Kurtosis receives high feature importance

**Result**: The sample is flagged as anomalous despite mixed class predictions, providing early warning.

## Summary

Random Forest excels at anomaly detection because:
- Anomalies naturally deviate from common decision paths
- Tree disagreement increases for unusual samples
- Leaf purity is low for abnormal patterns
- OOB error rises for deviating observations
- Feature importance reveals which sensors signal anomalies

While not explicitly designed as an anomaly detector, Random Forest's structure naturally exposes unusual behavior in equipment monitoring data.


---

<!-- cell 2 -->

---

# Part 2: Long Short-Term Memory (LSTM) for RUL Prediction

## Introduction

**Long Short-Term Memory (LSTM)** is a specialized recurrent neural network (RNN) architecture designed for sequential and temporal data analysis.

### Type
- Deep learning: Recurrent Neural Network (RNN) with memory gates
- Ideal for: Sensor logs, vibration traces, multivariate time-series data

### Primary Applications

LSTMs excel at time-series forecasting for equipment degradation and **Remaining Useful Life (RUL)** prediction:
- **Early Detection**: Identify degradation trends before failures occur
- **Trajectory Prediction**: Forecast future sensor readings
- **RUL Curves**: Estimate when equipment will fail
- **Temporal Fusion**: Learn complex interactions between multiple sensor streams

## Key Strengths

### 1. Long-Term Dependency Capture

Traditional RNNs suffer from **vanishing gradients**, forgetting information after a few timesteps. LSTMs introduce a **memory mechanism** that preserves relevant patterns over hundreds or thousands of timesteps—essential for slow equipment degradation.

### 2. Multivariate Sensor Integration

LSTMs naturally fuse multiple sensor streams:
- Vibration (RMS, kurtosis, harmonics)
- Temperature gradients
- Pressure fluctuations
- Rotational speed and load conditions
- Electrical current signatures

The model learns how these signals interact and evolve together.

### 3. Robustness to Noise

The gating mechanism filters transient noise while preserving meaningful temporal structure, improving predictions on real-world noisy sensor data.

## Practical Example: Turbomachinery RUL Prediction

**Input**: Multivariate time-series of 3-5 sensors over equipment lifetime  
**Output**: Continuous RUL estimate (e.g., 150 cycles until failure)  
**Challenge**: Learn degradation signatures despite noise and equipment variation

## LSTM Architecture and Mathematics

### The LSTM Cell

An LSTM cell maintains two key components:
- **Cell State** ($C_t$): Long-term memory conveyor belt carrying information over many timesteps
- **Hidden State** ($h_t$): Short-term output used for predictions and passed to the next cell

These are controlled by three gates (0 = forget, 1 = remember):
- **Forget Gate** ($f_t$): What past information to discard
- **Input Gate** ($i_t$): What new information to store
- **Output Gate** ($o_t$): What memory to expose as output

### Step 1: Inputs at Timestep $t$

- $x_t$: Current sensor readings (vibration, temperature, etc.)
- $h_{t-1}$: Previous hidden state
- $C_{t-1}$: Previous cell state
- Weights: $W_f, W_i, W_o, W_C$ and biases: $b_f, b_i, b_o, b_C$

### Step 2: Forget Gate — Deciding What to Remember

The forget gate outputs values between 0 and 1:
$$f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f)$$

where $\sigma$ is the sigmoid function: $\sigma(z) = \frac{1}{1 + e^{-z}}$.

**Interpretation**: 
- $f_t \approx 1$: Keep past degradation patterns
- $f_t \approx 0$: Discard outdated information

For equipment monitoring: Recent measurements from 50 cycles ago may be relevant to long-term degradation trends, so $f_t$ keeps this information.

### Step 3: Input Gate — Deciding What's New and Important

Two parts work together:

**Candidate Memory** (proposed new information):
$$\tilde{C}_t = \tanh(W_C \cdot [h_{t-1}, x_t] + b_C)$$

where $\tanh$ squashes values to $[-1, 1]$.

**Gate Controlling What to Write**:
$$i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_i)$$

**Combined Update**:
$$i_t \cdot \tilde{C}_t$$

**Interpretation**:
- If sudden temperature rise is meaningful (degradation indicator), $i_t \approx 1$ writes it into memory
- If temperature spike is transient noise, $i_t \approx 0$ suppresses it

### Step 4: Update Cell State — The Memory Conveyor Belt

$$C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$$

where $\odot$ denotes element-wise multiplication.

**Key Insight**: This equation is why LSTMs avoid vanishing gradients. The cell state gradients don't pass through many nonlinearities, allowing information flow over many timesteps.

**Intuitive View**: 
- Keep a fraction $f_t$ of old memories
- Add a fraction $i_t$ of new information
- This allows tracking cumulative degradation over long periods

### Step 5: Output Gate — What to Expose

Which part of the cell state becomes the next hidden state?

$$o_t = \sigma(W_o \cdot [h_{t-1}, x_t] + b_o)$$

$$h_t = o_t \odot \tanh(C_t)$$

**Interpretation**: The output gate decides how much of the long-term degradation trend should influence the current RUL prediction.

### Summary: Processing a Single Timestep

At each timestep, the LSTM:

1. **Examine**: Look at previous memory and current sensor readings
2. **Forget**: Discard irrelevant old patterns via $f_t$
3. **Input**: Decide which new observations matter via $i_t$
4. **Update**: Modify long-term memory with $C_t$
5. **Output**: Extract relevant information for prediction via $o_t$

## Why LSTMs Excel at RUL Prediction

- **Temporal Continuity**: Tracks equipment degradation as a continuous process
- **Slow Changes**: Captures subtle, gradual wear patterns
- **Cumulative Effects**: Remembers long-past events affecting current state
- **Multi-scale**: Learns both fast transients and slow trends
- **Multivariate Fusion**: Combines diverse sensors into coherent degradation estimate


---

<!-- cell 3 -->

---

## Part 2.1: Synthetic RUL Dataset Generation

To train LSTM models for RUL prediction, we'll generate synthetic degradation trajectories simulating multivariate sensor readings over equipment lifetimes.

### Problem Formulation

**Objective**: Given sensor readings up to current cycle $t$, predict remaining useful life.

**Key Assumptions**:
- Each equipment unit has a total lifespan $T_i$ (measured in cycles or hours)
- RUL at cycle $t$ is: $\text{RUL}(t) = T_i - t$
- Sensor signals exhibit slowly worsening trends superimposed with noise
- Different equipment units have different failure modes and degradation rates

### Dataset Structure

For each of $n$ equipment units:
- Generate a degradation trajectory with multiple sensors
- Each sensor follows a distinct degradation pattern:
  - Linear degradation (steady wear)
  - Exponential degradation (accelerating failure)
  - Cyclic + trend (seasonal patterns with overall decline)
- Label each timestep with its remaining useful life
- Add realistic noise to all signals

---

### Data Generation Code


---

<!-- cell 5 -->

### Windowing for Supervised Learning

Raw sequences have variable length. To train supervised models, we convert sequences into fixed-length windows:

$$[\text{Sensor}_{t-W:t}] \to \text{RUL}_t$$

where $W$ is the window size (e.g., 30 cycles of history to predict RUL at cycle $t$).

**Parameters:**
- **window_size**: Historical cycles used for prediction (look-back window)
- **step**: Stride for sliding window (1 = maximum overlap)
- **max_rul_cap**: Optional RUL threshold (e.g., only use data from last 150 cycles before failure)


---

<!-- cell 7 -->

### Train-Validation-Test Split

We divide the windowed dataset into three non-overlapping folds to enable proper model evaluation and avoid data leakage:

- **Train (70%)**: Model learning
- **Validation (15%)**: Hyperparameter tuning and early stopping
- **Test (15%)**: Final performance assessment


---

<!-- cell 9 -->

---

## Part 2.2: LSTM Model Architecture for RUL Prediction

We now build a deep LSTM model to learn degradation patterns from windowed sensor sequences.

### Model Architecture

**Input**: Sequence of sensor readings over $W$ timesteps with $d$ features  
**Output**: Scalar RUL prediction (regression task)

**Layers**:
1. **Input Layer**: $(W, d)$ temporal sensor data
2. **LSTM Layer 1**: 64 units with dropout for long-term dependencies
3. **LSTM Layer 2**: 64 units for refined temporal feature extraction
4. **Dense Layer**: 32 units (ReLU) for RUL pattern recognition
5. **Output Layer**: 1 unit (linear) for RUL regression

**Regularization**:
- Dropout (20%) to prevent overfitting
- Masking for variable-length sequences
- Early stopping and learning rate decay


---

<!-- cell 11 -->

### Model Training

We train the LSTM model with adaptive learning rate and early stopping to prevent overfitting:

- **Learning Rate Scheduling**: Reduce LR when validation loss plateaus
- **Early Stopping**: Stop training when validation performance stops improving
- **Batch Size**: 128 samples per update (balances convergence speed and memory)
- **Epochs**: Maximum 100, but typically stops early (~20-30 epochs)


---

<!-- cell 13 -->

### Model Evaluation on Test Set

We evaluate the trained model using standard regression metrics:

- **MAE** (Mean Absolute Error): Average absolute difference between predicted and actual RUL
- **RMSE** (Root Mean Squared Error): Penalizes larger errors more heavily
- **R² Score**: Proportion of variance explained by the model


---

<!-- cell 15 -->

---

## Part 2.3: Advanced Evaluation Metrics for RUL Prediction

Beyond standard regression metrics (RMSE, MAE), RUL prediction requires specialized evaluation criteria that reflect real-world consequences of prediction errors.

### Standard Regression Metrics

**Root Mean Squared Error (RMSE):**
$$\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$$

**Mean Absolute Error (MAE):**
$$\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$$

These treat all errors equally, but in practice, **late predictions are more dangerous** than early ones (predicting failure too late risks catastrophic failure).

### NASA C-MAPSS Asymmetric Scoring Function

The C-MAPSS (Commercial Modular Aero-Propulsion System Simulation) benchmark uses an **asymmetric penalty** function:

$$s(d) = \begin{cases}
e^{-d/13} - 1 & \text{if } d < 0 \quad \text{(early prediction - safe)} \\
e^{d/10} - 1 & \text{if } d \geq 0 \quad \text{(late prediction - dangerous)}
\end{cases}$$

where $d = \hat{y} - y$ is the prediction error (predicted RUL minus actual RUL).

**Interpretation:**
- **Early predictions** ($d < 0$): Gentle penalty—it's safer to predict failure sooner
- **Late predictions** ($d \geq 0$): Steep exponential penalty—predicting failure too late is risky

The total score is the sum across all test samples. Lower scores are better.


---

<!-- cell 17 -->

### Computing C-MAPSS Score

Implementation of the asymmetric scoring function for RUL prediction evaluation.


---

<!-- cell 19 -->

### Note on C-MAPSS for Training vs Evaluation

The C-MAPSS score is primarily used for **benchmarking and comparison**, not as a training loss function, because:
- Its asymmetry can destabilize gradient-based optimization
- MSE is smoother and more suitable for backpropagation
- Evaluation metrics and training objectives should sometimes differ

---

## Part 2.4: Comparing Architectures — GRU vs TCN vs Transformer

To choose the best model for production RUL systems, we train three competitive architectures and compare their performance, speed, and scalability.


---

<!-- cell 20 -->

### 4.1 Gated Recurrent Unit (GRU)

A simplified LSTM with fewer parameters but similar performance on many tasks.

**Key characteristics:**
- Single update gate (vs. LSTM's three gates)
- Faster training and inference than LSTM
- Excellent for moderate sequence lengths and limited data


---

<!-- cell 21 -->

4.1 GRU version

---

<!-- cell 23 -->

### 4.2 Temporal Convolutional Network (TCN)

A modern alternative to RNNs using **dilated causal convolutions** for temporal modeling.

**Key characteristics:**
- Highly parallelizable (no sequential dependencies like RNNs)
- Excellent for very long sequences (1000+ timesteps)
- Stable gradients: no vanishing/exploding gradient problem
- Efficient inference on edge devices
- Receptive field grows exponentially with dilation rate

**Architecture:**
- Residual connections for training deep networks
- Causal padding: only past information, never future
- Exponentially increasing dilation rates for multi-scale temporal features


---

<!-- cell 25 -->

### 4.3 Transformer Encoder

Self-attention architecture that models global temporal dependencies without recurrence.

**Key characteristics:**
- **Multi-head self-attention**: Each head learns different temporal patterns
- **Parallelizable**: Entire sequence processed simultaneously
- **Interpretable**: Attention weights show which timesteps are most relevant
- **Long-range dependencies**: Direct connections between distant timesteps
- **Scalability**: Works well with very large datasets (10K+ samples)

**Trade-offs:**
- Highest parameter count (memory intensive)
- Requires positional encoding for temporal information
- Slower inference than TCN due to attention computation


---

<!-- cell 27 -->

---

## Part 2.5: Architecture Selection Guide

### When to Use Each Architecture

**GRU (Gated Recurrent Unit)**

*Use when:*
- Dataset is modest in size (1K-10K samples)
- Sequences are moderate length (30-300 timesteps)
- Simplicity and interpretability matter
- Computational resources are limited

*Strengths:*
- Simpler than LSTM (fewer parameters)
- Proven, well-understood architecture
- Good generalization with limited data
- Fast training and inference

*Trade-offs:*
- Slower inference than TCN
- Less scalable to very large datasets

---

**TCN (Temporal Convolutional Network)**

*Use when:*
- Sequences are very long (500+ timesteps)
- Real-time inference is required
- Deploying to edge devices (IoT, embedded systems)
- Maximizing throughput is critical

*Strengths:*
- Fastest inference (fully parallelizable)
- Stable gradients, reliable training
- Excellent for high-frequency sensor data
- Memory-efficient inference

*Trade-offs:*
- Requires careful hyperparameter tuning (dilation rates)
- May struggle on very short sequences
- Less interpretable than attention-based models

---

**Transformer**

*Use when:*
- Large dataset available (10K+ samples)
- Complex sensor interactions need explicit modeling
- Interpretability via attention weights is valuable
- Research or high-accuracy benchmarking is the goal

*Strengths:*
- Best at capturing complex temporal patterns
- Attention weights reveal which sensors matter most
- Highly parallelizable training
- Excellent with large datasets

*Trade-offs:*
- Highest memory and parameter count
- Slowest inference
- Risk of overfitting with limited data
- Positional encoding complexity for time-series

---

## Part 2.6: Comprehensive Model Comparison

We now train all three architectures side-by-side to compare performance, speed, accuracy, and robustness.


---

<!-- cell 28 -->

### Comprehensive Evaluation

Comparison across six key metrics:
1. **RMSE** (Prediction Accuracy)
2. **MAE** (Average Error)
3. **R² Score** (Variance Explained)
4. **Inference Time** (Speed)
5. **Model Size** (Memory)
6. **C-MAPSS Score** (Domain-Specific Metric)


---

<!-- cell 30 -->

---

# Part 3: Isolation Forest for Unsupervised Anomaly Detection

## Introduction

**Isolation Forest** is an unsupervised anomaly detection algorithm that requires no labels. Unlike supervised methods (Random Forest classifier), it learns the intrinsic structure of normal data and identifies samples that deviate significantly.

### Type
- Unsupervised ensemble learning
- Anomaly detection (not classification)
- Does not require labeled data

### Primary Application

Detect outliers in sensor streams indicating emerging faults:
- Abnormal pressure spikes or drifts
- Unexpected vibration bursts or harmonics
- Temperature jumps or anomalous trends
- Unusual multivariate combinations of sensors
- Early degradation signatures

**Key Advantage**: Especially effective when normal operating data is abundant but failures are rare, making labeled data collection impractical.

## Why Isolation Forest Excels

### 1. Lightweight and Fast

Isolation Forest uses simple random partitioning (no impurity metrics or optimization), making it ideal for:
- Edge devices and embedded systems
- Real-time monitoring with millisecond latency
- Large-scale sensor networks

### 2. No Distributional Assumptions

Unlike statistical methods (e.g., Gaussian Mixture Models), Isolation Forest makes no assumptions about data distribution. It works with arbitrary multivariate sensor data without preprocessing or normalization.

### 3. Fundamentally Different Approach

Most anomaly detection methods model **normality** (what good data looks like). Isolation Forest models **how to isolate anomalies**—a conceptually superior approach for outlier detection.

## Mathematical Foundations

### Core Principle

**Anomalies are easier to isolate than normal points.**

In a high-dimensional space:
- Normal samples cluster in dense regions, requiring many partitions to isolate
- Anomalies scatter sparsely, requiring few partitions to separate

### Building Isolation Trees (iTrees)

For each tree in the forest:

1. Randomly select a feature: $f \in \{1, 2, \ldots, d\}$
2. Randomly select a split point: $s \sim \text{Uniform}(\min(x_f), \max(x_f))$
3. Create a binary split: $x_f < s$ (left) or $x_f \geq s$ (right)
4. Recursively partition each side until:
   - Samples are isolated, or
   - Maximum depth is reached

This creates an isolation tree with **no impurity-based optimization**—pure randomness.

### Path Length: The Isolation Metric

For a sample $x$, the path length in a single tree is:
$$h(x) = \text{number of splits required to isolate } x$$

**Intuition:**
- Dense regions (normal data): many overlapping samples → many splits needed → $h(x)$ large
- Sparse regions (anomalies): isolated samples → few splits needed → $h(x)$ small

### Anomaly Score

Since trees have different sizes, we normalize using the expected path length of a random binary tree with $n$ samples:

$$c(n) = 2H(n-1) - \frac{2(n-1)}{n}$$

where $H(n)$ is the $n$-th harmonic number: $H(n) = \sum_{i=1}^{n} \frac{1}{i}$.

The final anomaly score is:
$$s(x) = 2^{-\frac{E[h(x)]}{c(n)}}$$

where $E[h(x)]$ is the average path length across all trees.

**Interpretation:**
- $s(x) \approx 1.0$: Highly anomalous (isolated very quickly)
- $s(x) \approx 0.5$: Borderline (around mean isolation difficulty)
- $s(x) \approx 0.0$: Normal (requires many splits to isolate)

### Why This Works for Sensor Anomalies

Equipment anomalies typically:
- Occupy low-density regions of feature space
- Have unusual combinations of sensor readings
- Deviate from normal operating envelopes

Random isolation naturally separates these pathological samples, making Isolation Forest ideal for:
- Pressure surges in hydraulics
- Vibration bursts in rotating machinery
- Temperature excursions in thermal systems
- Multivariate outliers (e.g., high vibration + low temperature simultaneously)
- Early degradation patterns before failure

## Practical Example: Hydraulic System Anomaly Detection

**Scenario**: Monitor pressure, flow rate, and temperature

**Normal Operation**: Stable patterns within engineering specifications

**Anomaly Signatures**:
- Pressure spike beyond 20% of normal: early pump wear
- Negative pressure spike: cavitation event
- Temperature-pressure anticorrelation: valve malfunction
- All three sensors spiking simultaneously: catastrophic failure starting

Isolation Forest detects all of these because they're spatially isolated from normal operating data.


---

<!-- cell 31 -->

---

## Part 3.1: Implementation and Evaluation

### Step 1: Generate Synthetic Sensor Data

We simulate a hydraulic or thermal system with:
- **Normal data**: Three sensors with stable, correlated measurements
- **Anomalies**: Fault signatures with spikes, unusual correlations, or extreme values


---

<!-- cell 33 -->

### Step 2: Train Isolation Forest Model

Key parameters:
- **n_estimators**: Number of isolation trees (200 is typically sufficient)
- **contamination**: Expected fraction of anomalies (helps set threshold)
- **max_samples**: Size of samples used to train each tree
- **random_state**: Reproducibility


---

<!-- cell 35 -->

### Step 3: Compute Anomaly Scores and Predictions

Isolation Forest provides multiple metrics:

1. **score_samples**: Raw anomaly score where lower = more anomalous (negative scores indicate anomalies)
2. **predict**: Binary predictions (-1 = anomaly, +1 = normal)
3. **decision_function**: Signed distance from decision boundary

We'll convert these into a normalized 0-1 anomaly score for intuitive interpretation.


---

<!-- cell 37 -->

### Step 4: Create Results DataFrame

Organize results for analysis and visualization.


---

<!-- cell 39 -->

### Step 5: Visualization and Analysis

Visualize detected anomalies in sensor feature space and evaluate performance.


---

<!-- cell 41 -->

You’ll see anomalies glowing hot (high score) and normal points cooler.

---

<!-- cell 42 -->

5. Evaluate Detection Performanc

---

<!-- cell 44 -->

6. Why Isolation Forest Works Here

Anomalies:
- 	lie in low‑density regions
- 	require fewer random splits to isolate
- 	produce short path lengths
- 	get high anomaly scores

This makes it ideal for:
- 	hydraulic pressure spikes
- 	vibration bursts in bearings
- 	overheating events
- 	multivariate outliers
- 	early degradation signatures


---

<!-- cell 45 -->

# The Full Hybrid Anomaly‑Detection Pipeline
This pipeline has three layers, each catching different types of anomalies:
## Layer 1 — Isolation Forest (unsupervised)
- 	sudden spikes
- 	rare events
- 	multivariate outliers
- 	early faults with no labels

## Layer 2 — Random Forest (supervised anomaly scoring)
- 	known fault signatures
- 	subtle deviations
- 	feature‑based anomalies
- 	mislabeled or drifting states

## Layer 3 — LSTM/GRU/TCN/Transformer (temporal forecasting)
- 	slow degradation
- 	long‑term drift
- 	RUL‑related anomalies
- 	temporal inconsistencies

This is the same architecture used in:
- 	turbomachinery monitoring
- 	hydraulic systems
- 	wind turbine SCADA
- 	semiconductor fab equipment
- 	aircraft engine prognostics

### Step 1 — Generate Synthetic Sensor Data
We’ll simulate pressure, vibration, temperature, and a slow degradation trend.

---

<!-- cell 47 -->

## Step 2 — Isolation Forest (Unsupervised)

---

<!-- cell 49 -->

## Step 3 — Random Forest Anomaly Scoring (Supervised)
We’ll create a synthetic label for demonstration:

---

<!-- cell 51 -->

Train a Random Forest:

---

<!-- cell 53 -->

## Step 4 — LSTM Forecasting (Temporal Anomaly Detection)
We convert the time series into windows:

---

<!-- cell 55 -->

Build an LSTM:

---

<!-- cell 57 -->

Predict:

---

<!-- cell 59 -->

Normalize:

---

<!-- cell 61 -->

## Step 5 — Combine All Anomaly Score

---

<!-- cell 63 -->

This gives you a robust, multi‑layer anomaly score.

## Step 6 — Visualiz

---

<!-- cell 65 -->

I’ll now expand the system into a full industrial‑grade architecture that integrates:
- 	Isolation Forest (unsupervised anomalies)
- 	Random Forest (supervised anomalies)
- 	LSTM / GRU / TCN / Transformer (temporal degradation + RUL)
- 	Fusion logic for a unified anomaly score
- 	Interpretability (SHAP)
- 	Real‑time streaming
- 	RUL prediction + anomaly detection working together
This is the kind of architecture used in aerospace, energy, robotics, and heavy machinery prognostics.
Let’s build it cleanly and logically.

# 1. The Full Architecture (High‑Level Blueprint)
Here’s the system we’re constructing:

---

<!-- cell 67 -->

This is the gold standard for predictive maintenance.

## 2. Add GRU, TCN, and Transformer to the Pipeline
You already have LSTM. Let’s add the other three models so you can compare them.

✔ GRU (fast, lightweight)

---

<!-- cell 69 -->

✔ TCN (Temporal Convolutional Network)

Great for long sequences and edge deployment.

---

<!-- cell 71 -->

✔ Transformer Encoder (global dependencies)

---

<!-- cell 73 -->

## 3. Evaluate All Models Using NASA C‑MAPSS Metrics
You already have the C‑MAPSS scoring function.
Now we wrap it into a comparison:

---

<!-- cell 75 -->

Then:

---

<!-- cell 77 -->

This gives you a direct, apples‑to‑apples comparison.

## 4. Add SHAP Interpretability (for Random Forest + LSTM)
For Random Forest:

---

<!-- cell 79 -->

For LSTM/GRU/TCN/Transformer:

---

<!-- cell 81 -->

This tells you:
- 	which sensor caused the anomaly
- 	which feature contributed to RUL drop
- 	how degradation evolves over time

## 5. Add Real‑Time Streaming Logic
You can wrap the entire pipeline into a streaming function:

---

<!-- cell 83 -->

# Support Vector Machine (SVM)
## Type
- Supervised classification
- SVMs learn a decision boundary that best separates two classes—perfect for fault vs. normal classification.

## Use
Binary classification of equipment health states, such as:
- 	normal vs. faulty
- 	early‑wear vs. severe‑wear
- 	stable vs. unstable operation
SVMs shine when you have limited labeled data but high‑dimensional features (e.g., FFT bins, wavelet coefficients, MFCCs from acoustic signals).

## Strengths
1. Effective in high‑dimensional spaces
- SVMs don’t suffer from the curse of dimensionality as much as many other models.
- This is ideal for:
 - 	vibration spectra (hundreds of frequency bins)
 -  acoustic MFCC features
 - 	multichannel sensor fusion
2. Works well with small datasets
- Unlike deep learning, SVMs don’t need thousands of samples.
3. Kernel trick = nonlinear decision boundaries
- You can separate complex fault patterns using kernels:
 - 	RBF kernel → most common
 - 	Polynomial kernel
 - 	Sigmoid kernel
- This lets SVMs detect subtle fault signatures.
4. Robust to outliers (with proper C parameter)
- You can tune how strict or flexible the boundary is.

## Example
- Classifying gear wear stages from acoustic signals
- Pipeline:
1. 	Record acoustic signals from gearbox
2. 	Extract features:
  - 	MFCCs
  - 	spectral centroid
  - 	RMS energy
  - 	harmonic ratios
3. 	Train SVM to classify:
  - 	normal
  - 	mild wear
  - 	severe wear
SVM learns a boundary in feature space that separates wear stages—even when the raw signals overlap visually.


---

<!-- cell 84 -->

## 1. The Core Idea of SVM
- SVM tries to find the best possible boundary between two classes (normal vs fault).
- “Best” means:
- Maximum margin
- The boundary should be as far as possible from both classes.

Mathematically, SVM finds a hyperplane:

$w\cdot x+b=0$

and maximizes the margin:

$\mathrm{margin}=\frac{2}{\| w\| }$

So the optimization problem becomes:

$\min _{w,b}\frac{1}{2}\| w\| ^2$

subject to:

$y_i(w\cdot x_i+b)\geq 1$

This ensures all points are correctly classified and far from the boundary.

## 2. Support Vectors — the “critical” points
Only a few points matter:
- 	the ones closest to the boundary
- 	the ones that “support” the margin
These are the support vectors.
Everything else is irrelevant.
This is why SVMs work well even with:
- 	small datasets
- 	high‑dimensional features
- 	noisy sensor data

## 3. Soft Margin — handling noise and overlap
Real sensor data is messy.
So SVM introduces slack variables $\xi _i$:

$y_i(w\cdot x_i+b)\geq 1-\xi _i$

and a penalty term:

$C\sum _i\xi _i$

The parameter C controls:
- 	high C → strict boundary (less tolerant to misclassification)
- 	low C → flexible boundary (more tolerant to noise)
This is crucial for acoustic gear‑wear data where classes overlap.

## 4. Kernel Trick — nonlinear boundaries
- If the data isn’t linearly separable, SVM uses a kernel to map it into a higher‑dimensional space.
- You never compute the mapping explicitly.
- Instead, you compute:

$K(x_i,x_j)$

Common kernels:

RBF kernel (most used in fault detection)

$K(x_i,x_j)=\exp (-\gamma \| x_i-x_j\| ^2)$

This creates smooth, flexible boundaries.

Polynomial kernel

$K(x_i,x_j)=(x_i\cdot x_j+1)^d$

Sigmoid kernel

$K(x_i,x_j)=\tanh (\alpha x_i\cdot x_j+c)$

The kernel trick is why SVMs excel in:
- 	vibration FFT features
- 	MFCC acoustic features
- 	wavelet coefficients
- 	high‑dimensional sensor fusion

## 5. Why SVM Works for Gear Wear Classification
Acoustic signals from gears are:
  - 	high‑dimensional
  - 	noisy
  - 	nonlinear
  - 	overlapping between wear stages

SVM handles this beautifully because:
  - 	the RBF kernel captures nonlinear wear patterns
  - 	the margin maximization makes it robust to noise
  - 	support vectors focus on the most informative samples
  - 	it works well with small datasets (common in gear wear experiments)

Typical pipeline:
1. 	Record acoustic signals
2. 	Extract MFCCs or spectral features
3. 	Normalize features
4. 	Train SVM with RBF kernel
5. 	Classify:
  - 	normal
  - 	mild wear
  - 	severe wear

This is a standard approach in rotating machinery diagnostics.

---

<!-- cell 85 -->

### 1. Intuitive Math of SVM (Engineer‑Friendly)
- SVM tries to find the best separating boundary between two classes.
- The boundary is a hyperplane:

$w\cdot x+b=0$

The goal is to maximize the margin:

$\mathrm{margin}=\frac{2}{\| w\| }$

So SVM solves:

$\min _{w,b}\frac{1}{2}\| w\| ^2$

subject to:

$y_i(w\cdot x_i+b)\geq 1$

This gives a robust, noise‑resistant classifier.

Support vectors
- Only the points closest to the boundary matter.
- These define the margin and the decision boundary.

Kernel trick
- If the data is nonlinear, SVM uses a kernel:

$K(x_i,x_j)$

Most common for fault detection:

$K_{\mathrm{RBF}}(x_i,x_j)=\exp (-\gamma \| x_i-x_j\| ^2)$

This lets SVM separate complex fault patterns.

## 2. Synthetic Acoustic Gear‑Wear Data
We simulate:
- 	normal gear → stable acoustic features
- 	worn gear → higher harmonics, more noise, higher MFCC energy


---

<!-- cell 87 -->

### 3. Train an SVM Classifier

---

<!-- cell 89 -->

## 4. Evaluate SVM Peformance

---

<!-- cell 91 -->

## 5. Compare SVM vs Random Forest vs Neural Nets
- Random Forest
  - Pros: interpretable, robust
  - Cons: weaker on high‑dimensional spectral features
- SVM
  - Pros: excellent for MFCCs, FFTs, wavelets
  - Cons: slower on very large datasets
- Neural Nets (MLP or CNN)
  - Pros: can learn complex nonlinearities
  - Cons: need more data, more tuning

You can benchmark them:

---

<!-- cell 93 -->

SVM often wins on small‑to‑medium datasets with high‑dimensional features.

---

<!-- cell 94 -->

## Gradient Boosting (XGBoost, LightGBM)
### Type
- Supervised ensemble learning
- Builds many small decision trees sequentially, each correcting the errors of the previous ones.

### Use
Predict failure probability and maintenance priority, such as:
- 	probability a compressor will fail in the next 30 days
- 	ranking assets by risk level
- 	prioritizing maintenance tasks
- 	predicting severity of degradation

Gradient boosting is one of the strongest baselines in industrial prognostics.

### Strengths
1. Extremely high accuracy
- XGBoost and LightGBM consistently outperform:
  - 	Random Forest
  - 	SVM
  - 	Logistic Regression

…especially on tabular sensor + metadata datasets.

2. Handles missing data natively
- No need for imputation.
- Trees learn optimal “default directions” for missing values.

3. Works well with mixed features
- 	continuous sensor readings
- 	categorical metadata
- 	engineered features (FFT, statistics, rolling windows)
- 	operational modes

4. Fast training and inference
- LightGBM is especially optimized for:
  - 	large datasets
  - 	high‑dimensional features
  - 	real‑time scoring

5. Interpretable via SHAP
- You can see which features drive failure risk.

### Example
- Rank compressor units by risk level
- Input features might include:
  - 	pressure variance
  - 	vibration RMS, kurtosis
  - 	temperature gradients
  - 	run hours
  - 	load cycles
  - 	ambient conditions
  - 	maintenance history

Gradient boosting outputs:
- 	failure probability (0–1)
- 	risk score
- 	priority ranking

This lets you schedule maintenance proactively.

---

<!-- cell 95 -->

### 1. Intuitive Math Behind Gradient Boosting
- Gradient Boosting builds a model one small tree at a time, each correcting the errors of the previous ones.

Step 1 — Start with a simple prediction

Usually the mean of the target:

$F_0(x)=\arg \min _c\sum _iL(y_i,c)$

For binary failure prediction, this is the log‑odds.

Step 2 — Compute residuals (the “errors”)

For each sample:

$r_i=-\left[ \frac{\partial L(y_i,F(x_i))}{\partial F(x_i)}\right] $

This is why it’s called gradient boosting — each tree fits the gradient of the loss.

For logistic loss:

$r_i=y_i-p_i$

Residual = actual failure − predicted failure probability.

Step 3 — Fit a small decision tree to the residuals

This tree learns how to correct the current model.

Step 4 — Update the model

$F_m(x)=F_{m-1}(x)+\eta \cdot h_m(x)$

Where:
- 	$- h_m(x)$ = new tree
- 	$- \eta  $ = learning rate

Step 5 — Repeat

Do this hundreds of times.

Each tree is weak, but together they form a strong, accurate model.

### 2. What XGBoost Adds
XGBoost improves classic boosting with:

✔ Regularization

Penalizes complex trees:

$\Omega =\gamma T+\frac{1}{2}\lambda \sum _jw_j^2$

This prevents overfitting.

✔ Second‑order gradients

Uses both gradient and Hessian for more accurate updates.

✔ Sparse‑aware splitting

Handles missing sensor data automatically.

✔ Parallel tree construction

Fast even on large datasets.

## 3. What LightGBM Adds
- LightGBM is optimized for speed and large datasets.
-  Histogram‑based splits
- Bins continuous features → huge speedup.
-  Leaf‑wise tree growth
- Grows the leaf that reduces loss the most.
- More accurate than level‑wise (XGBoost).
-  Native categorical handling
- Great for equipment metadata (location, model, operator, etc.).

## 4. Example: Ranking Compressor Units by Failure Risk
We’ll simulate compressor units with:
- 	pressure variance
- 	vibration RMS
- 	temperature drift
- 	run hours
- 	load cycles
- 	ambient temperature
And predict:
- 	failure probability
- 	risk ranking

---

<!-- cell 96 -->

5. Python Implementation (XGBoost + LightGBM)

Generate synthetic compressor data


---

<!-- cell 98 -->

Train XGBoost

---

<!-- cell 100 -->

Train LightGBM

---

<!-- cell 102 -->

Predict failure probability + rank units

---

<!-- cell 104 -->

6. Interpretability with SHA

---

<!-- cell 106 -->

This shows:
- which features drive failure
- how each feature affects risk
- interactions between features


---

<!-- cell 107 -->

# Preprocessing

Adding a preprocessing layer is essential for any serious predictive‑maintenance pipeline. Raw sensor data is noisy, high‑dimensional, and often redundant. A well‑designed preprocessing stage dramatically improves the performance of:
- 	Isolation Forest
- 	Random Forest
- 	SVM
- 	XGBoost / LightGBM
- 	LSTM / GRU / TCN / Transformer

Let’s build a modular, production‑ready preprocessing layer that includes:
- 	normalization
- 	denoising
- 	feature extraction
- 	dimensionality reduction

This is exactly how industrial PHM systems prepare sensor data before modeling.

## 1. Generate Raw Sensor Data

Create raw, unprocessed sensor streams that will be used for preprocessing demonstrations.

---

<!-- cell 109 -->

1. Preprocessing Layer Overview
- Here’s the full pipeline:

---

<!-- cell 111 -->

This preprocessing layer feeds all your downstream models.

## 2. Normalization
Sensor channels often have different scales:
- 	pressure: 0–200 psi
- 	vibration: 0–20 mm/s
- 	temperature: 20–120 °C

Normalization ensures models treat them fairly.

StandardScaler (mean=0, std=1)

---

<!-- cell 113 -->

MinMaxScaler (0–1)

---

<!-- cell 115 -->

## 3. Denoising
Sensor data is noisy. Denoising improves signal quality.
- A. Moving Average Filter

---

<!-- cell 117 -->

B. Savitzky–Golay Filter (smooths without losing peaks)

---

<!-- cell 119 -->

C. Wavelet Denoising (best for vibration)

---

<!-- cell 121 -->

## 4. Feature Extraction
This is where the real power comes from.
A. Statistical Features (time domain)

---

<!-- cell 123 -->

B. FFT Features (frequency domain)

---

<!-- cell 124 -->

Useful for:
- 	bearing faults
- 	gear mesh frequencies
- 	compressor vibration

C. Wavelet Features (time-frequency)

---

<!-- cell 125 -->

Wavelets capture transient faults extremely well.

D. PCA for Dimensionality Reduction

After extracting many features, reduce dimensionality:

---

<!-- cell 126 -->

PCA helps:
• 	reduce noise
• 	compress FFT/wavelet features
• 	improve model speed

## 5. Full Preprocessing Pipeline (Python)
Here’s a unified function

---

<!-- cell 128 -->

# A theoretically grounded, real‑time, nonparametric anomaly detector

**Goal:** implement the detector from *A theoretically grounded, real‑time, nonparametric anomaly detector* (arXiv:1809.05250).  
We present: (1) mathematical derivation, (2) two practical summary statistics (PCA residual and k‑NN/GEM), (3) the nonparametric tail → evidence transform, (4) a CUSUM‑style sequential test, and (5) a runnable synthetic demo with calibration guidance.

## Core theory and notation

Let $x_t\in\mathbb{R}^p$ be the observation at time $t$. The method reduces $x_t$ to a univariate summary statistic $d_t$ such that nominal samples tend to produce small $d_t$ and anomalies produce large $d_t$.

**Two choices for $d_t$:**

1. **PCA residual energy (low intrinsic dimension)**  
   Compute offline a mean $\mu$ and top $r$ principal components $V\in\mathbb{R}^{p\times r}$. The residual is
   $$
   r_t = (I - VV^\top)(x_t - \mu),\qquad d_t = \|r_t\|^2.
   $$

2. **GEM k‑NN sum (general case)**  
   Using a nominal reference set $S_1$, let $e_t(i)$ be the distance from $x_t$ to its $i$‑th nearest neighbor in $S_1$. Define
   $$
   d_t = \sum_{i=1}^k e_t(i).
   $$

**Nonparametric tail (empirical p‑value):** using nominal reference statistics $\{d_j\}_{j=1}^{N_2}$ from an independent nominal set $S_2$,
$$
\hat p_t \;=\; \frac{1}{N_2}\sum_{j=1}^{N_2}\mathbf{1}\{d_j > d_t\}.
$$
Small $\hat p_t$ means $d_t$ is in the right tail of the nominal distribution.

**Evidence transform and sequential test:** choose significance level $\alpha\in(0,1)$ (paper suggests $\alpha<1/e$). Define
$$
s_t \;=\; \log\!\left(\frac{\alpha}{\hat p_t}\right),\qquad
g_t \;=\; \max\big(0,\,g_{t-1} + s_t\big).
$$
Declare an anomaly when $g_t \ge h$ for threshold $h>0$.

**Intuition:** $s_t>0$ when $\hat p_t<\alpha$ (an outlier); the CUSUM‑like accumulator $g_t$ requires persistence of outliers to trigger an alarm, reducing false alarms from single spikes.

**Practical safeguards:** floor $\hat p_t$ at $1/N_2$ (or add a small prior, e.g. Laplace smoothing) to avoid $\log(0)$; optionally smooth $\hat p_t$ with a short exponential window to reduce jitter.


---

<!-- cell 135 -->

# Practical notes and recommended extensions

- **Flooring and smoothing:** floor $\hat p_t$ at $1/N_2$ and optionally smooth $\hat p_t$ with an exponential moving average to reduce jitter from discrete empirical tails.
- **Approximate NN:** for GEM/k‑NN use ANN libraries (FAISS, Annoy) for large $N_1$.
- **Incremental updates:** for nonstationary environments, refresh $S_1/S_2$ periodically or use sliding windows; incremental PCA can update subspace cheaply.
- **Threshold reset policy:** after an alarm you may reset $g_t$ to 0 or continue accumulating; choose based on whether you want repeated alarms for persistent events.
- **Multiple statistics:** combine multiple $d_t$ (e.g., PCA residual + spectral energy) by forming a vector of p‑values and combining via Fisher or by running parallel accumulators.
- **Theoretical guarantees:** the paper shows that with $\alpha<1/e$ the accumulator has negative drift under nominal operation and provides asymptotic lower bounds on ARL; finite‑sample calibration via Monte Carlo is recommended in practice.


---

<!-- cell 136 -->

### Integration design

We will use the LSTM as predictor/encoder and feed a univariate summary $d_t$ into the nonparametric sequential detector:
- compute $d_t$ from LSTM (prediction error, reconstruction error, or embedding residual),
- estimate empirical tail $\hat{p}_t$ from nominal $S_2$,
- compute evidence $s_t = \log(\alpha / \hat{p}_t)$ and accumulator $g_t = \max(0, g_{t-1} + s_t)$,
- declare anomaly when $g_t \geq h$.

---

<!-- cell 160 -->

## Offline: build S1 / S2 and compute nominal statistics

Split your nominal historical data into two disjoint sets:
- **S1**: used to train models or build indices (LSTM, encoder, KDTree).
- **S2**: used to compute the empirical tail (nominal statistics) and produce `d_S2_sorted`.

Choose one summary statistic $d$:
- **Prediction error:** $d_t = \|x_t - \hat{x}_t\|^2$ (one-step LSTM predictor).
- **Reconstruction error:** $d_t = \|x_{t-w:t} - \widehat{x}_{t-w:t}\|^2$ (seq2seq autoencoder).
- **Embedding residual:** compute embeddings $h_t$, fit PCA on embeddings from S1, $d_t = \|(I - VV^\top)(h_t - \mu_h)\|^2$.

Below is code to train/load models and compute `d_S2_sorted`.


---

<!-- cell 162 -->

## Calibration: Monte Carlo ARL estimation

Estimate the average time to false alarm (ARL) under nominal streams for candidate thresholds $h$. Use the same `d_S2_sorted` computed offline and the chosen $d_t$ computation function.


---

<!-- cell 164 -->

## Online detector: streaming loop

This loop consumes windows (or single samples), computes the chosen summary $d_t$, converts to empirical tail $\hat{p}_t$, computes evidence $s_t$, updates accumulator $g_t$, and raises alarms when $g_t \ge h$.


---

<!-- cell 166 -->

## Visualization: accumulator, alarms, and context

Plot the accumulator $g_t$ over time with alarm markers. For each alarm, show:
- raw window vs predicted/reconstructed window,
- embedding distance or residual magnitude over time (if using embeddings).


---

<!-- cell 168 -->

Let’s generate synthetic multivariate degradation data that looks and behaves like real industrial sensor streams (pressure, vibration, temperature, etc.) with:
- 	slow degradation trends
- 	operating‑mode noise
- 	random shocks / anomalies
- 	run‑to‑failure trajectories
- 	multivariate correlations
- 	RUL labels

This dataset is perfect for testing:
- 	LSTM / GRU / TCN / Transformer RUL models
- 	Isolation Forest
- 	PCA/GEM sequential detectors
- 	Gradient Boosting failure‑probability models
- 	Hybrid anomaly‑detection pipelines

Below is a clean, ready‑to‑run Jupyter Notebook–friendly Python generator.

# Synthetic Multivariate Degradation Data Generator
This produces realistic run‑to‑failure sequences.

---

<!-- cell 170 -->

Example Usage


---

<!-- cell 172 -->

Visualize One Degradation Trajectory

You’ll see:
- 	pressure drifting upward
- 	vibration accelerating exponentially
- 	temperature drifting + oscillating
- 	occasional anomaly spikes

---

<!-- cell 174 -->

 let’s upgrade the synthetic multivariate degradation generator into a full C‑MAPSS‑style system with:
- 	multiple operating modes
- 	environmental conditions
- 	hidden health states
- 	nonlinear degradation
- 	fault types
- 	sensor correlations
- 	anomalies
- 	RUL labels
- 	train/val/test splits

This gives you a realistic, research‑grade dataset for anomaly detection, RUL prediction, and hybrid pipelines.
Below is a clean, ready‑to‑paste Jupyter Notebook implementation.

🚀 Advanced Synthetic Multivariate Degradation Generator

This version simulates:
- 	3 sensors (pressure, vibration, temperature)
- 	2 operating modes (low load, high load)
- 	2 environmental conditions (cool, hot)
- 	3 fault types (bearing wear, seal leak, overheating)
- 	nonlinear degradation curves
- 	random shocks / anomalies
- 	variable lifetimes
- 	RUL labels


---

<!-- cell 176 -->

Let’s upgrade the synthetic degradation generator even further and turn it into a full C‑MAPSS‑style simulation engine with:
- 	multiple operating regimes
- 	hidden health states (HMM‑like transitions)
- 	fault injection at random times
- 	sensor dropout / missing data
- 	correlated multivariate noise
- 	true failure thresholds
- 	labels for anomaly detection, fault classification, and RUL
This gives you a research‑grade dataset suitable for:
- 	anomaly detection (Isolation Forest, PCA/GEM sequential detector)
- 	fault classification (SVM, XGBoost, RF)
- 	RUL prediction (LSTM/GRU/TCN/Transformer)
- 	hybrid fusion pipelines
Let’s build it cleanly and modularly so you can extend it later.

# Ultra‑Realistic Synthetic Degradation Generator (C‑MAPSS‑Style)

---

<!-- cell 178 -->

# Comprehensive Comparison: Data Generators + RUL Models

## Objective
Compare the three RUL prediction models (GRU, TCN, Transformer) trained on two different data generation strategies:

1. **Advanced Degradation Data**: Synthetic degradation with fault types, operating modes, and anomalies
2. **CMAPPS-Style Data**: Realistic aircraft engine-like data with multiple operational regimes

## Key Metrics for Comparison
- **Training Loss**: How well each model learns from the data
- **Validation Performance**: MAE, RMSE, R² on unseen data
- **Inference Time**: Computational efficiency
- **Error Distribution**: Residuals and prediction reliability
- **Robustness**: How models handle different data characteristics

## Expected Strengths & Weaknesses
- **GRU**: Good sequential learning, faster, may miss long-term patterns
- **TCN**: Efficient parallel processing, fixed receptive field, good for regular patterns
- **Transformer**: Captures complex dependencies, higher capacity, may overfit on small datasets


---

<!-- cell 181 -->

# Hybrid Anomaly Detection: Isolation Forest + Random Forest + LSTM
## Enhanced Visualization & Comparative Analysis

This section demonstrates how the hybrid ensemble approach combines three distinct algorithms to achieve superior anomaly detection performance compared to using any single algorithm alone.

### Key Concepts:
- **Isolation Forest (IF)**: Unsupervised, density-based anomaly detection
- **Random Forest (RF)**: Supervised classification with anomaly probability scores
- **LSTM**: Temporal/sequential anomaly detection via reconstruction error
- **Ensemble Fusion**: Weighted combination capturing all three perspectives

---

<!-- cell 183 -->

---

# Conclusions and Key Insights

## Summary of Techniques Covered

This comprehensive notebook has explored **three complementary approaches** to equipment monitoring and predictive maintenance:

### 1. **Random Forest (Supervised Classification)**
- **Use case**: Health state classification with labeled data
- **Output**: Discrete predictions (healthy/degraded/failure) + anomaly scores
- **Strengths**: Interpretable, robust, feature importance
- **Speed**: Fast inference, suitable for real-time systems

### 2. **Deep Recurrent Networks (Supervised Regression)**
- **Architectures**: LSTM, GRU, TCN, Transformer
- **Use case**: Remaining Useful Life prediction from time-series
- **Output**: Continuous RUL estimates with uncertainty
- **Trade-off**: More complex but captures temporal degradation patterns
- **Selection**:
  - LSTM/GRU: Proven, moderate data requirements
  - TCN: Fastest inference, very long sequences
  - Transformer: Highest accuracy with abundant data

### 3. **Isolation Forest (Unsupervised Anomaly Detection)**
- **Use case**: Outlier detection without labeled failures
- **Output**: Anomaly scores (0-1), binary anomaly predictions
- **Strengths**: Lightweight, no distributional assumptions, edge-device friendly
- **Applications**: Early warning, unknown fault modes, embedded systems

## Mathematical Rigor

All models use **statistically principled approaches**:
- **Random Forest**: Entropy/Gini impurity, bootstrapping, ensemble voting
- **LSTM/GRU**: Gradient descent, backpropagation through time, gating mechanisms
- **TCN**: Dilated causal convolutions, residual connections, spectral properties
- **Transformer**: Multi-head self-attention, positional encodings, feed-forward networks
- **Isolation Forest**: Random path isolation, expected path length normalization

## Evaluation Metrics

**Classification**: Precision, Recall, F1-Score, ROC-AUC  
**Regression**: RMSE, MAE, R² Score, C-MAPSS Score  
**Anomaly Detection**: ROC-AUC, Precision/Recall curves, calibration

## Practical Recommendations

### For Production Deployment

1. **High-Consequence Systems** (aircraft, power plants)
   - Primary: Transformer RUL + Random Forest confidence
   - Backup: TCN for redundancy
   - Anomaly: Isolation Forest for unknown patterns
   - Validation: Human review for high-uncertainty predictions

2. **Wind Turbines / Rotating Machinery**
   - Primary: LSTM/GRU (proven on similar equipment)
   - Ensemble: TCN for cross-validation
   - Threshold: RUL=100 cycles + 20% uncertainty margin
   - Retrain: Monthly with new operational data

3. **Embedded / Edge Devices**
   - Primary: TCN (parallelizable, fast)
   - Lightweight: Isolation Forest for anomalies
   - Training: Transfer learning from centralized model
   - Update: Daily with lightweight fine-tuning

### Data Requirements

| Algorithm | Minimum Data | Recommended | Labels Required |
|-----------|--------------|-------------|-----------------|
| Random Forest | 500 samples | 5K+ | Yes (health states) |
| LSTM/GRU | 100 sequences | 1K+ sequences | Yes (RUL per time) |
| TCN | 100 sequences | 1K+ sequences | Yes (RUL per time) |
| Transformer | 1K sequences | 10K+ sequences | Yes (RUL per time) |
| Isolation Forest | 1K normal | 10K+ normal | No |

## Educational Value

This notebook demonstrates:
- ✓ Complete ML workflow: data → model → evaluation → deployment
- ✓ Mathematical foundations with intuitive explanations
- ✓ Publication-quality visualizations
- ✓ Production-ready Python code with docstrings
- ✓ Proper experimental design and validation
- ✓ Domain-specific evaluation metrics (C-MAPSS)
- ✓ Hybrid ensemble strategies
- ✓ Architectural trade-offs and selection criteria

## References

- **Random Forest**: Breiman, L. (2001). Machine Learning, 45(1), 5-32.
- **LSTM**: Hochreiter & Schmidhuber (1997). Neural Computation, 9(8), 1735-1780.
- **GRU**: Cho et al. (2014). EMNLP 2014, 1724-1734.
- **TCN**: Bai et al. (2018). arXiv:1803.01271.
- **Transformer**: Vaswani et al. (2017). NeurIPS, 5998-6008.
- **Isolation Forest**: Liu et al. (2008). IEEE ICDM, 413-422.
- **C-MAPSS Metrics**: Saxena & Goebel (2008). NASA/TM-2008-215954.

---

**Version**: 2.0 Educational & Production-Ready  
**Created**: December 2025  
**Status**: Ready for Academic and Industry Use  
**License**: Educational

For questions or extensions, refer to the official documentation of scikit-learn, TensorFlow/Keras, and PyTorch communities.
