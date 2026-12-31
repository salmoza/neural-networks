# Neural Networks — Lab 3 (Part B)

Alexandria University, Faculty of Engineering — Introduction to AI (Fall 2026).

NumPy-only neural network implementation for music genre classification on the GTZAN dataset ([`Lab3B.ipynb`](./Lab3B.ipynb)).

## Implemented Sections

### 1. Data Preparation
- **Dataset:** [GTZAN Music Genre Classification](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification?resource=download) (`features_30_sec.csv`) — 1,000 clips across 10 genres with 57 numeric audio features after dropping `filename` and `length`. Checks for missing values and class counts.
- **Label Encoding:** Genre names encoded as integers `0–9` with `LabelEncoder`.
- **Data Split:** Stratified **70% train / 15% validation / 15% test** split using two `train_test_split` calls with `SEED = 42`.
- **Standardization:** `StandardScaler` fitted on the training set only, then applied to the validation and test sets to avoid data leakage.

### 2. Network in NumPy
- **Forward Pass (`softmax`, `forward`):**
  - Numerically stable softmax (subtracts row-wise max before exponentiation).
  - ReLU activation (`np.maximum(0, Z)`) on hidden layers and softmax on the output layer.
- **Loss (`cross_entropy`):**
  - Multi-class cross-entropy loss with a small epsilon (`1e-12`) for numerical stability.
- **Backpropagation (`backward`):**
  - Computes gradients `dW` and `db` across all layers starting from `(P - Y) / len(Y)`, propagating through transposed weights and the ReLU derivative `(Z > 0)`.
- **Weight Initialization (`init_parms`):**
  - He initialization (`rng.standard_normal((i, o)) * sqrt(2 / i)`) for weights and zero initialization for biases.
- **Mini-Batch Training & Early Stopping (`train`):**
  - Default configuration: `hidden=(64,)`, `lr=0.01`, `batch_size=32`, `patience=30`, `max_epochs=200`, `early_stop=True`.
  - Shuffles training indices each epoch, runs mini-batch updates, logs per-epoch train and validation cross-entropy loss, tracks the best validation weights, and optionally stops early and restores them.
- **Accuracy Helper (`accuracy`):**
  - Computes classification accuracy from the forward-pass argmax predictions.

### 3. Hyperparameter Tuning
- Grid search on the validation set over `hidden` (`(64,)`, `(128,)`, `(256,)`, `(128, 64)`), `lr` (`0.01`, `0.05`, `0.1`), and `batch_size` (`32`, `64`), ranked by validation cross-entropy loss.
- **Best Configuration:** `hidden=(256,)`, `lr=0.1`, `batch_size=64` (validation loss `0.6353`, validation accuracy `0.813`).

### 4. Plots
- Trains both `early_stopping_model` (`early_stop=True`) and `full_model` (`early_stop=False`) using `best_params`.
- Plots side-by-side training and validation cross-entropy loss curves across epochs, marking the best validation epoch (green dotted line) and stopping epoch (red dashed line).

### 5. Results
- **Overall Accuracy:**
  - NumPy NN (early stopping): **81.33%** validation, **73.33%** test.
  - NumPy NN (no early stopping): **80.67%** validation, **72.67%** test.
- **Per-Genre Test Accuracy (Early Stopping):** `pop` and `reggae` (**87%**), `classical`, `hiphop`, `jazz`, and `metal` (**80%**), `country` and `rock` (**67%**), `blues` and `disco` (**53%**).

### 6. Network in PyTorch
- **`train_torch`:** Mirrors the NumPy MLP in PyTorch (`nn.Linear` in `double()` precision, `nn.ReLU`, `nn.Dropout`, `SGD`, `nn.CrossEntropyLoss`), copying the exact `init_parms` weights/biases and mini-batch shuffle order (`SEED = 42`).
- **NumPy vs. PyTorch Comparison:** Both reach best epoch `40` with validation loss `0.6353`, **81.33%** validation accuracy, **73.33%** test accuracy, and **100.0%** identical predictions on the test clips.

## Notes
- The dataset file is not included in this repository. Update the `pd.read_csv(...)` path in `Lab3B.ipynb` to match where `features_30_sec.csv` is stored locally.
