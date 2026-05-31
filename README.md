# 🫀 Heart Disease Custom Model

A logistic regression model for heart disease prediction, built **entirely from scratch** using NumPy — no scikit-learn or ML frameworks used for training. The model learns via gradient descent and can predict a patient's probability of having heart disease based on clinical features.

---

## 📁 Project Structure

```
heart_disease_custom_model/
│
├── dataset.csv               # Original raw dataset
├── processed_dataset.csv     # Vectorized/encoded dataset
├── train_dataset.csv         # Training split
├── test_dataset.csv          # Testing split
├── model_parameter.json      # Saved model weights (w, b, mu, sigma)
├── model_train.py            # Training script (custom gradient descent)
└── model_predict.py          # Prediction & accuracy evaluation script
```

---

## ⚙️ How It Works

### Training (`model_train.py`)

The model is implemented from scratch using only NumPy and pandas. The training pipeline includes:

- **Sigmoid activation** — computes `f(w·x + b)` with numerical stability via clipping
- **Binary cross-entropy loss** — measures prediction error
- **Gradient descent** — iteratively updates weights `w` and bias `b` to minimize cost
- **One-hot encoding** — categorical features (Sex, ChestPainType, etc.) are vectorized using `pd.get_dummies`
- **Z-score normalization** — features are rescaled using mean (`mu`) and standard deviation (`sigma`)
- **Parameter persistence** — trained weights are saved to `model_parameter.json` and reloaded on subsequent runs for continued training

**Hyperparameters:**
- Learning rate (`alpha`): `0.5`
- Iterations: `100,000`

### Prediction (`model_predict.py`)

- Loads saved parameters from `model_parameter.json`
- Accepts user input interactively via the terminal for all clinical features
- Applies the same feature encoding and z-score normalization used during training
- Outputs the **probability (%) of heart disease**
- Includes an `accuracy_report()` function that evaluates the model on `test_dataset.csv` using scikit-learn's classification report

---

## 🏥 Dataset Features

The model uses 11 clinical input features:

| Feature          | Description                              | Options / Type          |
|------------------|------------------------------------------|-------------------------|
| `Age`            | Age of the patient                       | Numeric                 |
| `Sex`            | Biological sex                           | `M`, `F`                |
| `ChestPainType`  | Type of chest pain                       | `ASY`, `ATA`, `NAP`, `TA` |
| `RestingBP`      | Resting blood pressure (mm Hg)           | Numeric                 |
| `Cholesterol`    | Serum cholesterol (mg/dl)                | Numeric                 |
| `FastingBS`      | Fasting blood sugar > 120 mg/dl          | `0` or `1`              |
| `RestingECG`     | Resting ECG results                      | `LVH`, `Normal`, `ST`   |
| `MaxHR`          | Maximum heart rate achieved              | Numeric                 |
| `ExerciseAngina` | Exercise-induced angina                  | `Y`, `N`                |
| `Oldpeak`        | ST depression induced by exercise        | Numeric (float)         |
| `ST_Slope`       | Slope of peak exercise ST segment        | `Down`, `Flat`, `Up`    |

After one-hot encoding, these expand into **20 processed features** fed into the model.

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install numpy pandas matplotlib scikit-learn
```

### Train the Model

```bash
python model_train.py
```

- Loads `dataset.csv`, encodes and normalizes features
- Runs gradient descent for 100,000 iterations
- Prints cost every 10 cycles and plots the cost curve
- Saves learned parameters to `model_parameter.json`

> On subsequent runs, it reloads existing parameters and continues training from where it left off.

### Run Predictions

```bash
python model_predict.py
```

You will be prompted to enter patient details interactively:

```
Enter Age :- 55
Enter Sex (Available Options are M, F) :- M
Enter ChestPainType (Available Options are ASY, ATA, NAP, TA) :- ASY
...
Chances of Heart Disease is 87.43%
```

---

## 🧠 Model Details

The core algorithm is logistic regression optimized with batch gradient descent, implemented without any ML library:

```
f(x) = sigmoid(w · x + b)
Loss = -y·log(f) - (1-y)·log(1-f)
∂J/∂w = (1/m) · (f - y)ᵀ · X
∂J/∂b = (1/m) · Σ(f - y)
```

All computations are vectorized using NumPy for efficiency.

---

## 📊 Evaluation

To view the classification report on the test set, call `accuray_report()` inside `model_predict.py`:

```python
accuray_report(w, b, mu, sigma, threshold=0.5)
```

This prints precision, recall, F1-score, and support for both classes using scikit-learn's `classification_report`.

---

## 🛠️ Tech Stack

- **Python 3.x**
- **NumPy** — vectorized math and gradient computation
- **Pandas** — data loading and preprocessing
- **Matplotlib** — cost curve visualization
- **scikit-learn** — evaluation only (`classification_report`)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

## 🙋 Author

**harshk-dev** — [GitHub Profile](https://github.com/harshk-dev)
