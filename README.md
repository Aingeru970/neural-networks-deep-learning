# 🧠 Neural Networks & Deep Learning Projects

Hands-on projects covering the main neural network families (**MLP, RNN/LSTM/GRU and CNN**) and **explainable AI (SHAP)**, applied to classification, time-series forecasting and computer vision with **scikit-learn** and **TensorFlow/Keras**.

Each notebook follows the same workflow: exploratory analysis → preprocessing → baseline model → improved model → evaluation → conclusions.

| # | Project | Task | Models | Key result |
|---|---|---|---|---|
| 01 | [MLP for non-linear binary classification](notebooks/01_mlp_binary_classification.ipynb) | Tabular classification | MLP (scikit-learn) | Accuracy **0.67 → 0.83** by fixing under-training and choosing ReLU |
| 02 | [Time series forecasting](notebooks/02_time_series_forecasting_rnn.ipynb) | Next-day humidity forecasting | MLP vs **LSTM** vs GRU | **LSTM** cuts RMSE from 8.82 (MLP) to **7.92** |
| 03 | [CNN image classification](notebooks/03_cnn_image_classification.ipynb) | 3-class image classification (airplane, bird, frog) | Baseline CNN vs deeper CNN | Accuracy **0.67 → 0.74** with a second convolutional block |
| 04 | [Explainable AI with SHAP](notebooks/04_explainable_ai_shap.ipynb) | Explaining a pass/fail classifier | MLP + SHAP DeepExplainer | Global and local explanations: **sleep hours** is the main driver |

---

## 01 · MLP for non-linear binary classification

- EDA with pairplots: classes are **not linearly separable**, so a non-linear model is needed.
- Learning-curve diagnosis: the baseline (100 epochs) had **not converged**. Training for 500 epochs raised test accuracy from 0.67 to 0.80.
- Activation comparison: **ReLU (0.83)** > identity (0.77) > logistic (0.57). The identity activation turns the MLP into a linear model, and the sigmoid saturates and learns too slowly.

![Activation comparison](images/01_activation_comparison.png)

## 02 · Time series forecasting: MLP vs LSTM vs GRU

- 10 years of daily humidity; 30-day sliding window to predict the next day.
- **Chronological** 60/20/20 split, with the scaler fitted **on training data only** (no data leakage).
- Evaluation in the **original scale** (MSE, RMSE, MAE).
- Test results (original scale):

| Model | RMSE | MAE |
|---|---|---|
| MLP | 8.82 | 6.85 |
| **LSTM** | **7.92** | **6.16** |
| GRU | 8.45 | 6.73 |

- The recurrent models capture the temporal dynamics better than an MLP, which treats the window as an unordered vector.

![LSTM predictions](images/02_predictions_lstm.png)

## 03 · CNN image classification

- 32×32 RGB images, 3 classes; held-out validation split, with the test set used only for the final evaluation.
- Baseline CNN (2 filters) vs deeper CNN (2 conv blocks, 8 → 16 filters): test accuracy **0.67 → 0.74**.
- Per-class analysis with classification report and confusion matrix: **bird** is the hardest class (it shares sky and vegetation backgrounds with the other two), and its recall improves from 0.51 to 0.65 with the deeper network.

![Confusion matrix](images/03_confusion_matrix_deeper_cnn.png)

## 04 · Explainable AI with SHAP

- MLP that predicts whether a student passes from study hours, sleep hours and stress level (imbalanced data: 90% pass).
- **Global explanation:** sleep and study hours push towards *Pass*, high stress pushes towards *Fail*, which is consistent with the data.
- **Local explanation** (waterfall and force plots) of an individual prediction, showing how each feature moves the output from the average prediction.

![SHAP summary](images/04_shap_summary.png)

---

## 🛠️ Tech stack

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat&logo=keras&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat&logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white)

## 🚀 How to run

```bash
git clone https://github.com/Aingeru970/neural-networks-deep-learning.git
cd neural-networks-deep-learning
pip install -r requirements.txt
jupyter notebook notebooks/
```

The notebooks are already executed, so results and figures can be viewed directly on GitHub. To re-run them, place the datasets in `data/` (see [data/README.md](data/README.md)); each notebook regenerates its figures in `images/`.

## 👤 Author

**Aingeru Asurmendi Urabayen** · [LinkedIn](https://www.linkedin.com/in/aingeruasurmendi-urabayen) · [GitHub](https://github.com/Aingeru970)
