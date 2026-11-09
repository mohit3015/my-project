# 📈 Stock Market Trend Prediction using Stacked LSTM

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow&logoColor=white)](https://tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-red?logo=keras&logoColor=white)](https://keras.io/)
[![yfinance](https://img.shields.io/badge/Data-yfinance-green)](https://pypi.org/project/yfinance/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A Deep Learning time-series forecasting project that predicts future stock prices using a 4-layer **Stacked Long Short-Term Memory (LSTM)** neural network. Trained on 10 years of historical Google stock (`GOOG`) market data extracted via Yahoo Finance API.

---

## 📌 Table of Contents
- [Project Overview](#-project-overview)
- [Why LSTM for Stock Prediction?](#-why-lstm-for-stock-prediction)
- [Key Features](#-key-features)
- [Model Architecture](#-model-architecture)
- [Tech Stack](#-tech-stack)
- [Pipeline Workflow](#-pipeline-workflow)
- [Installation & Setup](#-installation--setup)
- [Results & Visualizations](#-results--visualizations)
- [Author](#-author)

---

## 🔍 Project Overview

Stock market prices are notoriously non-linear, dynamic, and volatile. Standard machine learning regression models struggle to capture temporal dependencies and trends across continuous trading sessions.

This project implements an end-to-end Deep Learning pipeline:
1. Fetches 10 years of daily trading data (**2012-01-01 to 2022-12-21**) for Google (`GOOG`) via `yfinance`.
2. Computes **100-Day and 200-Day Moving Averages (MA100 & MA200)** for technical trend analysis.
3. Normalizes sequential data using `MinMaxScaler` and constructs a sliding time-window of **100 past trading days** to predict the 101st day price.
4. Trains a deep **Stacked LSTM** network with progressive Dropout layers to prevent overfitting.
5. Inverts the normalized predictions back to original USD currency and compares predicted vs. actual prices.

---

## 🧠 Why LSTM for Stock Prediction?

Standard Recurrent Neural Networks (RNNs) suffer from the **vanishing gradient problem**, making them incapable of learning long-term dependencies. 

**LSTM (Long Short-Term Memory)** networks overcome this limitation using a gated cell state mechanism:
* **Forget Gate:** Discards irrelevant historical market noise.
* **Input Gate:** Stores new price momentum and volume trends.
* **Output Gate:** Extracts the critical state to predict the next closing price.

---

## ✨ Key Features

- **Automated Data Ingestion:** Downloads updated historical daily stock prices directly from Yahoo Finance.
- **Technical Indicator Analysis:** Computes and plots **100 MA** and **200 MA** curves to identify golden and death crossover points.
- **Sequential 100-Day Lookback Window:** Prepares features $X_t = [P_{t-100}, \dots, P_{t-1}]$ to forecast target $y_t = P_t$.
- **4-Stage Deep Stacked LSTM Architecture:** Features increasing unit capacity (50 $\rightarrow$ 60 $\rightarrow$ 80 $\rightarrow$ 120) with dropout regularization ($0.2$ to $0.5$).
- **Inverse Min-Max Transformation:** Validates true prediction accuracy on actual stock dollar values.

---

## 🏗️ Model Architecture

The deep neural network consists of 4 stacked LSTM layers followed by a Dense layer:

| Layer | Type | Units / Rate | Activation | Output Shape |
| :--- | :--- | :--- | :--- | :--- |
| **Input** | Sequential Input | 100 timesteps | - | `(None, 100, 1)` |
| **Layer 1** | LSTM | 50 units | ReLU (return_seq=True) | `(None, 100, 50)` |
| **Dropout 1**| Dropout | 0.20 | - | `(None, 100, 50)` |
| **Layer 2** | LSTM | 60 units | ReLU (return_seq=True) | `(None, 100, 60)` |
| **Dropout 2**| Dropout | 0.30 | - | `(None, 100, 60)` |
| **Layer 3** | LSTM | 80 units | ReLU (return_seq=True) | `(None, 100, 80)` |
| **Dropout 3**| Dropout | 0.40 | - | `(None, 100, 80)` |
| **Layer 4** | LSTM | 120 units | ReLU (return_seq=False) | `(None, 120)` |
| **Dropout 4**| Dropout | 0.50 | - | `(None, 120)` |
| **Output** | Dense | 1 unit | Linear | `(None, 1)` |

* **Loss Function:** Mean Squared Error (`MSE`)
* **Optimizer:** Adam (`adam`)
* **Epochs:** 50
* **Batch Size:** 32

---

## 🛠️ Tech Stack

* **Language:** Python 3.8+
* **Deep Learning Framework:** TensorFlow, Keras
* **Data Manipulation:** Pandas, NumPy
* **Data Sourcing:** `yfinance` (Yahoo Finance API)
* **Feature Scaling:** Scikit-Learn (`MinMaxScaler`)
* **Data Visualization:** Matplotlib, Seaborn

---

## 🔄 Pipeline Workflow

```
[ Yahoo Finance API ]
         │ (10 Years GOOG Data)
         ▼
[ Data Cleaning & Moving Averages (MA100 & MA200) ]
         │
         ▼
[ Train/Test Split (80% Train, 20% Test) ]
         │
         ▼
[ MinMaxScaler (0 to 1 Scaling) ]
         │
         ▼
[ 100-Day Sliding Lookback Window Construction ]
         │
         ▼
[ 4-Layer Stacked LSTM Training (50 Epochs, Adam) ]
         │
         ▼
[ Model Inference on Test Set ]
         │
         ▼
[ Inverse Scaling (USD Price Recovery) ]
         │
         ▼
[ Matplotlib Evaluation Plot (Original vs Predicted) ]
```

---

## 💻 Installation & Setup

### 1. Clone the repository
```bash
git clone https://github.com/mohit3015/stock-market-prediction.git
cd stock-market-prediction
```

### 2. Create and activate a virtual environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install required packages
```bash
pip install -r requirements.txt
```

### 4. Run the Jupyter Notebook
```bash
jupyter notebook stock_market_prediction.ipynb
```

---

## 📊 Results & Visualizations

* **Moving Average Trend Analysis:** The 100-day and 200-day moving averages highlight long-term trends and momentum shifts across the 10-year timeline.
* **Prediction vs Actual:** On the unseen test dataset (recent 20%), the Stacked LSTM model accurately mimics the directional trends and price turning points of the actual Google stock.

---

## 👨‍💻 Author

**Mohit Kumar**  
*B.Tech CSE (AI & ML) | Aspiring AI/ML & GenAI Engineer*

- 🌐 **Portfolio:** [mohit3015.github.io/Mohit-Portfolio](https://mohit3015.github.io/Mohit-Portfolio/)
- 🐙 **GitHub:** [@mohit3015](https://github.com/mohit3015)
- 💼 **LinkedIn:** [Mohit Kumar](https://www.linkedin.com/in/mohit-kumar-9a33412b3/)
- 📧 **Email:** [mk5972345@gmail.com](mailto:mk5972345@gmail.com)

---
⭐ *If you find this project helpful, please consider starring the repository!*
