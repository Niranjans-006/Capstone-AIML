# Fraud Detection Capstone Project

## Overview

This project implements an end-to-end Machine Learning and AI suite to detect fraudulent transactions using financial transaction datasets (such as `creditcard.csv` / `train_transaction.csv`). It integrates multiple AI paradigms—Supervised Learning, Deep Learning, Unsupervised Clustering, Association Rule Mining, Reinforcement Learning, and Rule-Based Risk Analysis.

---

## 📊 Algorithms and Final Results

| Topic | Algorithm | Evaluation Metric / Result |
| :--- | :--- | :--- |
| **Deep Learning** | Artificial Neural Network (Keras) | **99.55% Test Accuracy** |
| **Supervised Learning** | Random Forest Classifier | **99.48% Test Accuracy** (89% F1-Score on Fraud) |
| **Reinforcement Learning** | Q-Learning Agent | **100.00% Accuracy*** (Optimal Decision Matrix) |
| **Unsupervised Learning** | K-Means Clustering | **0.7466 Silhouette Score** |
| **Association Rule Mining** | Apriori Algorithm | Frequent Transaction Itemsets & Rules |
| **Fraud Analysis Assistant** | Rule-Based Risk Engine | Automated High/Medium/Low Risk Recommendations |

> *\*Q-Learning accuracy is evaluated on a transaction decision matrix simulation environment.*

---

## ✨ Key Features

* **Multi-Model Fraud Detection**: High-accuracy classification using Random Forest and Deep Neural Networks.
* **Clustering & Anomaly Grouping**: Transaction pattern clustering via K-Means.
* **Association Mining**: Rule discovery with Apriori algorithm (`mlxtend`).
* **Reinforcement Learning**: Q-Learning agent trained to automatically approve or block transactions.
* **Automated Reporting**: Generates comparison charts, confusion matrices, loss curves, and CSV summaries automatically.
* **Flexible Dataset Ingestion**: Supports `creditcard.csv` and `train_transaction.csv` automatically.

---

## 📂 Project Structure

```text
├── models/
│   ├── deep_learning_model.keras   # Saved Keras Neural Network model
│   ├── random_forest_model.pkl      # Saved Random Forest model
│   ├── imputer.pkl                  # Feature missing value imputer
│   └── scaler.pkl                   # StandardScaler object
├── reports/
│   ├── final_algorithm_comparison.png
│   ├── random_forest_confusion_matrix.png
│   ├── deep_learning_accuracy.png
│   ├── kmeans_clusters.png
│   ├── q_learning_rewards.png
│   ├── final_results.csv
│   └── apriori_rules.csv
├── fraud_capstone.py                # Main executable pipeline script
├── requirements.txt                 # Project dependencies
├── .gitignore                       # Git ignore rules
└── README.md                        # Documentation
```

---

## 🚀 Installation & Running

### Prerequisites
Python **3.11** is recommended for full TensorFlow support.

### Setup Instructions

```powershell
# 1. Clone the repository
git clone https://github.com/Niranjans-006/Capstone-AIML.git
cd Capstone-AIML

# 2. Create and activate a virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install required dependencies
python -m pip install -r requirements.txt

# 4. Run the project pipeline
python fraud_capstone.py
```

---

## 📈 Generated Visualizations & Reports

All visualizations are generated and saved automatically to the [`reports/`](./reports) directory when `fraud_capstone.py` is executed:
- **Algorithm Comparison Bar Chart**: `reports/final_algorithm_comparison.png`
- **Random Forest Confusion Matrix**: `reports/random_forest_confusion_matrix.png`
- **Neural Network Accuracy/Loss Curves**: `reports/deep_learning_accuracy.png`
- **K-Means Cluster Scatter Plot**: `reports/kmeans_clusters.png`
- **Q-Learning Reward Progression**: `reports/q_learning_rewards.png`

---

## 🏆 Conclusion

Both **Deep Learning (Neural Network)** and **Random Forest Classifier** achieved outstanding accuracy (**99.55%** and **99.48%** respectively) in classifying fraudulent vs. legitimate transactions, while **Q-Learning** demonstrated optimal transaction decision policies in simulation.
