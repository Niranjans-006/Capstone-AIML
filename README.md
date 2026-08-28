Paste only this into your `README.md`:

# Fraud Detection Capstone Project

## Overview

This project applies different Machine Learning and AI techniques to detect fraudulent transactions using the `train_transaction.csv` dataset.

## Algorithms and Results

| Topic                   | Algorithm            | Result                       |
| ----------------------- | -------------------- | ---------------------------- |
| Supervised Learning     | Random Forest        | **86.72% Accuracy**          |
| Unsupervised Learning   | K-Means Clustering   | **0.378 Silhouette Score**   |
| Association Rule Mining | Apriori              | Association Rules Generated  |
| Reinforcement Learning  | Q-Learning           | **100% Accuracy***           |
| Deep Learning           | Neural Network       | **79.30% Accuracy**          |
| Fraud Analysis          | Rule-Based Assistant | High-Risk Analysis Generated |

> *Q-Learning accuracy is based on a simplified simulation environment.*

## Features

* Fraud detection using Random Forest
* Transaction clustering using K-Means
* Pattern discovery using Apriori
* Fraud decision simulation using Q-Learning
* Neural Network for fraud classification
* Fraud risk analysis and recommendation
* Automatic generation of graphs and reports

## Project Structure

```text
├── data/raw/train_transaction.csv
├── models/
├── reports/
├── fraud_capstone.py
├── requirements.txt
└── README.md
```

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run the Project

```powershell
python fraud_capstone.py
```

## Conclusion

Among the classification models, **Random Forest achieved the highest accuracy of 86.72%**, while the **Neural Network achieved 79.30% accuracy**.
