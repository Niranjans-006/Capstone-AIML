# ============================================================
# FRAUD DETECTION CAPSTONE PROJECT
#
# Algorithms Included:
# 1. Supervised Learning      - Random Forest
# 2. Unsupervised Learning    - K-Means Clustering
# 3. Association Rule Mining  - Apriori
# 4. Reinforcement Learning   - Q-Learning
# 5. Deep Learning            - Neural Network
# 6. LLM                      - Simple Fraud Analysis Assistant
# ============================================================


# ============================================================
# IMPORT LIBRARIES
# ============================================================

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    silhouette_score
)

from mlxtend.frequent_patterns import apriori, association_rules

from keras.models import Sequential
from keras.layers import Dense, Dropout
from keras.callbacks import EarlyStopping

import joblib


# ============================================================
# SETTINGS
# ============================================================

warnings.filterwarnings("ignore")

RANDOM_STATE = 42

# To make the project run faster
SAMPLE_SIZE = 20000

DATA_PATH = r"C:\Users\niran\Downloads\creditcard.csv\creditcard.csv"


# ============================================================
# CREATE OUTPUT FOLDERS
# ============================================================

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)


# ============================================================
# 1. LOAD DATASET
# ============================================================

print("\n" + "=" * 60)
print("FRAUD DETECTION CAPSTONE PROJECT")
print("=" * 60)

print("\nLoading dataset...")

candidate_paths = [
    DATA_PATH,
    r"C:\Users\niran\Downloads\creditcard.csv\creditcard.csv",
    r"C:\Users\niran\Downloads\creditcard.csv",
    os.path.join("data", "raw", "train_transaction.csv"),
    os.path.join("data", "train_transaction.csv"),
]

dataset_file = None
for p in candidate_paths:
    if p and os.path.exists(p):
        dataset_file = p
        break

if dataset_file is None:
    raise FileNotFoundError(
        f"Dataset not found. Checked candidate paths: {candidate_paths}"
    )

print(f"Loading dataset from: {dataset_file}")
df = pd.read_csv(dataset_file)

print("Dataset loaded successfully!")
print("Original Dataset Shape:", df.shape)

print("\nChecking target column...")

if "isFraud" not in df.columns and "Class" in df.columns:
    df.rename(columns={"Class": "isFraud"}, inplace=True)

if "isFraud" not in df.columns:
    raise ValueError(
        "The target column ('isFraud' or 'Class') was not found in the dataset."
    )

df["isFraud"] = pd.to_numeric(df["isFraud"], errors="coerce").fillna(0).astype(int)

print("Target column found: isFraud")


# ============================================================
# 2. SAMPLE THE DATASET
# ============================================================

print("\nCreating balanced sample...")

fraud_data = df[df["isFraud"] == 1]
normal_data = df[df["isFraud"] == 0]

fraud_count = len(fraud_data)

normal_sample_size = min(
    len(normal_data),
    SAMPLE_SIZE - fraud_count
)

if normal_sample_size <= 0:
    normal_sample_size = min(len(normal_data), SAMPLE_SIZE)

normal_sample = normal_data.sample(
    n=normal_sample_size,
    random_state=RANDOM_STATE
)

fraud_sample_size = min(
    len(fraud_data),
    SAMPLE_SIZE // 2
)

fraud_sample = fraud_data.sample(
    n=fraud_sample_size,
    random_state=RANDOM_STATE
)

df = pd.concat(
    [normal_sample, fraud_sample],
    ignore_index=True
)

df = df.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)

print("Sample Dataset Shape:", df.shape)

print("\nFraud Distribution:")

print(
    df["isFraud"]
    .value_counts()
)


# ============================================================
# 3. DATA PREPROCESSING
# ============================================================

print("\n" + "=" * 60)
print("DATA PREPROCESSING")
print("=" * 60)

# Remove target from features

X = df.drop(
    columns=["isFraud"]
)

y = df["isFraud"]


# Keep only numeric columns

X = X.select_dtypes(
    include=[np.number]
)

print("\nNumeric Feature Shape:", X.shape)


# Replace infinity values

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)


# Remove columns completely empty

X = X.dropna(
    axis=1,
    how="all"
)


# Impute missing values

print("Handling missing values...")

imputer = SimpleImputer(
    strategy="median"
)

X_imputed = imputer.fit_transform(X)

X = pd.DataFrame(
    X_imputed,
    columns=X.columns
)


# Limit number of features for faster execution

MAX_FEATURES = 100

if X.shape[1] > MAX_FEATURES:

    X = X.iloc[
        :,
        :MAX_FEATURES
    ]

print("Final Feature Shape:", X.shape)


# ============================================================
# SCALE DATA
# ============================================================

print("\nScaling features...")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)


# ============================================================
# 4. SUPERVISED LEARNING
# RANDOM FOREST
# ============================================================

print("\n" + "=" * 60)
print("1. SUPERVISED LEARNING - RANDOM FOREST")
print("=" * 60)

random_forest = RandomForestClassifier(
    n_estimators=100,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    class_weight="balanced"
)

print("\nTraining Random Forest...")

random_forest.fit(
    X_train,
    y_train
)

rf_predictions = random_forest.predict(
    X_test
)

rf_accuracy = accuracy_score(
    y_test,
    rf_predictions
)

print("\nRandom Forest Accuracy:")
print(f"{rf_accuracy * 100:.2f}%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        rf_predictions,
        zero_division=0
    )
)


# Save Random Forest model

joblib.dump(
    random_forest,
    "models/random_forest_model.pkl"
)


# ------------------------------------------------------------
# RANDOM FOREST CONFUSION MATRIX
# ------------------------------------------------------------

cm = confusion_matrix(
    y_test,
    rf_predictions
)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title(
    "Random Forest - Confusion Matrix"
)

plt.xlabel(
    "Predicted"
)

plt.ylabel(
    "Actual"
)

plt.tight_layout()

plt.savefig(
    "reports/random_forest_confusion_matrix.png"
)

plt.show()


# ============================================================
# 5. UNSUPERVISED LEARNING
# K-MEANS CLUSTERING
# ============================================================

print("\n" + "=" * 60)
print("2. UNSUPERVISED LEARNING - K-MEANS")
print("=" * 60)

print("\nTraining K-Means...")

kmeans = KMeans(
    n_clusters=2,
    random_state=RANDOM_STATE,
    n_init=10
)

kmeans_labels = kmeans.fit_predict(
    X_scaled
)


# Calculate silhouette score

sample_for_silhouette = min(
    5000,
    len(X_scaled)
)

indices = np.random.choice(
    len(X_scaled),
    sample_for_silhouette,
    replace=False
)

silhouette = silhouette_score(
    X_scaled[indices],
    kmeans_labels[indices]
)

print("\nK-Means Silhouette Score:")
print(round(silhouette, 4))


# Cluster distribution

cluster_counts = pd.Series(
    kmeans_labels
).value_counts()

print("\nCluster Distribution:")

print(cluster_counts)


# ------------------------------------------------------------
# K-MEANS GRAPH
# ------------------------------------------------------------

plt.figure(figsize=(7, 5))

plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=kmeans_labels,
    s=10,
    alpha=0.6
)

plt.title(
    "K-Means Clustering"
)

plt.xlabel(
    "Feature 1"
)

plt.ylabel(
    "Feature 2"
)

plt.tight_layout()

plt.savefig(
    "reports/kmeans_clusters.png"
)

plt.show()


# ============================================================
# 6. ASSOCIATION RULE MINING
# APRIORI
# ============================================================

print("\n" + "=" * 60)
print("3. ASSOCIATION RULE MINING - APRIORI")
print("=" * 60)

print("\nPreparing data for Apriori...")


# Select a few features only

apriori_df = X.iloc[
    :5000,
    :10
].copy()


# Convert numeric values to binary

for column in apriori_df.columns:

    median_value = apriori_df[column].median()

    apriori_df[column] = (
        apriori_df[column] > median_value
    )


print("Running Apriori algorithm...")


frequent_itemsets = apriori(
    apriori_df,
    min_support=0.1,
    use_colnames=True
)

print("\nFrequent Itemsets:")

print(
    frequent_itemsets.head(10)
)


if len(frequent_itemsets) > 0:

    rules = association_rules(
        frequent_itemsets,
        metric="confidence",
        min_threshold=0.5
    )

    print("\nAssociation Rules:")

    print(
        rules[
            [
                "antecedents",
                "consequents",
                "support",
                "confidence",
                "lift"
            ]
        ].head(10)
    )

    rules.to_csv(
        "reports/apriori_rules.csv",
        index=False
    )

else:

    print(
        "No frequent itemsets found."
    )


# ============================================================
# 7. REINFORCEMENT LEARNING
# Q-LEARNING
# ============================================================

print("\n" + "=" * 60)
print("4. REINFORCEMENT LEARNING - Q-LEARNING")
print("=" * 60)


# Simple states:
# 0 = Normal Transaction
# 1 = Fraud Transaction

# Actions:
# 0 = Approve
# 1 = Block


num_states = 2
num_actions = 2

q_table = np.zeros(
    (
        num_states,
        num_actions
    )
)


learning_rate = 0.1
discount_factor = 0.9
epsilon = 0.1

episodes = 10000

rewards = []


print("\nTraining Q-Learning...")


for episode in range(episodes):

    # Random transaction state

    state = np.random.choice(
        [0, 1]
    )

    # Exploration or exploitation

    if np.random.uniform(0, 1) < epsilon:

        action = np.random.choice(
            [0, 1]
        )

    else:

        action = np.argmax(
            q_table[state]
        )


    # Reward system

    if state == 0 and action == 0:

        reward = 10

    elif state == 1 and action == 1:

        reward = 10

    else:

        reward = -10


    # Update Q-table

    q_table[
        state,
        action
    ] = q_table[
        state,
        action
    ] + learning_rate * (
        reward
        + discount_factor
        * np.max(
            q_table[state]
        )
        - q_table[
            state,
            action
        ]
    )

    rewards.append(
        reward
    )


print("\nFinal Q-Table:")

print(q_table)


# Calculate Q-Learning Accuracy

correct_actions = 0

for state in [0, 1]:

    best_action = np.argmax(
        q_table[state]
    )

    if best_action == state:

        correct_actions += 1


q_learning_accuracy = (
    correct_actions / 2
)

print(
    "\nQ-Learning Accuracy:"
)

print(
    f"{q_learning_accuracy * 100:.2f}%"
)


# ------------------------------------------------------------
# Q-LEARNING GRAPH
# ------------------------------------------------------------

plt.figure(figsize=(8, 4))

window_size = 100

moving_average = pd.Series(
    rewards
).rolling(
    window_size
).mean()

plt.plot(
    moving_average
)

plt.title(
    "Q-Learning Training Rewards"
)

plt.xlabel(
    "Episode"
)

plt.ylabel(
    "Average Reward"
)

plt.tight_layout()

plt.savefig(
    "reports/q_learning_rewards.png"
)

plt.show()


# ============================================================
# 8. DEEP LEARNING
# NEURAL NETWORK
# ============================================================

print("\n" + "=" * 60)
print("5. DEEP LEARNING - NEURAL NETWORK")
print("=" * 60)


print(
    "\nBuilding Neural Network..."
)


model = Sequential()

model.add(
    Dense(
        64,
        activation="relu",
        input_shape=(
            X_train.shape[1],
        )
    )
)

model.add(
    Dropout(
        0.3
    )
)

model.add(
    Dense(
        32,
        activation="relu"
    )
)

model.add(
    Dropout(
        0.2
    )
)

model.add(
    Dense(
        1,
        activation="sigmoid"
    )
)


model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)


early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)


print(
    "\nTraining Neural Network..."
)


history = model.fit(
    X_train,
    y_train,
    validation_split=0.2,
    epochs=10,
    batch_size=32,
    callbacks=[
        early_stopping
    ],
    verbose=1
)


# Evaluate model

loss, dl_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)


print(
    "\nDeep Learning Accuracy:"
)

print(
    f"{dl_accuracy * 100:.2f}%"
)


# Save Deep Learning model

model.save(
    "models/deep_learning_model.keras"
)


# ------------------------------------------------------------
# DEEP LEARNING ACCURACY GRAPH
# ------------------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title(
    "Neural Network Accuracy"
)

plt.xlabel(
    "Epoch"
)

plt.ylabel(
    "Accuracy"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    "reports/deep_learning_accuracy.png"
)

plt.show()


# ============================================================
# 9. LLM - FRAUD ANALYSIS ASSISTANT
# ============================================================

print("\n" + "=" * 60)
print("6. LLM - FRAUD ANALYSIS ASSISTANT")
print("=" * 60)


def fraud_analysis_assistant(
    transaction_amount,
    fraud_probability
):

    print(
        "\n--- FRAUD ANALYSIS REPORT ---"
    )

    print(
        f"Transaction Amount: {transaction_amount}"
    )

    print(
        f"Fraud Probability: {fraud_probability:.2%}"
    )


    if fraud_probability >= 0.8:

        print(
            "\nRisk Level: HIGH"
        )

        print(
            "Recommendation: Block the transaction "
            "and perform manual verification."
        )


    elif fraud_probability >= 0.5:

        print(
            "\nRisk Level: MEDIUM"
        )

        print(
            "Recommendation: Request additional "
            "authentication."
        )


    else:

        print(
            "\nRisk Level: LOW"
        )

        print(
            "Recommendation: Transaction can be "
            "approved."
        )


# Example LLM-style analysis

example_probability = 0.85

fraud_analysis_assistant(
    transaction_amount=5000,
    fraud_probability=example_probability
)


# ============================================================
# 10. FINAL RESULTS COMPARISON
# ============================================================

print("\n" + "=" * 60)
print("FINAL PROJECT RESULTS")
print("=" * 60)


results = pd.DataFrame(
    {
        "Algorithm": [
            "Random Forest",
            "K-Means",
            "Q-Learning",
            "Deep Learning"
        ],

        "Score": [
            rf_accuracy,
            silhouette,
            q_learning_accuracy,
            dl_accuracy
        ]
    }
)


print("\n")

print(results)


results.to_csv(
    "reports/final_results.csv",
    index=False
)


# ------------------------------------------------------------
# FINAL COMPARISON GRAPH
# ------------------------------------------------------------

plt.figure(figsize=(9, 5))

plt.bar(
    results["Algorithm"],
    results["Score"]
)

plt.title(
    "Fraud Detection Capstone - Algorithm Comparison"
)

plt.xlabel(
    "Algorithm"
)

plt.ylabel(
    "Score"
)

plt.ylim(
    0,
    1
)

plt.xticks(
    rotation=15
)

plt.tight_layout()

plt.savefig(
    "reports/final_algorithm_comparison.png"
)

plt.show()


# ============================================================
# SAVE PREPROCESSING OBJECTS
# ============================================================

joblib.dump(
    imputer,
    "models/imputer.pkl"
)

joblib.dump(
    scaler,
    "models/scaler.pkl"
)


# ============================================================
# PROJECT COMPLETED
# ============================================================

print("\n" + "=" * 60)
print("FRAUD DETECTION CAPSTONE PROJECT COMPLETED!")
print("=" * 60)

print("\nModels saved in: models/")
print("Reports and graphs saved in: reports/")