import joblib
import shap
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
data = pd.read_csv("data/UCI_Credit_Card.csv")

# Remove unnecessary ID column
data = data.drop("ID", axis=1)

# Separate input and output
X = data.drop("default.payment.next.month", axis=1)
y = data["default.payment.next.month"]

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scale the input features
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Data Preprocessing Completed!")

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

print("Preprocessing Successful!")
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# Model 1: Logistic Regression
lr_model = LogisticRegression(max_iter=1000)

lr_model.fit(X_train_scaled, y_train)

lr_prediction = lr_model.predict(X_test_scaled)

print("\nLOGISTIC REGRESSION RESULTS")
print("Accuracy:", accuracy_score(y_test, lr_prediction))
print(classification_report(y_test, lr_prediction))


# Model 2: Decision Tree
dt_model = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)

dt_model.fit(X_train, y_train)

dt_prediction = dt_model.predict(X_test)

print("\nDECISION TREE RESULTS")
print("Accuracy:", accuracy_score(y_test, dt_prediction))
print(classification_report(y_test, dt_prediction))
# K-Means Clustering
print("\nK-MEANS RISK SEGMENTATION")

# Create 3 customer clusters
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# Train clustering model
train_clusters = kmeans.fit_predict(X_train_scaled)

# Calculate default rate in each cluster
cluster_data = pd.DataFrame({
    "Cluster": train_clusters,
    "Default": y_train.to_numpy()
})

risk_summary = cluster_data.groupby("Cluster")["Default"].mean()

# Assign risk labels based on default rate
sorted_clusters = risk_summary.sort_values().index

risk_labels = {
    sorted_clusters[0]: "Low Risk",
    sorted_clusters[1]: "Medium Risk",
    sorted_clusters[2]: "High Risk"
}

print("\nCustomer Risk Groups:")

for cluster, rate in risk_summary.items():
    print(
        "Cluster:", cluster,
        "| Risk:", risk_labels[cluster],
        "| Default Rate:", round(rate * 100, 2), "%"
    )

print("\nRisk Segmentation Completed!")
# SHAP Explainable AI
print("\nSHAP EXPLANATION")

# Create SHAP explainer for Decision Tree
explainer = shap.TreeExplainer(dt_model)

# Explain first 100 test records
sample_data = X_test.iloc[:100]

shap_values = explainer.shap_values(sample_data)

# Select SHAP values for default class (class 1)
if isinstance(shap_values, list):
    default_shap_values = shap_values[1]
elif len(shap_values.shape) == 3:
    default_shap_values = shap_values[:, :, 1]
else:
    default_shap_values = shap_values

# Display feature importance
shap.summary_plot(
    default_shap_values,
    sample_data,
    show=False
)

plt.title("SHAP - Loan Default Prediction")
plt.tight_layout()

# Save graph
plt.savefig("shap_summary.png", bbox_inches="tight")

plt.show()

print("SHAP Explanation Completed!")
print("Graph saved as shap_summary.png")
# Save trained models
joblib.dump(dt_model, "models/decision_tree.pkl")
joblib.dump(lr_model, "models/logistic_regression.pkl")
joblib.dump(scaler, "models/scaler.pkl")

# Save default values for input fields
joblib.dump(X.median(), "models/medians.pkl")

print("\nModels saved successfully!")