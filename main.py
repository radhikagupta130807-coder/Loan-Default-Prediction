import pandas as pd

# Load the dataset
data = pd.read_csv("data/UCI_Credit_Card.csv")

# Show first five records
print("First Five Rows:")
print(data.head())

# Show number of rows and columns
print("\nDataset Shape:")
print(data.shape)

# Show column names
print("\nColumn Names:")
print(data.columns.tolist())

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Dataset information
print("\nDataset Information:")
data.info()