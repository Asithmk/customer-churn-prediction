
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

print("\n========== DATASET OVERVIEW ==========")
print("Dataset shape:", df.shape)
print("\nFirst five records:")
print(df.head())

# Data types
print("\n========== DATA TYPES ==========")
print(df.dtypes)

# Missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# Duplicate records
print("\nDuplicate rows:", df.duplicated().sum())

# Clean TotalCharges
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

print("\n========== DATA CLEANING ==========")
print("Missing TotalCharges after conversion:",
      df["TotalCharges"].isnull().sum())

# Remove rows with missing TotalCharges
df = df.dropna(subset=["TotalCharges"]).copy()

# Remove duplicate customer records
df = df.drop_duplicates(subset=["customerID"]).copy()

# Churn analysis
print("\n========== CHURN ANALYSIS ==========")

churn_counts = df["Churn"].value_counts()
churn_rate = (df["Churn"] == "Yes").mean() * 100

print("Customer count:", len(df))
print("Churned customers:", churn_counts.get("Yes", 0))
print("Retained customers:", churn_counts.get("No", 0))
print(f"Churn rate: {churn_rate:.2f}%")

# Save cleaned dataset
cleaned_path = ROOT / "data" / "processed" / "customers_cleaned.csv"
df.to_csv(cleaned_path, index=False)

# Churn distribution chart
sns.set_theme(style="whitegrid")

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Churn")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "churn_distribution.png", dpi=150)
plt.close()

# Contract type analysis
contract_churn = pd.crosstab(
    df["Contract"], df["Churn"], normalize="index"
) * 100

print("\n========== CHURN BY CONTRACT ==========")
print(contract_churn.round(2))

contract_churn.plot(
    kind="bar",
    stacked=True,
    figsize=(9, 5)
)
plt.title("Churn Distribution by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Percentage of Customers")
plt.legend(title="Churn")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "churn_by_contract.png", dpi=150)
plt.close()

# Monthly charges analysis
print("\n========== MONTHLY CHARGES ==========")
print(df.groupby("Churn")["MonthlyCharges"].mean().round(2))

print("\nData cleaning and exploratory analysis completed.")
print("Cleaned data saved to:", cleaned_path)
print("Charts saved to:", OUTPUT_DIR)
