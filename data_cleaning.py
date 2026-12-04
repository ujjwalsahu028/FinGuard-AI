import pandas as pd

df = pd.read_csv("transactions_large.csv")

print("\n===== DATASET OVERVIEW =====")
print(df.head())

print("\n===== DATASET DIMENSIONS =====")
print(df.shape)

print("\n===== COLUMN NAMES =====")
print(df.columns.tolist())

print("\n===== DATA TYPES =====")
print(df.dtypes)

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

print("\n===== DUPLICATE RECORDS =====")
print(df.duplicated().sum())

print("\n===== STATISTICAL SUMMARY =====")
print(df.describe())
# Introduce data quality problems

df.loc[0:49, "amount"] = None

df.loc[50:79, "country"] = None

df.loc[80:99, "amount"] = -500

df.loc[100:119, "country"] = "singapore"

df = pd.concat([df, df.head(100)], ignore_index=True)

df.to_csv("transactions_dirty.csv", index=False)

print("\n===== DIRTY DATASET GENERATED =====")

print("Total Records:", len(df))

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nInvalid Amounts:")
print((df["amount"] <= 0).sum())
# Load dirty dataset

df = pd.read_csv("transactions_dirty.csv")

print("\n===== DATA CLEANING STARTED =====")

print("Records Before Cleaning:", len(df))

df = df.drop_duplicates()

print("Records After Removing Duplicates:", len(df))
# Remove records with missing essential values

df = df.dropna(subset=["amount", "country"])

print("\nRecords After Handling Missing Values:", len(df))
# Remove invalid amounts

df = df[df["amount"] > 0].copy()

print("\nRecords After Removing Invalid Amounts:", len(df))
# Standardize country names

df["country"] = df["country"].str.strip().str.title()

print("\nCountry Names:")
print(df["country"].unique())
print("\n===== FINAL DATA QUALITY REPORT =====")

print("Total Clean Records:", len(df))

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nInvalid Amounts:")
print((df["amount"] <= 0).sum())

df.to_csv("transactions_cleaned.csv", index=False)

print("\nCleaned Dataset Saved Successfully!")