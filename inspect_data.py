
import pandas as pd

# Read the JSONL dataset
df = pd.read_json("train.jsonl", lines=True)

# Display first five records
print("\nFIRST FIVE RECORDS")
print(df.head())

# Display total rows and columns
print("\nDATASET SHAPE")
print(df.shape)

# Display column names
print("\nCOLUMN NAMES")
print(df.columns)

# Display dataset information
print("\nDATASET INFORMATION")
df.info()

# Count review labels
print("\nFAKE AND GENUINE REVIEWS")
print(df["label"].value_counts())
print("\nMISSING VALUES")
print(df.isnull().sum())
print("\nDUPLICATE ROWS")
print(df.duplicated().sum())
print("\nEMPTY REVIEWS")
print((df["text"].str.strip() == "").sum())
print("\nREVIEW LENGTH")
print(df["text"].str.len().describe())
print("\nUNIQUE LABELS")
print(df["label"].unique())
print("\nDUPLICATE REVIEWS")

duplicates = df[df.duplicated(keep=False)]

print(duplicates)
# Remove duplicate records
clean_df = df.drop_duplicates().copy()

# Compare original and cleaned data
print("\nDATA CLEANING RESULTS")

print("Original records:", len(df))
print("Duplicate records removed:", len(df) - len(clean_df))
print("Cleaned records:", len(clean_df))

# Save cleaned dataset
clean_df.to_csv("cleaned_reviews.csv", index=False)

print("\nCleaned dataset saved successfully!")
# Read the cleaned CSV file
cleaned_data = pd.read_csv("cleaned_reviews.csv")

print("\nCLEANED DATASET")
print(cleaned_data.head())

print("\nCLEANED DATASET SHAPE")
print(cleaned_data.shape)

print("\nCLEANED DATASET COLUMNS")
print(cleaned_data.columns)
print("\nFINAL DATA VALIDATION")

print("Total records:", len(cleaned_data))

print("\nClass distribution:")
print(cleaned_data["label"].value_counts())

print("\nMissing values:")
print(cleaned_data.isnull().sum())

print("\nDuplicate records:")
print(cleaned_data.duplicated().sum())