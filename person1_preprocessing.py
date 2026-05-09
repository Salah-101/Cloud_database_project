import pandas as pd
from sklearn.preprocessing import LabelEncoder

# ============================================================
# Person 1 — Data Lead: Ingestion + Preprocessing
# ============================================================

def load_and_preprocess(filepath='hr_data_set.csv'):
    df = pd.read_csv(filepath)
    print("✅ Data loaded successfully!")
    print(f"   Employees: {df.shape[0]:,} | Columns: {df.shape[1]}")

    # Encode Attrition: Yes → 1, No → 0
    df['Attrition'] = df['Attrition'].map({'Yes': 1, 'No': 0})

    # Fill missing values with column mean
    df.fillna(df.mean(numeric_only=True), inplace=True)

    # Encode categorical columns
    le = LabelEncoder()
    cat_cols = ["BusinessTravel", "Department", "EducationField",
                "Gender", "JobRole", "MaritalStatus", "OverTime"]
    for col in cat_cols:
        if col in df.columns:
            df[col] = le.fit_transform(df[col])

    # Drop useless columns
    df.drop(columns=["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"],
            errors='ignore', inplace=True)

    print("✅ Preprocessing done!")
    print(f"   Missing Values: {df.isnull().sum().sum()} | Attrition Rate: {df['Attrition'].mean()*100:.2f}%")

    return df


if __name__ == "__main__":
    df = load_and_preprocess()
