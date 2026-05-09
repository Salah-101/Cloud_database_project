import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score, silhouette_score

# ============================================================
# Person 4 — ML + Clustering
# Tasks:
#   1. Classification → Who is a high performer?
#   2. Regression     → Predict employee salary
#   3. Clustering     → Group employees into 3 groups
# ============================================================

def run_ml_clustering(filepath="final_hr_results.csv"):
    print("\n" + "=" * 50)
    print("       Person 4 — ML + Clustering")
    print("=" * 50)

    df4 = pd.read_csv(filepath)
    print(f"\n✅ Data loaded: {df4.shape[0]} employees | {df4.shape[1]} columns")

    # Quick check — make sure key columns exist
    required = ["PerformanceRating", "MonthlyIncome", "JobSatisfaction",
                "EngagementScore", "WorkLifeBalance",
                "PercentSalaryHike", "TotalWorkingYears"]
    missing_cols = [col for col in required if col not in df4.columns]
    if missing_cols:
        print(f"⚠️  Missing columns: {missing_cols}")
    else:
        print("✅ All required columns found!")

    # --------------------------------------------------
    # Step 1: Classification — Who is a high performer?
    # --------------------------------------------------
    df4["HighPerformance"] = (df4["PerformanceRating"] >= 4).astype(int)

    print(f"\n✅ Classification — Predicting High Performance")
    print(f"   High Performers  : {df4['HighPerformance'].sum()}")
    print(f"   Normal Performers: {(df4['HighPerformance'] == 0).sum()}")

    clf_features = ["JobSatisfaction", "MonthlyIncome", "WorkLifeBalance",
                    "PercentSalaryHike", "TotalWorkingYears", "EngagementScore"]
    clf_features = [col for col in clf_features if col in df4.columns]

    X_clf = df4[clf_features]
    y_clf = df4["HighPerformance"]

    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X_clf, y_clf, test_size=0.2, random_state=42
    )

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train_c, y_train_c)

    clf_accuracy = accuracy_score(y_test_c, clf.predict(X_test_c))
    print(f"   Accuracy: {round(clf_accuracy, 4)}")

    df4["PredictedHighPerformance"] = clf.predict(X_clf)

    # --------------------------------------------------
    # Step 2: Regression — Predict Monthly Income
    # --------------------------------------------------
    reg_features = ["JobSatisfaction", "WorkLifeBalance",
                    "PercentSalaryHike", "TotalWorkingYears", "EngagementScore"]
    reg_features = [col for col in reg_features if col in df4.columns]

    X_reg = df4[reg_features]
    y_reg = df4["MonthlyIncome"]

    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42
    )

    reg = RandomForestRegressor(n_estimators=100, random_state=42)
    reg.fit(X_train_r, y_train_r)

    y_pred_r = reg.predict(X_test_r)
    rmse = round(np.sqrt(mean_squared_error(y_test_r, y_pred_r)), 2)
    r2   = round(r2_score(y_test_r, y_pred_r), 4)

    print(f"\n✅ Regression — Predicting Monthly Income")
    print(f"   RMSE    : {rmse}  (average error in $)")
    print(f"   R² Score: {r2}   (1.0 = perfect)")

    # --------------------------------------------------
    # Step 3: Clustering — Group employees into 3 clusters
    # --------------------------------------------------
    cluster_features = ["EngagementScore", "MonthlyIncome", "JobSatisfaction"]
    cluster_features  = [col for col in cluster_features if col in df4.columns]

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(df4[cluster_features])

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df4["EmployeeCluster"] = kmeans.fit_predict(X_scaled)

    sil_score = silhouette_score(X_scaled, df4["EmployeeCluster"])

    print(f"\n✅ Clustering — Grouping Employees into 3 Clusters")
    print(f"   Silhouette Score: {round(sil_score, 4)}")
    print("\n   Cluster Summary (averages):")
    print(df4.groupby("EmployeeCluster")[cluster_features].mean().round(2))

    # Plot clusters
    plt.figure(figsize=(7, 5))
    sns.scatterplot(data=df4, x="EngagementScore", y="MonthlyIncome",
                    hue="EmployeeCluster", palette="Set2", s=60)
    plt.title("Employee Clusters — Engagement vs Income")
    plt.xlabel("Engagement Score")
    plt.ylabel("Monthly Income ($)")
    plt.tight_layout()
    plt.savefig("employee_clusters.png", dpi=300)
    plt.show()

    # Save results
    df4.to_csv("person4_results.csv", index=False)

    return clf_accuracy, r2, rmse, sil_score


if __name__ == "__main__":
    run_ml_clustering()
