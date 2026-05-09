import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score

# ============================================================
# Person 3 — ML Engineer: Feature Engineering + Attrition Prediction
# ============================================================

def run_attrition_model(df):
    # Feature Engineering: create 2 new meaningful columns
    df["EngagementScore"] = (
        df["JobSatisfaction"] + df["RelationshipSatisfaction"] +
        df["EnvironmentSatisfaction"] + df["WorkLifeBalance"]
    ) / 4

    df["PerformanceIndicator"] = (
        df["PercentSalaryHike"] / 25 * 0.4 +
        df["JobInvolvement"]    / 4  * 0.3 +
        df["PerformanceRating"] / 4  * 0.3
    )

    # Train / Test Split
    X = df.drop(columns=["Attrition"])
    y = df["Attrition"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train model
    model = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42)
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    p3_f1  = round(f1_score(y_test, y_pred), 4)

    print("\n✅ Person 3 — Attrition Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Stayed", "Left"]))
    print(f"   F1 Score: {p3_f1}")

    # Feature Importance Chart
    importances = pd.Series(model.feature_importances_, index=X.columns)
    top10 = importances.sort_values(ascending=False).head(10)
    plt.figure(figsize=(8, 5))
    top10.sort_values().plot(kind="barh", color="salmon")
    plt.title("Top 10 Important Features")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=300)
    plt.show()
    print("✅ Feature importance chart saved!")

    # Top 5 high-risk employees
    df["risk_score"] = model.predict_proba(X)[:, 1]
    high_risk = df.sort_values("risk_score", ascending=False).head(5)
    print("\nTop 5 High-Risk Employees:")
    print(high_risk[["Age", "MonthlyIncome", "EngagementScore", "risk_score"]])

    # Save results to CSV (Person 4 will read this)
    df.to_csv("final_hr_results.csv", index=False)
    print("\n✅ Results saved to final_hr_results.csv")

    return df, p3_f1


if __name__ == "__main__":
    from person1_preprocessing import load_and_preprocess
    df = load_and_preprocess()
    run_attrition_model(df)
