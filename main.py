from person1_preprocessing  import load_and_preprocess
from person2_eda            import run_eda
from person3_attrition_model import run_attrition_model
from person4_ml_clustering  import run_ml_clustering

# ============================================================
# main.py — Orchestrator: runs all 4 persons in order
# ============================================================

def main():
    # ── Person 1: Load & preprocess data ──────────────────
    df = load_and_preprocess('hr_data_set.csv')

    # ── Person 2: EDA Dashboard ───────────────────────────
    run_eda(df)

    # ── Person 3: Attrition Prediction ────────────────────
    # Returns enriched df (with EngagementScore, risk_score …)
    # and saves final_hr_results.csv for Person 4
    df, p3_f1 = run_attrition_model(df)

    # ── Person 4: ML + Clustering ─────────────────────────
    # Reads from final_hr_results.csv saved by Person 3
    clf_accuracy, r2, rmse, sil_score = run_ml_clustering('final_hr_results.csv')

    # ── Full Project Summary ───────────────────────────────
    print("\n" + "=" * 50)
    print("           FULL PROJECT SUMMARY")
    print("=" * 50)
    print(f"  Person 1 — Preprocessing")
    print(f"    → Employees      : {df.shape[0]:,}")
    print(f"    → Attrition Rate : {df['Attrition'].mean()*100:.2f}%")
    print(f"\n  Person 2 — EDA")
    print(f"    → Dashboard saved: HR_Strategic_Dashboard.png")
    print(f"\n  Person 3 — Attrition Prediction")
    print(f"    → F1 Score       : {p3_f1}")
    print(f"    → Chart saved    : feature_importance.png")
    print(f"\n  Person 4 — ML + Clustering")
    print(f"    → Classification Accuracy : {round(clf_accuracy, 4)}")
    print(f"    → Regression R² Score     : {r2}")
    print(f"    → Regression RMSE         : {rmse}")
    print(f"    → Silhouette Score        : {round(sil_score, 4)}")
    print(f"    → Chart saved    : employee_clusters.png")
    print("=" * 50)
    print("✅ All done! Files saved:")
    print("   - HR_Strategic_Dashboard.png")
    print("   - feature_importance.png")
    print("   - employee_clusters.png")
    print("   - final_hr_results.csv")
    print("   - person4_results.csv")


if __name__ == "__main__":
    main()
