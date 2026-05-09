import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# Person 5 — Insights Lead
# Reads results from Person 3 & 4, then produces:
#   1. Evaluation Report  (F1 + RMSE + R² + Silhouette)
#   2. High-Risk Employees (Top 10)
#   3. Cluster Insights
#   4. HR Strategy Recommendations
#   5. Insights Dashboard (person5_dashboard.png)
# ============================================================

def run_insights(df, p3_f1, clf_accuracy, rmse, r2, sil_score):

    # EmployeeCluster lives in df4 (Person 4), not in df — merge it in
    df4_clusters = pd.read_csv("person4_results.csv")[["EmployeeCluster"]]
    df = df.reset_index(drop=True)
    df["EmployeeCluster"] = df4_clusters["EmployeeCluster"].values

    sil_score = round(float(sil_score), 4)

    print("\n" + "=" * 55)
    print("        Person 5 — Insights Lead")
    print("=" * 55)

    # ── 1. Evaluation Report ──────────────────────────────
    print("\n📊 EVALUATION REPORT")
    print(f"   Attrition F1 Score     : {p3_f1}   (>0.7 = good)")
    print(f"   Performance Accuracy   : {clf_accuracy}")
    print(f"   Salary RMSE            : ${rmse:,}  (avg error)")
    print(f"   Salary R² Score        : {r2}   (1.0 = perfect)")
    print(f"   Clustering Silhouette  : {sil_score}  (>0.4 = acceptable)")

    # ── 2. High-Risk Employees ────────────────────────────
    print("\n🚨 HIGH-RISK EMPLOYEES (Top 10)")
    high_risk = df.sort_values("risk_score", ascending=False).head(10)
    print(high_risk[["Age", "MonthlyIncome", "EngagementScore",
                      "TotalWorkingYears", "risk_score"]].to_string(index=False))

    # ── 3. Cluster Insights ───────────────────────────────
    print("\n🔍 CLUSTER INSIGHTS")
    cluster_cols = ["EngagementScore", "MonthlyIncome", "JobSatisfaction", "Attrition"]
    summary = df.groupby("EmployeeCluster")[cluster_cols].mean().round(2)
    med_eng = summary["EngagementScore"].median()
    med_atr = summary["Attrition"].median()

    cluster_labels = {}
    for cid, row in summary.iterrows():
        if row["EngagementScore"] >= med_eng and row["Attrition"] <= med_atr:
            label = "🟢 Engaged & Stable  (Retain)"
        elif row["EngagementScore"] < med_eng and row["Attrition"] > med_atr:
            label = "🔴 At-Risk           (Intervene)"
        else:
            label = "🟡 Mid-Tier          (Monitor)"
        cluster_labels[cid] = label
        count = (df["EmployeeCluster"] == cid).sum()
        print(f"\n  Cluster {cid} — {label}")
        print(f"    Employees    : {count}")
        print(f"    Engagement   : {row['EngagementScore']}")
        print(f"    Avg Income   : ${row['MonthlyIncome']:,.0f}")
        print(f"    Attrition    : {row['Attrition']*100:.1f}%")

    # ── 4. HR Strategy Recommendations ───────────────────
    high_risk_count = (df["risk_score"] > 0.6).sum()
    low_eng_count   = (df["EngagementScore"] < 2.5).sum()
    overall_atr     = df["Attrition"].mean() * 100

    print("\n💡 HR STRATEGY RECOMMENDATIONS")
    print(f"""
  1. 🎯 TARGET HIGH-RISK EMPLOYEES
     → {high_risk_count} employees have >60% attrition probability.
     → Schedule 1-on-1 check-ins and personalized retention plans.

  2. 💰 FIX COMPENSATION GAPS
     → Low income is a key attrition driver.
     → Benchmark salaries and review stagnant salary bands.

  3. 🔥 BOOST LOW ENGAGEMENT
     → {low_eng_count} employees score below 2.5 on EngagementScore.
     → Launch mentorship / flexible-work / team-building programs.

  4. 📈 MONITOR WORK-LIFE BALANCE
     → OverTime is a top attrition predictor — audit and limit it.

  5. 🏆 RETAIN HIGH PERFORMERS
     → Fast-track promotions and bonuses for top-rated employees.

  Overall attrition rate: {overall_atr:.1f}%  (benchmark target: <15%)
    """)

    # ── 5. Save Dashboard ─────────────────────────────────
    _save_dashboard(df, summary, cluster_labels, p3_f1, r2, sil_score)
    df.to_csv("person5_results.csv", index=False)
    print("✅ Dashboard saved  → person5_dashboard.png")
    print("✅ Results saved    → person5_results.csv")


def _save_dashboard(df, summary, cluster_labels, f1, r2, sil):
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(2, 3, figsize=(20, 11))
    fig.suptitle("Person 5 — HR Insights Dashboard",
                 fontsize=20, fontweight='bold', y=0.98)

    # Chart 1: Evaluation Scores
    metrics = ["F1\n(Attrition)", "R²\n(Salary)", "Silhouette\n(Clusters)"]
    values  = [f1, r2, sil]
    colors  = ["#4CAF50", "#2196F3", "#FF9800"]
    axes[0, 0].bar(metrics, values, color=colors, edgecolor='black')
    axes[0, 0].set_ylim(0, 1.1)
    axes[0, 0].set_title("Model Evaluation Scores", fontsize=13, fontweight='bold')
    for i, v in enumerate(values):
        axes[0, 0].text(i, v + 0.03, str(v), ha='center', fontweight='bold')

    # Chart 2: Risk Score Distribution
    axes[0, 1].hist(df["risk_score"], bins=30, color='salmon', edgecolor='black')
    axes[0, 1].axvline(0.6, color='red', linestyle='--', label='High Risk (>0.6)')
    axes[0, 1].set_title("Attrition Risk Score Distribution", fontsize=13, fontweight='bold')
    axes[0, 1].set_xlabel("Risk Score")
    axes[0, 1].legend()

    # Chart 3: Clusters Scatter
    palette = {0: "#4CAF50", 1: "#F44336", 2: "#FF9800"}
    for cid in df["EmployeeCluster"].unique():
        sub = df[df["EmployeeCluster"] == cid]
        axes[0, 2].scatter(sub["EngagementScore"], sub["MonthlyIncome"],
                           label=f"Cluster {cid}", alpha=0.6,
                           color=palette.get(cid, "gray"), s=40)
    axes[0, 2].set_title("Employee Clusters", fontsize=13, fontweight='bold')
    axes[0, 2].set_xlabel("Engagement Score")
    axes[0, 2].set_ylabel("Monthly Income ($)")
    axes[0, 2].legend()

    # Chart 4: Top 10 High-Risk
    top10 = df.nlargest(10, "risk_score")[["Age", "risk_score"]].reset_index(drop=True)
    axes[1, 0].barh(range(10), top10["risk_score"], color='tomato', edgecolor='black')
    axes[1, 0].set_yticks(range(10))
    axes[1, 0].set_yticklabels([f"Emp {i+1} (Age {int(r.Age)})" for i, r in top10.iterrows()])
    axes[1, 0].set_title("Top 10 High-Risk Employees", fontsize=13, fontweight='bold')
    axes[1, 0].set_xlabel("Attrition Risk Score")

    # Chart 5: Attrition Rate by Cluster
    atr = df.groupby("EmployeeCluster")["Attrition"].mean() * 100
    bars = axes[1, 1].bar(atr.index, atr.values,
                          color=["#4CAF50", "#F44336", "#FF9800"], edgecolor='black')
    axes[1, 1].set_title("Attrition Rate by Cluster", fontsize=13, fontweight='bold')
    axes[1, 1].set_xlabel("Cluster")
    axes[1, 1].set_ylabel("Attrition Rate (%)")
    for bar, val in zip(bars, atr.values):
        axes[1, 1].text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.5, f"{val:.1f}%", ha='center', fontweight='bold')

    # Chart 6: Engagement vs Risk
    axes[1, 2].scatter(df["EngagementScore"], df["risk_score"],
                       alpha=0.4, color='steelblue', s=30)
    axes[1, 2].axhline(0.6, color='red', linestyle='--', label='High Risk Threshold')
    axes[1, 2].set_title("Engagement vs Attrition Risk", fontsize=13, fontweight='bold')
    axes[1, 2].set_xlabel("Engagement Score")
    axes[1, 2].set_ylabel("Attrition Risk Score")
    axes[1, 2].legend()

    plt.tight_layout(pad=3.0)
    plt.savefig("person5_dashboard.png", dpi=150, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    from person1_preprocessing   import load_and_preprocess
    from person3_attrition_model import run_attrition_model
    from person4_ml_clustering   import run_ml_clustering

    df                          = load_and_preprocess()
    df, p3_f1                   = run_attrition_model(df)
    clf_accuracy, r2, rmse, sil = run_ml_clustering()

    run_insights(df, p3_f1, clf_accuracy, rmse, r2, sil)