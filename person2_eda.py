import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# Person 2 — EDA Analyst: Dashboard
# ============================================================

def run_eda(df):
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    fig.suptitle("IBM HR Analytics — Executive EDA Dashboard",
                 fontsize=22, fontweight='bold', y=0.98)

    # Chart 1: Attrition Distribution (Pie)
    axes[0, 0].pie(df['Attrition'].value_counts(),
                   labels=['No', 'Yes'], autopct='%1.1f%%',
                   colors=['#4CAF50', '#F44336'], startangle=90,
                   explode=[0, 0.1], shadow=True)
    axes[0, 0].set_title('Attrition Distribution', fontsize=15, fontweight='bold')

    # Chart 2: Average Salary — Stayed vs Left
    avg_salary = df.groupby('Attrition')['MonthlyIncome'].mean().reset_index()
    sns.barplot(ax=axes[0, 1], x='Attrition', y='MonthlyIncome', data=avg_salary,
                hue='Attrition', palette=['#2196F3', '#FF9800'],
                edgecolor='black', legend=False)
    axes[0, 1].set_title('Avg Salary: Stayed vs Left', fontsize=15, fontweight='bold')
    axes[0, 1].set_ylabel('Monthly Income ($)')

    # Chart 3: Attrition by Department
    sns.countplot(ax=axes[1, 0], x='Department', hue='Attrition', data=df,
                  palette=['#4CAF50', '#F44336'], edgecolor='black')
    axes[1, 0].set_title('Attrition by Department', fontsize=15, fontweight='bold')
    axes[1, 0].tick_params(axis='x', rotation=15)

    # Chart 4: Age Distribution by Attrition
    sns.histplot(ax=axes[1, 1], data=df, x='Age', hue='Attrition',
                 element='step', palette=['#2196F3', '#F44336'], bins=25, alpha=0.5)
    axes[1, 1].set_title('Age Distribution by Attrition', fontsize=15, fontweight='bold')

    plt.tight_layout(pad=4.0)
    plt.savefig('HR_Strategic_Dashboard.png', dpi=300)
    plt.show()
    print("✅ EDA Dashboard saved!")


if __name__ == "__main__":
    from person1_preprocessing import load_and_preprocess
    df = load_and_preprocess()
    run_eda(df)
