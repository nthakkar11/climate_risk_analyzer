import matplotlib
matplotlib.use('Agg')  # ✅ Required for Django (no GUI)
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from io import BytesIO
import base64


def _to_dataframe(loans):
    """Convert Django QuerySet or DataFrame or dict-like data to a DataFrame."""
    if isinstance(loans, pd.DataFrame):
        return loans.copy()
    elif hasattr(loans, 'values'):
        return pd.DataFrame(list(loans.values()))
    else:
        return pd.DataFrame(loans)


def create_risk_distribution_chart(loans):
    """Creates a pie chart of risk category distribution."""
    df = _to_dataframe(loans)
    if df.empty or 'risk_category' not in df.columns:
        return None

    risk_counts = df['risk_category'].value_counts()

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.pie(
        risk_counts,
        labels=risk_counts.index,
        autopct='%1.1f%%',
        colors=['#e74c3c', '#f1c40f', '#2ecc71'],
        startangle=90,
    )
    ax.set_title("Risk Category Distribution")

    buffer = BytesIO()
    plt.savefig(buffer, format='png', bbox_inches='tight')
    buffer.seek(0)
    chart = base64.b64encode(buffer.getvalue()).decode('utf-8')
    plt.close(fig)
    return chart


def create_sector_risk_chart(loans):
    """Creates a bar chart showing average risk per sector."""
    df = _to_dataframe(loans)
    if df.empty or 'sector' not in df.columns:
        return None

    # Some dataframes might use 'predicted_risk_score' instead of 'risk_score'
    if 'risk_score' not in df.columns and 'predicted_risk_score' in df.columns:
        df['risk_score'] = df['predicted_risk_score']

    sector_avg = df.groupby('sector')['risk_score'].mean().sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(x=sector_avg.index, y=sector_avg.values, palette='coolwarm', ax=ax)
    plt.xticks(rotation=45)
    ax.set_title("Average Risk Score by Sector")
    ax.set_ylabel("Average Risk")

    buffer = BytesIO()
    plt.savefig(buffer, format='png', bbox_inches='tight')
    buffer.seek(0)
    chart = base64.b64encode(buffer.getvalue()).decode('utf-8')
    plt.close(fig)
    return chart
