"""
╔══════════════════════════════════════════════════════════════════╗
║         Customer Lifecycle & Cohort Analytics System            ║
║                                                                  ║
║  Performs cohort retention analysis, RFM customer segmentation, ║
║  Customer Lifetime Value estimation, churn identification, and  ║
║  reactivation targeting for e-commerce demand management.        ║
║                                                                  ║
║  Author : Ayush | IIT Bhilai                                     ║
║  Tools  : Python, Pandas, NumPy, Matplotlib                     ║
╚══════════════════════════════════════════════════════════════════╝

Key Concepts Demonstrated:
  - Monthly Cohort Retention Matrix (heatmap)
  - RFM (Recency, Frequency, Monetary) Segmentation
  - Customer Lifetime Value (CLV) Estimation
  - Churn Identification & Scoring
  - Reactivation Candidate Targeting
  - Discount Usage Analysis across Segments
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# ═══════════════════════════════════════════════════════════════════
# SECTION 1 — SYNTHETIC TRANSACTION DATA
# ═══════════════════════════════════════════════════════════════════

def generate_customer_transactions(n_customers: int = 1200,
                                   n_days: int = 365) -> pd.DataFrame:
    """
    Generate realistic e-commerce customer transaction history.

    Customer segments are modelled with distinct purchase behaviors:
      Champion       — frequent, high-value, recent purchasers
      Loyal          — consistent buyers, moderate value
      Potential      — growing segment, a few orders
      At Risk        — previously active, slowing down
      Churned        — haven't purchased in months
      New Customer   — just joined, first 1–2 orders

    Parameters
    ----------
    n_customers : int  — Total simulated customers
    n_days      : int  — History window in days

    Returns
    -------
    pd.DataFrame with:
        customer_id, segment_actual, order_date, order_value,
        discount_used, category, cohort_month, order_month
    """
    start_date = datetime(2024, 1, 1)
    categories = ['Tops', 'Footwear', 'Ethnic Wear', 'Dresses', 'Accessories']

    SEGMENTS = {
        # segment: (population_share, avg_orders, avg_order_value, active_window_fraction)
        'Champion'     : (0.10, 14, 1800, 1.00),
        'Loyal'        : (0.20,  8, 1000, 1.00),
        'Potential'    : (0.25,  4,  650, 0.85),
        'At Risk'      : (0.20,  3,  450, 0.55),
        'Churned'      : (0.15,  2,  320, 0.30),
        'New Customer' : (0.10,  2,  550, 1.00),   # recent, within last quarter
    }

    records      = []
    customer_seq = 1

    for segment, (share, avg_orders, avg_value, active_frac) in SEGMENTS.items():
        n_seg    = int(n_customers * share)
        max_day  = int(n_days * active_frac)

        for _ in range(n_seg):
            n_orders = max(1, int(np.random.poisson(avg_orders)))
            n_orders = min(n_orders, max_day)

            # New customers acquire in the last 90 days
            if segment == 'New Customer':
                pool_start = n_days - 90
                order_days = sorted(
                    np.random.choice(range(pool_start, n_days), size=n_orders, replace=False)
                )
            else:
                order_days = sorted(
                    np.random.choice(max_day, size=n_orders, replace=False)
                )

            for day in order_days:
                value         = max(99.0, np.random.normal(avg_value, avg_value * 0.28))
                discount_used = np.random.choice([True, False], p=[0.42, 0.58])
                category      = np.random.choice(categories, p=[0.25, 0.20, 0.22, 0.18, 0.15])

                records.append({
                    'customer_id'    : f'CUST_{customer_seq:04d}',
                    'segment_actual' : segment,
                    'order_date'     : start_date + timedelta(days=int(day)),
                    'order_value'    : round(value, 2),
                    'discount_used'  : discount_used,
                    'category'       : category,
                })

            customer_seq += 1

    df = pd.DataFrame(records)
    df['order_date']   = pd.to_datetime(df['order_date'])
    df['cohort_month'] = (df.groupby('customer_id')['order_date']
                            .transform('min')
                            .dt.to_period('M'))
    df['order_month']  = df['order_date'].dt.to_period('M')
    return df


# ═══════════════════════════════════════════════════════════════════
# SECTION 2 — COHORT RETENTION MATRIX
# ═══════════════════════════════════════════════════════════════════

def cohort_retention_analysis(df: pd.DataFrame):
    """
    Build a monthly cohort retention matrix.

    Each row  = acquisition cohort (month of first purchase)
    Each col  = months since acquisition (M+0, M+1, …)
    Cell value = % of cohort still active in that month

    Also computes:
      - Average retention curve across all cohorts
      - Month-over-month retention drop rate
    """
    dfr = df.copy()
    dfr['cohort_month'] = dfr['cohort_month'].astype(str)
    dfr['order_month']  = dfr['order_month'].astype(str)

    grouped = (dfr.groupby(['cohort_month', 'order_month'])['customer_id']
                  .nunique()
                  .reset_index())
    grouped.columns = ['cohort_month', 'order_month', 'customers']

    grouped['cohort_dt'] = pd.to_datetime(grouped['cohort_month'])
    grouped['order_dt']  = pd.to_datetime(grouped['order_month'])
    grouped['period']    = (
        (grouped['order_dt'].dt.year  - grouped['cohort_dt'].dt.year)  * 12 +
        (grouped['order_dt'].dt.month - grouped['cohort_dt'].dt.month)
    )

    pivot        = grouped.pivot_table(index='cohort_month', columns='period', values='customers')
    cohort_sizes = pivot.iloc[:, 0]
    retention    = (pivot.divide(cohort_sizes, axis=0) * 100).round(1)

    # Average retention curve
    avg_retention = retention.mean(axis=0).round(1)

    return retention, cohort_sizes, avg_retention


# ═══════════════════════════════════════════════════════════════════
# SECTION 3 — RFM SEGMENTATION
# ═══════════════════════════════════════════════════════════════════

def rfm_segmentation(df: pd.DataFrame,
                     reference_date: datetime = None) -> pd.DataFrame:
    """
    Compute RFM (Recency, Frequency, Monetary) metrics and assign segments.

    Scoring:
      R — days since last purchase (lower = better → score 5)
      F — number of orders (higher = better → score 5)
      M — total spend (higher = better → score 5)

    Segment Rules:
      Champion         R≥4, F≥4, M≥4
      Loyal            R≥3, F≥3
      Potential Loyalist R≥3, F≤2
      At Risk          R≤2, F≥3
      Churned          R=1, F=1
      Need Attention   all others
    """
    if reference_date is None:
        reference_date = df['order_date'].max() + timedelta(days=1)

    rfm = df.groupby('customer_id').agg(
        recency   = ('order_date',  lambda x: (reference_date - x.max()).days),
        frequency = ('order_date',  'count'),
        monetary  = ('order_value', 'sum'),
    ).reset_index()

    # Quintile scoring
    rfm['R_score'] = pd.qcut(rfm['recency'],
                              q=5, labels=[5, 4, 3, 2, 1]).astype(int)
    rfm['F_score'] = pd.qcut(rfm['frequency'].rank(method='first'),
                              q=5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm['M_score'] = pd.qcut(rfm['monetary'],
                              q=5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm['RFM_score'] = rfm['R_score'] + rfm['F_score'] + rfm['M_score']

    def assign_segment(row: pd.Series) -> str:
        r, f, m = row['R_score'], row['F_score'], row['M_score']
        if r >= 4 and f >= 4 and m >= 4:   return 'Champion'
        elif r >= 3 and f >= 3:             return 'Loyal'
        elif r >= 3 and f <= 2:             return 'Potential Loyalist'
        elif r <= 2 and f >= 3:             return 'At Risk'
        elif r == 1 and f == 1:             return 'Churned'
        else:                               return 'Need Attention'

    rfm['segment'] = rfm.apply(assign_segment, axis=1)
    return rfm


# ═══════════════════════════════════════════════════════════════════
# SECTION 4 — CUSTOMER LIFETIME VALUE (CLV)
# ═══════════════════════════════════════════════════════════════════

def compute_clv(rfm_df: pd.DataFrame,
                avg_margin: float = 0.35,
                monthly_discount_rate: float = 0.008) -> pd.DataFrame:
    """
    Estimate Customer Lifetime Value using the BG/NBD-inspired simplified formula:

        CLV = (Margin × AOV × Monthly_Freq) × (Retention / (1 + d - Retention))

    where:
      AOV       = average order value
      d         = monthly discount rate (cost of capital)
      Retention = 1 − estimated monthly churn rate

    Churn rate is estimated from Recency score:
      R=5 → ~5% monthly churn (loyal champions)
      R=1 → ~80% monthly churn (about to be lost)
    """
    rfm_df = rfm_df.copy()
    rfm_df['monthly_freq']    = rfm_df['frequency'] / 12
    rfm_df['avg_order_value'] = rfm_df['monetary'] / rfm_df['frequency']

    churn_map = {5: 0.05, 4: 0.15, 3: 0.30, 2: 0.55, 1: 0.80}
    rfm_df['churn_rate']     = rfm_df['R_score'].map(churn_map)
    rfm_df['retention_rate'] = 1 - rfm_df['churn_rate']

    d = monthly_discount_rate
    rfm_df['CLV'] = (
        avg_margin *
        rfm_df['avg_order_value'] *
        rfm_df['monthly_freq'] *
        (rfm_df['retention_rate'] / (1 + d - rfm_df['retention_rate']))
    ).clip(lower=0).round(2)

    return rfm_df


# ═══════════════════════════════════════════════════════════════════
# SECTION 5 — CHURN IDENTIFICATION & REACTIVATION SCORING
# ═══════════════════════════════════════════════════════════════════

def churn_and_reactivation_analysis(rfm_df: pd.DataFrame,
                                    churn_threshold_days: int = 90):
    """
    Identify churned customers and rank by reactivation potential.

    Reactivation Score prioritises:
      50% Monetary Score  — high spenders worth winning back
      30% Frequency Score — habitual buyers easier to re-engage
      20% Inverse Recency — recently churned still remember the brand

    Returns the ranked reactivation list and a summary dict.
    """
    churned = rfm_df[rfm_df['recency'] > churn_threshold_days].copy()

    churned['reactivation_score'] = (
        churned['M_score'] * 0.50 +
        churned['F_score'] * 0.30 +
        (5 - churned['R_score']) * 0.20
    ).round(3)

    churned = churned.sort_values('reactivation_score', ascending=False)

    summary = {
        'total_churned'          : len(churned),
        'high_value_churned'     : int((churned['monetary'] > churned['monetary'].median()).sum()),
        'avg_churned_spend'      : round(churned['monetary'].mean(), 2),
        'max_reactivation_score' : churned['reactivation_score'].max(),
        'top_targets'            : churned.head(10)[[
            'customer_id', 'recency', 'frequency',
            'monetary', 'segment', 'reactivation_score'
        ]],
    }
    return churned, summary


# ═══════════════════════════════════════════════════════════════════
# SECTION 6 — DISCOUNT USAGE ANALYSIS BY SEGMENT
# ═══════════════════════════════════════════════════════════════════

def discount_usage_by_segment(df: pd.DataFrame,
                               rfm_df: pd.DataFrame) -> pd.DataFrame:
    """
    Join transaction data with RFM segments to analyse
    how discount sensitivity varies across customer segments.
    """
    merged = df.merge(rfm_df[['customer_id', 'segment']], on='customer_id', how='left')
    analysis = merged.groupby('segment').agg(
        discount_usage_rate = ('discount_used', 'mean'),
        avg_order_value_disc = ('order_value', lambda x:
            x[merged.loc[x.index, 'discount_used']].mean() if
            merged.loc[x.index, 'discount_used'].any() else 0),
        avg_order_value_full = ('order_value', lambda x:
            x[~merged.loc[x.index, 'discount_used']].mean() if
            (~merged.loc[x.index, 'discount_used']).any() else 0),
        total_orders = ('order_value', 'count'),
    ).reset_index()

    analysis['discount_usage_rate'] = (analysis['discount_usage_rate'] * 100).round(1)
    analysis['avg_order_value_disc'] = analysis['avg_order_value_disc'].round(2)
    analysis['avg_order_value_full'] = analysis['avg_order_value_full'].round(2)
    return analysis


# ═══════════════════════════════════════════════════════════════════
# SECTION 7 — CATEGORY PREFERENCE BY SEGMENT
# ═══════════════════════════════════════════════════════════════════

def category_preference_by_segment(df: pd.DataFrame,
                                    rfm_df: pd.DataFrame) -> pd.DataFrame:
    """Which categories do Champions & Loyal customers buy most?"""
    merged = df.merge(rfm_df[['customer_id', 'segment']], on='customer_id', how='left')
    pivot = merged.groupby(['segment', 'category'])['order_value'].sum().unstack(fill_value=0)
    pivot_pct = pivot.div(pivot.sum(axis=1), axis=0).round(3) * 100
    return pivot_pct


# ═══════════════════════════════════════════════════════════════════
# SECTION 8 — VISUALIZATION DASHBOARD
# ═══════════════════════════════════════════════════════════════════

SEG_COLORS = {
    'Champion'          : '#27AE60',
    'Loyal'             : '#2980B9',
    'Potential Loyalist': '#F39C12',
    'At Risk'           : '#E67E22',
    'Churned'           : '#E74C3C',
    'Need Attention'    : '#8E44AD',
}

def plot_dashboard(df, retention_matrix, avg_retention, rfm_df,
                   churned_df, discount_analysis, cat_pref):
    """
    9-panel Customer Lifecycle Analytics Dashboard:
      1. Cohort Retention Heatmap
      2. Average Retention Curve
      3. RFM Segment Distribution (Pie)
      4. Avg Total Spend by Segment
      5. CLV by Segment
      6. Recency Distribution & Churn Threshold
      7. Monthly Revenue & Order Volume
      8. Discount Usage Rate by Segment
      9. Top Reactivation Targets
    """
    ACCENT = '#2C3E50'
    fig = plt.figure(figsize=(22, 17))
    fig.suptitle('Customer Lifecycle & Cohort Analytics Dashboard',
                 fontsize=17, fontweight='bold', color=ACCENT, y=0.995)
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.52, wspace=0.38)

    # ── 1: Cohort Retention Heatmap ───────────────────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    ret_data = retention_matrix.iloc[:, :9].fillna(0)
    im = ax1.imshow(ret_data.values, aspect='auto', cmap='YlGn', vmin=0, vmax=100)
    ax1.set_xticks(range(len(ret_data.columns)))
    ax1.set_xticklabels([f'M+{c}' for c in ret_data.columns], fontsize=8)
    ax1.set_yticks(range(len(ret_data.index)))
    ax1.set_yticklabels(ret_data.index, fontsize=7)
    for i in range(len(ret_data.index)):
        for j in range(len(ret_data.columns)):
            v = ret_data.values[i, j]
            if v > 0:
                ax1.text(j, i, f'{v:.0f}%', ha='center', va='center',
                         fontsize=6,
                         color='white' if v > 60 else 'black')
    plt.colorbar(im, ax=ax1, shrink=0.75, label='Retention %')
    ax1.set_title('Monthly Cohort Retention Matrix', fontweight='bold', color=ACCENT)
    ax1.set_xlabel('Months Since First Purchase')
    ax1.set_ylabel('Acquisition Cohort')

    # ── 2: Average Retention Curve ────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    months = avg_retention.index[:9]
    values = avg_retention.values[:9]
    ax2.plot(months, values, marker='o', color='#27AE60', linewidth=2.5, markersize=7)
    ax2.fill_between(months, values, alpha=0.15, color='#27AE60')
    for x, y in zip(months, values):
        ax2.text(x, y + 1.5, f'{y:.0f}%', ha='center', fontsize=7)
    ax2.set_title('Avg Retention Curve\n(All Cohorts)', fontweight='bold', color=ACCENT)
    ax2.set_xlabel('Month Since Acquisition')
    ax2.set_ylabel('Avg Retention (%)')
    ax2.set_ylim(0, 115)

    # ── 3: RFM Segment Pie ────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    seg_counts = rfm_df['segment'].value_counts()
    colors_pie  = [SEG_COLORS.get(s, '#95a5a6') for s in seg_counts.index]
    ax3.pie(seg_counts.values, labels=seg_counts.index, autopct='%1.1f%%',
            colors=colors_pie, startangle=90,
            textprops={'fontsize': 7})
    ax3.set_title('Customer Segments (RFM)', fontweight='bold', color=ACCENT)

    # ── 4: Avg Spend by Segment ────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    seg_spend = rfm_df.groupby('segment')['monetary'].mean().sort_values(ascending=False)
    bar_colors = [SEG_COLORS.get(s, '#95a5a6') for s in seg_spend.index]
    bars = ax4.bar(range(len(seg_spend)), seg_spend.values, color=bar_colors)
    ax4.set_xticks(range(len(seg_spend)))
    ax4.set_xticklabels(seg_spend.index, rotation=30, ha='right', fontsize=7)
    ax4.set_title('Avg Total Spend by Segment (₹)', fontweight='bold', color=ACCENT)
    ax4.set_ylabel('Avg Spend (₹)')
    for bar, val in zip(bars, seg_spend.values):
        ax4.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 50, f'₹{val:.0f}',
                 ha='center', fontsize=7)

    # ── 5: CLV by Segment ─────────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 2])
    seg_clv = rfm_df.groupby('segment')['CLV'].mean().sort_values(ascending=False)
    colors_clv = [SEG_COLORS.get(s, '#95a5a6') for s in seg_clv.index]
    ax5.barh(range(len(seg_clv)), seg_clv.values, color=colors_clv)
    ax5.set_yticks(range(len(seg_clv)))
    ax5.set_yticklabels(seg_clv.index, fontsize=8)
    ax5.set_title('Avg CLV by Segment (₹)', fontweight='bold', color=ACCENT)
    ax5.set_xlabel('Estimated Customer Lifetime Value (₹)')
    for i, val in enumerate(seg_clv.values):
        ax5.text(val + 20, i, f'₹{val:.0f}', va='center', fontsize=7)

    # ── 6: Recency Distribution ───────────────────────────────────
    ax6 = fig.add_subplot(gs[2, 0])
    ax6.hist(rfm_df['recency'], bins=35, color='#3498DB',
             edgecolor='white', alpha=0.85)
    ax6.axvline(90, color='red', linestyle='--', linewidth=1.5,
                label='Churn Threshold (90d)')
    churned_count = (rfm_df['recency'] > 90).sum()
    ax6.text(95, ax6.get_ylim()[1] * 0.85,
             f'{churned_count} churned\ncustomers', fontsize=8, color='red')
    ax6.set_title('Customer Recency Distribution', fontweight='bold', color=ACCENT)
    ax6.set_xlabel('Days Since Last Purchase')
    ax6.set_ylabel('No. of Customers')
    ax6.legend(fontsize=8)

    # ── 7: Monthly Revenue & Orders ───────────────────────────────
    ax7 = fig.add_subplot(gs[2, 1])
    df2 = df.copy()
    df2['month'] = df2['order_date'].dt.to_period('M').astype(str)
    monthly = df2.groupby('month').agg(
        revenue=('order_value', 'sum'),
        orders =('order_value', 'count')
    ).reset_index()
    ax7b = ax7.twinx()
    ax7.bar(range(len(monthly)), monthly['revenue'],
            alpha=0.55, color='#3498DB', label='Revenue (₹)')
    ax7b.plot(range(len(monthly)), monthly['orders'],
              color='#E74C3C', marker='o', linewidth=2,
              markersize=5, label='Orders')
    ax7.set_xticks(range(len(monthly)))
    ax7.set_xticklabels(monthly['month'], rotation=45, fontsize=7)
    ax7.set_title('Monthly Revenue & Order Volume', fontweight='bold', color=ACCENT)
    ax7.set_ylabel('Revenue (₹)', color='#3498DB')
    ax7b.set_ylabel('Order Count', color='#E74C3C')
    ax7.legend(loc='upper left', fontsize=7)
    ax7b.legend(loc='upper right', fontsize=7)

    # ── 8: Discount Usage by Segment ─────────────────────────────
    ax8 = fig.add_subplot(gs[2, 2])
    disc_colors = [SEG_COLORS.get(s, '#95a5a6') for s in discount_analysis['segment']]
    bars8 = ax8.barh(discount_analysis['segment'],
                     discount_analysis['discount_usage_rate'], color=disc_colors)
    ax8.set_title('Discount Usage Rate by Segment (%)',
                  fontweight='bold', color=ACCENT)
    ax8.set_xlabel('% of Orders Using Discounts')
    for bar, val in zip(bars8, discount_analysis['discount_usage_rate']):
        ax8.text(val + 0.5, bar.get_y() + bar.get_height() / 2,
                 f'{val:.1f}%', va='center', fontsize=7)

    plt.savefig('customer_lifecycle_dashboard.png', dpi=150, bbox_inches='tight')
    print("  ✓  Dashboard saved → customer_lifecycle_dashboard.png")
    plt.show()


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    DIVIDER = "=" * 62

    print(DIVIDER)
    print("   Customer Lifecycle & Cohort Analytics System")
    print(DIVIDER)

    # ── Step 1: Generate Data ─────────────────────────────────────
    print("\n[1/7]  Generating customer transaction data …")
    df = generate_customer_transactions(n_customers=1200, n_days=365)
    print(f"       Transactions  : {len(df):,}")
    print(f"       Customers     : {df['customer_id'].nunique():,}")
    print(f"       Date Range    : {df['order_date'].min().date()} → "
          f"{df['order_date'].max().date()}")

    # ── Step 2: Cohort Retention ──────────────────────────────────
    print("\n[2/7]  Cohort Retention Analysis …")
    retention_matrix, cohort_sizes, avg_retention = cohort_retention_analysis(df)
    print(f"       Cohorts Identified    : {len(retention_matrix)}")
    print(f"       Avg M+1 Retention     : {avg_retention.get(1, float('nan')):.1f}%")
    print(f"       Avg M+3 Retention     : {avg_retention.get(3, float('nan')):.1f}%")
    print(f"       Avg M+6 Retention     : {avg_retention.get(6, float('nan')):.1f}%")

    # ── Step 3: RFM Segmentation ──────────────────────────────────
    print("\n[3/7]  RFM Segmentation …")
    rfm_df = rfm_segmentation(df)
    seg_dist = rfm_df['segment'].value_counts()
    for seg, cnt in seg_dist.items():
        pct = cnt / len(rfm_df) * 100
        print(f"       {seg:<22s}: {cnt:4d} customers ({pct:.1f}%)")

    # ── Step 4: CLV Estimation ────────────────────────────────────
    print("\n[4/7]  Customer Lifetime Value Estimation …")
    rfm_df = compute_clv(rfm_df)
    clv_summary = rfm_df.groupby('segment')['CLV'].mean().sort_values(ascending=False)
    for seg, clv in clv_summary.items():
        print(f"       {seg:<22s}: ₹{clv:,.2f}")

    # ── Step 5: Churn & Reactivation ─────────────────────────────
    print("\n[5/7]  Churn Identification & Reactivation Analysis …")
    churned_df, churn_summary = churn_and_reactivation_analysis(rfm_df)
    print(f"       Total Churned        : {churn_summary['total_churned']}")
    print(f"       High-Value Churned   : {churn_summary['high_value_churned']}")
    print(f"       Avg Churned Spend    : ₹{churn_summary['avg_churned_spend']:,}")
    print("\n       Top 10 Reactivation Targets:")
    print(churn_summary['top_targets'].to_string(index=False))

    # ── Step 6: Discount Usage ────────────────────────────────────
    print("\n[6/7]  Discount Usage Analysis by Segment …")
    discount_analysis = discount_usage_by_segment(df, rfm_df)
    print(discount_analysis[['segment', 'discount_usage_rate',
                              'avg_order_value_disc', 'avg_order_value_full']
                            ].to_string(index=False))

    # ── Step 7: Visualize ─────────────────────────────────────────
    print("\n[7/7]  Generating Dashboard …")
    cat_pref = category_preference_by_segment(df, rfm_df)
    plot_dashboard(df, retention_matrix, avg_retention, rfm_df,
                   churned_df, discount_analysis, cat_pref)

    # ── Save Outputs ──────────────────────────────────────────────
    rfm_df.to_csv('rfm_segments.csv', index=False)
    churned_df.to_csv('reactivation_targets.csv', index=False)
    retention_matrix.to_csv('cohort_retention_matrix.csv')
    discount_analysis.to_csv('discount_usage_by_segment.csv', index=False)
    cat_pref.to_csv('category_preference_by_segment.csv')

    print(f"\n  Output CSVs saved: rfm_segments, reactivation_targets,")
    print(f"                     cohort_retention_matrix, discount_usage,")
    print(f"                     category_preference_by_segment")
    print(f"\n{DIVIDER}")
    print("  Analysis Complete ✓")
    print(DIVIDER)
