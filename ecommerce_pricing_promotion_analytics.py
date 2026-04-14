"""
╔══════════════════════════════════════════════════════════════════╗
║       E-Commerce Pricing & Promotion Analytics Engine           ║
║                                                                  ║
║  Models price elasticity, promotional impact, campaign ROI,     ║
║  optimal discount strategies, and conversion optimization        ║
║  for large-scale e-commerce demand management.                   ║
║                                                                  ║
║  Author : Ayush | IIT Bhilai                                     ║
║  Tools  : Python, Pandas, NumPy, Matplotlib, SciPy              ║
╚══════════════════════════════════════════════════════════════════╝

Key Concepts Demonstrated:
  - Price Elasticity of Demand modeling
  - Promotion impact on conversion & demand
  - Optimal discount computation (profit-maximizing)
  - Campaign ROI analysis (Sale Events vs Weekends vs Regular)
  - Discount sensitivity curves
  - Revenue trend detection around campaign events
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.optimize import minimize_scalar
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# ═══════════════════════════════════════════════════════════════════
# SECTION 1 — SYNTHETIC DATA GENERATION
# ═══════════════════════════════════════════════════════════════════

def generate_product_data(n_products: int = 60, n_days: int = 90) -> pd.DataFrame:
    """
    Generate synthetic daily sales data across fashion categories.
    Simulates realistic demand response to pricing and promotional events.

    Parameters
    ----------
    n_products : int  — Number of unique SKUs
    n_days     : int  — Simulation window in days

    Returns
    -------
    pd.DataFrame with columns:
        product_id, category, brand, day, base_price, discount_pct,
        selling_price, units_sold, views, conversion_rate, revenue,
        is_sale_event, is_weekend, elasticity
    """
    categories = ['Tops', 'Footwear', 'Ethnic Wear', 'Dresses', 'Accessories']
    brands     = ['Brand_A', 'Brand_B', 'Brand_C', 'Brand_D', 'Brand_E']

    records = []

    for prod_id in range(n_products):
        category    = np.random.choice(categories)
        brand       = np.random.choice(brands)
        base_price  = np.random.uniform(299, 3999)
        base_demand = np.random.randint(20, 200)

        # Elasticity: how sensitive this product is to price changes
        # Elastic (< -1): customers very price-sensitive (e.g., basics)
        # Inelastic (> -1): brand-loyal / premium segment
        elasticity = np.random.uniform(-2.5, -0.7)

        for day in range(n_days):
            is_weekend    = (day % 7) in [5, 6]
            is_sale_event = day in [10, 25, 40, 55, 70, 85]  # Periodic sale events

            # Discount logic — sale events get deep discounts
            if is_sale_event:
                discount_pct = np.random.uniform(30, 65)
            elif is_weekend:
                discount_pct = np.random.uniform(10, 25)
            else:
                discount_pct = np.random.uniform(0, 15)

            selling_price = base_price * (1 - discount_pct / 100)

            # Demand Model: Q = Q_base × (P / P_base)^elasticity  + noise
            # This is the standard power-law demand function in economics
            price_ratio = selling_price / base_price
            demand = base_demand * (price_ratio ** elasticity)
            demand = max(0, demand + np.random.normal(0, demand * 0.10))

            # Conversion Rate Model: base rate + lift from discount
            base_conversion    = np.random.uniform(0.02, 0.08)
            conversion_lift    = (discount_pct / 100) * 0.45
            conversion_rate    = min(0.28, base_conversion + conversion_lift
                                     + np.random.normal(0, 0.005))

            views   = int(demand / conversion_rate) if conversion_rate > 0 else 0
            revenue = demand * selling_price

            records.append({
                'product_id'      : f'PROD_{prod_id:03d}',
                'category'        : category,
                'brand'           : brand,
                'day'             : day,
                'base_price'      : round(base_price, 2),
                'discount_pct'    : round(discount_pct, 2),
                'selling_price'   : round(selling_price, 2),
                'units_sold'      : int(demand),
                'views'           : views,
                'conversion_rate' : round(conversion_rate, 4),
                'revenue'         : round(revenue, 2),
                'is_sale_event'   : is_sale_event,
                'is_weekend'      : is_weekend,
                'elasticity'      : elasticity,
            })

    return pd.DataFrame(records)


# ═══════════════════════════════════════════════════════════════════
# SECTION 2 — PRICE ELASTICITY OF DEMAND
# ═══════════════════════════════════════════════════════════════════

def compute_price_elasticity(df: pd.DataFrame) -> pd.DataFrame:
    """
    Estimate price elasticity of demand per category using log-log regression.
    
    Econometric model: log(Q) = α + ε·log(P)
    where ε is the elasticity coefficient.

    Interpretation:
      ε < -1  →  Elastic (price cuts drive significant volume lift)
      ε > -1  →  Inelastic (premium / brand-loyal segment)
    """
    results = []

    for category, grp in df.groupby('category'):
        grp = grp.copy()
        grp['log_price']  = np.log(grp['selling_price'])
        grp['log_demand'] = np.log(grp['units_sold'] + 1)

        std_p = grp['log_price'].std()
        std_q = grp['log_demand'].std()
        corr  = np.corrcoef(grp['log_price'], grp['log_demand'])[0, 1]

        elasticity = (corr * std_q / std_p) if std_p > 0 else 0

        results.append({
            'category'            : category,
            'price_elasticity'    : round(elasticity, 3),
            'avg_conversion_rate' : round(grp['conversion_rate'].mean(), 4),
            'avg_discount_pct'    : round(grp['discount_pct'].mean(), 2),
            'total_revenue'       : round(grp['revenue'].sum(), 2),
            'avg_units_per_day'   : round(grp['units_sold'].mean(), 1),
        })

    return pd.DataFrame(results).sort_values('price_elasticity')


# ═══════════════════════════════════════════════════════════════════
# SECTION 3 — OPTIMAL DISCOUNT FINDER
# ═══════════════════════════════════════════════════════════════════

def find_optimal_discount(base_price: float, base_demand: float,
                           elasticity: float, cost_pct: float = 0.40) -> dict:
    """
    Find the discount % that maximizes gross profit.

    Profit = (Selling Price − Cost) × Demand(Price)
    Subject to: Selling Price > Cost  (margin constraint)

    Uses scipy bounded scalar minimization on −Profit.

    Parameters
    ----------
    base_price  : MRP of product
    base_demand : baseline daily units at full price
    elasticity  : price elasticity coefficient (negative)
    cost_pct    : cost as fraction of base_price (default 40%)
    """
    cost = base_price * cost_pct

    def neg_profit(discount_pct: float) -> float:
        price = base_price * (1 - discount_pct / 100)
        if price <= cost:
            return 0.0
        demand = base_demand * ((price / base_price) ** elasticity)
        return -(price - cost) * demand

    result = minimize_scalar(neg_profit, bounds=(0, 70), method='bounded')
    opt_disc  = result.x
    opt_price = base_price * (1 - opt_disc / 100)
    opt_demand = base_demand * ((opt_price / base_price) ** elasticity)
    opt_profit = (opt_price - cost) * opt_demand

    return {
        'optimal_discount_pct' : round(opt_disc, 2),
        'optimal_price'        : round(opt_price, 2),
        'expected_units'       : int(opt_demand),
        'expected_profit'      : round(opt_profit, 2),
        'margin_pct'           : round(((opt_price - cost) / opt_price) * 100, 1),
    }


def batch_optimal_discounts(df: pd.DataFrame) -> pd.DataFrame:
    """Run optimal discount finder across all unique products."""
    results = []
    product_stats = df.groupby('product_id').agg(
        base_price=('base_price', 'first'),
        base_demand=('units_sold', 'mean'),
        elasticity=('elasticity', 'first'),
        category=('category', 'first'),
    ).reset_index()

    for _, row in product_stats.iterrows():
        opt = find_optimal_discount(row['base_price'], row['base_demand'], row['elasticity'])
        results.append({
            'product_id'           : row['product_id'],
            'category'             : row['category'],
            'base_price'           : row['base_price'],
            **opt
        })

    return pd.DataFrame(results)


# ═══════════════════════════════════════════════════════════════════
# SECTION 4 — CAMPAIGN PERFORMANCE & ROI ANALYSIS
# ═══════════════════════════════════════════════════════════════════

def campaign_performance_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compare KPIs across three period types:
      - Sale Event : platform-level promotional campaigns
      - Weekend    : organic weekend traffic lift
      - Regular    : baseline weekday performance

    Computes conversion lift, demand lift, and revenue contribution.
    """
    df = df.copy()
    df['period_type'] = 'Regular'
    df.loc[df['is_weekend'] & ~df['is_sale_event'], 'period_type'] = 'Weekend'
    df.loc[df['is_sale_event'], 'period_type']                      = 'Sale Event'

    summary = df.groupby('period_type').agg(
        avg_discount_pct  = ('discount_pct',    'mean'),
        avg_conversion    = ('conversion_rate',  'mean'),
        avg_units_sold    = ('units_sold',       'mean'),
        avg_revenue       = ('revenue',          'mean'),
        total_revenue     = ('revenue',          'sum'),
        days_count        = ('day',              'nunique'),
    ).reset_index()

    # Lift metrics relative to Regular baseline
    reg = summary[summary['period_type'] == 'Regular'].iloc[0]
    summary['conversion_lift_%'] = (
        (summary['avg_conversion'] - reg['avg_conversion'])
        / reg['avg_conversion'] * 100
    ).round(2)
    summary['demand_lift_%'] = (
        (summary['avg_units_sold'] - reg['avg_units_sold'])
        / reg['avg_units_sold'] * 100
    ).round(2)
    summary['revenue_lift_%'] = (
        (summary['avg_revenue'] - reg['avg_revenue'])
        / reg['avg_revenue'] * 100
    ).round(2)

    return summary


# ═══════════════════════════════════════════════════════════════════
# SECTION 5 — DISCOUNT SENSITIVITY CURVES
# ═══════════════════════════════════════════════════════════════════

def discount_sensitivity_curve(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bin transactions by discount depth and compute:
      - Average conversion rate per discount band
      - Average units sold per discount band
      - Average revenue per transaction per discount band

    Identifies the "sweet spot" discount range for each category.
    """
    df = df.copy()
    bins   = [0, 10, 20, 30, 40, 50, 60, 100]
    labels = ['0–10%', '10–20%', '20–30%', '30–40%', '40–50%', '50–60%', '60%+']

    df['discount_bin'] = pd.cut(df['discount_pct'], bins=bins, labels=labels)

    overall = df.groupby('discount_bin', observed=True).agg(
        avg_conversion = ('conversion_rate', 'mean'),
        avg_units      = ('units_sold',      'mean'),
        avg_revenue    = ('revenue',         'mean'),
        n_records      = ('units_sold',      'count'),
    ).reset_index()

    by_category = df.groupby(['category', 'discount_bin'], observed=True).agg(
        avg_conversion = ('conversion_rate', 'mean'),
        avg_revenue    = ('revenue',         'mean'),
    ).reset_index()

    return overall, by_category


# ═══════════════════════════════════════════════════════════════════
# SECTION 6 — BRAND × CATEGORY HEATMAP
# ═══════════════════════════════════════════════════════════════════

def brand_category_revenue_heatmap(df: pd.DataFrame) -> pd.DataFrame:
    """Revenue breakdown: Brand × Category pivot table."""
    pivot = df.pivot_table(
        values='revenue',
        index='brand',
        columns='category',
        aggfunc='sum',
        fill_value=0
    ).round(0)
    return pivot


# ═══════════════════════════════════════════════════════════════════
# SECTION 7 — VISUALIZATION DASHBOARD
# ═══════════════════════════════════════════════════════════════════

def plot_dashboard(df, elasticity_df, campaign_df, sensitivity_df,
                   sensitivity_by_cat, brand_heatmap):
    """
    Generate a 9-panel analytics dashboard covering:
      1. Price Elasticity by Category
      2. Avg Conversion Rate by Category
      3. Revenue Share (Pie)
      4. Campaign KPI Comparison
      5. Discount → Conversion Sensitivity
      6. Discount → Revenue Sensitivity
      7. Daily Revenue Trend with Sale Event Markers
      8. Avg Discount % by Category
      9. Brand × Category Revenue Heatmap
    """
    PALETTE = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']
    ACCENT  = '#2C3E50'

    fig = plt.figure(figsize=(20, 16))
    fig.suptitle(
        'E-Commerce Pricing & Promotion Analytics Dashboard',
        fontsize=17, fontweight='bold', color=ACCENT, y=0.99
    )
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.52, wspace=0.38)

    # ── 1: Price Elasticity ────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    colors_elas = [PALETTE[0] if e < -1.5 else PALETTE[2] if e < -1 else PALETTE[3]
                   for e in elasticity_df['price_elasticity']]
    bars = ax1.barh(elasticity_df['category'], elasticity_df['price_elasticity'], color=colors_elas)
    ax1.axvline(0, color='black', linewidth=0.8, linestyle='--')
    ax1.axvline(-1, color='red', linewidth=0.8, linestyle=':', alpha=0.6, label='Elastic threshold')
    ax1.set_title('Price Elasticity by Category', fontweight='bold', color=ACCENT)
    ax1.set_xlabel('Elasticity (ε)')
    ax1.legend(fontsize=7)
    for bar, val in zip(bars, elasticity_df['price_elasticity']):
        ax1.text(val - 0.04 if val < 0 else val + 0.01,
                 bar.get_y() + bar.get_height() / 2,
                 f'{val:.2f}', va='center', fontsize=8)

    # ── 2: Conversion Rate by Category ────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.bar(elasticity_df['category'],
            elasticity_df['avg_conversion_rate'] * 100, color=PALETTE)
    ax2.set_title('Avg Conversion Rate by Category', fontweight='bold', color=ACCENT)
    ax2.set_ylabel('Conversion Rate (%)')
    ax2.tick_params(axis='x', rotation=30)
    for i, v in enumerate(elasticity_df['avg_conversion_rate'] * 100):
        ax2.text(i, v + 0.1, f'{v:.2f}%', ha='center', fontsize=7)

    # ── 3: Revenue Pie ────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.pie(elasticity_df['total_revenue'], labels=elasticity_df['category'],
            autopct='%1.1f%%', colors=PALETTE, startangle=90,
            textprops={'fontsize': 8})
    ax3.set_title('Revenue Share by Category', fontweight='bold', color=ACCENT)

    # ── 4: Campaign KPI Comparison ────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    period_order = ['Regular', 'Weekend', 'Sale Event']
    cam = campaign_df.set_index('period_type').reindex(period_order).reset_index()
    x   = np.arange(len(cam))
    w   = 0.28
    ax4.bar(x - w, cam['avg_conversion'] * 100, w, label='Conversion %', color='#4ECDC4')
    ax4.bar(x,     cam['demand_lift_%'],         w, label='Demand Lift %', color='#FF6B6B')
    ax4.bar(x + w, cam['revenue_lift_%'],        w, label='Revenue Lift %', color='#FFEAA7',
            edgecolor='#aaa')
    ax4.set_title('Campaign KPIs vs Regular Baseline', fontweight='bold', color=ACCENT)
    ax4.set_xticks(x)
    ax4.set_xticklabels(cam['period_type'], fontsize=9)
    ax4.axhline(0, color='black', linewidth=0.5)
    ax4.legend(fontsize=7)

    # ── 5: Discount → Conversion Curve ───────────────────────────
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.plot(range(len(sensitivity_df)), sensitivity_df['avg_conversion'] * 100,
             marker='o', color='#45B7D1', linewidth=2.5, markersize=7)
    ax5.fill_between(range(len(sensitivity_df)),
                     sensitivity_df['avg_conversion'] * 100, alpha=0.15, color='#45B7D1')
    best_conv_idx = sensitivity_df['avg_conversion'].idxmax()
    ax5.axvline(best_conv_idx, color='red', linestyle='--', alpha=0.6,
                label=f"Peak: {sensitivity_df.loc[best_conv_idx, 'discount_bin']}")
    ax5.set_xticks(range(len(sensitivity_df)))
    ax5.set_xticklabels(sensitivity_df['discount_bin'].astype(str), rotation=30, fontsize=8)
    ax5.set_title('Discount Band → Conversion Rate', fontweight='bold', color=ACCENT)
    ax5.set_ylabel('Avg Conversion Rate (%)')
    ax5.legend(fontsize=8)

    # ── 6: Discount → Revenue Curve ──────────────────────────────
    ax6 = fig.add_subplot(gs[1, 2])
    best_rev_idx = sensitivity_df['avg_revenue'].idxmax()
    bar_colors = [PALETTE[0] if i == best_rev_idx else PALETTE[4]
                  for i in range(len(sensitivity_df))]
    ax6.bar(range(len(sensitivity_df)), sensitivity_df['avg_revenue'], color=bar_colors)
    ax6.set_xticks(range(len(sensitivity_df)))
    ax6.set_xticklabels(sensitivity_df['discount_bin'].astype(str), rotation=30, fontsize=8)
    ax6.set_title('Discount Band → Avg Revenue / Transaction (₹)',
                  fontweight='bold', color=ACCENT)
    ax6.set_ylabel('Avg Revenue (₹)')
    best_label = sensitivity_df.loc[best_rev_idx, 'discount_bin']
    ax6.annotate(f'Optimal: {best_label}',
                 xy=(best_rev_idx, sensitivity_df.loc[best_rev_idx, 'avg_revenue']),
                 xytext=(best_rev_idx + 0.5, sensitivity_df['avg_revenue'].max() * 0.95),
                 arrowprops=dict(arrowstyle='->', color='red'), fontsize=8, color='red')

    # ── 7: Daily Revenue Trend ───────────────────────────────────
    ax7 = fig.add_subplot(gs[2, :2])
    daily     = df.groupby('day')['revenue'].sum().reset_index()
    sale_days = df[df['is_sale_event']]['day'].unique()

    ax7.plot(daily['day'], daily['revenue'], color='#45B7D1',
             linewidth=1.5, label='Daily Revenue')
    ax7.fill_between(daily['day'], daily['revenue'], alpha=0.1, color='#45B7D1')
    labeled = False
    for sd in sale_days:
        ax7.axvline(sd, color='red', alpha=0.45, linestyle='--', linewidth=1.2,
                    label='Sale Event' if not labeled else None)
        labeled = True
    ax7.set_title('Daily Revenue Trend with Sale Event Markers', fontweight='bold', color=ACCENT)
    ax7.set_xlabel('Day')
    ax7.set_ylabel('Total Revenue (₹)')
    ax7.legend()

    # ── 8: Brand × Category Heatmap ─────────────────────────────
    ax8 = fig.add_subplot(gs[2, 2])
    im = ax8.imshow(brand_heatmap.values, aspect='auto', cmap='Blues')
    ax8.set_xticks(range(len(brand_heatmap.columns)))
    ax8.set_xticklabels(brand_heatmap.columns, rotation=30, fontsize=7)
    ax8.set_yticks(range(len(brand_heatmap.index)))
    ax8.set_yticklabels(brand_heatmap.index, fontsize=7)
    for i in range(len(brand_heatmap.index)):
        for j in range(len(brand_heatmap.columns)):
            val = brand_heatmap.values[i, j]
            ax8.text(j, i, f'₹{val/1000:.0f}K', ha='center', va='center',
                     fontsize=6, color='white' if val > brand_heatmap.values.max() * 0.6 else 'black')
    ax8.set_title('Brand × Category Revenue Heatmap', fontweight='bold', color=ACCENT)
    plt.colorbar(im, ax=ax8, shrink=0.8)

    plt.savefig('pricing_promotion_dashboard.png', dpi=150, bbox_inches='tight')
    print("  ✓  Dashboard saved → pricing_promotion_dashboard.png")
    plt.show()


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    DIVIDER = "=" * 62

    print(DIVIDER)
    print("   E-Commerce Pricing & Promotion Analytics Engine")
    print(DIVIDER)

    # ── Step 1: Generate Data ─────────────────────────────────────
    print("\n[1/6]  Generating synthetic product sales data …")
    df = generate_product_data(n_products=60, n_days=90)
    print(f"       Records  : {len(df):,}")
    print(f"       Products : {df['product_id'].nunique()} | "
          f"Categories : {df['category'].nunique()} | "
          f"Brands : {df['brand'].nunique()}")

    # ── Step 2: Elasticity ────────────────────────────────────────
    print("\n[2/6]  Computing Price Elasticity by Category …")
    elasticity_df = compute_price_elasticity(df)
    print(elasticity_df[['category', 'price_elasticity',
                          'avg_conversion_rate', 'total_revenue']].to_string(index=False))

    # ── Step 3: Optimal Discounts ─────────────────────────────────
    print("\n[3/6]  Finding Optimal Discount per Product …")
    optimal_df = batch_optimal_discounts(df)
    print("\n  Top 5 Products by Expected Profit at Optimal Discount:")
    print(
        optimal_df.nlargest(5, 'expected_profit')[
            ['product_id', 'category', 'base_price',
             'optimal_discount_pct', 'optimal_price', 'expected_profit']
        ].to_string(index=False)
    )

    # ── Step 4: Campaign Performance ─────────────────────────────
    print("\n[4/6]  Campaign Performance Analysis …")
    campaign_df = campaign_performance_analysis(df)
    print(
        campaign_df[['period_type', 'avg_discount_pct', 'avg_conversion',
                      'demand_lift_%', 'revenue_lift_%', 'total_revenue']
        ].to_string(index=False)
    )

    # ── Step 5: Sensitivity ───────────────────────────────────────
    print("\n[5/6]  Discount Sensitivity Analysis …")
    sensitivity_df, sensitivity_by_cat = discount_sensitivity_curve(df)
    print(sensitivity_df[['discount_bin', 'avg_conversion', 'avg_units', 'avg_revenue']
                         ].to_string(index=False))

    # ── Step 6: Visualize ─────────────────────────────────────────
    print("\n[6/6]  Generating Analytics Dashboard …")
    brand_heatmap = brand_category_revenue_heatmap(df)
    plot_dashboard(df, elasticity_df, campaign_df, sensitivity_df,
                   sensitivity_by_cat, brand_heatmap)

    # ── Save Outputs ──────────────────────────────────────────────
    df.to_csv('sales_data.csv', index=False)
    elasticity_df.to_csv('elasticity_summary.csv', index=False)
    optimal_df.to_csv('optimal_discounts.csv', index=False)
    campaign_df.to_csv('campaign_performance.csv', index=False)
    sensitivity_df.to_csv('discount_sensitivity.csv', index=False)

    print(f"\n  Output CSVs saved: sales_data, elasticity_summary,")
    print(f"                     optimal_discounts, campaign_performance,")
    print(f"                     discount_sensitivity")
    print(f"\n{DIVIDER}")
    print("  Analysis Complete ✓")
    print(DIVIDER)
