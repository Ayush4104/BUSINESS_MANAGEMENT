# E-Commerce Analytics Projects
### Demand Management | Pricing Strategy | Customer Lifecycle

> Built as part of applied analytics work aligned with e-commerce demand management,
> pricing & promotions strategy, and customer growth — concepts core to platforms like Myntra.

---

## Projects

### 1. `ecommerce_pricing_promotion_analytics.py`
**E-Commerce Pricing & Promotion Analytics Engine**

Models how pricing and promotional decisions drive customer demand, conversion, and revenue at scale.

| What It Does | Business Relevance |
|---|---|
| Price Elasticity of Demand (log-log regression) | Which categories respond most to price cuts? |
| Optimal Discount Finder (profit-maximizing) | What discount maximises margin without killing revenue? |
| Campaign ROI: Sale Events vs Weekends vs Regular | Did the campaign actually work? |
| Discount Sensitivity Curves | At what discount band does conversion peak? |
| Brand × Category Revenue Heatmap | Which brand-category combos drive the most revenue? |
| Daily Revenue Trend with Event Markers | Revenue lift detection around sale events |

**Run:**
```bash
pip install numpy pandas matplotlib scipy
python ecommerce_pricing_promotion_analytics.py
```

**Outputs:**
- `pricing_promotion_dashboard.png` — 9-panel analytics dashboard
- `sales_data.csv` — Raw simulated transactions
- `elasticity_summary.csv` — Category-level elasticity coefficients
- `optimal_discounts.csv` — Per-product optimal discount recommendations
- `campaign_performance.csv` — Campaign KPIs and lift metrics
- `discount_sensitivity.csv` — Conversion & revenue by discount band

---

### 2. `customer_lifecycle_cohort_analytics.py`
**Customer Lifecycle & Cohort Analytics System**

Full customer analytics pipeline — from acquisition cohorts to churn prediction to reactivation targeting.

| What It Does | Business Relevance |
|---|---|
| Monthly Cohort Retention Matrix | Are we retaining the customers we acquired last month? |
| RFM Segmentation (Recency, Frequency, Monetary) | Champion / Loyal / At Risk / Churned classification |
| Customer Lifetime Value (CLV) Estimation | Who is worth re-engaging? How much should we spend? |
| Churn Identification & Reactivation Scoring | Rank churned customers by win-back potential |
| Discount Usage Rate by Segment | Do our Champions actually need discounts? |
| Category Preference by Segment | Personalise storefront/campaigns by customer tier |

**Run:**
```bash
pip install numpy pandas matplotlib
python customer_lifecycle_cohort_analytics.py
```

**Outputs:**
- `customer_lifecycle_dashboard.png` — 8-panel analytics dashboard
- `rfm_segments.csv` — Full RFM scores and CLV per customer
- `reactivation_targets.csv` — Ranked churned customers for win-back
- `cohort_retention_matrix.csv` — Month-by-month retention matrix
- `discount_usage_by_segment.csv` — Discount sensitivity by segment
- `category_preference_by_segment.csv` — Category affinity heatmap

---

## Tech Stack
```
Python 3.9+  |  Pandas  |  NumPy  |  Matplotlib  |  SciPy
```

## Skills Demonstrated
- Customer Behavior Analysis
- Pricing & Promotion Strategy
- Cohort Analysis & Retention Modeling
- RFM Segmentation
- Customer Lifetime Value (CLV)
- Churn & Reactivation Analysis
- Campaign Performance Measurement
- Data-Driven Decision Making

---

*Author: Ayush | IIT Bhilai — B.Tech Mechanical Engineering*
