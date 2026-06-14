"""
Digital Lending: Synthetic Dataset Generator
Consulting & Analytics Club — IIT Guwahati | Summer Projects '26
Problem: Portfolio Optimization for Emerging-Market Digital Lender

Generates 5,000 loan accounts with realistic correlations:
  - Lower income tiers → higher default probability
  - Weaker credit tiers → elevated delinquency and DPD
  - Faster/cheaper acquisition channels (Digital Ad, Telesales) → carry higher risk
  - Gig/Unemployed borrowers → amplified stress signals
  - BNPL product type → highest default rate, lowest ticket size
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)
N = 5000

# ─────────────────────────────────────────────────────────────
# 1. HELPER UTILITIES
# ─────────────────────────────────────────────────────────────

def weighted_choice(options, weights, size):
    """Draw samples from options with given weights."""
    return np.random.choice(options, size=size, p=weights)


def clip01(arr):
    return np.clip(arr, 0, 1)


# ─────────────────────────────────────────────────────────────
# 2. CUSTOMER PROFILE
# ─────────────────────────────────────────────────────────────

geography = weighted_choice(
    ["Urban", "Semi-Urban", "Rural"],
    [0.50, 0.35, 0.15], N
)

income_tier = weighted_choice(
    ["High", "Mid", "Low"],
    [0.25, 0.45, 0.30], N
)

# Employment type correlated with income tier
emp_map = {
    "High": weighted_choice(["Salaried", "Self-Employed", "Gig", "Unemployed"], [0.65, 0.28, 0.05, 0.02], N),
    "Mid":  weighted_choice(["Salaried", "Self-Employed", "Gig", "Unemployed"], [0.50, 0.30, 0.15, 0.05], N),
    "Low":  weighted_choice(["Salaried", "Self-Employed", "Gig", "Unemployed"], [0.30, 0.25, 0.30, 0.15], N),
}
employment_type = np.where(
    income_tier == "High", emp_map["High"],
    np.where(income_tier == "Mid", emp_map["Mid"], emp_map["Low"])
)

# Credit tier (bureau proxy) correlated with income + employment
def assign_credit_tier(income, emp):
    if income == "High" and emp == "Salaried":
        return weighted_choice(["Prime", "Near-Prime", "Subprime"], [0.70, 0.25, 0.05], 1)[0]
    elif income == "High":
        return weighted_choice(["Prime", "Near-Prime", "Subprime"], [0.55, 0.35, 0.10], 1)[0]
    elif income == "Mid" and emp == "Salaried":
        return weighted_choice(["Prime", "Near-Prime", "Subprime"], [0.40, 0.45, 0.15], 1)[0]
    elif income == "Mid":
        return weighted_choice(["Prime", "Near-Prime", "Subprime"], [0.25, 0.45, 0.30], 1)[0]
    elif income == "Low" and emp in ("Gig", "Unemployed"):
        return weighted_choice(["Prime", "Near-Prime", "Subprime"], [0.05, 0.30, 0.65], 1)[0]
    else:  # Low income, Salaried/Self-Employed
        return weighted_choice(["Prime", "Near-Prime", "Subprime"], [0.15, 0.40, 0.45], 1)[0]

credit_tier = np.array([
    assign_credit_tier(inc, emp)
    for inc, emp in zip(income_tier, employment_type)
])

# Income proxy (monthly, INR): realistic ranges by tier
income_proxy_map = {
    "High": np.random.randint(80_000, 350_000, N),
    "Mid":  np.random.randint(30_000, 80_000, N),
    "Low":  np.random.randint(8_000, 30_000, N),
}
income_proxy = np.where(
    income_tier == "High", income_proxy_map["High"],
    np.where(income_tier == "Mid", income_proxy_map["Mid"], income_proxy_map["Low"])
)

# ─────────────────────────────────────────────────────────────
# 3. LOAN & PRODUCT
# ─────────────────────────────────────────────────────────────

product_type = weighted_choice(
    ["Personal_Loan", "BNPL", "SME_Working_Capital"],
    [0.55, 0.30, 0.15], N
)

# Loan amount correlated with product type and income
def assign_loan_amount(prod, inc_tier):
    if prod == "BNPL":
        return np.random.randint(2_000, 50_000)
    elif prod == "SME_Working_Capital":
        return np.random.randint(100_000, 2_000_000)
    else:  # Personal Loan
        if inc_tier == "High":   return np.random.randint(200_000, 1_500_000)
        elif inc_tier == "Mid":  return np.random.randint(50_000, 500_000)
        else:                    return np.random.randint(10_000, 150_000)

loan_amount = np.array([
    assign_loan_amount(p, i)
    for p, i in zip(product_type, income_tier)
])

# Tenure correlated with product type
tenure_map = {
    "BNPL": np.random.choice([1, 3, 6, 9], N),
    "Personal_Loan": np.random.choice([12, 18, 24, 36, 48, 60], N),
    "SME_Working_Capital": np.random.choice([6, 12, 18, 24], N),
}
tenure_months = np.where(
    product_type == "BNPL", tenure_map["BNPL"],
    np.where(product_type == "Personal_Loan", tenure_map["Personal_Loan"], tenure_map["SME_Working_Capital"])
)

# Interest rate: risk-based pricing (higher for riskier profiles)
base_rate = {"Prime": 12.0, "Near-Prime": 18.0, "Subprime": 26.0}
income_premium = {"High": -2.0, "Mid": 0.0, "Low": 3.5}
emp_premium = {"Salaried": -1.0, "Self-Employed": 1.5, "Gig": 3.0, "Unemployed": 5.0}

interest_rate = np.array([
    round(
        base_rate[ct] + income_premium[it] + emp_premium[et]
        + np.random.uniform(-1.5, 1.5),
        2
    )
    for ct, it, et in zip(credit_tier, income_tier, employment_type)
])
interest_rate = np.clip(interest_rate, 8.0, 42.0)

# Origination risk grade (A=best, D=worst) derived from credit tier + income
def grade(ct, it):
    score = {"Prime": 3, "Near-Prime": 2, "Subprime": 1}[ct] \
          + {"High": 2, "Mid": 1, "Low": 0}[it]
    return {5: "A", 4: "A", 3: "B", 2: "C", 1: "D", 0: "D"}[score]

origination_risk_grade = np.array([
    grade(ct, it) for ct, it in zip(credit_tier, income_tier)
])

# Acquisition channel (with risk annotation)
# Organic / Referral = lower risk; Digital Ad / Telesales = higher risk; DSA = moderate
acquisition_channel = weighted_choice(
    ["Organic", "Referral", "DSA", "Digital_Ad", "Telesales"],
    [0.20, 0.25, 0.20, 0.22, 0.13], N
)

# Cost of acquisition (INR)
coa_map = {
    "Organic":     np.random.randint(100, 500, N),
    "Referral":    np.random.randint(200, 800, N),
    "DSA":         np.random.randint(1000, 3500, N),
    "Digital_Ad":  np.random.randint(400, 1500, N),
    "Telesales":   np.random.randint(600, 2000, N),
}
cost_of_acquisition = np.array([
    coa_map[ch][i] for i, ch in enumerate(acquisition_channel)
])

# Origination date (spread over 3 years, 2021–2023)
start_date = datetime(2021, 1, 1)
end_date   = datetime(2023, 12, 31)
date_range_days = (end_date - start_date).days
origination_date = np.array([
    (start_date + timedelta(days=int(d))).strftime("%Y-%m-%d")
    for d in np.random.randint(0, date_range_days, N)
])
cohort = np.array([d[:7] for d in origination_date])  # YYYY-MM

# ─────────────────────────────────────────────────────────────
# 4. CORE RISK SCORE (latent variable driving outcomes)
# ─────────────────────────────────────────────────────────────
# Higher score → higher default probability

credit_risk_base = {
    "Prime": 0.08, "Near-Prime": 0.22, "Subprime": 0.42
}
income_add = {"High": -0.05, "Mid": 0.00, "Low": 0.12}
emp_add    = {"Salaried": -0.04, "Self-Employed": 0.02, "Gig": 0.10, "Unemployed": 0.18}
channel_add = {
    "Organic": -0.03, "Referral": -0.02, "DSA": 0.01,
    "Digital_Ad": 0.06, "Telesales": 0.05
}
product_add = {"Personal_Loan": 0.00, "BNPL": 0.08, "SME_Working_Capital": 0.04}

latent_risk = np.array([
    credit_risk_base[ct] + income_add[it] + emp_add[et]
    + channel_add[ch] + product_add[pt] + np.random.normal(0, 0.04)
    for ct, it, et, ch, pt in zip(
        credit_tier, income_tier, employment_type,
        acquisition_channel, product_type
    )
])
latent_risk = clip01(latent_risk)

# ─────────────────────────────────────────────────────────────
# 5. REPAYMENT BEHAVIOR
# ─────────────────────────────────────────────────────────────

default_indicator = (np.random.random(N) < latent_risk).astype(int)

# Days Past Due: non-defaulters can still be slightly late
days_past_due = np.where(
    default_indicator == 1,
    np.random.choice(
        [31, 45, 60, 90, 120, 150, 180],
        N, p=[0.15, 0.20, 0.20, 0.20, 0.12, 0.08, 0.05]
    ),
    np.random.choice(
        [0, 0, 0, 1, 7, 15, 30],
        N, p=[0.55, 0.15, 0.10, 0.08, 0.06, 0.04, 0.02]
    )
)

# Delinquency status derived from DPD
def dpd_to_status(dpd):
    if dpd == 0:          return "Current"
    elif dpd <= 30:       return "SMA-0"
    elif dpd <= 60:       return "SMA-1"
    elif dpd <= 90:       return "SMA-2"
    elif dpd <= 180:      return "NPA-Substandard"
    else:                 return "NPA-Doubtful"

delinquency_status = np.array([dpd_to_status(d) for d in days_past_due])

# Partial payments: stressed accounts make partial rather than full payments
partial_payment_rate = clip01(latent_risk * 0.9 + np.random.normal(0, 0.05, N))
num_partial_payments = np.random.binomial(
    n=np.minimum(tenure_months, 12),
    p=partial_payment_rate
)
# Ensure defaulters have at least some partial payments
num_partial_payments = np.where(
    default_indicator == 1,
    np.maximum(num_partial_payments, np.random.randint(1, 4, N)),
    num_partial_payments
)

# ─────────────────────────────────────────────────────────────
# 6. BEHAVIORAL SIGNALS
# ─────────────────────────────────────────────────────────────

# Balance volatility (0–1 scale; higher = more volatile cash flows)
balance_volatility = clip01(
    latent_risk * 0.7 + np.random.beta(2, 5, N) * 0.3
)

# Cash flow consistency score (0–100; higher = more stable)
cash_flow_consistency_score = np.round(
    100 - (balance_volatility * 60) - (np.random.beta(2, 6, N) * 20)
    + np.random.normal(0, 4, N), 1
)
cash_flow_consistency_score = np.clip(cash_flow_consistency_score, 0, 100)

# Spending shock flag: sudden large outflow (proxy for financial stress event)
shock_prob = clip01(latent_risk * 0.6 + 0.05)
spending_shock_flag = (np.random.random(N) < shock_prob).astype(int)

# ─────────────────────────────────────────────────────────────
# 7. OUTCOMES & VALUE PROXY
# ─────────────────────────────────────────────────────────────

# EMI (simplified flat-rate estimate)
monthly_interest = interest_rate / 100 / 12
emi = np.where(
    tenure_months > 0,
    (loan_amount * monthly_interest) / (1 - (1 + monthly_interest) ** (-tenure_months)),
    0
)
emi = np.round(emi, 2)

# Lifetime value proxy (interest revenue collected before default or full repayment)
payments_made = np.where(
    default_indicator == 1,
    np.round(days_past_due / 30).astype(int),  # months before default
    tenure_months                               # full repayment
)
payments_made = np.clip(payments_made, 0, tenure_months)
revenue_proxy = np.round(emi * payments_made, 2)

# Loss Given Default (LGD proxy)
outstanding_at_default = np.where(
    default_indicator == 1,
    np.round(loan_amount * (1 - payments_made / tenure_months), 2),
    0
)

# ─────────────────────────────────────────────────────────────
# 8. EARLY WARNING SIGNAL FLAGS
# ─────────────────────────────────────────────────────────────
# These encode the EWS framework into the dataset itself

ews_level_1 = (
    (days_past_due.astype(int) > 0) & (days_past_due.astype(int) <= 15)
    | (num_partial_payments >= 1)
).astype(int)

ews_level_2 = (
    ((days_past_due.astype(int) > 15) & (days_past_due.astype(int) <= 30))
    | (num_partial_payments >= 3)
    | (balance_volatility > 0.65)
).astype(int)

ews_level_3 = (
    (days_past_due.astype(int) > 30)
    | (spending_shock_flag == 1)
    | ((num_partial_payments >= 5) & (cash_flow_consistency_score < 40))
).astype(int)

# Composite EWS Score (0 = no signal, 3 = critical)
ews_composite_score = ews_level_1 + ews_level_2 + ews_level_3

# ─────────────────────────────────────────────────────────────
# 9. ASSEMBLE DATAFRAME
# ─────────────────────────────────────────────────────────────

df = pd.DataFrame({
    # Identifiers
    "customer_id":              [f"CUST{str(i+1).zfill(5)}" for i in range(N)],
    "loan_id":                  [f"LOAN{str(i+1).zfill(5)}" for i in range(N)],
    "origination_date":         origination_date,
    "cohort_month":             cohort,

    # Customer Profile
    "geography":                geography,
    "income_tier":              income_tier,
    "income_proxy_monthly_inr": income_proxy,
    "employment_type":          employment_type,
    "credit_tier":              credit_tier,

    # Loan & Product
    "product_type":             product_type,
    "loan_amount_inr":          loan_amount,
    "tenure_months":            tenure_months,
    "interest_rate_pct":        interest_rate,
    "emi_inr":                  emi,
    "origination_risk_grade":   origination_risk_grade,

    # Acquisition
    "acquisition_channel":      acquisition_channel,
    "cost_of_acquisition_inr":  cost_of_acquisition,

    # Repayment Behavior
    "days_past_due":            days_past_due,
    "delinquency_status":       delinquency_status,
    "num_partial_payments":     num_partial_payments,
    "default_indicator":        default_indicator,

    # Behavioral Signals
    "balance_volatility_score": np.round(balance_volatility, 4),
    "cash_flow_consistency_score": cash_flow_consistency_score,
    "spending_shock_flag":      spending_shock_flag,

    # Outcomes
    "payments_made_count":      payments_made,
    "revenue_proxy_inr":        revenue_proxy,
    "outstanding_at_default_inr": outstanding_at_default,

    # Early Warning Signals
    "ews_level_1_flag":         ews_level_1,
    "ews_level_2_flag":         ews_level_2,
    "ews_level_3_flag":         ews_level_3,
    "ews_composite_score":      ews_composite_score,

    # Internal latent risk (keep for validation, remove before submission)
    "latent_risk_score":        np.round(latent_risk, 4),
})

# ─────────────────────────────────────────────────────────────
# 10. VALIDATION REPORT
# ─────────────────────────────────────────────────────────────

print("=" * 60)
print("  SYNTHETIC DATASET VALIDATION REPORT")
print("=" * 60)
print(f"\n  Total Records        : {len(df):,}")
print(f"  Columns              : {len(df.columns)}")
print(f"\n{'─'*60}")

print("\n  [1] DEFAULT RATE BY CREDIT TIER")
print(df.groupby("credit_tier")["default_indicator"].agg(
    Count="count", Defaults="sum",
    Default_Rate=lambda x: f"{x.mean()*100:.1f}%"
).to_string())

print("\n\n  [2] DEFAULT RATE BY INCOME TIER")
print(df.groupby("income_tier")["default_indicator"].agg(
    Count="count", Defaults="sum",
    Default_Rate=lambda x: f"{x.mean()*100:.1f}%"
).to_string())

print("\n\n  [3] DEFAULT RATE BY ACQUISITION CHANNEL")
print(df.groupby("acquisition_channel")["default_indicator"].agg(
    Count="count", Defaults="sum",
    Default_Rate=lambda x: f"{x.mean()*100:.1f}%"
).sort_values("Default_Rate", ascending=False).to_string())

print("\n\n  [4] DEFAULT RATE BY PRODUCT TYPE")
print(df.groupby("product_type")["default_indicator"].agg(
    Count="count", Defaults="sum",
    Default_Rate=lambda x: f"{x.mean()*100:.1f}%"
).to_string())

print("\n\n  [5] EWS COVERAGE")
print(f"  EWS Level 1 triggered : {ews_level_1.sum():,} ({ews_level_1.mean()*100:.1f}%)")
print(f"  EWS Level 2 triggered : {ews_level_2.sum():,} ({ews_level_2.mean()*100:.1f}%)")
print(f"  EWS Level 3 triggered : {ews_level_3.sum():,} ({ews_level_3.mean()*100:.1f}%)")

print("\n\n  [6] PORTFOLIO OVERVIEW")
print(f"  Total Loan Book (INR) : {df['loan_amount_inr'].sum():>15,.0f}")
print(f"  Avg Loan Size  (INR)  : {df['loan_amount_inr'].mean():>15,.0f}")
print(f"  Total Defaults (INR)  : {df['outstanding_at_default_inr'].sum():>15,.0f}")
overall_default = df["default_indicator"].mean()
print(f"  Overall Default Rate  : {overall_default*100:.2f}%")

print("\n" + "=" * 60)
print("  Dataset generation COMPLETE")
print("=" * 60)

# ─────────────────────────────────────────────────────────────
# 11. EXPORT
# ─────────────────────────────────────────────────────────────

output_path = "digital_lending_synthetic_dataset.csv"
df.to_csv(output_path, index=False)
print(f"\n  Saved → {output_path}")
print(f"  Shape : {df.shape}\n")
