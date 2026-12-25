"""Settings carried over from the notebook so the package reproduces its results."""

SEED = 42

DATASET = "jpacse/datasets-for-churn-telecom"
TRAIN_FILE = "cell2celltrain.csv"
HOLDOUT_FILE = "cell2cellholdout.csv"
EXPECTED_MD5 = {
    TRAIN_FILE: "4e746027551a40b649677606bd4e80a3",
    HOLDOUT_FILE: "4a1ef2f2f325246e6ff605fae244a56a",
}

# Columns that may be recorded after a customer has already decided to leave (notebook 3.5)
LEAKAGE_COLS = ["RetentionCalls", "RetentionOffersAccepted", "MadeCallToRetentionTeam"]
ONE_HOT_COLS = ["PrizmCode", "Occupation", "MaritalStatus"]
ENGINEERED = ["DroppedCallRate", "RevenuePerMinute", "OverageShare", "CareCallsPerTenureMonth",
              "EquipmentAgeBand", "HandsetNeverUpgraded", "ContractEndWindow"]

# XGBoost settings chosen by randomised search in notebook 3.2 (3-fold PR-AUC 0.4617)
XGB_PARAMS = {"n_estimators": 600, "max_depth": 5, "learning_rate": 0.02, "subsample": 0.85,
              "colsample_bytree": 0.5, "min_child_weight": 5}

# Behaviour columns for segmentation and anomaly detection (notebook 4.1)
SEG_FEATURES = ["MonthlyMinutes", "OverageMinutes", "PercChangeMinutes", "MonthlyRevenue", "TotalRecurringCharge",
                "RevenuePerMinute", "MonthsInService", "CurrentEquipmentDays", "Handsets", "CustomerCareCalls",
                "DroppedCallRate", "CreditRating"]
LOG_FEATURES = ["MonthlyMinutes", "OverageMinutes", "MonthlyRevenue", "TotalRecurringCharge", "RevenuePerMinute",
                "MonthsInService", "CurrentEquipmentDays", "Handsets", "CustomerCareCalls", "DroppedCallRate"]
N_SEGMENTS = 3            # best silhouette for k = 2..10 in notebook 4.2
ANOMALY_SHARE = 0.02      # Isolation Forest flags the most unusual 2%

# Illustrative retention economics (notebook 5.3); replace with real figures
ASSUMPTIONS = {"offer_cost": 30.0, "success_rate": 0.30, "months_retained": 12, "margin": 0.60}

# Cut-offs found in the notebook from out-of-fold predictions. Used when training skips cross-validation.
DEFAULT_THRESHOLDS = {"profit": 0.228, "robust": 0.44}

SEGMENT_ORDER = ["Engaged heavy users", "Light users, ageing handsets", "Dormant payers"]
ACTION_MATRIX = {
    ("Engaged heavy users", "High"): "Personal retention call; loyalty bundle or early handset upgrade",
    ("Engaged heavy users", "Medium"): "Loyalty recognition (priority care, bonus allowance); no price cut",
    ("Engaged heavy users", "Low"): "No offer; watch network quality (dropped calls) for these high-value lines",
    ("Light users, ageing handsets", "High"): "Handset-upgrade offer, timed before months 10-13 of the contract",
    ("Light users, ageing handsets", "Medium"): "Automated upgrade-eligibility SMS or email",
    ("Light users, ageing handsets", "Low"): "No action; rescore monthly",
    ("Dormant payers", "High"): "Proactive call to right-size: move to a cheaper plan that fits actual use",
    ("Dormant payers", "Medium"): "Usage-based plan suggestion by SMS; check the line is still wanted",
    ("Dormant payers", "Low"): "Low-cost usage nudge (tips, app onboarding)",
}
ANOMALY_ACTION = "Manual account review before any automated offer"
