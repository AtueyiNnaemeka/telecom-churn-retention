"""Synthetic data with the same 58 columns and value formats as cell2celltrain.csv."""

import numpy as np
import pandas as pd
import pytest

FAST_PARAMS = {"n_estimators": 30, "max_depth": 3}

YES_NO = ["ChildrenInHH", "HandsetRefurbished", "HandsetWebCapable", "TruckOwner", "RVOwner", "BuysViaMailOrder",
          "RespondsToMailOffers", "OptOutMailings", "NonUSTravel", "OwnsComputer", "HasCreditCard",
          "NewCellphoneUser", "NotNewCellphoneUser", "OwnsMotorcycle", "MadeCallToRetentionTeam"]
CALL_COLS = ["DirectorAssistedCalls", "RoamingCalls", "DroppedCalls", "BlockedCalls", "UnansweredCalls",
             "CustomerCareCalls", "ThreewayCalls", "ReceivedCalls", "OutboundCalls", "InboundCalls",
             "PeakCallsInOut", "OffPeakCallsInOut", "DroppedBlockedCalls", "CallForwardingCalls", "CallWaitingCalls"]


def make_cell2cell(n=900, seed=0):
    rng = np.random.default_rng(seed)
    equip = rng.integers(10, 1500, n).astype(float)
    minutes = rng.gamma(1.5, 300, n).round()
    months = rng.integers(6, 60, n)
    df = pd.DataFrame({
        "CustomerID": np.arange(3000002, 3000002 + n),
        "MonthlyRevenue": rng.gamma(2, 25, n).round(2),
        "MonthlyMinutes": minutes,
        "TotalRecurringCharge": rng.integers(10, 120, n).astype(float),
        "OverageMinutes": rng.poisson(20, n).astype(float),
        "PercChangeMinutes": rng.normal(-10, 200, n).round(),
        "PercChangeRevenues": rng.normal(-1, 30, n).round(),
        "MonthsInService": months,
        "UniqueSubs": rng.integers(1, 4, n),
        "ActiveSubs": rng.integers(1, 3, n),
        "ServiceArea": rng.choice(["SEAPOR503", "NYCBRO917", "LAXSFN818", "DALDAL214", "ATLATL404"], n),
        "Handsets": rng.integers(1, 5, n).astype(float),
        "HandsetModels": rng.integers(1, 4, n).astype(float),
        "CurrentEquipmentDays": equip,
        "AgeHH1": rng.choice([0, 25, 35, 45, 55, 70], n).astype(float),
        "AgeHH2": rng.choice([0, 30, 50], n).astype(float),
        "Homeownership": rng.choice(["Known", "Unknown"], n),
        "RetentionCalls": rng.integers(0, 3, n),
        "RetentionOffersAccepted": rng.integers(0, 2, n),
        "ReferralsMadeBySubscriber": rng.integers(0, 3, n),
        "IncomeGroup": rng.integers(0, 10, n),
        "AdjustmentsToCreditRating": rng.integers(0, 3, n),
        "HandsetPrice": rng.choice(["Unknown", "10", "30", "80", "150"], n),
        "CreditRating": rng.choice(["1-Highest", "2-High", "3-Good", "4-Medium", "5-Low", "6-VeryLow", "7-Lowest"], n),
        "PrizmCode": rng.choice(["Suburban", "Town", "Rural", "Other"], n),
        "Occupation": rng.choice(["Professional", "Crafts", "Other", "Clerical", "Retired"], n),
        "MaritalStatus": rng.choice(["Yes", "No", "Unknown"], n),
    })
    for c in CALL_COLS:
        df[c] = rng.gamma(1.0, 5.0, n).round(1)
    for c in YES_NO:
        df[c] = rng.choice(["Yes", "No"], n)
    # Real data quirks: a missing billing block, a few impossible negatives
    billing = ["MonthlyRevenue", "MonthlyMinutes", "TotalRecurringCharge"]
    df.loc[df.sample(frac=0.02, random_state=seed).index, billing] = np.nan
    df.loc[df.sample(n=5, random_state=seed + 1).index, "MonthlyRevenue"] = -5.0
    # Churn linked to old handsets and low use, so a model has something to learn
    logit = -1.2 + 1.5 * (equip > 700) + 1.0 * (minutes < 100) + rng.normal(0, 0.5, n)
    df["Churn"] = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "Yes", "No")
    return df


@pytest.fixture(scope="session")
def cell2cell():
    return make_cell2cell()


@pytest.fixture(scope="session")
def bundle(cell2cell):
    from churn.model import train_bundle

    return train_bundle(cell2cell, params=FAST_PARAMS, cv_thresholds=True, n_splits=3)
