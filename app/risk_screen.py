"""Score one customer with the saved risk pipeline and apply the offer rule."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "risk_pipeline.joblib"
DATA_PATH = ROOT / "data" / "cleaned" / "customer_features.csv"

CITY_PROVINCE = {
    "Abbottabad": "Khyber Pakhtunkhwa",
    "Faisalabad": "Punjab",
    "Gilgit": "Gilgit-Baltistan",
    "Gujranwala": "Punjab",
    "Hyderabad": "Sindh",
    "Islamabad": "Islamabad",
    "Karachi": "Sindh",
    "Lahore": "Punjab",
    "Mirpur": "AJK",
    "Multan": "Punjab",
    "Peshawar": "Khyber Pakhtunkhwa",
    "Quetta": "Balochistan",
    "Rawalpindi": "Punjab",
    "Sialkot": "Punjab",
    "Sukkur": "Sindh",
}

FACTOR_LABELS = {
    "age": "Age",
    "years_with_bank": "Years with the bank",
    "monthly_income_pkr": "Monthly income",
    "avg_balance": "Average balance",
    "min_balance": "Lowest balance",
    "income_regularity": "Income regularity",
    "n_bill_payments": "Utility bill payments",
    "n_late_fees": "Late fees",
    "n_late_installments": "Late installments",
    "digital_share": "Digital payment share",
    "spending_to_income": "Spending relative to income",
    "debt_burden_ratio": "Debt burden",
    "has_credit_card": "Existing credit card",
    "has_personal_loan": "Existing personal loan",
    "has_car_financing": "Existing car finance",
    "has_home_finance": "Existing home finance",
    "has_term_deposit": "Existing term deposit",
    "gender": "Gender",
    "city": "City",
    "province": "Province",
    "occupation": "Occupation",
    "account_type": "Account type",
    "tax_status": "Tax status",
}


@lru_cache(maxsize=1)
def load_artifact():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "The trained pipeline was not found. Run DS5002_Modeling.ipynb first. "
            f"Looked in {MODEL_PATH}"
        )
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def load_examples():
    """One customer per class that the saved model also places in that class."""
    if not DATA_PATH.exists():
        return {}
    features = pd.read_csv(DATA_PATH)
    artifact = load_artifact()
    columns = artifact["numeric_features"] + artifact["categorical_features"]
    features = features.copy()
    features["_pred"] = artifact["pipeline"].predict(features[columns])
    agreed = features.loc[features["_pred"].eq(features["risk_level"])]
    examples = {}
    for level in ("Low", "Medium", "High"):
        part = agreed.loc[agreed["risk_level"].eq(level)]
        if part.empty:
            part = features.loc[features["_pred"].eq(level)]
        if level == "High":
            late = part.loc[part["n_late_fees"].ge(2)]
            part = late if len(late) else part
        elif level == "Low":
            quiet = part.loc[
                part["n_late_fees"].eq(0) & part["debt_burden_ratio"].eq(0)
            ]
            part = quiet if len(quiet) else part
        elif level == "Medium":
            mid = part.loc[part["debt_burden_ratio"].gt(0) & part["debt_burden_ratio"].lt(0.5)]
            part = mid if len(mid) else part
        distance = (part["monthly_income_pkr"] - part["monthly_income_pkr"].median()).abs()
        examples[level] = part.loc[distance.idxmin()]
    return examples


def original_feature(encoded_name, numeric_features, categorical_features):
    prefix, raw = encoded_name.split("__", 1)
    if prefix == "num":
        return raw
    matches = [col for col in categorical_features if raw.startswith(col + "_")]
    if not matches:
        return raw
    return max(matches, key=len)


def financing_decision(risk, debt_burden, income_regularity):
    """Same offer bands as the modeling notebook."""
    if risk == "High" or debt_burden >= 0.5:
        return "No new financing"
    if risk == "Medium" or debt_burden >= 0.35 or income_regularity < 0.8:
        return "Limited offer only"
    return "Standard offer"


def offer_copy(band, risk):
    if band == "No new financing":
        financing = (
            "Do not offer a credit card, personal loan, car finance or home finance."
        )
    elif band == "Limited offer only":
        financing = (
            "A small credit card or personal loan only, and only if the new installment "
            "keeps total debt service under 50% of income. Do not add home finance on "
            "top of an existing installment."
        )
    else:
        financing = (
            "A credit card and a personal loan can be offered. Car finance only if the "
            "new installment keeps debt service under 50% of income. Home finance only "
            "when income is regular and existing debt is low."
        )
    if risk == "High":
        deposit = (
            "A term deposit can still be offered. It uses the customer's own money and "
            "does not add an installment."
        )
    else:
        deposit = "A term deposit can be offered."
    return financing, deposit


def warning_signs(values, debt_burden):
    signs = []
    if values["income_regularity"] < 0.8:
        signs.append("Income does not arrive in most months.")
    if values["spending_to_income"] > 0.9:
        signs.append("Spending is close to, or above, monthly income.")
    if debt_burden >= 0.5:
        signs.append("Existing installments are already at or above the SBP 50% line.")
    elif debt_burden >= 0.35:
        signs.append("Existing installments already take a large share of income.")
    if values["n_late_fees"] > 0:
        signs.append("The account has been charged a late fee in the last 12 months.")
    if values["n_late_installments"] > 0:
        signs.append("At least one installment was paid on the 15th or later.")
    return signs


def _contributions(pipeline, frame, numeric_features, categorical_features):
    prepared = pipeline.named_steps["prep"].transform(frame)
    model = pipeline.named_steps["model"]
    names = pipeline.named_steps["prep"].get_feature_names_out()
    high_index = list(model.classes_).index("High")
    effects = prepared[0] * model.coef_[high_index]
    grouped = {}
    for name, effect in zip(names, effects):
        column = original_feature(name, numeric_features, categorical_features)
        grouped[column] = grouped.get(column, 0.0) + float(effect)
    return pd.Series(grouped).sort_values(ascending=False)


def assess(values):
    """Return the risk class, class scores, reasons and the offer band.

    `values` uses the model column names, plus monthly_spending_pkr and
    monthly_installment_pkr. Debt burden and spending-to-income are derived.
    """
    income = float(values["monthly_income_pkr"])
    if income <= 0:
        raise ValueError("Monthly income must be greater than zero.")
    spending_ratio = float(values["monthly_spending_pkr"]) / income
    debt_burden = float(values["monthly_installment_pkr"]) / income
    province = CITY_PROVINCE[values["city"]]

    artifact = load_artifact()
    numeric_features = artifact["numeric_features"]
    categorical_features = artifact["categorical_features"]
    row = {
        "age": int(values["age"]),
        "years_with_bank": int(values["years_with_bank"]),
        "monthly_income_pkr": income,
        "avg_balance": float(values["avg_balance"]),
        "min_balance": float(values["min_balance"]),
        "income_regularity": float(values["income_regularity"]),
        "n_bill_payments": int(values["n_bill_payments"]),
        "n_late_fees": int(values["n_late_fees"]),
        "n_late_installments": int(values["n_late_installments"]),
        "digital_share": float(values["digital_share"]),
        "spending_to_income": spending_ratio,
        "debt_burden_ratio": debt_burden,
        "has_credit_card": int(bool(values["has_credit_card"])),
        "has_personal_loan": int(bool(values["has_personal_loan"])),
        "has_car_financing": int(bool(values["has_car_financing"])),
        "has_home_finance": int(bool(values["has_home_finance"])),
        "has_term_deposit": int(bool(values["has_term_deposit"])),
        "gender": values["gender"],
        "city": values["city"],
        "province": province,
        "occupation": values["occupation"],
        "account_type": values["account_type"],
        "tax_status": values["tax_status"],
    }
    frame = pd.DataFrame([row])[numeric_features + categorical_features]
    pipeline = artifact["pipeline"]
    risk = str(pipeline.predict(frame)[0])
    probabilities = pipeline.predict_proba(frame)[0]
    classes = list(pipeline.named_steps["model"].classes_)
    scores = {label: float(prob) for label, prob in zip(classes, probabilities)}

    effects = _contributions(pipeline, frame, numeric_features, categorical_features)
    reasons = [
        (FACTOR_LABELS.get(name, name), float(effect))
        for name, effect in effects.items()
        if effect > 0
    ][:5]

    band = financing_decision(risk, debt_burden, row["income_regularity"])
    financing, deposit = offer_copy(band, risk)
    return {
        "risk": risk,
        "scores": scores,
        "reasons": reasons,
        "offer_band": band,
        "financing": financing,
        "deposit": deposit,
        "warnings": warning_signs(row, debt_burden),
        "debt_burden": debt_burden,
        "spending_to_income": spending_ratio,
        "province": province,
        "model_name": artifact["model_name"],
    }


def example_form_values(row):
    """Map a saved feature row onto the form fields."""
    income = float(row["monthly_income_pkr"])
    return {
        "age": int(row["age"]),
        "gender": str(row["gender"]),
        "city": str(row["city"]),
        "occupation": str(row["occupation"]),
        "years_with_bank": int(row["years_with_bank"]),
        "account_type": str(row["account_type"]),
        "tax_status": str(row["tax_status"]),
        "monthly_income_pkr": income,
        "monthly_spending_pkr": float(row["spending_to_income"]) * income,
        "income_regularity": float(row["income_regularity"]),
        "avg_balance": float(row["avg_balance"]),
        "min_balance": float(row["min_balance"]),
        "monthly_installment_pkr": float(row["debt_burden_ratio"]) * income,
        "n_late_fees": int(row["n_late_fees"]),
        "n_late_installments": int(row["n_late_installments"]),
        "n_bill_payments": int(row["n_bill_payments"]),
        "digital_share": float(row["digital_share"]),
        "has_credit_card": bool(row["has_credit_card"]),
        "has_personal_loan": bool(row["has_personal_loan"]),
        "has_car_financing": bool(row["has_car_financing"]),
        "has_home_finance": bool(row["has_home_finance"]),
        "has_term_deposit": bool(row["has_term_deposit"]),
    }
