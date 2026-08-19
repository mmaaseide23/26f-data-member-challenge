"""Cleaning, feature building and model for the salary predictor.

Same steps as data_exploration.ipynb, pulled into one file so the notebook and the
Streamlit app can't drift apart. The reasoning behind each choice is in the notebook.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path(__file__).parent / "data" / "survey.csv"

# individual rows dropped for being implausible, see the cleaning section of the notebook
BAD_IDS = [37353, 25269, 13861, 21456, 14240, 10340, 38008, 32038]

MIN_SALARY = 1000          # below this is not a yearly salary anywhere
MIN_CATEGORY_COUNT = 20    # rarer categories get folded into "Other"
N_LANGUAGES = 15           # how many languages become 0/1 columns

AGE_MAP = {
    "18-24 years old": 0,
    "25-34 years old": 1,
    "35-44 years old": 2,
    "45-54 years old": 3,
    "55-64 years old": 4,
    "65 years or older": 5,
}

NUM_COLS = ["WorkExp", "YearsCode", "age_ordinal"]
CAT_COLS = ["EdLevel", "Employment", "Industry", "OrgSize", "ICorPM",
            "RemoteWork", "Country_grouped", "DevType_grouped"]

# missing in these means self employed, not missing data
NOT_APPLICABLE_COLS = ["ICorPM", "RemoteWork", "OrgSize"]
UNKNOWN_COLS = ["EdLevel", "Industry"]


def kept_categories(s, min_count=MIN_CATEGORY_COUNT):
    """The category values common enough to keep as their own column."""
    counts = s.value_counts()
    return set(counts[counts >= min_count].index)


def group_rare(s, min_count=MIN_CATEGORY_COUNT):
    keep = kept_categories(s, min_count)
    return s.where(s.isin(keep), "Other")


def load_clean():
    """Read the survey and apply every row level cleaning decision."""
    clean = pd.read_csv(DATA)
    clean = clean.dropna(subset=["annual_salary_usd"])
    clean = clean[clean["annual_salary_usd"] >= MIN_SALARY]
    clean = clean[~clean["ResponseId"].isin(BAD_IDS)]
    clean = clean.drop(columns=["ResponseId", "Currency"])

    clean["log_salary"] = np.log10(clean["annual_salary_usd"])
    clean["Country_grouped"] = group_rare(clean["Country"])
    clean["DevType_grouped"] = group_rare(clean["DevType"])
    return clean


def top_languages(clean, n=N_LANGUAGES):
    return clean["LanguageHaveWorkedWith"].str.split(";").explode().value_counts().head(n).index.tolist()


def build_features(clean, languages=None):
    """Turn the cleaned frame into the model's input columns."""
    m = clean.copy()
    languages = languages or top_languages(m)

    m["age_ordinal"] = m["Age"].map(AGE_MAP)

    split = m["LanguageHaveWorkedWith"].str.split(";")
    lang_cols = []
    for lang in languages:
        col = "lang_" + lang
        # membership in the split list, not a substring match, or "C" matches C# and C++
        m[col] = split.apply(lambda x: lang in x if isinstance(x, list) else False).astype(int)
        lang_cols.append(col)

    for col in NOT_APPLICABLE_COLS:
        m[col] = m[col].fillna("Not applicable")
    for col in UNKNOWN_COLS:
        m[col] = m[col].fillna("Unknown")

    X = m[NUM_COLS + CAT_COLS + lang_cols]
    y = m["log_salary"]
    return X, y, lang_cols


def make_pipeline(lang_cols):
    preprocess = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ("lang", "passthrough", lang_cols),
    ])
    return Pipeline([
        ("prep", preprocess),
        ("model", HistGradientBoostingRegressor(random_state=0)),
    ])


def train():
    """Fit on everything, and measure the typical error on a held out split.

    The held out split is only used to work out how wide the prediction range should be.
    The model the app uses is fitted on all the data.

    The error band is the 25th to 75th percentile of the held out residuals, in log10
    units. Empirical quantiles rather than a standard deviation, because the residuals
    are skewed and one standard deviation here is a factor of two either way, which is
    true but useless to look at.
    """
    clean = load_clean()
    languages = top_languages(clean)
    X, y, lang_cols = build_features(clean, languages)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    scored = make_pipeline(lang_cols).fit(X_train, y_train)
    residuals = y_test - scored.predict(X_test)
    error_band = (float(np.quantile(residuals, 0.25)), float(np.quantile(residuals, 0.75)))

    model = make_pipeline(lang_cols).fit(X, y)
    return model, clean, languages, lang_cols, error_band


def row_from_inputs(answers, clean, languages, lang_cols):
    """Build the single row the model expects out of the form answers."""
    countries = kept_categories(clean["Country"])
    devtypes = kept_categories(clean["DevType"])

    row = {
        "WorkExp": answers["WorkExp"],
        "YearsCode": answers["YearsCode"],
        "age_ordinal": AGE_MAP.get(answers["Age"]),
        "EdLevel": answers["EdLevel"],
        "Employment": answers["Employment"],
        "Industry": answers["Industry"],
        "OrgSize": answers["OrgSize"],
        "ICorPM": answers["ICorPM"],
        "RemoteWork": answers["RemoteWork"],
        "Country_grouped": answers["Country"] if answers["Country"] in countries else "Other",
        "DevType_grouped": answers["DevType"] if answers["DevType"] in devtypes else "Other",
    }
    for lang, col in zip(languages, lang_cols):
        row[col] = int(lang in answers["languages"])

    return pd.DataFrame([row])[NUM_COLS + CAT_COLS + lang_cols]
