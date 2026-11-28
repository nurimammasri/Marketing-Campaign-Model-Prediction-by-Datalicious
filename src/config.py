"""Single source of truth for paths, constants and the trained feature contract.

Every number in this module is taken from the project notebooks so the packaged
pipeline reproduces the modelling decisions made there.
"""

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_DATA_PATH = DATA_DIR / "marketing_campaign.csv"
RAW_DATA_SEP = ";"

PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
MODEL_PATH = MODELS_DIR / "model_rf.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"
SHAP_PATH = MODELS_DIR / "shap_test.npz"
SEGMENTATION_PATH = MODELS_DIR / "segmentation_kmeans.joblib"

METRICS_PATH = REPORTS_DIR / "metrics.json"
COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"

# --------------------------------------------------------------------------- #
# Dataset facts
# --------------------------------------------------------------------------- #
TARGET = "Response"
ID_COL = "ID"

# The dataset was collected by SAS Institute in 2014; every age / tenure
# feature is anchored to that year rather than to "today", otherwise the
# engineered features drift every time the pipeline is re-run.
REFERENCE_YEAR = 2014

# Campaign economics, straight out of the two constant columns of the dataset.
Z_COST_CONTACT = 3   # cost of contacting one customer
Z_REVENUE = 11       # revenue booked when a contacted customer responds

# --------------------------------------------------------------------------- #
# Cleaning rules
# --------------------------------------------------------------------------- #
MARITAL_TO_SINGLE = ["Widow", "Alone", "Absurd", "YOLO"]
MARITAL_TO_MARRIED = ["Together"]
EDUCATION_TO_MASTER = ["2n Cycle"]

# Manual trim, applied to the training split only.
MIN_VALID_YEAR_BIRTH = 1900      # drop rows at or below this birth year
MAX_VALID_INCOME = 666_666       # drop rows at or above this income

# --------------------------------------------------------------------------- #
# Splitting / resampling
# --------------------------------------------------------------------------- #
TEST_SIZE = 0.25
RANDOM_STATE = 42
SMOTE_SAMPLING_STRATEGY = 0.5
SMOTE_RANDOM_STATE = 2
MODEL_RANDOM_STATE = 2

# --------------------------------------------------------------------------- #
# Encoding maps
# --------------------------------------------------------------------------- #
EDUCATION_MAP = {"Basic": 0, "Graduation": 1, "Master": 2, "PhD": 3}
AGE_GROUP_MAP = {"Young Adult": 0, "Adult": 1, "Senior Adult": 2}
INCOME_SEGMENT_MAP = {"Low": 0, "Medium": 1, "High": 2}
MARITAL_CATEGORIES = ["Divorced", "Married", "Single"]

# Recency is bucketed into a 0-4 score in roughly 19-day bands (half a month,
# one month, one and a half months, two months, three months).
RECENCY_BANDS = [19, 39, 59, 79]

# --------------------------------------------------------------------------- #
# Feature contract
# --------------------------------------------------------------------------- #
# The 17 features that survived the notebook's selection funnel (ANOVA
# F-value -> variance threshold -> mutual information -> feature importance ->
# correlation -> VIF / redundancy drop). Order is part of the contract: the
# model was fitted on this exact column order.
FEATURES = [
    "AcceptedCmp1",
    "AcceptedCmp2",
    "AcceptedCmp3",
    "AcceptedCmp4",
    "Age",
    "Education",
    "Income",
    "Lifetime",
    "Married",
    "MntGoldProds",
    "NumCatalogPurchases",
    "NumDealsPurchases",
    "NumWebVisitsMonth",
    "Recency",
    "Recency_sgmt",
    "Teenhome",
    "Total_Cmp",
]

# Continuous features that go through the Yeo-Johnson power transform. The
# remaining features are binary flags or ordinal scores and are passed through
# untouched, matching the `exclude` list used in the notebook.
TRANSFORM_FEATURES = [
    "Age",
    "Income",
    "Lifetime",
    "MntGoldProds",
    "NumCatalogPurchases",
    "NumDealsPurchases",
    "NumWebVisitsMonth",
    "Recency",
]

# Columns fed to the multivariate imputer that fills the 24 missing incomes.
IMPUTER_FEATURES = [
    "Year_Birth",
    "Income",
    "Kidhome",
    "Teenhome",
    "Recency",
    "MntWines",
    "MntFruits",
    "MntMeatProducts",
    "MntFishProducts",
    "MntSweetProducts",
    "MntGoldProds",
    "NumDealsPurchases",
    "NumWebPurchases",
    "NumCatalogPurchases",
    "NumStorePurchases",
    "NumWebVisitsMonth",
]

# Columns the user must supply for a single prediction, before any feature
# engineering. Everything the model needs is derived from these.
RAW_INPUT_FEATURES = [
    "Year_Birth",
    "Education",
    "Marital_Status",
    "Income",
    "Kidhome",
    "Teenhome",
    "Dt_Customer",
    "Recency",
    "MntWines",
    "MntFruits",
    "MntMeatProducts",
    "MntFishProducts",
    "MntSweetProducts",
    "MntGoldProds",
    "NumDealsPurchases",
    "NumWebPurchases",
    "NumCatalogPurchases",
    "NumStorePurchases",
    "NumWebVisitsMonth",
    "AcceptedCmp1",
    "AcceptedCmp2",
    "AcceptedCmp3",
    "AcceptedCmp4",
    "AcceptedCmp5",
    "Complain",
]

PRODUCT_COLS = [
    "MntWines",
    "MntFruits",
    "MntMeatProducts",
    "MntFishProducts",
    "MntSweetProducts",
    "MntGoldProds",
]

PURCHASE_COLS = [
    "NumDealsPurchases",
    "NumWebPurchases",
    "NumCatalogPurchases",
    "NumStorePurchases",
]

CAMPAIGN_COLS = [
    "AcceptedCmp1",
    "AcceptedCmp2",
    "AcceptedCmp3",
    "AcceptedCmp4",
    "AcceptedCmp5",
]
