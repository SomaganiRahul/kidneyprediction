import pandas as pd
import joblib
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Load dataset
df = pd.read_csv("kidney_disease.csv")

# Remove spaces from column names
df.columns = df.columns.str.strip()

# Remove spaces from string values
df = df.apply(lambda x: x.str.strip() if x.dtype == "object" else x)

# Replace '?' with NaN
df.replace('?', pd.NA, inplace=True)

# Fill missing values
imputer = SimpleImputer(strategy='most_frequent')
df = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)

# Convert target column
df["classification"] = df["classification"].replace({
    "ckd": 1,
    "notckd": 0
})

# Encode remaining categorical columns
for col in df.columns:
    if df[col].dtype == object and col != "classification":
        df[col] = pd.factorize(df[col])[0]

# Select numeric features that the web form provides
FEATURES = [
    "age",
    "bp",
    "sg",
    "al",
    "su",
    "bgr",
    "bu",
    "sc",
    "sod",
    "pot",
    "hemo",
]

# Ensure features exist in dataset
X = df[FEATURES].copy()
y = df["classification"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Model
model = XGBClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=4,
    use_label_encoder=False,
    eval_metric='logloss',
    random_state=42
)

# Build a pipeline: imputer -> scaler -> model
pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler()),
    ("model", model),
])

# Train
pipeline.fit(X_train, y_train)

# Save pipeline
joblib.dump(pipeline, "clinical_pipeline.pkl")

print("Clinical pipeline trained and saved to clinical_pipeline.pkl")