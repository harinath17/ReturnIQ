from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template, request
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

app = Flask(__name__)

# Keep dataset.csv in the same project folder as app.py.
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset.csv"

NUMERIC_FEATURES = [
    "Price",
    "Discount",
    "Delivery_Time",
    "Past_Returns",
    "Order_Frequency",
    "Avg_Order_Value",
    "COD_Usage",
]
CATEGORICAL_FEATURES = ["Category", "Payment"]
TARGET = "Returned"

ALLOWED_CATEGORIES = {"Electronics", "Clothing", "Home", "Beauty"}
ALLOWED_PAYMENTS = {"Online", "COD"}


def build_pipeline(classifier):
    """Preprocess numeric/categorical columns without data leakage."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def load_and_train():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {DATASET_PATH.name}. Place it beside app.py."
        )

    data = pd.read_csv(DATASET_PATH)

    required_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET]
    missing = [column for column in required_columns if column not in data.columns]
    if missing:
        raise ValueError(f"dataset.csv is missing columns: {', '.join(missing)}")

    data = data[required_columns].copy()
    data = data.dropna()

    # Ensure numeric columns and target are valid.
    for column in NUMERIC_FEATURES + [TARGET]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna()

    for column in CATEGORICAL_FEATURES:
        data[column] = data[column].astype(str).str.strip()

    data[TARGET] = data[TARGET].astype(int)

    if set(data[TARGET].unique()) != {0, 1}:
        raise ValueError("Returned column must contain both 0 and 1 classes.")

    if len(data) < 10 or data[TARGET].value_counts().min() < 5:
        raise ValueError(
            "The dataset needs at least 10 valid rows and at least 5 examples "
            "for each Returned class to train and compare models reliably."
        )

    X = data[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = data[TARGET]

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, random_state=42, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            random_state=42,
            class_weight="balanced",
        ),
    }

    # Five-fold stratified cross-validation is more useful than a single
    # train/test split for this small sample dataset.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = {}

    for name, classifier in models.items():
        pipeline = build_pipeline(classifier)
        fold_scores = cross_val_score(
            pipeline, X, y, cv=cv, scoring="accuracy"
        )
        scores[name] = float(fold_scores.mean())

    best_name = max(scores, key=scores.get)
    best_model = build_pipeline(models[best_name])
    best_model.fit(X, y)

    return best_model, best_name, scores, len(data)


model, best_model_name, model_scores, training_rows = load_and_train()
print(f"Selected model: {best_model_name}")
print("5-fold cross-validation accuracy:", model_scores)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Read and validate numeric values from the frontend form.
        price = float(request.form["price"])
        discount = float(request.form["discount"])
        delivery = float(request.form["delivery"])
        past = int(request.form["past"])
        order_frequency = int(request.form["freq"])
        average_order_value = float(request.form["avg"])
        cod = int(request.form["cod"])

        category = request.form["category"].strip()
        payment = request.form["payment"].strip()

        if price <= 0 or average_order_value <= 0:
            return jsonify(error="Price and average order value must be greater than 0."), 400
        if not 0 <= discount <= 100:
            return jsonify(error="Discount must be between 0 and 100."), 400
        if not 1 <= delivery <= 30:
            return jsonify(error="Delivery time must be between 1 and 30 days."), 400
        if past < 0 or order_frequency < 1:
            return jsonify(error="Past returns cannot be negative and order frequency must be at least 1."), 400
        if cod not in (0, 1):
            return jsonify(error="COD usage must be 0 or 1."), 400
        if category not in ALLOWED_CATEGORIES:
            return jsonify(error="Please select a valid product category."), 400
        if payment not in ALLOWED_PAYMENTS:
            return jsonify(error="Please select a valid payment method."), 400

        # Keep payment and COD usage consistent if a request is submitted
        # outside the frontend's synchronized controls.
        if (payment == "COD") != (cod == 1):
            return jsonify(error="Payment method and COD usage do not match."), 400

        input_data = pd.DataFrame(
            [
                {
                    "Price": price,
                    "Discount": discount,
                    "Delivery_Time": delivery,
                    "Past_Returns": past,
                    "Order_Frequency": order_frequency,
                    "Avg_Order_Value": average_order_value,
                    "COD_Usage": cod,
                    "Category": category,
                    "Payment": payment,
                }
            ]
        )

        predicted_class = int(model.predict(input_data)[0])
        probabilities = model.predict_proba(input_data)[0]
        positive_class_index = list(model.classes_).index(1)
        probability = float(probabilities[positive_class_index])

        result = "RETURNED" if predicted_class == 1 else "NOT RETURNED"

        # Business-rule risk indicator shown separately from model probability.
        if past > 5 or discount > 50 or cod == 1:
            risk = "HIGH"
        elif past > 2 or discount > 30:
            risk = "MEDIUM"
        else:
            risk = "LOW"

        return jsonify(
            result=result,
            probability=round(probability, 4),
            risk=risk,
            model=best_model_name,
            model_accuracy=round(model_scores[best_model_name], 4),
        )

    except (KeyError, TypeError, ValueError) as error:
        return jsonify(error=f"Invalid or missing form value: {error}"), 400
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify(error="Prediction failed. Check the Flask server log."), 500


if __name__ == "__main__":
    # debug=True is convenient for local development. Turn it off when deploying.
    app.run(host="127.0.0.1", port=5000, debug=True)
