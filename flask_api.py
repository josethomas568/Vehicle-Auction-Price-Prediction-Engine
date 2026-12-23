import math
import os

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from flask import Flask, jsonify, request

HERE = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)

print("Loading model and artifacts...")
model = xgb.XGBRegressor()
model.load_model(os.path.join(HERE, "xgb_auction_model.json"))
artifacts = joblib.load(os.path.join(HERE, "model_artifacts.pkl"))
imputer = artifacts['imputer']
expected_columns = list(artifacts['columns'])

# The model has no `year` column, only Vehicle_Age. The training code is not in
# this repo; 2026 is inferred from the artifacts (median age 14, minimum age 12).
# It must stay fixed: using today's date would shift every prediction each year.
REFERENCE_YEAR = 2026

# request field -> one-hot prefix used in training
CATEGORICAL = {'make': 'Make', 'model': 'Model', 'body': 'Body', 'state': 'State',
               'color': 'Color', 'transmission': 'Transmission'}


class BadRequest(ValueError):
    """The caller sent something we can't price."""


def _number(data, name):
    """Return a finite float, or None when the field is absent or null."""
    value = data.get(name)
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise BadRequest(f"'{name}' must be a number")
    if not math.isfinite(value):
        raise BadRequest(f"'{name}' must be a finite number")
    return value


def build_features(data):
    """Turn a request payload into (one-row feature frame, warnings)."""
    row = dict.fromkeys(expected_columns, 0.0)
    warnings = []

    # Already-encoded columns (e.g. "Make_FORD": 1) are accepted as they are.
    for key in data:
        if key in row:
            row[key] = _number(data, key) or 0.0

    # Missing numbers go in as NaN so that the training medians fill them.
    for name, flag in (('condition', 'Condition_Missing'), ('odometer', 'Odometer_Missing')):
        value = _number(data, name)
        row[name] = np.nan if value is None else value
        row[flag] = float(value is None)

    age, year = _number(data, 'Vehicle_Age'), _number(data, 'year')
    if age is None and year is not None:
        age = REFERENCE_YEAR - year
    row['Vehicle_Age'] = np.nan if age is None else age
    if age is None:
        warnings.append("no 'year' given; used the median vehicle age")
    elif age < 12:
        warnings.append("vehicle is newer than the training data (2014 and earlier); "
                        "it is priced like a 2014 vehicle")

    for field, prefix in CATEGORICAL.items():
        value = data.get(field)
        if value is None or not str(value).strip():
            continue
        column = f"{prefix}_{str(value).strip().upper()}"
        if column in row:
            row[column] = 1.0
        elif f"{prefix}_OTHER_VAL" in row:
            row[f"{prefix}_OTHER_VAL"] = 1.0
            warnings.append(f"{field} '{value}' is not a category the model knows; used 'other'")
        else:
            warnings.append(f"{field} '{value}' is not a category the model knows; ignored")

    return pd.DataFrame([row], columns=expected_columns), warnings


@app.route('/', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'error': 'Send a JSON object with the vehicle details'}), 400
    try:
        base_mmr = _number(data, 'mmr')
        if base_mmr is None:
            raise BadRequest('Missing required baseline value: mmr')
        features, warnings = build_features(data)
    except BadRequest as e:
        return jsonify({'error': str(e)}), 400

    try:
        predicted_delta = float(model.predict(imputer.transform(features))[0])
    except Exception:
        app.logger.exception("prediction failed")
        return jsonify({'error': 'Prediction failed'}), 500

    return jsonify({
        'status': 'success',
        'baseline_mmr': round(base_mmr, 2),
        'predicted_markup_discount': round(predicted_delta, 2),
        'final_predicted_price': round(base_mmr + predicted_delta, 2),
        'warnings': warnings,
    })
