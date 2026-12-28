# Vehicle auction price prediction

What will a used car sell for at a wholesale auction? This project predicts the price from the car's details and its market value, and serves the model as a REST API.

**Result:** a typical error (RMSE) of $1,475 with XGBoost, against $5,085 for a linear model with the same target.

| Model | Target | RMSE |
|---|---|---|
| Linear regression | Price | $5,778 |
| Linear regression | Price minus market value | $5,085 |
| **XGBoost** | **Price minus market value** | **$1,475** |

## The main idea

Auctions already have a market value for each car, the Manheim Market Report (MMR). It is so close to the sale price that a model can lean on it and learn little about the car itself.

So the model predicts the difference instead:

```
target = selling price - MMR
```

It learns how condition, mileage, age, make, body, color and state move a car above or below the market. The API then adds the MMR back to give a price. The model uses 88 features and was trained on more than 500,000 auction records.

## Run the API

The trained model is in this repository. It was saved with scikit-learn 1.6.1 and fails to load correctly in newer versions, so install that version.

```bash
pip install flask pandas numpy xgboost joblib "scikit-learn==1.6.1"
flask --app flask_api run --port 5000
```

```python
import requests

car = {
    "mmr": 18500,           # market value, required
    "Vehicle_Age": 3,       # years
    "odometer": 35000,      # miles
    "condition": 4.5,       # 1 to 5
    "Make_FORD": 1,
    "Model_F-150": 1,
    "Body_SUPERCREW": 1,
    "Transmission_AUTOMATIC": 1,
}
print(requests.post("http://localhost:5000/predict", json=car).json())
# final_predicted_price: 18543.66
```

Use the exact feature names. The API ignores a name that it does not know, such as `year`, without an error.

The `Dockerfile` builds the same service for Google Cloud Run.

## Limits

- The table does not include the simplest baseline, which is the MMR alone. That comparison would show how much the model really adds.
- The training notebook is not in this repository, so the scores cannot be reproduced from here.
- `requirements.txt` does not fix the library versions yet.
