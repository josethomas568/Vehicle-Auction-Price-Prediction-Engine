import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import flask_api  # noqa: E402

CAR = {"year": 2012, "condition": 3.5, "odometer": 60000, "mmr": 18500,
       "make": "Ford", "model": "F-150"}


@pytest.fixture
def post():
    client = flask_api.app.test_client()
    return lambda payload: client.post('/predict', json=payload)


def features(payload):
    return flask_api.build_features(payload)[0].iloc[0]


def test_year_reaches_the_model(post):
    assert features({**CAR, "year": 2012})["Vehicle_Age"] == 14
    new, old = (post({**CAR, "year": y}).json["final_predicted_price"] for y in (2012, 1996))
    assert new != old


def test_plain_and_encoded_categories_match(post):
    encoded = {k: v for k, v in CAR.items() if k not in ("make", "model")}
    encoded.update({"Make_FORD": 1, "Model_F-150": 1})
    assert features(CAR).equals(features(encoded))


def test_missing_numbers_use_the_medians_not_zero(post):
    f = features({"mmr": 18500})
    assert f[["condition", "odometer", "Vehicle_Age"]].isna().all()
    assert f["Odometer_Missing"] == f["Condition_Missing"] == 1
    r = post({k: v for k, v in CAR.items() if k != "odometer"})
    assert r.status_code == 200


def test_missing_values_are_encoded_as_in_training():
    f = features({**CAR, "odometer": 0})
    assert f["Odometer_Missing"] == 1
    assert f["Body_NAN"] == f["Transmission_NAN"] == 1
    assert f["Model_NAN"] == 0


def test_2015_is_inside_the_training_range(post):
    assert post({**CAR, "year": 2015}).json["warnings"] == []


def test_unknown_make_and_new_car_are_reported(post):
    r = post({**CAR, "make": "Rivian", "year": 2024})
    assert r.status_code == 200 and len(r.json["warnings"]) == 2


@pytest.mark.parametrize("payload", [
    {}, [1], "text", {"mmr": "abc"}, {"mmr": None}, {**CAR, "odometer": "many"},
    {**CAR, "mmr": "nan"},
])
def test_bad_input_is_a_400(post, payload):
    assert post(payload).status_code == 400
