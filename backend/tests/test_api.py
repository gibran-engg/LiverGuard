import json
import logging

import numpy as np

from conftest import png_bytes, synthetic_scan

BLOOD = dict(albumin=dict(value=42, unit="g/L"), alp=dict(value=66), alt=dict(value=23), ast=dict(value=25),
             bilirubin=dict(value=7))


def assert_error_shape(r, status, code):
    assert r.status_code == status, r.text
    err = r.json()["error"]
    assert err["code"] == code and err["message"]
    return err


# ---- meta --------------------------------------------------------------------------------------------------------
def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    assert r.json()["models"]["blood"]["available"] is True
    assert r.json()["models"]["ultrasound"]["available"] is True
    assert "X-Request-ID" in r.headers


def test_health_reports_unavailable_models(client_no_models):
    m = client_no_models.get("/api/health").json()["models"]
    assert m["blood"]["available"] is False and m["blood"]["reason"]
    assert m["ultrasound"]["available"] is False


def test_models_endpoint(client):
    d = client.get("/api/models").json()
    assert "not a medical device" in d["disclaimer"]
    assert d["blood_inputs"]["albumin"]["canonical_unit"] == "g/L" and "g/dL" in d["blood_inputs"]["albumin"]["units"]
    assert set(d["ultrasound_input_kinds"]) == {"raw_scan", "preprocessed_224"}
    assert d["models"]["fusion"]["method"] == "rule_based_consistency"


def test_openapi_docs(client):
    assert client.get("/openapi.json").status_code == 200


# ---- blood -------------------------------------------------------------------------------------------------------
def test_blood_ok(client):
    r = client.post("/api/predict/blood", json=BLOOD)
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "ok" and d["predicted_class"] in d["class_scores"]
    assert d["score_type"] == "uncalibrated_model_score"


def test_blood_out_of_range_422(client):
    err = assert_error_shape(client.post("/api/predict/blood", json={**BLOOD, "alt": {"value": 99999}}), 422,
                             "invalid_input")
    assert err["details"][0]["field"] == "alt" and err["details"][0]["code"] == "outside_technical_range"


def test_blood_schema_error_does_not_echo_values(client):
    r = client.post("/api/predict/blood", json={**BLOOD, "alt": {"value": "secret-ish-string"}})
    err = assert_error_shape(r, 422, "invalid_request")
    assert "secret-ish-string" not in r.text and err["details"]


def test_blood_unknown_unit_422(client):
    assert_error_shape(client.post("/api/predict/blood", json={**BLOOD, "alt": {"value": 3, "unit": "mg"}}), 422,
                       "invalid_input")


def test_blood_model_unavailable_503(client_no_models):
    assert_error_shape(client_no_models.post("/api/predict/blood", json=BLOOD), 503, "model_unavailable")


# ---- ultrasound --------------------------------------------------------------------------------------------------
def test_ultrasound_ok(client, scan_png):
    r = client.post("/api/predict/ultrasound", files={"file": ("scan.png", scan_png, "image/png")})
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "ok" and r.json()["metadata"]["input_kind"] == "raw_scan"


def test_ultrasound_preprocessed_kind(client):
    img = png_bytes(np.random.default_rng(0).integers(20, 200, (224, 224), dtype=np.uint8))
    r = client.post("/api/predict/ultrasound", files={"file": ("x.png", img, "image/png")},
                    data={"input_kind": "preprocessed_224"})
    assert r.status_code == 200 and r.json()["metadata"]["input_kind"] == "preprocessed_224"


def test_ultrasound_bad_input_kind(client, scan_png):
    r = client.post("/api/predict/ultrasound", files={"file": ("scan.png", scan_png, "image/png")},
                    data={"input_kind": "whatever"})
    assert_error_shape(r, 422, "invalid_request")


def test_ultrasound_garbage_file(client):
    err = assert_error_shape(client.post("/api/predict/ultrasound", files={"file": ("x.png", b"nope", "image/png")}),
                             422, "invalid_input")
    assert err["details"][0]["code"] == "undecodable_image"


def test_ultrasound_content_type_is_not_trusted(client, scan_png):
    # a real PNG labelled as text is fine: the bytes are checked, not the declared type
    r = client.post("/api/predict/ultrasound", files={"file": ("scan.txt", scan_png, "text/plain")})
    assert r.status_code == 200


def test_ultrasound_file_over_limit(mock_blood_artifact, mock_us_artifact):
    # body passes the request-size guard (limit + 256 KB margin) but the file itself exceeds the upload limit
    from backend.tests.conftest import make_client
    with make_client(mock_blood_artifact, mock_us_artifact, max_upload_bytes=1000) as c:
        r = c.post("/api/predict/ultrasound", files={"file": ("scan.png", b"\0" * 5000, "image/png")})
        err = assert_error_shape(r, 422, "invalid_input")
        assert err["details"][0]["code"] == "file_too_large"


def test_request_body_limit_413(mock_blood_artifact, mock_us_artifact):
    from backend.tests.conftest import make_client
    with make_client(mock_blood_artifact, mock_us_artifact, max_upload_bytes=10) as c:
        r = c.post("/api/predict/ultrasound", files={"file": ("x.bin", b"\0" * 400_000, "image/png")})
        assert_error_shape(r, 413, "request_too_large")


def test_ultrasound_unavailable_503(client_no_models, scan_png):
    r = client_no_models.post("/api/predict/ultrasound", files={"file": ("scan.png", scan_png, "image/png")})
    assert_error_shape(r, 503, "model_unavailable")


# ---- combined ----------------------------------------------------------------------------------------------------
def test_combined_both(client, scan_png):
    r = client.post("/api/predict/combined", data={"blood": json.dumps(BLOOD)},
                    files={"file": ("scan.png", scan_png, "image/png")})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["blood"]["status"] == "ok" and d["ultrasound"]["status"] == "ok"
    assert d["consistency"]["combined_class"] is None
    assert d["consistency"]["status"] in ("consistent", "disagreement", "not_directly_comparable")
    assert "not a medical device" in d["disclaimer"]


def test_combined_blood_only(client):
    d = client.post("/api/predict/combined", data={"blood": json.dumps(BLOOD)}).json()
    assert d["ultrasound"]["status"] == "not_provided" and d["consistency"]["status"] == "single_modality"


def test_combined_one_modality_fails(client):
    d = client.post("/api/predict/combined", data={"blood": json.dumps(BLOOD)},
                    files={"file": ("scan.png", b"garbage", "image/png")}).json()
    assert d["blood"]["status"] == "ok" and d["ultrasound"]["status"] == "rejected_input"
    assert any(f["code"] == "ultrasound_rejected_input" for f in d["consistency"]["flags"])


def test_combined_with_models_missing(client_no_models, scan_png):
    r = client_no_models.post("/api/predict/combined", data={"blood": json.dumps(BLOOD)},
                              files={"file": ("scan.png", scan_png, "image/png")})
    assert r.status_code == 200
    d = r.json()
    assert d["blood"]["status"] == "unavailable" and d["ultrasound"]["status"] == "unavailable"
    assert d["consistency"]["status"] == "no_valid_prediction"


def test_combined_nothing(client):
    assert_error_shape(client.post("/api/predict/combined", data={}), 422, "invalid_input")


def test_combined_malformed_blood_json(client):
    assert_error_shape(client.post("/api/predict/combined", data={"blood": "{not json"}), 422, "invalid_input")


# ---- privacy -----------------------------------------------------------------------------------------------------
def test_values_are_not_logged(client, scan_png, caplog):
    marker = 47.123456
    with caplog.at_level(logging.DEBUG):
        client.post("/api/predict/combined", data={"blood": json.dumps({**BLOOD, "ast": {"value": marker}})},
                    files={"file": ("patient-name.png", scan_png, "image/png")})
    assert str(marker) not in caplog.text and "patient-name" not in caplog.text
    assert "/api/predict/combined" in caplog.text


# ---- frontend ----------------------------------------------------------------------------------------------------
def test_frontend_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "LiverGuard" in r.text
