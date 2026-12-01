from mlops_engine.data import clean_and_label, make_synthetic
from mlops_engine.drift import check_drift, compute_reference_stats, psi


def test_identical_distributions_have_zero_psi():
    shares = {"A": 0.7, "B": 0.3}
    assert psi(shares, shares) == 0.0


def test_a_new_category_raises_psi():
    assert psi({"A": 1.0}, {"A": 0.8, "NEW": 0.2}) > 0.2


def test_similar_data_is_not_flagged(synthetic_df):
    reference = compute_reference_stats(synthetic_df)
    similar = clean_and_label(make_synthetic(seed=7))
    report = check_drift(reference, similar)
    assert report["drift_detected"] is False
    assert report["drifted_features"] == []


def test_shifted_data_is_flagged(synthetic_df):
    reference = compute_reference_stats(synthetic_df)
    shifted = clean_and_label(make_synthetic(seed=7, shifted=True))
    report = check_drift(reference, shifted)
    assert report["drift_detected"] is True
    assert "complaint_type" in report["drifted_features"]


def test_report_covers_every_feature(synthetic_df):
    reference = compute_reference_stats(synthetic_df)
    report = check_drift(reference, synthetic_df)
    assert set(report["features"]) == set(reference["features"])
