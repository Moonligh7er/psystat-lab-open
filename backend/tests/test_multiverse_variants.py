"""Every test variant offered in the multiverse screen must run its own test (not silently
fall back to the default), and effect sizes must share one sign convention."""
import numpy as np
import pytest
from scipy import stats as sp_stats
from fastapi.testclient import TestClient

from app.main import app
from app.routers.multiverse import _welch_anova

client = TestClient(app)


def _run(test_type, data, iv, variants):
    r = client.post("/api/multiverse/run", json={
        "data": data, "dv": "y", "iv": iv, "test_type": test_type,
        "decisions": [{"name": "test_variant", "options": [{"method": v} for v in variants]}],
    })
    assert r.status_code == 200, r.text
    return {s["decisions"]["test_variant"]: s for s in r.json()["specification_curve"]}


def test_correlation_variants_differ():
    rng = np.random.RandomState(1)
    x = rng.normal(size=40)
    y = x + rng.standard_t(2, size=40)
    out = _run("correlation", {"x": x.tolist(), "y": y.tolist()}, "x", ["default", "spearman", "kendall"])
    assert out["spearman"]["effect_size"] == pytest.approx(sp_stats.spearmanr(x, y)[0])
    assert out["kendall"]["effect_size"] == pytest.approx(sp_stats.kendalltau(x, y)[0])
    assert out["default"]["effect_size"] == pytest.approx(sp_stats.pearsonr(x, y)[0])


def test_regression_robust_and_bootstrap_change_p_not_slope():
    rng = np.random.RandomState(2)
    x = rng.normal(size=60)
    y = 0.4 * x + rng.normal(size=60) * (1 + np.abs(x))
    out = _run("regression", {"x": x.tolist(), "y": y.tolist()}, "x", ["default", "robust", "bootstrap"])
    es = {k: v["effect_size"] for k, v in out.items()}
    assert es["robust"] == pytest.approx(es["default"]) and es["bootstrap"] == pytest.approx(es["default"])
    ps = {k: v["p_value"] for k, v in out.items()}
    assert len({round(p, 6) for p in ps.values()}) == 3


def test_anova_welch_and_kruskal():
    rng = np.random.RandomState(3)
    groups = [rng.normal(0, 1, 15), rng.normal(0.8, 3, 25), rng.normal(0.3, 0.5, 10)]
    y = np.concatenate(groups).tolist()
    g = [0] * 15 + [1] * 25 + [2] * 10
    out = _run("anova", {"g": g, "y": y}, "g", ["default", "welch", "kruskal"])
    assert out["kruskal"]["p_value"] == pytest.approx(sp_stats.kruskal(*groups)[1])
    assert out["welch"]["p_value"] == pytest.approx(_welch_anova(groups)[1])
    assert out["welch"]["p_value"] != pytest.approx(out["default"]["p_value"])


def test_welch_anova_matches_reference():
    # Reference: R oneway.test(y ~ g, var.equal = FALSE) gives the same F and df as this formula;
    # with two groups it reduces to Welch's t-test (F = t^2, same p).
    rng = np.random.RandomState(4)
    a, b = rng.normal(0, 1, 12), rng.normal(1, 2, 20)
    F, p = _welch_anova([a, b])
    t, pt = sp_stats.ttest_ind(a, b, equal_var=False)
    assert F == pytest.approx(t ** 2) and p == pytest.approx(pt)


def test_mann_whitney_effect_has_same_sign_as_cohens_d():
    rng = np.random.RandomState(5)
    hi, lo = rng.normal(2, 1, 20), rng.normal(0, 1, 20)
    out = _run("t-test", {"g": [0] * 20 + [1] * 20, "y": np.concatenate([hi, lo]).tolist()}, "g",
               ["default", "mann_whitney"])
    assert out["default"]["effect_size"] > 0
    assert out["mann_whitney"]["effect_size"] > 0


def test_text_group_labels_work_for_t_test():
    """The screen's sample data uses group labels A/B; the t-test must accept them."""
    score = [23.4, 25.1, 28.7, 22.0, 26.3, 31.2, 29.8, 33.5, 27.1, 34.0]
    out = _run("t-test", {"group": ["A"] * 5 + ["B"] * 5, "y": score}, "group", ["default", "welch"])
    assert out["default"]["p_value"] < 0.05


def test_text_predictor_for_correlation_gets_a_clear_error():
    r = client.post("/api/multiverse/run", json={
        "data": {"g": ["A", "B", "A", "B"], "y": [1.0, 2.0, 3.0, 4.0]}, "dv": "y", "iv": "g",
        "test_type": "correlation", "decisions": [{"name": "test_variant", "options": [{"method": "default"}]}],
    })
    assert r.status_code == 422
    assert "must contain numbers" in r.json()["detail"]


@pytest.mark.parametrize("name", ["t-test", "ttest", "t_test"])
def test_dual_framework_accepts_the_apps_t_test_name(name):
    """The Dual Framework panel sends "ttest"; it used to get a 400."""
    r = client.post("/api/extended-stats/dual-framework",
                    json={"test_type": name, "data1": [23, 25, 28, 30, 27, 24, 26], "data2": [31, 33, 35, 29, 34, 32, 30]})
    assert r.status_code == 200, r.text
    assert r.json()["test_type"] == "t-test"
