"""Hand-written request bodies for browser paths the schema generator can't produce valid
input for (the endpoints check combinations of fields). Used by make_cases.py."""
import numpy as np

_r = np.random.default_rng(42)
_g1 = _r.normal(10, 2, 40).round(3).tolist()
_g2 = _r.normal(11, 2, 40).round(3).tolist()
_x = _r.normal(0, 1, 60)
_y = (0.5 * _x + _r.normal(0, 1, 60))
_labels = (_y > 0).astype(int).tolist()
_preds = np.column_stack([_x, _r.normal(0, 1, 60)]).round(4).tolist()

EXTRA = {
    "/api/effect-size/confidence-interval": [
        {"effect_size_type": "d", "value": 0.5, "n1": 30, "n2": 30, "alpha": 0.05},
        {"effect_size_type": "r", "value": 0.3, "n": 100, "alpha": 0.05},
    ],
    "/api/effect-size/from-statistics": [
        {"stat_type": "means", "mean1": 10, "mean2": 12, "sd1": 2, "sd2": 2.5, "n1": 30, "n2": 35},
        {"stat_type": "t", "t_value": 2.4, "df": 58, "n1": 30, "n2": 30},
        {"stat_type": "F", "f_value": 5.1, "df1": 2, "df2": 87},
        {"stat_type": "chi_square", "chi_square": 7.8, "N": 120, "k": 2},
        {"stat_type": "odds_ratio", "odds_ratio": 2.2},
        {"stat_type": "proportions", "p1": 0.4, "p2": 0.25, "n1": 80, "n2": 80},
        {"stat_type": "r_squared", "r_squared": 0.18, "n": 90, "k": 3},
    ],
    "/api/effect-size/nnt": [
        {"effect_size_type": "d", "value": 0.5, "base_rate": 0.2},
        {"effect_size_type": "OR", "value": 1.8, "base_rate": 0.3},
    ],
    "/api/effect-size/power-from-effect": [
        {"effect_size_type": "d", "value": 0.5, "n1": 30, "n2": 30, "alpha": 0.05},
        {"effect_size_type": "r", "value": 0.3, "n": 80, "alpha": 0.05},
        {"effect_size_type": "f", "value": 0.25, "n": 120, "alpha": 0.05},
    ],
    "/api/equivalence/analyze": [
        {"test_type": "ttest", "group1": _g1, "group2": _g2, "equivalence_bound": 0.5},
        {"test_type": "one_sample", "x": _g1, "mu0": 10, "equivalence_bound": 1.0},
        {"test_type": "correlation", "x": _x.round(4).tolist(), "y": _y.round(4).tolist(), "equivalence_bound": 0.3},
        {"test_type": "proportion", "successes1": 40, "n1": 100, "successes2": 45, "n2": 100, "equivalence_bound": 0.1},
    ],
    "/api/extended-stats/dual-framework": [
        {"test_type": "t-test", "data1": _g1, "data2": _g2},
        {"test_type": "correlation", "data1": _x.round(4).tolist(), "data2": _y.round(4).tolist()},
    ],
    "/api/extended-stats/effect-size-benchmarks": [
        {"effect_size": 0.45, "effect_type": "cohens_d", "domain": "general"},
        {"effect_size": 0.12, "effect_type": "eta_squared", "domain": "general"},
    ],
    "/api/extended-stats/logistic-regression": [
        {"dependent": _labels, "predictors": _preds, "predictor_names": ["x1", "x2"]},
    ],
    "/api/extended-stats/roc-auc": [
        {"true_labels": _labels, "scores": _y.round(4).tolist()},
    ],
    "/api/power/anova": [
        {"effect_size_f": 0.25, "alpha": 0.05, "power": 0.8, "k_groups": 3},
        {"effect_size_f": 0.25, "alpha": 0.05, "n_per_group": 40, "k_groups": 3},
    ],
    "/api/power/chi-square": [
        {"w": 0.3, "alpha": 0.05, "power": 0.8, "df": 2},
        {"w": 0.3, "alpha": 0.05, "n": 100, "df": 2},
    ],
    "/api/power/correlation": [
        {"r": 0.3, "alpha": 0.05, "power": 0.8},
        {"r": 0.3, "alpha": 0.05, "n": 60},
    ],
    "/api/power/equivalence": [
        {"equivalence_bound": 0.5, "true_difference": 0.0, "sd": 1.0, "alpha": 0.05, "power": 0.8},
        {"equivalence_bound": 0.5, "true_difference": 0.1, "sd": 1.0, "alpha": 0.05, "n": 80},
    ],
    "/api/power/logistic-regression": [
        {"odds_ratio": 1.5, "p_exposure": 0.5, "p_outcome": 0.2, "alpha": 0.05, "power": 0.8},
        {"odds_ratio": 2.0, "p_exposure": 0.4, "p_outcome": 0.3, "alpha": 0.05, "n": 300},
    ],
    "/api/power/regression": [
        {"f_squared": 0.15, "alpha": 0.05, "power": 0.8, "n_predictors": 3},
        {"r_squared": 0.1, "alpha": 0.05, "n": 100, "n_predictors": 2},
    ],
    "/api/apa/format": [
        {"test_type": "t-test", "results": {"t_statistic": -4.9915, "df": 12, "p_value": 3.137e-4, "cohens_d": -2.668,
                                            "group1_mean": 5.54, "group2_mean": 6.7, "group1_std": 0.48, "group2_std": 0.38,
                                            "group1_n": 7, "group2_n": 7, "levene_p": 0.51, "levene_statistic": 0.46}},
        {"test_type": "paired", "results": {"t_statistic": 2.3, "df": 9, "p_value": 0.047, "cohens_d": 0.73,
                                            "mean_difference": 1.2, "n_pairs": 10}},
        {"test_type": "anova", "results": {"f_statistic": 5.1, "p_value": 0.012, "eta_squared": 0.27, "df_between": 2,
                                           "df_within": 27, "group_means": [1, 2, 3], "levene_p": 0.02,
                                           "tukey_pairwise": [{"group1": "A", "group2": "B", "p_adj": 0.03, "mean_diff": 1.0}]}},
        {"test_type": "chi-square", "results": {"chi2": 7.2, "p_value": 0.027, "dof": 2, "cramers_v": 0.21}, "alpha": 0.01},
        {"test_type": "regression", "results": {"r_squared": 0.4, "f_statistic": 12.0, "p_value": 0.001}},
        {"test_type": "unknown-test", "results": {"p_value": 0.2}},
        {"test_type": "t-test", "results": {"t_statistic": "not a number"}},
    ],
    "/api/power/t-test": [
        {"effect_size": 0.5, "alpha": 0.05, "power": 0.8, "test_type": "independent"},
        {"effect_size": 0.4, "alpha": 0.05, "n": 50},
        {"alpha": 0.05, "power": 0.8, "n": 64},
    ],
}
