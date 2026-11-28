"""Model construction: `build_model`, the `VoteSelector` step and `build_pipeline`."""
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_selection import SelectorMixin
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from imblearn import FunctionSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.pipeline import Pipeline
from sklearn.random_projection import SparseRandomProjection
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.preprocessing import AnomalyScore, build_preprocessor, drop_anomalies


def adaboost(max_depth: int = 1, **params):
    """AdaBoost over trees of depth `max_depth` (1 = stumps); tuned as `model__estimator__max_depth`."""
    return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=max_depth), **params)


def oblique_random_forest(n_estimators: int = 100, n_components: int = 10, density="auto",
                          random_state=None, n_jobs=None, **tree_params):
    """
    Forest of oblique trees: each tree splits on `n_components` random sparse linear combinations
    of the features. `tree_params` go to every tree (`max_features` defaults to "sqrt").
    """
    tree_params.setdefault("max_features", "sqrt")
    oblique_tree = Pipeline([
        ("project", SparseRandomProjection(n_components=n_components, density=density)),
        ("tree", DecisionTreeClassifier(**tree_params)),
    ])
    return BaggingClassifier(estimator=oblique_tree, n_estimators=n_estimators,
                             random_state=random_state, n_jobs=n_jobs)


_MODELS = {
    "dummy": DummyClassifier,
    "logistic_regression": LogisticRegression,
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "oblique_random_forest": oblique_random_forest,
    "adaboost": adaboost,
    "gradient_boosting": GradientBoostingClassifier,
    "hist_gradient_boosting": HistGradientBoostingClassifier,
    "naive_bayes": GaussianNB,
    "xgboost": XGBClassifier,
}


def build_model(model_config: dict):
    """Builds the model named by `model_config["type"]` with `model_config["params"]`."""
    model_type = model_config["type"]
    params = model_config.get("params") or {}

    if model_type not in _MODELS:
        raise ValueError(f"Unknown model type: {model_type}. Options: {list(_MODELS)}")

    return _MODELS[model_type](**params)


class VoteSelector(SelectorMixin, BaseEstimator):
    """
    Keeps features with at least `min_votes` votes from a random forest, gradient boosting
    (above-average importance) and an L1 logistic regression (non-zero coefficient).
    """

    def __init__(self, min_votes: int = 2, random_state=None):
        self.min_votes = min_votes
        self.random_state = random_state

    def fit(self, X, y):
        forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=20, random_state=self.random_state, n_jobs=-1).fit(X, y)
        booster = GradientBoostingClassifier(random_state=self.random_state).fit(X, y)
        lasso = LogisticRegression(l1_ratio=1.0, C=0.01, solver="liblinear").fit(X, y)
        self.votes_ = ((forest.feature_importances_ > forest.feature_importances_.mean()).astype(int)
                       + (booster.feature_importances_ > booster.feature_importances_.mean())
                       + (np.abs(lasso.coef_[0]) > 1e-8))
        self.support_ = self.votes_ >= self.min_votes
        return self

    def _get_support_mask(self):
        return self.support_


def build_pipeline(preprocessing_config: dict, model_config: dict, selection_config: dict = None,
                   memory=None, anomaly_config: dict = None):
    """
    Preprocessing, optional outlier handling (training-only dropping, then an anomaly-score column),
    optional feature selection and model as one Pipeline, so every learned step is re-fit per fold.
    `memory` (a folder) caches the fitted learned steps across trials.
    """
    anomaly_config = anomaly_config or {}
    steps = [("prep", build_preprocessor(preprocessing_config))]
    drop = anomaly_config.get("drop") or {}
    if drop.get("method", "none") != "none":
        steps.append(("drop_anomalies", FunctionSampler(func=drop_anomalies, kw_args={
            "method": drop["method"], "fraction": drop.get("fraction", 0.02),
            "n_neighbors": drop.get("n_neighbors", 20), "random_state": anomaly_config.get("random_state")})))
    if anomaly_config.get("method", "none") != "none":
        steps.append(("anomaly", AnomalyScore(method=anomaly_config["method"],
                                              n_neighbors=anomaly_config.get("n_neighbors", 20),
                                              random_state=anomaly_config.get("random_state"))))
    if selection_config and selection_config.get("enabled", False):
        steps.append(("select", VoteSelector(min_votes=selection_config.get("min_votes", 2),
                                             random_state=selection_config.get("random_state"))))
    steps.append(("model", build_model(model_config)))
    # imblearn's Pipeline is needed only for the sampler step; it behaves like sklearn's otherwise.
    pipeline_class = ImbPipeline if any(name == "drop_anomalies" for name, _ in steps) else Pipeline
    return pipeline_class(steps, memory=memory)
