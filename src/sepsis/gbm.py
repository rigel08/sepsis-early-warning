"""LightGBM baseline."""
import lightgbm as lgb
import numpy as np

from .config import SEED

PARAMS = dict(
    # chosen on A validation from 3 configs (see DECISIONS.md #17): small, heavily
    # regularised trees, because hours within a patient are highly correlated.
    objective="binary", learning_rate=0.03, num_leaves=15, min_child_samples=2000,
    feature_fraction=0.4, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0,
    metric="auc", verbose=-1, seed=SEED, num_threads=8,
)


def train_gbm(X_tr, y_tr, X_va, y_va, pos_weight, max_rounds=3000, log_every=100):
    params = dict(PARAMS, scale_pos_weight=pos_weight)
    dtr = lgb.Dataset(X_tr, y_tr, free_raw_data=True)
    dva = lgb.Dataset(X_va, y_va, reference=dtr)
    return lgb.train(params, dtr, num_boost_round=max_rounds, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(150, verbose=False),
                                lgb.log_evaluation(log_every)])


def imbalance_weight(y):
    """sqrt(neg/pos): up-weights positives without fully equalising classes, which tends to
    hurt calibration and precision. Probabilities are recalibrated on validation afterwards."""
    pos = float(np.sum(y))
    return float(np.sqrt((len(y) - pos) / pos))
