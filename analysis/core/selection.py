"""
Select one configuration from a pool with a method of core.scores.METHODS, and grade the choice.

A pool is {key: scores} as returned by seed_metrics (one algorithm) or merged across algorithms.
Every selector returns (accuracy, its std over trials, selected key) and reports `report`:
'test_in' (test env IN split, DomainBed's reported number) or 'oracle' (OUT split).
"""
from .stats import spearman

NONE = (None, None, None)


def _valid(pool, key, report):
    return {k: d for k, d in pool.items()
            if d.get(key) is not None and d.get('oracle') is not None and d.get(report) is not None}


def _result(pool, best, report):
    return float(pool[best][report]), pool[best].get(f'{report}_std'), best


def select(pool, key, pick='max', report='test_in'):
    """Highest (or lowest) score."""
    valid = _valid(pool, key, report)
    if not valid:
        return NONE
    return _result(valid, (max if pick == 'max' else min)(valid, key=lambda k: valid[k][key]), report)


def select_by_regime(pool, key, regime, higher_is_similar, report='test_in'):
    """Most like ERM if the ACL is positive ('misspecified'), least like ERM if negative.
    higher_is_similar: True for agreement scores, False for distances. Needs >= 3 scored candidates."""
    valid = _valid(pool, key, report)
    if regime is None or len(valid) < 3:
        return NONE
    want_max = (regime == 'misspecified') == higher_is_similar
    return _result(valid, (max if want_max else min)(valid, key=lambda k: valid[k][key]), report)


def select_method(pool, method, regime, report='test_in'):
    """Apply one core.scores.Method."""
    if method.rule in ('max', 'min'):
        return select(pool, method.key, method.rule, report)
    if method.rule == 'similar':
        return select_by_regime(pool, method.key, regime, True, report)
    if method.rule == 'distance':
        return select_by_regime(pool, method.key, regime, False, report)
    if method.rule == 'cra_tv':
        if regime == 'misspecified':
            return select(pool, 'trainval', 'max', report)
        return select_by_regime(pool, method.key, regime, True, report)
    raise ValueError(method.rule)


def oracle(pool, report='test_in'):
    """Selected by true test accuracy (OUT split), reporting `report`: the upper bound."""
    return select(pool, 'oracle', 'max', report)


def rank_correlation(pool, key, truth='test_in'):
    """Spearman correlation of a score with true test accuracy over the pool (>= 3 scored candidates)."""
    valid = {k: d for k, d in pool.items() if d.get(key) is not None and d.get(truth) is not None}
    if len(valid) < 3:
        return None
    return spearman([d[key] for d in valid.values()], [d[truth] for d in valid.values()])
