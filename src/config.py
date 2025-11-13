BASELINE = {
    "lookback_months": 12,
    "top_n": 20,
    "costs_bps": 20,
    "long_only": True,
    "cap": 0.05,
}

LS = {
    "top_n": 10,
    "bottom_n": 10,
    "gross": 1.0,
    "cap": 0.05,
    "borrow_cost_bps": 30,
}

RISK = {
    "loss_limit_bps": 100000,
    "lookback_vol": 21,
    "target_vol": 0.15,
    "max_leverage": 2.0,
    "gross_max": 1.5,
}
