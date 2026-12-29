import numpy as np

inf = np.inf
SETTINGS = {
    "config_seed": 20261130,
    "families_main": ["SPK", "NSE", "STK", "OFS", "DRF", "CTX", "MIS"],
    "families_heldout": ["LAG"],
    "start_min": 100,
    "gap": 8,
    "multichannel_share": 0.2,
    "multichannel_k": [2, 3],
    "mis_allchannel_share": 0.2,
    "sigma_loc_window": 64,
    "sigma_loc_median": 9,
    "sigma_loc_floor": 0.1,
    "period_range": [24, 1000],
    "period_min_acf": 0.3,
    "ctx_ridge_alpha_grid": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0],
    "ctx_floor": 0.1,
    "hard_ratio_ctx": 3.0,
    "hard_criterion": "per (event, channel): S_ctx = ||Delta||_2 / mean(sigma_ctx "
    "over the event cells) >= 3; every channel",
    "hard_redraws": 20,
    "flat_threshold": 0.1,
    "flat_window": 64,
    "invalid_applies_to_mis": False,
    "tau": 0.05,
    "invalid_redraws": 20,
    "ctx_source_gap_noperiod": 256,
    "ctx_source_tries": 400,
    "SPK": {"L": {"E": [1, 1], "M": [1, 1], "H": [1, 1]}, "k": {"E": [8, 15], "M": [4, 8], "H": [2, 4]}},
    "NSE": {
        "L": {"E": [16, 64], "M": [16, 64], "H": [16, 64]},
        "r": {"E": [3, 5], "M": [1.5, 3], "H": [0.75, 1.5]},
    },
    "STK": {
        "L": {"E": [6, 96], "M": [6, 96], "H": [6, 96]},
        "band_dev_over_sigma_loc": {"E": [8, inf], "M": [4, 8], "H": [2, 4]},
        "band_tries": 400,
    },
    "OFS": {
        "L": {"E": [48, 240], "M": [48, 240], "H": [48, 240]},
        "b": {"E": [3, 6], "M": [1, 3], "H": [0.3, 1]},
        "gain_share": 0.5,
        "gain_range_log_uniform": [0.25, 4.0],
        "gain_band_dev_over_sigma_c": {"E": [3, 6], "M": [1, 3], "H": [0.3, 1]},
        "gain_redraws": 20,
    },
    "DRF": {
        "L": {"E": [96, 480], "M": [96, 480], "H": [96, 480]},
        "A": {"E": [4, 8], "M": [2, 4], "H": [0.5, 2]},
        "ramp": "linear from 0 to A sigma_c over the whole event length L; "
        "back to the truth after the event",
    },
    "CTX": {"L": {"M": [24, 96], "H": [24, 96]}, "level_M_min": 1.0, "level_H_max": 1.0},
    "MIS": {"L": {"E": [1, 5], "M": [6, 24], "H": [25, 48]}},
    "LAG": {"L": {"M": [96, 480], "H": [96, 480]}, "d": {"M": [4, 10], "H": [2, 3]}},
    "scenarios": {
        "mixed_r20": [0.2, "main"],
        "curve_r05": [0.05, "main"],
        "curve_r10": [0.1, "main"],
        "curve_r30": [0.3, "main"],
        "curve_r40": [0.4, "main"],
        "lag_r10": [0.1, "LAG"],
        "single_r10": [0.1, "each main family alone"],
    },
    "scenario_datasets": {
        "mixed_r20": ["Exchange", "AEP", "PSM", "ETTh1", "SWaT"],
        "curve_r05": ["PSM"],
        "curve_r10": ["PSM"],
        "curve_r30": ["PSM"],
        "curve_r40": ["PSM"],
        "single_*": ["PSM", "ETTh1"],
        "lag_r10": ["Exchange", "AEP", "PSM", "ETTh1"],
    },
    "tier_shares": "1/3 each (CTX, LAG: M/H 1/2 each), by error cells",
    "seeds_dev": [0, 1, 2, 3, 4],
    "seeds_test": [100, 101, 102, 103, 104],
}


def P(key):
    return SETTINGS[key]


def as_np_band(b):
    return float(b[0]), float(b[1])
