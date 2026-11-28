"""Data-driven search for a C vs IP theta effect anywhere in channel x time (0-1.5 s, 47 subjects).

1. Whole-scalp cluster tests over every sensor and time point at several cluster-forming thresholds,
   plus TFCE (no threshold choice). These already consider every contiguous sensor-time region.
2. Split-half selection, the honest version of a data-driven ROI: within each subject, odd trials
   pick the region (the strongest supra-threshold sensor-time cluster of the group t-map), even trials
   test it, and vice versa. The held-out test is a one-sample t-test on the region mean.

    python -m br_analysis.research.theta_search
"""

from __future__ import annotations

import json

import mne
import numpy as np
from scipy import stats

from ..config import ProjectPaths
from ..power import load_power_dataset
from ..reduction import channel_adjacency
from ..tasks import get_task


def _effects(power: np.ndarray, y: np.ndarray, subjects: np.ndarray, ids: list[str], trial_mask=None) -> np.ndarray:
    """(subjects, channels, times) of IP - C."""
    out = []
    for s in ids:
        m = subjects == s
        if trial_mask is not None:
            m = m & trial_mask
        out.append(power[m & (y == 1)].mean(0) - power[m & (y == 0)].mean(0))
    return np.stack(out)


def _cluster(effects, adjacency, threshold, n_perm=2000):
    return mne.stats.spatio_temporal_cluster_1samp_test(
        effects.transpose(0, 2, 1), adjacency=adjacency, threshold=threshold, tail=0,
        n_permutations=n_perm, seed=42, out_type="indices", verbose=False)


def _describe(idx, channels, times):
    t_idx, c_idx = idx
    return {"points": int(len(t_idx)), "channels": sorted({channels[c] for c in c_idx}),
            "t_from": round(float(times[t_idx].min()), 3), "t_to": round(float(times[t_idx].max()), 3)}


def main() -> None:
    paths = ProjectPaths.from_env("research", create_dirs=False)
    d = load_power_dataset(paths, get_task("c_vs_ip"), verbose=False)
    channels, times, ids = list(d.channel_names), np.asarray(d.times), d.subject_ids
    power = d.band("theta")
    adjacency = channel_adjacency(channels)
    effects = _effects(power, d.y, d.subjects, ids)
    df = len(ids) - 1
    result = {"n_subjects": len(ids), "band": "theta 5-7 Hz", "window_s": [float(times[0]), float(times[-1])]}

    # 1. whole-scalp searches
    for p_form in (0.1, 0.05, 0.01, 0.005, 0.001):
        thr = float(stats.t.ppf(1 - p_form / 2, df))
        _, clusters, pv, _ = _cluster(effects, adjacency, thr)
        best = sorted(zip(clusters, pv), key=lambda c: c[1])[:2]
        result[f"cluster p_form={p_form}"] = [{"p": round(float(p), 4), **_describe(c, channels, times)} for c, p in best]
    t_tfce, _, p_tfce, _ = mne.stats.spatio_temporal_cluster_1samp_test(
        effects.transpose(0, 2, 1), adjacency=adjacency, threshold={"start": 0, "step": 0.2}, tail=0,
        n_permutations=1000, seed=42, out_type="indices", verbose=False)
    p_tfce = np.asarray(p_tfce).reshape(len(times), len(channels))
    i = np.unravel_index(np.argmin(p_tfce), p_tfce.shape)
    result["TFCE"] = {"min_p": round(float(p_tfce.min()), 4), "at_channel": channels[i[1]], "at_time": round(float(times[i[0]]), 3),
                      "n_points_p<0.05": int((p_tfce < 0.05).sum())}
    t_map = stats.ttest_1samp(effects, 0).statistic
    j = np.unravel_index(np.argmax(np.abs(t_map)), t_map.shape)
    result["max |t| uncorrected"] = {"t": round(float(t_map[j]), 2), "channel": channels[j[0]], "time": round(float(times[j[1]]), 3)}

    # 2. split-half region selection (odd/even trials within subject)
    order = np.zeros(len(d.y), dtype=int)
    for s in ids:
        m = np.where(d.subjects == s)[0]
        order[m] = np.arange(len(m))
    halves = {"odd": order % 2 == 1, "even": order % 2 == 0}
    thr = float(stats.t.ppf(1 - 0.05 / 2, df))
    split = {}
    for pick, test in (("odd", "even"), ("even", "odd")):
        e_pick = _effects(power, d.y, d.subjects, ids, halves[pick])
        e_test = _effects(power, d.y, d.subjects, ids, halves[test])
        t_obs, clusters, pv, _ = _cluster(e_pick, adjacency, thr, n_perm=500)
        if not clusters:
            split[f"pick {pick}"] = "no supra-threshold region"
            continue
        mass = [abs(t_obs[c].sum()) for c in clusters]
        best = clusters[int(np.argmax(mass))]
        mask = np.zeros((len(times), len(channels)), bool)
        mask[best] = True
        region = e_test.transpose(0, 2, 1)[:, mask].mean(1)
        sign = np.sign(t_obs[best].sum())
        test_t, test_p = stats.ttest_1samp(region, 0)
        split[f"pick {pick}, test {test}"] = {**_describe(best, channels, times), "picked_sign_IP_minus_C": float(sign),
                                              "held_out_t": round(float(test_t), 2), "held_out_p": round(float(test_p), 4)}
    result["split-half"] = split
    out = paths.artifacts_dir / "research" / "theta_search.json"
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
