"""Detection metrics.

Times are numbers of observations consumed: an alarm at time t uses the first t
observations, and a change point cp is the number of pre-change observations.
Hence an alarm at t <= cp precedes the change, and the delay is t - cp >= 1.
"""

import numpy as np


def summarize(delays, false_alarms, not_detected):
    """Delay statistics cover detected changes only (population standard deviation)."""
    return {
        "detected": len(delays),
        "FA": false_alarms,
        "ND": not_detected,
        "DD_mean": float(np.mean(delays)) if delays else None,
        "DD_std": float(np.std(delays)) if delays else None,
    }


def summarize_crossings(statistics, threshold, cps):
    """Independent sequences: classify the first strict threshold crossing of each."""
    if len(statistics) != len(cps) or not np.isfinite(threshold):
        raise ValueError("Provide one change point per sequence and a finite threshold")
    rows = []
    for run, (values, cp) in enumerate(zip(statistics, cps)):
        hits = np.flatnonzero(np.asarray(values) > threshold)
        alarm = int(hits[0]) + 1 if len(hits) else None
        outcome = ("no_alarm" if alarm is None else
                   "false_alarm" if alarm <= cp else "detected")
        rows.append({"run": run, "alarm_time": alarm, "outcome": outcome,
                     "delay": alarm - int(cp) if outcome == "detected" else None})
    delays = [r["delay"] for r in rows if r["outcome"] == "detected"]
    outcomes = [r["outcome"] for r in rows]
    return summarize(delays, outcomes.count("false_alarm"), outcomes.count("no_alarm")), rows


def match_next_alarm(alarms, cps):
    """Match each change to the first alarm after it and not after the next change (WISDM).

    Alarms up to the first change and extra alarms in an interval are false alarms.
    """
    alarms, cps = sorted(alarms), sorted(cps)
    bounds = [*cps, np.inf]
    delays, false_alarms, not_detected = [], sum(a <= cps[0] for a in alarms), 0
    for left, right in zip(bounds[:-1], bounds[1:]):
        inside = [a for a in alarms if left < a <= right]
        if inside:
            delays.append(int(inside[0] - left))
            false_alarms += len(inside) - 1
        else:
            not_detected += 1
    return summarize(delays, int(false_alarms), not_detected)


def match_with_tolerance(alarms, cps, min_diff):
    """Sequential matching that tolerates inaccurate annotations (Occupancy)."""
    cps = sorted(cps)
    delays, false_alarms, index = [], 0, 0
    for alarm in sorted(alarms):
        if index == len(cps) or alarm < cps[index] - min_diff:
            false_alarms += 1
        else:
            delays.append(int(alarm - cps[index]) if alarm > cps[index] + min_diff else 0)
            index += 1
    return summarize(delays, false_alarms, len(cps) - index)
