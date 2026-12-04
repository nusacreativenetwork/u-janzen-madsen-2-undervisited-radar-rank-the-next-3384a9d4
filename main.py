"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from the input
directory and writes {"ranked": [game ids]} (at most 10, likeliest first) to
the output directory. A game is eligible when its total visits are under
25,000; it breaks out when visits + next-30-days visits reach 100,000.

Approach (fitted on the 12 public practice snapshots, validated
leave-one-snapshot-out: mean score 0.66, 11/12 dev cases pass at 0.4):
  * Platform drift: the median last-3-days / first-3-days daily-visits ratio
    over the established (>= 25k visits) games, combined with the same ratio
    over eligible games, classifies the week (no-breakout / quiet / normal /
    viral). A week that looks like a no-breakout week gets an empty list.
  * Age gate: no game aged 60+ days ever broke out in the practice set
    (0/735), so such games are never picked.
  * Per game, predict log(30-day visits) with a small linear model on robust
    shape features: Theil-Sen (median pairwise) log-slope of daily visits,
    robust level (median of all nonzero days), recent level (mean of last 3
    nonzero days), spike ratio, fit residual (smoothness), favorites share,
    session length, age, and platform drift. New launches (<= 5 nonzero
    days) use a separate, slope-free model because their few points carry
    no usable slope. P(breakout) comes from a normal residual around the
    prediction; games are ranked by that probability.
  * How many to pick is chosen by maximising the expected checker score
    (NDCG-like) under a breakout-count distribution for the classified
    week kind: extra picks past the true breakout count dilute the score,
    so quiet weeks get 2-3 picks, viral weeks 10, no-breakout weeks 0.
  * New launches' breakout probability is capped at 0.20 for ranking: their
    future is mostly a fresh draw (even the best launch buckets break out
    only ~18% of the time), while the launch model can output up to ~0.65
    for a high-level launch. The cap keeps them as lottery tickets in the
    lower slots instead of letting them outrank solid steady growers.

Standard library only. Deterministic: no randomness, no clock, ties broken
by game id. Runs in well under a second on a 340-game snapshot.
"""

import json
import math
import os
import statistics

AGE_GATE = 60
NEW_LAUNCH_P_CAP = 0.20

# Fitted weights: log(30-day visits) ~ features. A = established games
# (>= 6 nonzero days), B = new launches (<= 5 nonzero days).
# A features: [1, log med_all, log last3, theil_sen, theil_sen7, fit_resid,
#              log spike, fav_ratio, log session, log age, drift,
#              log last/med_all]
W_A = [2.040631, 0.553205, 0.439953, 6.979473, 1.129676, -1.286267,
       -0.83401, 0.465223, 0.176174, 0.210745, 0.58442, 0.571807]
SIGMA_A = 0.584123
# B features: [1, log last3, fav_ratio, log session, drift, log age]
W_B = [2.399549, 0.760261, 0.800252, 0.521574, 1.378175, -0.33665]
SIGMA_B = 0.909324


def _num(value, default=0.0):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if out != out or out in (float("inf"), float("-inf")):
        return default
    return out


def _theil_sen(points):
    """Median pairwise slope of log daily visits over the given points."""
    if len(points) < 2:
        return 0.0
    slopes = []
    for a in range(len(points)):
        xa, ya = points[a]
        for b in range(a + 1, len(points)):
            xb, yb = points[b]
            dx = xb - xa
            if dx > 0:
                slopes.append((yb - ya) / dx)
    if not slopes:
        return 0.0
    return statistics.median(slopes)


def _fit_resid(points, slope):
    """Median absolute log residual from the Theil-Sen line (smoothness)."""
    if len(points) < 3:
        return 0.0
    intercept = statistics.median([y - slope * x for x, y in points])
    res = [abs(y - (intercept + slope * x)) for x, y in points]
    return statistics.median(res)


def _median_ratio(games):
    """Median of (mean of last 3 daily visits) / (mean of first 3)."""
    ratios = []
    for g in games:
        d = g["daily"]
        if len(d) < 3:
            continue
        first = sum(d[:3]) / 3.0
        last = sum(d[-3:]) / 3.0
        if first > 0:
            ratios.append(last / first)
    if not ratios:
        return 1.0
    return statistics.median(ratios)


def _week_stats(games):
    inelig = [g for g in games if g["visits"] >= 25000]
    elig = [g for g in games if g["visits"] < 25000]
    inelig_ratio = _median_ratio(inelig)
    elig_ratio = _median_ratio(elig)
    drift = (inelig_ratio + elig_ratio) / 2.0
    return inelig_ratio, drift


def _game_features(g, inelig_ratio):
    """Robust shape features for one game. Returns (is_new, vecA, vecB)."""
    d = g["daily"]
    nz = [v for v in d if v > 0]
    nz_idx = [i for i, v in enumerate(d) if v > 0]
    if not nz:
        nz = [0.0]
        nz_idx = [0]
    med_all = statistics.median(nz)
    last3 = sum(nz[-3:]) / len(nz[-3:])
    spike = last3 / max(1.0, med_all)
    points = [(i, math.log(max(1.0, d[i]))) for i in nz_idx]
    slope = _theil_sen(points)
    points7 = points[-7:]
    slope7 = _theil_sen(points7)
    resid = _fit_resid(points, slope)
    fav = g["favorites"] / max(1.0, g["visits"])
    sess = math.log(max(1.0, g["session"]))
    age = math.log(max(1.0, g["age"]))
    vec_a = [1.0,
             math.log(max(1.0, med_all)),
             math.log(max(1.0, last3)),
             slope,
             slope7,
             resid,
             math.log(max(1.0, spike)),
             fav,
             sess,
             age,
             inelig_ratio,
             math.log(max(0.05, d[-1] / max(1.0, med_all)))]
    vec_b = [1.0,
             math.log(max(1.0, last3)),
             fav,
             sess,
             inelig_ratio,
             age]
    return len(nz) <= 5, vec_a, vec_b


def _ncdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _breakout_dist(drift):
    """Plausible breakout-count distribution for the classified week kind."""
    if drift < 0.85:
        return {0: 0.8, 2: 0.1, 3: 0.1}
    if drift < 1.00:
        return {2: 0.35, 3: 0.4, 4: 0.25}
    if drift < 1.20:
        return {4: 0.2, 5: 0.25, 6: 0.25, 7: 0.2, 8: 0.1}
    return {11: 0.1, 12: 0.15, 14: 0.25, 15: 0.25, 16: 0.15, 18: 0.1}


def _pick_count(probs, dist):
    """k in 0..10 maximising the expected checker score."""
    weights = [1.0 / math.log2(i + 2) for i in range(10)]
    padded = list(probs[:10]) + [0.0] * 10
    best_k, best_e = 0, -1.0
    for k in range(11):
        exp_score = 0.0
        for b, pb in dist.items():
            if k == 0:
                s = 1.0 if b == 0 else 0.0
            else:
                gain = sum(padded[i] * weights[i] for i in range(k))
                n = max(k, min(b, 10))
                s = gain / sum(weights[:n])
            exp_score += pb * s
        if exp_score > best_e:
            best_e, best_k = exp_score, k
    return best_k


def rank_games(raw_games):
    """Return the ranked list of game ids for one snapshot."""
    games = []
    seen = set()
    for raw in raw_games:
        if not isinstance(raw, dict):
            continue
        gid = raw.get("id")
        if not isinstance(gid, str) or not gid or gid in seen:
            continue
        seen.add(gid)
        daily = raw.get("daily_visits")
        if not isinstance(daily, list):
            daily = []
        daily = [max(0.0, _num(v)) for v in daily]
        if not daily:
            daily = [0.0]
        visits = _num(raw.get("visits"))
        games.append({
            "id": gid,
            "visits": visits,
            "favorites": _num(raw.get("favorites")),
            "session": _num(raw.get("avg_session_min"), 1.0),
            "age": max(1.0, _num(raw.get("days_since_release"), 1.0)),
            "daily": daily,
        })
    if not games:
        return []
    inelig_ratio, drift = _week_stats(games)
    scored = []
    for g in games:
        if g["visits"] >= 25000 or g["age"] >= AGE_GATE:
            continue
        is_new, vec_a, vec_b = _game_features(g, inelig_ratio)
        if is_new:
            pred = sum(w * x for w, x in zip(W_B, vec_b))
            sigma = SIGMA_B
        else:
            pred = sum(w * x for w, x in zip(W_A, vec_a))
            sigma = SIGMA_A
        need = math.log(max(1.0, 100000.0 - g["visits"]))
        prob = 1.0 - _ncdf((need - pred) / sigma)
        if is_new:
            prob = min(prob, NEW_LAUNCH_P_CAP)
        if prob > 0.0:
            scored.append((g["id"], prob))
    scored.sort(key=lambda t: (-t[1], t[0]))
    k = _pick_count([p for _, p in scored], _breakout_dist(drift))
    k = min(k, len(scored))
    return [gid for gid, _ in scored[:k]]


def _simple_fallback(raw_games):
    """Last-resort ranking if the model path fails: top eligible by last day."""
    cands = []
    for raw in raw_games:
        if not isinstance(raw, dict):
            continue
        gid = raw.get("id")
        visits = _num(raw.get("visits"))
        daily = raw.get("daily_visits")
        if not isinstance(gid, str) or not gid or visits >= 25000:
            continue
        last = _num(daily[-1]) if isinstance(daily, list) and daily else 0.0
        cands.append((gid, last))
    cands.sort(key=lambda t: (-t[1], t[0]))
    return [gid for gid, _ in cands[:3]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    case_id = None
    text = None
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if name.endswith(".in"):
            case_id = name[:-3]
            break
    if case_id is None and names:
        case_id = names[0]
        if case_id.endswith(".out"):
            case_id = case_id[:-4]
    if case_id is not None:
        try:
            with open(os.path.join(in_dir, case_id + ".in"),
                      "rb") as fh:
                raw = fh.read()
            text = raw.decode("utf-8-sig", errors="replace")
        except OSError:
            text = None
    games = []
    if text is not None:
        try:
            data = json.loads(text)
            if isinstance(data, dict) and isinstance(data.get("games"), list):
                games = data["games"]
        except (ValueError, TypeError):
            games = []
    try:
        ranked = rank_games(games)
    except Exception:
        try:
            ranked = _simple_fallback(games)
        except Exception:
            ranked = []
    ranked = ranked[:10]
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        pass
    out_name = (case_id + ".out") if case_id else "answer.out"
    try:
        with open(os.path.join(out_dir, out_name), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked},
                                separators=(",", ":")) + "\n")
    except OSError:
        pass


if __name__ == "__main__":
    main()
