# Undervisited Radar — build notes

Entry: `main.py` (Python 3.13, standard library only). Reads the snapshot
from `MAKEFUN_INPUT_DIR` (else `/input`), discovers the case id by listing
the directory, writes `{"ranked": [...]}` to `MAKEFUN_OUTPUT_DIR` (else
`/output`). Deterministic, no network, no randomness, ~60 ms per case.

## What the practice data showed

Fitted and validated on the 12 public practice snapshots (+ ex1). 68
breakouts among ~2,300 eligible games.

- **Growth shape beats level.** Raw level (last-day or total visits) barely
  separates breakouts (AUC ~0.55 for total visits). What matters is a
  smooth, persistent rise: steady growers have a Theil–Sen log-slope of
  ~0.1–0.25/day and keep growing into the 30 days after (30-day visits /
  last-3-day mean ≈ 50–200, up to ~400); one-day spikes fade within days
  (multiplier ~3) and fading post-launch games decline.
- **Spikes must be discounted, not just detected.** A spike on the last day
  makes last/max = 1, so the level has to be spike-robust: median of all
  nonzero days as the level, median pairwise (Theil–Sen) slope, and a
  spike ratio (recent mean / median). A 3-day spike still inflates the
  median of the last 5 days, which is why the all-days median is used.
- **Age gate: no game aged 60+ days ever broke out** (0/735 eligible games;
  max breakout age 59). Growth duration in the simulator is capped near
  60 days, so such games are never picked. Ages 56–59 that are still
  growing actually break out at a high rate (3/22).
- **Week kind is visible in platform drift.** Median last-3/first-3 daily
  ratio over established (≥25k) games: no-breakout weeks 0.76–0.79, quiet
  0.89–0.97, normal 0.98–1.02, viral 1.33–1.35. Combined with the same
  ratio over eligible games, the week is classified and the pick count
  follows it. All three no-breakout practice weeks are caught (empty list,
  score 1.0).
- **Staying power is noisy but real.** Favorites share (AUC 0.70) and
  session length (AUC 0.65) predict the 30-day multiplier among steady
  growers (corr with log-multiplier +0.28 / +0.34) — they proxy remaining
  growth duration.
- **New launches are mostly a lottery.** Age ≤ 5 games break out 5.4%
  overall; even the best buckets (last-day visits 800–1,500, session
  ≥ 25 min, favorites ≥ 12%) reach only ~17–18%. Their breakout
  probability is therefore capped at 0.20 for ranking, so they fill lower
  slots instead of outranking solid steady growers.
- **~9% of breakouts are unpredictable**: flat at the snapshot (slope ≈ 0,
  low level) and rising only in the 30 days after (multiplier up to ~3,900).
  Nothing in the snapshot shows them; they cap achievable recall.

## Model

Per eligible game, predict log(30-day visits) with a small linear
regression, then P(breakout) = P(visits + 30-day visits ≥ 100,000) under a
normal residual. Two regressions:

- Established (≥ 6 nonzero days): features log median-of-all-days,
  log mean-of-last-3-nonzero-days, Theil–Sen slope, Theil–Sen slope over
  the last 7 nonzero days, median absolute fit residual (smoothness),
  log spike ratio, favorites share, log session, log age, platform drift
  (established-games ratio), log last-day / median. Residual σ = 0.584.
- New launches (≤ 5 nonzero days): features log last-3 level, favorites
  share, log session, drift, log age (no slope — a 1–3 point slope is
  noise). Residual σ = 0.909. Probability capped at 0.20.

Pick count: k in 0..10 maximising the expected checker score under a
breakout-count distribution for the classified week kind (quiet 2–4,
normal 4–8, viral 11–18, no-breakout 0 with weight 0.8). This matters as
much as ranking: picking 10 on a 2-breakout week scores ~0.31 even with
the top pick correct; picking 2 scores ~0.61.

Calibration (leave-one-snapshot-out predictions): predicted-p bins vs
actual breakout rate — [0.10,0.20): 0.22, [0.20,0.30): 0.32,
[0.30,0.45): 0.57, [0.45,0.70): 0.75. Roughly calibrated, slightly
conservative at the top.

## Scores (kit checker, per case)

| case | model (in-sample) | model (LOSO) | best baseline* |
|------|-------------------|--------------|----------------|
| ex1  | 1.000 | — | 1.000 |
| p01  | 0.613 | 0.613 | 0.139 |
| p02  | 0.469 | 0.469 | 0.073 |
| p03  | 0.704 | 0.469 | 0.145 |
| p04  | 0.509 | 0.509 | 0.085 |
| p05  | 0.611 | 0.571 | 0.073 |
| p06  | 0.271 | 0.373 | 0.220 |
| p07  | 0.728 | 0.710 | 0.179 |
| p08  | 0.722 | 0.710 | 0.221 |
| p09  | 0.639 | 0.624 | 0.069 |
| p10  | 1.000 | 1.000 | 0.000 |
| p11  | 1.000 | 1.000 | 0.000 |
| p12  | 1.000 | 1.000 | 0.000 |
| mean | 0.713 | 0.694 | ~0.13 |

\* Best of five simple baselines (top-10 by last-day visits, total visits,
last-3/need, last-3 mean, slope-weighted level); all scored mean 0.12–0.15
and passed only ex1. Dev bar is 0.4 per practice case (1.0 for ex1).

LOSO (fit on 11 snapshots, test on the 12th, rotate): mean 0.694,
11/12 pass at 0.4 — only p06 (0.37) misses, a B-heavy week where 4 of 7
breakouts are new launches plus one flat-then-rise game.

## Validation

- Kit checker on all 13 dev cases: 12/13 pass (only p06 fails), mean 0.713.
- `grade-local --driver process` (commit ffbb36b; this VM has no Python
  3.13 or Docker, so the process driver ran via a local `python3.13`
  shim pointing at the system Python 3.12 — the entry uses only stdlib
  features present in both): **score 92/100, tests_passed 12/13**
  (only p06 fails), compressed size 5,502.772 bytes, L1 regrade
  reproduced byte for byte. Result sha256
  6702a48baa217ea89d0a18685b922cc2bac86942f13fe418a9357eba9f8e74f4
  (differs from the server's only because the local Node version differs).
- Determinism: two runs over p01 produce byte-identical outputs (also
  confirmed by grade-local's L1 regrade).
- Timing: ~57–65 ms per case including interpreter start on the largest
  practice input (337 games); limit is 2,000 ms.
- Edge robustness (all return code 0 with a valid answer file): input
  file under an unexpected name, BOM + extra whitespace, malformed JSON
  (→ empty list), empty games list, missing/odd-typed fields, duplicate
  ids, missing input directory (→ `answer.out` with an empty list),
  all-zero recent days. Any parse problem still writes a valid
  (possibly empty) answer instead of crashing.

## Known limits / main risk on hidden snapshots

- The week-kind classifier hinges on the platform-drift gap (no-breakout
  ~0.79 vs quiet ~0.91 combined ratio). A hidden no-breakout week drawn
  with unusually high drift, or a quiet week drawn low, flips the
  empty-list decision and costs that case outright (0 instead of 1.0, or
  0 instead of ~0.5). The gap in practice is wide, but it is a single
  threshold on a median.
- The age-60 gate is a hard structural bet: if a hidden snapshot's
  simulator draw lets a 60+-day game break out, it is excluded by design.
  Practice evidence (0/735) makes this unlikely.
- Growth-duration noise is irreducible: among similar-looking steady
  growers, the 30-day multiplier varies ~1.8× (residual σ 0.58 in log),
  so ranking within the top candidates is partly luck; viral weeks are
  forgiving (10 picks), quiet weeks are not (2–3 picks, one wrong
  rank-1 pick can drop the score below the bar).
- New launches and flat-then-rise games (~25% of breakouts combined)
  are only weakly predictable; the model treats them as capped lottery
  tickets rather than chasing them.
