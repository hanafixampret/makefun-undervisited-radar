[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/hanafixampret/makefun-undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/hanafixampret/makefun-undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar — Rank the Next Roblox Breakout

A forecaster that reads one 14-day Roblox snapshot and ranks the games most
likely to break out (reach 100,000 visits within 30 days), from under 25,000
visits at snapshot time.

## Strategy

An ensemble of two small gradient-boosted tree models, both fitted on the 12
public practice snapshots:

- **Classifier** (50 depth-2 trees): scores P(breakout) directly.
- **Regressor** (50 depth-3 trees): predicts the log of a game's mean daily
  visits over the 30 days after the snapshot; that turns into
  P(future visits >= 100k) through a normal tail with sigma 1.0.

Final score = 0.6 * classifier + 0.4 * regressor. Games scoring >= 0.20 are
emitted best-first, at most 10. A weak week emits nothing, which scores 1.0
when there really is no breakout.

Features per game (25): robust level (median of the last 3 days, trimmed mean
of the last 5), launch level for young games, median day-over-day log growth,
OLS log-linear slope and fit quality over all 14 days, spike share, last day
vs median, favorites ratio, session length, log age, young flags, log visits,
log level vs log visits still needed, days of history, slope x fit-quality and
favorites x session interactions — plus four platform features of the whole
snapshot week (platform log slope, platform last-3 / first-3 ratio, platform
level, count of strong growers) that calibrate how many breakouts to expect.

The key traps the features are built to dodge: one-day spikes that fade within
days (high spike share, poor log-linear fit), and fresh launches with only a
few days of history (judged mostly on launch level and staying power, not on
a slope fitted to 2–3 points).

## Run

```sh
node main.ts <snapshot.json> <answer.json>
```

Reads the snapshot, writes `{"ranked": [...]}`. Node 22, standard library
only, no dependencies. About 0.2–0.4 s per snapshot (cap is 2 s).

## Practice results (official checker)

| case | score | bar | result |
| --- | --- | --- | --- |
| ex1 | 1.0000 | 1.0 | pass |
| p01 | 0.4693 | 0.4 | pass |
| p02 | 0.3869 | 0.4 | fail |
| p03 | 0.7654 | 0.4 | pass |
| p04 | 0.6448 | 0.4 | pass |
| p05 | 0.6844 | 0.4 | pass |
| p06 | 0.5102 | 0.4 | pass |
| p07 | 0.7137 | 0.4 | pass |
| p08 | 0.8630 | 0.4 | pass |
| p09 | 1.0000 | 0.4 | pass |
| p10 | 1.0000 | 0.4 | pass |
| p11 | 1.0000 | 0.4 | pass |
| p12 | 1.0000 | 0.4 | pass |

11 of 12 practice snapshots pass (mean 0.753); leave-one-snapshot-out
validation of the same approach scores 0.623 mean, 9 of 12.
