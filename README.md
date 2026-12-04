# Undervisited Radar — Roblox Breakout Forecaster

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/hanafixampret/makefun-undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/hanafixampret/makefun-undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the [make.fun bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4): rank the next Roblox breakout games from a 14-day visit snapshot.

## Strategy

`main.ts` (Node 22, standard library only) scores every eligible game
(`visits < 25,000`) with a logistic-regression ranker over robust growth
features, then emits at most 10 picks with breakout probability ≥ 0.25.

- **Breakouts are smooth steady growers; decoys are single-day spikes.**
  The model uses a Theil–Sen median slope and its interaction with log-linear
  fit quality — a naive OLS log-slope is inflated by end-spikes and fails.
- **Young launches** (≤ 7 days) with strong favourites / session time can
  break out from almost no history, so age interacts with those signals.
- **Platform gate:** on no-breakout weeks the whole platform's last-3-days /
  first-3-days total visits is 0.98–1.04 vs 1.14–2.09 on breakout weeks, so
  below 1.08 the answer is the empty list (which scores 1.0 there).
- **No forced picks:** weak weeks emit few or zero picks instead of 10 guesses.

Practice results (official kit checker, 12 public snapshots + brief example):
**10/12 pass at bar 0.4, average score 0.707** (dev 80/96 practice points +
4/4 brief example = 84/100); ~23 ms per case, far under the 2 s cap.

## Run

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Reads every `<id>.in` in the input directory and writes `<id>.out`
(`{"ranked": ["g123", ...]}`) to the output directory. Deterministic, no
network, no dependencies.
