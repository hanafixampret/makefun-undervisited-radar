// Undervisited Radar — Roblox breakout forecaster.
// make.fun bounty u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4
//
// Strategy: a logistic-regression ranker over robust growth features of each
// eligible game's 14-day visit history, plus a platform-level gate that
// answers the empty list on flat (no-breakout) weeks.
//
// What the model learned from the 12 practice snapshots:
//  - breakouts are SMOOTH steady growers (high Theil-Sen slope with a clean
//    log-linear fit); decoys are single-day spikes that fade — the robust
//    Theil-Sen slope and its interaction with fit quality carry the signal,
//    while a naive OLS log-slope is inflated by end-spikes and fails.
//  - young launches with strong favourites / session time can break out from
//    almost no history, so age interacts with fav and session.
//  - no-breakout weeks are cleanly separated by platform growth: the whole
//    platform's last-3-days / first-3-days total visits is 0.98–1.04 on
//    no-breakout weeks and 1.14–2.09 on breakout weeks, so the gate sits at
//    1.08 and the empty list scores 1.0 there.
//  - some games are flat in-window and only rise afterwards; those are
//    unpredictable by design, so the model never forces 10 picks — it emits
//    only games with P >= 0.25, up to 10.
//
// Node 22, standard library only. Reads every <id>.in in the input dir and
// writes <id>.out next to it in the output dir:
//   MAKEFUN_INPUT_DIR  (default /input)  / MAKEFUN_OUTPUT_DIR (default /output)
// One case at a time in the grader; deterministic; ~milliseconds per case.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const GATE = 1.08; // platform last3/first3 growth below this -> empty list
const THRESH = 0.25; // minimum breakout probability to emit a pick
const MAX_PICKS = 10;

// Logistic model fitted (l2 = 0.5) on all 12 practice snapshots.
// w[0] is the intercept; w[1..20] weight the 20 standardized features below.
const W = [-4.919854588165941, 0.4430886345453831, 0.6408043428473024, 0.3595779661879996, -0.2763991594431742, -0.3997959172072703, 0.13702932683855232, 0.4119593192683678, 0.20811328340144178, -0.4781364823558867, 0.5730174747896337, 0.0754395867917402, 0.24348308036583186, 0.2472271072369127, -0.24348308036584623, 1.2742446885849452, -0.08793027974766916, 0.21903386859602922, -0.38224282507439394, -0.3946069907376381, -0.3083950987776395];
const MU = [4.568440973111975, 4.624822707388195, 0.008996292226573983, 0.006369687680772973, 0.015304245557932555, 0.38477518617973894, 0.052467210006016916, 0.6949354838709673, 3.5727746340272803, 8.059431624644303, 0.9030683147625971, 0.1477419354838709, 11.446982157075968, 0.8522580645161282, 0.0054332954447656925, 0.04331353074829194, 0.11036559139784947, 0.832705068995873, 0.840030749148558, -0.05638173427622566];
const SD = [1.663156703764628, 1.5022400161672886, 0.07930166811329022, 0.014546657590685989, 0.0867173022456612, 0.33525198298964953, 0.02984697592663667, 0.38740678636009845, 1.5817431165028097, 1.3163214094674833, 1.5178966573692816, 0.28769713914976697, 0.07147674985333805, 0.2876971391497669, 0.06422814341698468, 0.11584962780415341, 0.2942067085595589, 2.076415519640026, 1.4607908183149345, 0.7319055793934717];

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

const clamp = (x: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, x));
const log1p = (x: number): number => Math.log(x + 1);

/** Median of the pairwise slopes of (day, log visits) over non-zero days. */
function theilSen(xs: number[], ys: number[]): number {
  const slopes: number[] = [];
  for (let i = 0; i < xs.length; i++) {
    for (let j = i + 1; j < xs.length; j++) {
      slopes.push((ys[j] - ys[i]) / (xs[j] - xs[i]));
    }
  }
  if (slopes.length === 0) return 0;
  slopes.sort((a, b) => a - b);
  return slopes[Math.floor(slopes.length / 2)];
}

/** OLS slope and R^2 of log visits against day index, non-zero days only. */
function logLinear(xs: number[], ys: number[]): [number, number] {
  if (xs.length < 3) return [0, 0];
  const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
  const my = ys.reduce((a, b) => a + b, 0) / ys.length;
  let sxy = 0;
  let sxx = 0;
  for (let i = 0; i < xs.length; i++) {
    sxy += (xs[i] - mx) * (ys[i] - my);
    sxx += (xs[i] - mx) ** 2;
  }
  const slope = sxx === 0 ? 0 : sxy / sxx;
  let ssTot = 0;
  let ssRes = 0;
  for (let i = 0; i < xs.length; i++) {
    const yh = my + slope * (xs[i] - mx);
    ssTot += (ys[i] - my) ** 2;
    ssRes += (ys[i] - yh) ** 2;
  }
  return [slope, ssTot > 0 ? 1 - ssRes / ssTot : 0];
}

/** The 20 features the logistic model was fitted on, in fitted order. */
function features(g: Game): number[] {
  const d = g.daily_visits;
  const n = d.length;
  const nz: number[] = [];
  for (let i = 0; i < n; i++) if (d[i] > 0) nz.push(i);
  const xs = nz;
  const ys = nz.map((i) => Math.log(d[i]));
  const ts = clamp(theilSen(xs, ys), -0.3, 0.6);
  const [ols, r2] = logLinear(xs, ys);
  const last3 = [...d.slice(-3)].sort((a, b) => a - b)[1];
  const base = [...d.slice(0, -2)].sort((a, b) => a - b);
  const baseMed = base.length > 0 ? base[Math.floor(base.length / 2)] : 1;
  const spike = Math.max(...d.slice(-2)) / Math.max(baseMed, 1);
  const last7 = d.slice(-7).reduce((a, b) => a + b, 0) / 7;
  const fav = g.visits > 0 ? g.favorites / g.visits : 0;
  const young = g.days_since_release <= 7 ? 1 : 0;
  const zeros = d.filter((v) => v === 0).length;
  const half = Math.floor(n / 2);
  const h1 = d.slice(0, half).map(log1p);
  const h2 = d.slice(half).map(log1p);
  const acc = h2.reduce((a, b) => a + b, 0) / h2.length - h1.reduce((a, b) => a + b, 0) / h1.length;
  return [
    log1p(last3),
    log1p(last7),
    ts,
    ts * ts,
    clamp(ols, -0.3, 0.6),
    r2,
    Math.min(fav, 0.2),
    g.avg_session_min / 20,
    Math.log(g.days_since_release),
    Math.log(g.visits),
    Math.log(Math.min(spike, 50)),
    zeros / n,
    Math.log(Math.max(100000 - g.visits, 1)),
    xs.length / n,
    ts * Math.max(r2, 0),
    young * Math.min(fav, 0.2) * 5,
    young * (g.avg_session_min / 20),
    young * log1p(last3),
    acc,
    log1p(last3) - log1p(last7),
  ];
}

/** Breakout probability for one eligible game. */
function breakoutProb(g: Game): number {
  const f = features(g);
  let z = W[0];
  for (let i = 0; i < 20; i++) z += W[i + 1] * ((f[i] - MU[i]) / SD[i]);
  z = clamp(z, -30, 30);
  return 1 / (1 + Math.exp(-z));
}

/** Platform growth: all games' total visits, last-3-days mean over first-3-days mean. */
function platformGrowth(games: Game[]): number {
  const n = games[0].daily_visits.length;
  const tot: number[] = [];
  for (let day = 0; day < n; day++) {
    let s = 0;
    for (const g of games) s += g.daily_visits[day];
    tot.push(s);
  }
  const first = tot.slice(0, 3).reduce((a, b) => a + b, 0) / 3;
  const last = tot.slice(-3).reduce((a, b) => a + b, 0) / 3;
  return last / Math.max(first, 1);
}

/** Rank the eligible games of one snapshot, most-confident first. */
function rankSnapshot(snap: { games: Game[] }): string[] {
  const games = snap.games;
  if (games.length === 0) return [];
  if (platformGrowth(games) < GATE) return [];
  const scored: { id: string; p: number }[] = [];
  for (const g of games) {
    if (g.visits >= 25000) continue; // ineligible: not undervisited
    const p = breakoutProb(g);
    if (p >= THRESH) scored.push({ id: g.id, p });
  }
  scored.sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : 1));
  return scored.slice(0, MAX_PICKS).map((s) => s.id);
}

function main(): void {
  mkdirSync(OUTPUT_DIR, { recursive: true });
  const files = readdirSync(INPUT_DIR).filter((f) => f.endsWith('.in')).sort();
  for (const f of files) {
    const id = f.slice(0, -3);
    const snap = JSON.parse(readFileSync(join(INPUT_DIR, f), 'utf8'));
    const ranked = rankSnapshot(snap);
    writeFileSync(join(OUTPUT_DIR, `${id}.out`), JSON.stringify({ ranked }) + '\n');
  }
}

main();
