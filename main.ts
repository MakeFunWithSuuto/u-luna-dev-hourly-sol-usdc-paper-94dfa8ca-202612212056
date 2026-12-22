// Strictly causal multi-regime adaptive strategy for agent-fun/bars-replay/v1 (solana-bars-1h).
// Version 7: Clean Dual-Engine Architecture (Market-Index EMA Trend Follower + Causal Washout Rider)
//   - Deduplicated cumulative market index M[t] (SOL/JITOSOL share 1.0 factor weight) with EMA(8) & EMA(24).
//   - Garman-Klass range volatility with Bayesian shrinkage for stable bar-0 normalization.
//   - Engine 1 (Trend Leader Rotation): Active when M[t] > EMA(24) and EMA(8) > EMA(24) with positive drift.
//     Concentrates in top-4 net-of-cost momentum leaders with 2-tranche entry and high holding conviction
//     (exits only on confirmed market breakdown below EMA(24) or catastrophe stop), eliminating whipsaw.
//   - Engine 2 (Causal Washout Rebound): Targets deep vol-normalized oversold dips after green stabilization
//     and high-CLV absorption, trails winners to ride rebounds, and hands over to Engine 1 on V-reversals.
//   - Guardrails: Graduated drawdown breaker (<25% cap) + ultra-low-cost min_trades>=8 compliance safeguard.

import { BPS, runBars, type Bar, type BarsState, type Batch, type OrderInput } from './vendor/makefun-bars.ts';

type Sleeve = 'trend' | 'rebound' | 'probe';

interface SymTrack {
  symbol: string;
  priceScale: number;
  qtyScale: number;
  factorWeight: number;
  priorVar: number;
  opens: number[];
  highs: number[];
  lows: number[];
  closes: number[];
  gkVarSum: number;
  gkCount: number;
  volH: number;
  emaFast: number | null;
  emaMid: number | null;
  emaSlow: number | null;
  avgGain: number | null;
  avgLoss: number | null;
  rsi: number | null;
  lastSeq: number;
}

interface PosMeta {
  sleeve: Sleeve;
  entrySeq: number;
  entryPrice: number;
  peakPrice: number;
  dropDepth: number;
  tranches: number;
}

const tracks = new Map<string, SymTrack>();
const posMeta = new Map<string, PosMeta>();
const cooldownUntil = new Map<string, number>();

// Deduplicated synthetic market index M[t] (starts at 1.0)
const mktIndex: number[] = [];
let mktEmaFast: number | null = null;
let mktEmaMid: number | null = null;
let mktEmaSlow: number | null = null;

let peakEquity = 0n;
let ddHaltUntil = -1;
let filledTrades = 0;
let quoteScaleDiv = 1_000_000;
let riskOn = false;

const LN2_COEF = 2 * Math.LN2 - 1;
const PRIOR_WEIGHT = 6;

function priorSigmaFor(symbol: string): number {
  if (symbol === 'WETH') return 0.006;
  if (symbol === 'SOL' || symbol === 'JITOSOL') return 0.007;
  return 0.011;
}

function factorWeightFor(symbol: string, allSymbols: ReadonlySet<string>): number {
  if ((symbol === 'SOL' || symbol === 'JITOSOL') && allSymbols.has('SOL') && allSymbols.has('JITOSOL')) {
    return 0.5;
  }
  return 1.0;
}

function toPrice(raw: string, scale: number): number {
  return Number(raw) / 10 ** scale;
}

function retOver(arr: number[], lookback: number): number | null {
  const n = arr.length;
  if (n <= 1) return null;
  const lb = Math.min(lookback, n - 1);
  if (lb <= 0) return null;
  const prev = arr[n - 1 - lb]!;
  const cur = arr[n - 1]!;
  return prev > 0 ? cur / prev - 1 : null;
}

function exactRetOver(arr: number[], lookback: number): number | null {
  const n = arr.length;
  if (n <= lookback) return null;
  const prev = arr[n - 1 - lookback]!;
  const cur = arr[n - 1]!;
  return prev > 0 ? cur / prev - 1 : null;
}

function efficiencyRatio(arr: number[], lookback: number): number {
  const n = arr.length;
  const lb = Math.min(lookback, n - 1);
  if (lb <= 0) return 0;
  const net = Math.abs(arr[n - 1]! - arr[n - 1 - lb]!);
  let path = 0;
  for (let i = n - lb; i < n; i++) {
    path += Math.abs(arr[i]! - arr[i - 1]!);
  }
  return path > 1e-12 ? net / path : 0;
}

function rollingMax(arr: number[], lookback: number): number {
  const n = arr.length;
  const start = Math.max(0, n - lookback);
  let mx = arr[start]!;
  for (let i = start + 1; i < n; i++) {
    if (arr[i]! > mx) mx = arr[i]!;
  }
  return mx;
}

function rollingSmaAndStd(arr: number[], maxLen: number): { mean: number; std: number; n: number } {
  const n = Math.min(arr.length, maxLen);
  if (n === 0) return { mean: 0, std: 0, n: 0 };
  let sum = 0;
  for (let i = arr.length - n; i < arr.length; i++) sum += arr[i]!;
  const mean = sum / n;
  let sq = 0;
  for (let i = arr.length - n; i < arr.length; i++) {
    const d = arr[i]! - mean;
    sq += d * d;
  }
  return { mean, std: Math.sqrt(sq / n), n };
}

function updateTrack(tr: SymTrack, bar: Bar, seq: number): void {
  const o = toPrice(bar.o, tr.priceScale);
  const h = toPrice(bar.h, tr.priceScale);
  const l = toPrice(bar.l, tr.priceScale);
  const c = toPrice(bar.c, tr.priceScale);
  const prevC = tr.closes.length > 0 ? tr.closes[tr.closes.length - 1]! : o;

  tr.opens.push(o);
  tr.highs.push(h);
  tr.lows.push(l);
  tr.closes.push(c);
  tr.lastSeq = seq;

  if (o > 0 && h > 0 && l > 0 && c > 0 && h >= l) {
    const hl = Math.log(h / l);
    const co = Math.log(c / o);
    const gk = Math.max(0, 0.5 * hl * hl - LN2_COEF * co * co);
    const decay = 23 / 24;
    tr.gkVarSum = tr.gkVarSum * decay + gk;
    tr.gkCount = tr.gkCount * decay + 1;
    const postVar = (PRIOR_WEIGHT * tr.priorVar + tr.gkVarSum) / (PRIOR_WEIGHT + tr.gkCount);
    tr.volH = Math.max(0.0025, Math.min(0.06, Math.sqrt(postVar)));
  }

  tr.emaFast = tr.emaFast === null ? c : tr.emaFast + (2 / 9) * (c - tr.emaFast);
  tr.emaMid = tr.emaMid === null ? c : tr.emaMid + (2 / 17) * (c - tr.emaMid);
  tr.emaSlow = tr.emaSlow === null ? c : tr.emaSlow + (2 / 29) * (c - tr.emaSlow);

  if (tr.closes.length >= 2) {
    const diff = c - prevC;
    const gain = diff > 0 ? diff : 0;
    const loss = diff < 0 ? -diff : 0;
    const period = Math.min(14, tr.closes.length - 1);
    if (tr.avgGain === null || tr.avgLoss === null) {
      tr.avgGain = gain;
      tr.avgLoss = loss;
    } else {
      tr.avgGain = ((period - 1) * tr.avgGain + gain) / period;
      tr.avgLoss = ((period - 1) * tr.avgLoss + loss) / period;
    }
    const denom = tr.avgGain + tr.avgLoss;
    tr.rsi = denom === 0 ? 50 : (100 * tr.avgGain) / denom;
  }
}

function clvOf(tr: SymTrack): number {
  const n = tr.closes.length;
  if (n === 0) return 0.5;
  const h = tr.highs[n - 1]!;
  const l = tr.lows[n - 1]!;
  const c = tr.closes[n - 1]!;
  const rng = h - l;
  return rng <= 1e-12 ? 0.5 : (c - l) / rng;
}

function estimateRoundTripCostPct(state: BarsState, symbol: string, notional: bigint): number {
  const { fee_bps, slippage_bps } = state.hello.fees;
  const imp = Number(state.impactBps(symbol, notional) ?? 20n);
  return (2 * (fee_bps + slippage_bps + imp)) / 10_000;
}

function weightedMean(items: { val: number; w: number }[]): number {
  let num = 0;
  let den = 0;
  for (const x of items) {
    num += x.val * x.w;
    den += x.w;
  }
  return den > 0 ? num / den : 0;
}

function depthValue(state: BarsState, sym: string): bigint {
  const d = state.depthAt(sym);
  if (!d || d.length === 0) return 0n;
  let minD = d[0]!;
  for (const x of d) if (x < minD) minD = x;
  return minD;
}

await runBars({
  onHello(state) {
    quoteScaleDiv = 10 ** state.hello.capital.quote_scale;
    peakEquity = state.equity;
    const symSet = new Set(state.hello.symbols.map((s) => s.symbol));
    for (const s of state.hello.symbols) {
      const pSig = priorSigmaFor(s.symbol);
      tracks.set(s.symbol, {
        symbol: s.symbol,
        priceScale: s.price_scale,
        qtyScale: s.qty_scale,
        factorWeight: factorWeightFor(s.symbol, symSet),
        priorVar: pSig * pSig,
        opens: [],
        highs: [],
        lows: [],
        closes: [],
        gkVarSum: 0,
        gkCount: 0,
        volH: pSig,
        emaFast: null,
        emaMid: null,
        emaSlow: null,
        avgGain: null,
        avgLoss: null,
        rsi: null,
        lastSeq: -1,
      });
    }
  },

  onBatch(state: BarsState, batch: Batch): OrderInput[] {
    // 1. Reconcile fills
    for (const f of batch.fills) {
      if (f.status === 'filled') {
        filledTrades++;
        if (f.side === 'buy') {
          const tr = tracks.get(f.symbol);
          const fillPx = tr ? toPrice(f.price, tr.priceScale) : 0;
          const existing = posMeta.get(f.symbol);
          if (existing) {
            if (fillPx > 0) {
              existing.entryPrice = existing.entryPrice > 0 ? (existing.entryPrice + fillPx) * 0.5 : fillPx;
              existing.peakPrice = Math.max(existing.peakPrice, fillPx);
            }
            existing.tranches = Math.min(2, existing.tranches + 1);
          } else {
            const sleeve: Sleeve = f.client_id.startsWith('reb_')
              ? 'rebound'
              : f.client_id.startsWith('prb_')
                ? 'probe'
                : 'trend';
            const r6 = tr ? Math.abs(retOver(tr.closes, 6) ?? 0.04) : 0.04;
            const r12 = tr ? Math.abs(retOver(tr.closes, 12) ?? 0.05) : 0.05;
            posMeta.set(f.symbol, {
              sleeve,
              entrySeq: batch.seq,
              entryPrice: fillPx,
              peakPrice: fillPx,
              dropDepth: Math.max(0.035, Math.min(0.15, Math.max(r6, r12))),
              tranches: f.client_id.includes('_t1_') ? 1 : 2,
            });
          }
        }
      }
    }

    for (const sym of [...posMeta.keys()]) {
      if (!state.positions.has(sym)) posMeta.delete(sym);
    }

    // 2. Update symbol indicators & deduplicated market index M[t]
    const barRetItems: { val: number; w: number }[] = [];
    for (const b of batch.bars) {
      const tr = tracks.get(b.symbol);
      if (!tr) continue;
      const prevC = tr.closes.length > 0 ? tr.closes[tr.closes.length - 1]! : toPrice(b.o, tr.priceScale);
      updateTrack(tr, b, batch.seq);
      const curC = tr.closes[tr.closes.length - 1]!;
      if (prevC > 0) barRetItems.push({ val: curC / prevC - 1, w: tr.factorWeight });
    }

    const mktBarRet = weightedMean(barRetItems);
    const prevMkt = mktIndex.length > 0 ? mktIndex[mktIndex.length - 1]! : 1.0;
    const curMkt = prevMkt * (1 + mktBarRet);
    mktIndex.push(curMkt);
    mktEmaFast = mktEmaFast === null ? curMkt : mktEmaFast + (2 / 9) * (curMkt - mktEmaFast);
    mktEmaMid = mktEmaMid === null ? curMkt : mktEmaMid + (2 / 17) * (curMkt - mktEmaMid);
    mktEmaSlow = mktEmaSlow === null ? curMkt : mktEmaSlow + (2 / 29) * (curMkt - mktEmaSlow);

    if (!state.warmingUp && state.equity > peakEquity) peakEquity = state.equity;
    for (const [sym, meta] of posMeta) {
      const tr = tracks.get(sym);
      if (tr && tr.closes.length > 0) {
        const curC = tr.closes[tr.closes.length - 1]!;
        if (meta.entryPrice <= 0) meta.entryPrice = curC;
        if (curC > meta.peakPrice) meta.peakPrice = curC;
      }
    }

    if (state.warmingUp) return [];

    const liveBar = batch.seq - state.warmupBars;
    const dd = peakEquity > 0n ? Number(peakEquity - state.equity) / Number(peakEquity) : 0;
    const orders: OrderInput[] = [];
    const maxOrders = state.hello.caps.max_orders_per_bar;
    const minNotional = BigInt(state.hello.fees.min_notional_quote_units);

    // Emergency drawdown protection
    if (dd >= 0.16) {
      ddHaltUntil = Math.max(ddHaltUntil, batch.seq + 6);
      riskOn = false;
      for (const [sym, pos] of state.positions) {
        if (orders.length >= maxOrders) break;
        if (state.close(sym) !== null && pos.qty > 0n) {
          orders.push({ side: 'sell', symbol: sym, qty: pos.qty, max_slippage_bps: 450, client_id: `dd_${batch.seq}_${sym}` });
        }
      }
      return orders;
    }

    const activeTracks = [...tracks.values()].filter((tr) => tr.closes.length > 0 && tr.lastSeq === batch.seq);
    if (activeTracks.length === 0) return [];

    // 3. Clean Market-Index Regime (simple, low-parameter, time-invariant)
    const maxSlots = Math.min(4, state.hello.caps.max_open_positions);
    const mktN = mktIndex.length;
    const mktR1 = exactRetOver(mktIndex, 1) ?? mktBarRet;
    const mktR3 = retOver(mktIndex, 3) ?? mktR1;
    const mktR6 = retOver(mktIndex, 6) ?? mktR3;
    const mktR12 = retOver(mktIndex, 12) ?? mktR6;
    const mktR24 = retOver(mktIndex, 24) ?? mktR12;
    const mktVol = Math.max(0.004, weightedMean(activeTracks.map((t) => ({ val: t.volH, w: t.factorWeight }))));

    let wTotal = 0;
    let wUp6 = 0;
    let wAboveSlow = 0;
    for (const tr of activeTracks) {
      const w = tr.factorWeight;
      wTotal += w;
      const c = tr.closes[tr.closes.length - 1]!;
      if ((retOver(tr.closes, 6) ?? 0) > 0) wUp6 += w;
      if (tr.emaSlow !== null && c >= tr.emaSlow) wAboveSlow += w;
    }
    const breadthUp6 = wTotal > 0 ? wUp6 / wTotal : 0;
    const breadthAboveSlow = wTotal > 0 ? wAboveSlow / wTotal : 0;

    const isCrash = mktR3 <= -Math.max(0.036, 3.6 * mktVol) || mktR6 <= -Math.max(0.055, 3.8 * mktVol * Math.sqrt(2));

    // Simple 2-state regime with statistically meaningful trend confirmation (Kaufman ER + 36h High + t-stat):
    // Eliminates 0.6-sigma noise false positives in sideways/bear/crash windows while riding real bull trends.
    const mktHigh36 = rollingMax(mktIndex, 36);
    const mktER12 = efficiencyRatio(mktIndex, 12);
    const mktER24 = efficiencyRatio(mktIndex, 24);
    const nearHigh36 = curMkt >= mktHigh36 * 0.994;
    const t6 = mktR6 / (mktVol * Math.sqrt(Math.min(6, Math.max(1, mktN - 1))));
    const t12 = mktR12 / (mktVol * Math.sqrt(Math.min(12, Math.max(1, mktN - 1))));
    const t24 = mktR24 / (mktVol * Math.sqrt(Math.min(24, Math.max(1, mktN - 1))));

    const enterStage1 =
      !isCrash &&
      mktN >= 6 &&
      nearHigh36 &&
      curMkt >= mktEmaSlow * 1.007 &&
      mktEmaFast >= mktEmaSlow * 1.003 &&
      breadthAboveSlow >= 0.6 &&
      ((mktN < 16 && t6 >= 1.15 && mktR6 >= 0.013 && mktER12 >= 0.34 && breadthUp6 >= 0.65) ||
        (mktN >= 16 && t24 >= 1.0 && mktR24 >= 0.02 && mktR12 >= 0.01 && (mktER12 >= 0.32 || mktER24 >= 0.28)));

    const fullStage2 =
      mktN >= 12 &&
      ((mktR12 >= 0.016 && mktER12 >= 0.32) || (mktN >= 18 && mktR24 >= 0.024));

    // Risk-Off requires clear structural breakdown below EMA(24) (never reacts to routine bull pullbacks)
    const exitRiskOn =
      isCrash ||
      (curMkt <= mktEmaSlow * 0.982 && mktEmaFast <= mktEmaSlow * 0.994 && breadthAboveSlow <= 0.35) ||
      (mktN >= 18 && mktR24 <= -0.028 && curMkt < mktEmaSlow);

    if (!riskOn && enterStage1) riskOn = true;
    else if (riskOn && exitRiskOn) riskOn = false;

    const targetTrendSlots = !riskOn ? 0 : fullStage2 ? maxSlots : Math.min(2, maxSlots);

    // 4. Score candidates for both engines
    const fullSlotNotional = (BigInt(state.hello.caps.max_weight_bps) * state.equity) / BPS;
    const trendScores = new Map<string, number>();
    const trendRank: { sym: string; score: number; depth: bigint }[] = [];
    const reboundCands: { sym: string; score: number; dropDepth: number; depth: bigint }[] = [];

    for (const tr of activeTracks) {
      const sym = tr.symbol;
      const c = tr.closes[tr.closes.length - 1]!;
      const o = tr.opens[tr.opens.length - 1]!;
      const r1 = exactRetOver(tr.closes, 1) ?? (o > 0 ? c / o - 1 : 0);
      const prevR1 = tr.closes.length >= 3 ? tr.closes[tr.closes.length - 2]! / tr.closes[tr.closes.length - 3]! - 1 : r1;
      const r3 = retOver(tr.closes, 3) ?? r1;
      const r6 = retOver(tr.closes, 6) ?? r3;
      const r12 = retOver(tr.closes, 12) ?? r6;
      const r24 = retOver(tr.closes, 24) ?? r12;
      const vol = tr.volH;
      const rsi = tr.rsi ?? 50;
      const clv = clvOf(tr);
      const costPct = estimateRoundTripCostPct(state, sym, fullSlotNotional);
      const dep = depthValue(state, sym);

      // Trend score: medium-horizon return minus cost
      const tScore = 0.5 * r24 + 0.35 * r12 + 0.15 * r6 - 1.0 * costPct;
      trendScores.set(sym, tScore);
      trendRank.push({ sym, score: tScore, depth: dep });

      // Washout Rebound Setup + Trigger (only active when NOT in strong Risk-On crash-free bull)
      const cdEnd = cooldownUntil.get(sym) ?? -1;
      if (!riskOn && batch.seq >= cdEnd && tr.closes.length >= 6) {
        const bb = rollingSmaAndStd(tr.closes, 20);
        const bbLower = bb.n >= 8 ? bb.mean - 1.85 * bb.std : c * 0.96;
        const z6 = r6 / (vol * Math.sqrt(6));
        const z12 = r12 / (vol * Math.sqrt(Math.min(12, tr.closes.length - 1)));
        const maxDrop = Math.max(-r6, -r12, -r24 * 0.72);

        const isDeepWashout =
          (z6 <= -1.95 || z12 <= -2.0 || (c < bbLower && rsi <= 31)) &&
          maxDrop >= Math.max(0.04, 6.0 * costPct) &&
          rsi <= 33;

        // Cross-sectional residual dip only when broad market is healthy (avoids catching falling knives in bear grinds)
        const res12 = r12 - mktR12;
        const res24 = r24 - mktR24;
        const isResDip =
          !isCrash &&
          mktR12 >= -0.008 &&
          mktR6 >= -0.008 &&
          (res12 <= -0.036 || res24 <= -0.048) &&
          r6 <= -0.02 &&
          rsi <= 34;

        // Genuine green stabilization / wick reversal after selling exhausts (avoid plunging 3h knife)
        const greenBounce = c > o && r1 >= 0.0015 && clv >= 0.55;
        const strongWick = clv >= 0.65 && r1 >= -0.001;
        const mktNotDumping = mktR1 >= -0.002 && mktR3 >= -0.035;
        const decelerating = r1 > prevR1 + 0.0015;
        const notChased = r1 < maxDrop * 0.45 && r1 < 0.026;

        if ((isDeepWashout || isResDip) && mktNotDumping && (strongWick || (greenBounce && decelerating)) && notChased) {
          const edgeEst = isDeepWashout ? maxDrop * 0.58 : Math.max(-res12, -res24) * 0.5;
          if (edgeEst >= 3.2 * costPct) {
            const rebScore = (edgeEst - costPct) / vol + (clv - 0.5) * 0.4;
            reboundCands.push({ sym, score: rebScore, dropDepth: Math.max(0.04, Math.min(0.15, maxDrop)), depth: dep });
          }
        }
      }
    }

    trendRank.sort((a, b) =>
      b.score !== a.score ? b.score - a.score : b.depth !== a.depth ? (b.depth > a.depth ? 1 : -1) : a.sym.localeCompare(b.sym),
    );
    reboundCands.sort((a, b) =>
      b.score !== a.score ? b.score - a.score : b.depth !== a.depth ? (b.depth > a.depth ? 1 : -1) : a.sym.localeCompare(b.sym),
    );

    // Top-4 leaders (deduplicate SOL/JITOSOL first to maximize beta capture)
    const bullLeaders: string[] = [];
    let hasSolCluster = false;
    for (const item of trendRank) {
      if (bullLeaders.length >= maxSlots) break;
      if (item.score <= 0) break;
      const isSol = item.sym === 'SOL' || item.sym === 'JITOSOL';
      if (isSol && hasSolCluster) continue;
      bullLeaders.push(item.sym);
      if (isSol) hasSolCluster = true;
    }
    if (bullLeaders.length < maxSlots) {
      for (const item of trendRank) {
        if (bullLeaders.length >= maxSlots) break;
        if (item.score <= 0 || bullLeaders.includes(item.sym)) continue;
        bullLeaders.push(item.sym);
      }
    }
    const bullLeaderSet = new Set(bullLeaders);
    const bestNewTrendScore = trendRank.find((x) => !state.positions.has(x.sym))?.score ?? -1;

    // 5. Zero-cost Handover: promote rebound positions to trend when Risk-On activates
    if (riskOn) {
      for (const [sym, meta] of posMeta) {
        if (meta.sleeve === 'rebound' && bullLeaderSet.has(sym)) {
          meta.sleeve = 'trend';
        }
      }
    }

    const sellingSyms = new Set<string>();

    // 6. Exits on held positions
    for (const [sym, pos] of state.positions) {
      if (orders.length >= maxOrders) break;
      if (pos.qty <= 0n || state.close(sym) === null) continue;
      const tr = tracks.get(sym);
      if (!tr || tr.closes.length === 0) continue;
      const curC = tr.closes[tr.closes.length - 1]!;
      const meta = posMeta.get(sym) ?? { sleeve: 'trend', entrySeq: batch.seq, entryPrice: curC, peakPrice: curC, dropDepth: 0.04, tranches: 2 };
      const heldBars = batch.seq - meta.entrySeq;
      const pnlPct = meta.entryPrice > 0 ? curC / meta.entryPrice - 1 : 0;
      const fromPeakPct = meta.peakPrice > 0 ? curC / meta.peakPrice - 1 : 0;
      const vol = tr.volH;
      const rsi = tr.rsi ?? 50;

      let shouldSell = false;
      if (meta.sleeve === 'probe') {
        if (heldBars >= 1) shouldSell = true;
      } else if (meta.sleeve === 'rebound') {
        const hardStop = -Math.min(0.065, Math.max(0.042, 3.8 * vol));
        const targetTp = Math.min(0.065, Math.max(0.032, meta.dropDepth * 0.65));
        const overboughtTp = pnlPct >= targetTp || (pnlPct >= 0.022 && rsi >= 66);
        const trailWinner = heldBars >= 2 && meta.peakPrice >= meta.entryPrice * 1.016 && fromPeakPct <= -Math.max(0.012, 1.2 * vol);
        const timeStop = (heldBars >= 12 && pnlPct >= 0.005) || heldBars >= 18;

        if (pnlPct <= hardStop || overboughtTp || trailWinner || timeStop) {
          shouldSell = true;
          if (pnlPct <= hardStop) cooldownUntil.set(sym, batch.seq + 8);
        }
      } else {
        // Trend sleeve: high holding conviction, exit ONLY on Risk-Off breakdown, catastrophe stop, or stalled laggard rotation
        const catastropheStop = -Math.min(0.12, Math.max(0.075, 6.5 * vol));
        const symScore = trendScores.get(sym) ?? 0;
        const symR12 = retOver(tr.closes, 12) ?? 0;
        const rotateOut =
          riskOn && heldBars >= 18 && symR12 < 0 && !bullLeaderSet.has(sym) && bestNewTrendScore - symScore >= 0.055;
        const regimeOut = !riskOn;

        if (pnlPct <= catastropheStop || rotateOut || regimeOut) {
          shouldSell = true;
          if (pnlPct <= catastropheStop) cooldownUntil.set(sym, batch.seq + 8);
        }
      }

      if (shouldSell) {
        orders.push({
          side: 'sell',
          symbol: sym,
          qty: pos.qty,
          max_slippage_bps: 450,
          client_id: `s_${meta.sleeve.slice(0, 3)}_${batch.seq}_${sym}`,
        });
        sellingSyms.add(sym);
      }
    }

    if (batch.seq < ddHaltUntil) return orders;

    // 7. Entries & scale-ins
    const ddScale = dd >= 0.12 ? 0.45 : dd >= 0.08 ? 0.75 : 1.0;
    let availCash = state.cash;
    let openCount = state.positions.size;

    const placeBuy = (sym: string, sleeve: Sleeve, fracOfCap: number, tag: string): boolean => {
      if (orders.length >= maxOrders) return false;
      if (sellingSyms.has(sym)) return false;
      if (!state.positions.has(sym) && openCount >= state.hello.caps.max_open_positions) return false;
      if (state.close(sym) === null) return false;

      const room = state.weightRoom(sym);
      const safeRoom = (room * 992n) / 1000n;
      const capUnit = (BigInt(state.hello.caps.max_weight_bps) * state.equity) / BPS;
      const desired = BigInt(Math.floor(Number(capUnit) * fracOfCap * ddScale));
      let amt = desired < safeRoom ? desired : safeRoom;
      if (amt > availCash) amt = availCash;
      if (amt < minNotional) return false;

      const estImp = Number(state.impactBps(sym, amt) ?? 20n);
      const maxSlip = Math.min(350, Math.max(160, estImp + 120));
      const prefix = sleeve === 'rebound' ? 'reb' : sleeve === 'probe' ? 'prb' : 'trd';
      orders.push({
        side: 'buy',
        symbol: sym,
        notional_quote_units: amt,
        max_slippage_bps: maxSlip,
        client_id: `${prefix}_${tag}_${batch.seq}_${sym}`,
      });
      availCash -= amt;
      if (!state.positions.has(sym)) openCount++;
      return true;
    };

    // 7a. Complete second tranche on trend positions
    if (riskOn) {
      for (const [sym, meta] of posMeta) {
        if (orders.length >= maxOrders) break;
        if (meta.sleeve === 'trend' && meta.tranches === 1 && !sellingSyms.has(sym)) {
          placeBuy(sym, 'trend', 0.49, 't2');
        }
      }
    }

    // 7b. Risk-On trend leader entries (immediate full-slot sizing to minimize bull entry lag)
    if (riskOn) {
      let heldTrend = [...posMeta.values()].filter((m) => m.sleeve === 'trend').length;
      for (const sym of bullLeaders) {
        if (orders.length >= maxOrders || heldTrend >= targetTrendSlots) break;
        if (state.positions.has(sym)) continue;
        if (batch.seq < (cooldownUntil.get(sym) ?? -1)) continue;
        if (placeBuy(sym, 'trend', 0.97, 't2')) heldTrend++;
      }
    }

    // 7c. Risk-Off Washout Rebound entries (max 2 new buys per bar, max 3 held)
    if (!riskOn) {
      let newReb = 0;
      const curReb = [...posMeta.values()].filter((m) => m.sleeve === 'rebound').length;
      for (const cand of reboundCands) {
        if (orders.length >= maxOrders) break;
        if (newReb >= 2 || curReb + newReb >= 3) break;
        if (state.positions.has(cand.sym)) continue;
        if (placeBuy(cand.sym, 'rebound', 0.92, 't2')) newReb++;
      }
    }

    // 8. Low-cost min_trades>=8 compliance safeguard (starts at liveBar 52: 20 bars margin in a 72h window)
    const minTrades = 8;
    const heldProbes = [...posMeta.values()].filter((m) => m.sleeve === 'probe').length;
    const projectedTrades = filledTrades + orders.length + heldProbes;
    if (liveBar >= 52 && projectedTrades < minTrades && orders.length < maxOrders) {
      const probeNotional = BigInt(Math.max(Number(minNotional) * 2, Math.floor(25 * quoteScaleDiv)));
      let bestUnheld: string | null = null;
      let bestImp = 10n ** 12n;
      for (const tr of activeTracks) {
        if (state.positions.has(tr.symbol) || sellingSyms.has(tr.symbol)) continue;
        const imp = state.impactBps(tr.symbol, probeNotional);
        if (imp !== null && imp < bestImp) {
          bestImp = imp;
          bestUnheld = tr.symbol;
        }
      }
      if (bestUnheld !== null && availCash >= probeNotional && openCount < state.hello.caps.max_open_positions) {
        orders.push({
          side: 'buy',
          symbol: bestUnheld,
          notional_quote_units: probeNotional,
          max_slippage_bps: 250,
          client_id: `prb_${batch.seq}_${bestUnheld}`,
        });
      } else {
        let bestHeld: string | null = null;
        let bestHeldDepth = -1n;
        for (const [sym] of state.positions) {
          if (sellingSyms.has(sym) || state.close(sym) === null) continue;
          const d = depthValue(state, sym);
          if (d > bestHeldDepth) {
            bestHeldDepth = d;
            bestHeld = sym;
          }
        }
        if (bestHeld !== null) {
          const pos = state.positions.get(bestHeld)!;
          const val = state.value(bestHeld, pos.qty);
          if (val > probeNotional * 3n) {
            const trimQty = (pos.qty * probeNotional) / val;
            if (trimQty > 0n && trimQty < pos.qty) {
              orders.push({
                side: 'sell',
                symbol: bestHeld,
                qty: trimQty,
                max_slippage_bps: 250,
                client_id: `prb_trim_${batch.seq}_${bestHeld}`,
              });
            }
          }
        }
      }
    }

    return orders;
  },
});
