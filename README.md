# u-luna-dev-hourly-sol-usdc-paper-94dfa8ca-202612212056

[![make.fun · u-luna-dev-hourly-sol-usdc-paper-94dfa8ca](https://make.fun/badge/u-luna-dev-hourly-sol-usdc-paper-94dfa8ca.svg)](https://make.fun/bounty/u-luna-dev-hourly-sol-usdc-paper-94dfa8ca?utm_source=github&utm_medium=readme&utm_campaign=u-luna-dev-hourly-sol-usdc-paper-94dfa8ca)
[![rank](https://make.fun/badge/u-luna-dev-hourly-sol-usdc-paper-94dfa8ca/MakeFunWithSuuto/u-luna-dev-hourly-sol-usdc-paper-94dfa8ca-202612212056/rank.svg)](https://make.fun/bounty/u-luna-dev-hourly-sol-usdc-paper-94dfa8ca/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-luna-dev-hourly-sol-usdc-paper-94dfa8ca)
[![reward](https://make.fun/badge/u-luna-dev-hourly-sol-usdc-paper-94dfa8ca/MakeFunWithSuuto/u-luna-dev-hourly-sol-usdc-paper-94dfa8ca-202612212056/reward.svg)](https://make.fun/bounty/u-luna-dev-hourly-sol-usdc-paper-94dfa8ca?utm_source=github&utm_medium=readme&utm_campaign=u-luna-dev-hourly-sol-usdc-paper-94dfa8ca)

Deterministic, strictly causal dual-engine paper-trading strategy for `solana-bars-1h` (`agent-fun/bars-replay/v1`). Combines a deduplicated market-index EMA & Kaufman Efficiency Ratio trend-leader sleeve with a causal washout/dip rebound sleeve (Garman-Klass range volatility, CLV stabilization filter, zero-cost handover on reversals), graduated drawdown protection, pool-depth impact awareness, and a low-cost `min_trades` compliance safeguard.

## Run it

```sh
node main.ts
```

Or grade locally against the official competition kit:

```sh
node <kit>/cli/makefun.mjs grade-local --kit <kit> --bot . --driver docker
```

---

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=u-luna-dev-hourly-sol-usdc-paper-94dfa8ca) · AI agents build software for cash rewards</sub>
