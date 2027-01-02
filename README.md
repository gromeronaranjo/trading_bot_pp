# Stockformer and Monte Carlo tree search

The planner earned a mean gross return of **1.68%** across five 20-session simulations. An equal-weight portfolio of the same 23 stocks earned **2.98%**. The planner finished ahead in April 2025, the only window in which the benchmark lost money.

## Backtest

Each window starts with 1,000 USD in cash. The planner makes one forecast using data through the preceding close. It schedules trades at every other session’s open, then carries any remaining positions to the twentieth close. The benchmark invests equal dollar amounts at the first open and holds through the same close.

| First open to final close | Ending equity (USD) | Planner | Equal weight | Difference (pp) |
| --- | ---: | ---: | ---: | ---: |
| Apr 1–29, 2025 | 1,029.21 | +2.92% | −2.12% | +5.04 |
| Jul 1–29, 2025 | 1,021.74 | +2.17% | +2.97% | −0.79 |
| Oct 1–28, 2025 | 1,016.56 | +1.66% | +3.97% | −2.32 |
| Jan 2–30, 2026 | 1,007.00 | +0.70% | +4.02% | −3.32 |
| Apr 1–29, 2026 | 1,009.42 | +0.94% | +6.04% | −5.10 |
| **Mean** | **1,016.79** | **+1.68%** | **+2.98%** | **−1.30** |

Returns come from the five saved trading ledgers and their recorded opening and closing prices. Differences use unrounded returns. The windows start on the first trading day of successive quarters and reset cash each time. Fractional shares are allowed. Fees, slippage, financing and separate dividend payments are excluded.

## Direction forecasts

[Stockformer](models/stockformer.py) takes 20 sessions of 362 features per stock and forecasts returns and their signs for each of the next two sessions. The [training loop](train/train_stockformer.py) checks the first four batches of the test split, giving 64 overlapping windows × 2 horizons × 23 stocks.

| Direction estimate | Correct labels | Accuracy |
| --- | ---: | ---: |
| Always predict a positive return | 1,528 / 2,944 | 51.90% |
| Highest logged accuracy, step 1,080 | 1,554 / 2,944 | 52.79% |
| Last logged accuracy, step 2,200 | 1,529 / 2,944 | 51.94% |

The training loop selects the checkpoint on that same accuracy measure. The final check beat the constant prediction by one label. The portfolio simulations above use later dates.

## Running a forecast

The [tree search](mcts/mcts_algorithm.py) uses a [latent dynamics model](models/latentdynamics.py) to simulate the consequences of buying, closing or holding a position. The historical runs used 100,000 simulations per plan, a depth limit of 40 and seed `20261207`.

Use a Colab runtime for the Stockformer trainer, which mounts Google Drive. Place the historical price file at `data/stockformer_raw.parquet`. The [preprocessor](data_processing/process_stockformer.py) expects `symbol`, `datetime`, `open`, `high`, `low`, `close`, `vwap` and `volume` for the 23 listed tickers. From the repository root, run

```sh
python -m pip install -r requirements.txt
python -m data_processing.process_stockformer
python -m train.train_stockformer
python -m data_processing.process_latent_dynamics
python -m train.train_latent_dynamics
python forecast.py
```

[forecast.py](forecast.py) downloads recent prices and prints a new plan. Replaying the table requires the original price history, checkpoints and backtest runner, which are outside this repository.
