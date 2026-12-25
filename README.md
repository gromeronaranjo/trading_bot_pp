# Stockformer with tree-search planning

A PyTorch implementation of the Stockformer architecture for 23 large US stocks, extended with a learned latent dynamics model and Monte Carlo Tree Search that plans buy, close and hold actions over future days.

**This is a research project. It did not show that it can predict price direction, and it is not trading advice.**

## Layout

| Path | What it holds |
| --- | --- |
| `data_processing/` | 362 features per stock per day from daily prices |
| `models/stockformer.py` | The forecasting model |
| `models/latentdynamics.py` | Predicts the next latent state from a return and its direction |
| `mcts/mcts_algorithm.py` | Plans actions on the predicted market states |
| `train/` | Training scripts |
| `forecast.py` | Downloads recent prices and prints a planned sequence |

## Results

* Direction accuracy on the held-out period stayed around 52 to 53%. About 52.5% of the days in that period went up, so always guessing "up" does as well.
* In five 20-session windows between April 2025 and April 2026, the planner averaged 1.68% gross. Holding all 23 stocks equally averaged about 2.94% over windows starting on the same dates, and did better in four of the five.

## Known limitations

* The model trains on the training period only, but the best checkpoint is picked by test accuracy instead of validation accuracy, so test figures are optimistic.
* No fees or slippage are modelled.
* The script that downloaded the raw price file is not in this repository.

## Running it

Place `data/stockformer_raw.parquet` in the repository, then run from the root:

```
pip install -r requirements.txt
python -m data_processing.process_stockformer
python -m train.train_stockformer
python -m data_processing.process_latent_dynamics
python -m train.train_latent_dynamics
python forecast.py
```
