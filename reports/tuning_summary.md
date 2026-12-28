# Tuning summary (T5)

Random search: 20 trials per model type and sequence length, identical search space for RNN and LSTM, paired hyperparameter samples across model types (same sample for a given length and trial index). Selection: validation RMSE of scaled return (common validation target dates). Trials: `artifacts/tuning/trials.csv`; learning curves: `artifacts/tuning/histories/`.

## Sequence-length comparison on validation (best trial per model and length)

| Model | L | Trial | Hidden | Layers | Dropout | LR | Weight decay | Batch | Loss | Val RMSE (scaled) | Val RMSE $ | Val skill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| lstm | 10 | 0 | 64 | 2 | 0.4 | 6.32e-03 | 1e-05 | 64 | mse | 0.8579 | 3.690 | +0.0030 |
| lstm | 20 | 17 | 128 | 2 | 0.4 | 3.68e-03 | 1e-05 | 64 | mse | 0.8551 | 3.679 | +0.0057 |
| lstm | 60 | 3 | 64 | 2 | 0.4 | 7.29e-03 | 1e-05 | 64 | mse | 0.8526 | 3.675 | +0.0068 |
| rnn | 10 | 13 | 128 | 2 | 0.4 | 1.79e-04 | 1e-05 | 32 | mse | 0.8610 | 3.681 | +0.0053 |
| rnn | 20 | 2 | 128 | 1 | 0.4 | 1.77e-03 | 0.0001 | 32 | mse | 0.8615 | 3.677 | +0.0063 |
| rnn | 60 | 10 | 128 | 2 | 0.0 | 4.84e-04 | 0.0001 | 32 | huber | 0.8593 | 3.687 | +0.0038 |

## Feature ablation on validation (chosen setup per model, seeds 0,1,2)

| Model | L | Features | Count | Val RMSE (scaled) mean +- std | Val RMSE $ mean | Val skill | Dir acc |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: |
| lstm | 60 | all | 13 | 0.8595 +- 0.0053 | 3.684 | +0.0046 | 0.538 |
| lstm | 60 | returns_volume | 3 | 0.8656 +- 0.0007 | 3.694 | +0.0017 | 0.536 |
| rnn | 60 | all | 13 | 0.8652 +- 0.0001 | 3.697 | +0.0009 | 0.530 |
| rnn | 60 | returns_volume | 3 | 0.8674 +- 0.0003 | 3.694 | +0.0017 | 0.536 |

## Frozen final setups

- **LSTM**: seq_len 60, hidden 64, layers 2, dropout 0.4, lr 7.295e-03, weight decay 1e-05, batch 64, loss mse, val RMSE (scaled) 0.8526.
- **RNN**: seq_len 60, hidden 128, layers 2, dropout 0.0, lr 4.839e-04, weight decay 0.0001, batch 32, loss huber, val RMSE (scaled) 0.8593.
