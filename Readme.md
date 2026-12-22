# Self-Training on MNIST with an ANN

Can a model learn from its own predictions, and when does that help?

> **Status:** planning. The code has not been written yet, and there are no results.

## How it works

Each round has four steps:

1. **Generate:** predict labels for the unlabelled pool.
2. **Verify:** keep only the predictions that pass the filter.
3. **Commit:** add them to the 100 real labels.
4. **Distill:** train a new model from scratch on that set.

```
MNIST train (60,000) ──► seed: 100 labelled (10 per class)
                    └──► pool: 59,900 unlabelled (true labels hidden)

Round 0:    train on seed ──► baseline
Rounds 1–5: predict pool ──► filter ──► seed + accepted ──► new model

MNIST test (10,000) ──► measurement only
```

## Project structure

```
self_training_mnist/
├── README.md
├── config.py          # every setting in one place
├── data.py            # load MNIST, split seed/pool, hide pool labels
├── model.py           # the ANN
├── train.py           # train one model, predict
├── filters.py         # decides which pseudo-labels to trust
├── self_train.py      # the loop
├── metrics.py         # the only file that sees hidden labels
├── plots.py           # Matplotlib figures
├── main.py            # seeds, control, threshold sweep
└── results/           # CSV files and figures
```

## Setup (planned)

```bash
pip install torch torchvision numpy pandas matplotlib
python main.py
```

`torchvision` is used only to download MNIST.

## Settings

| Setting | Value |
|---|---|
| Model | 784 → 256 → 128 → 10, ReLU, dropout 0.2 |
| Optimizer | Adam, learning rate 0.001 |
| Batch size | 64 |
| Training length | 2,000 steps per model (starting value) |
| Filter | maximum softmax probability > 0.95 |
| Pseudo-labels | hard, rebuilt every round |
| Rounds | 5 |
| Seeds | 0, 1, 2 |

## Experiments

| Experiment | What changes | Question |
|---|---|---|
| Main run | τ = 0.95 | Does self-training beat round 0? |
| Control | Same number of pseudo-labels, chosen at random | Does the filter help? |
| Upper bound (optional) | Same number of random real labels | How far are we from perfect labels? |
| Failure case | τ = 0.50, 0.95, 0.999 | Where does it break, and why? |

## What is recorded each round

- Test accuracy
- Pseudo-label accuracy
- Number of accepted examples, and the count per class
- Fraction of pool predictions that changed

All results are reported as mean and spread over the three seeds.

## Rules

- Hidden pool labels never enter training, threshold choice or stopping.
- Test accuracy is never used to make a decision.
- The 100 real labels stay in every round.
- No pretrained weights and no semi-supervised libraries.

