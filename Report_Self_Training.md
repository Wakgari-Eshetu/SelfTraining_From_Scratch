# Self-Training on MNIST with an ANN — Report

**Source:** `implementing-selftraining-from-scratch (2).ipynb` (7 code cells, run on Kaggle, Tesla T4 GPU).
**Question:** Can a model learn from its own predictions, and when does that help?

---

## 1. Summary

- The notebook runs the full self-training loop on MNIST: 100 real labels, 59,900 unlabelled images, 10,000 test images.
- Round 0 test accuracy (3 seeds): **0.752 ± 0.017**.
- Final self-training round (mc-dropout filter): **0.775 ± 0.019** (3 seeds, last round each), a gain of **+0.024**.
- Matched control with the same number of **real** labels: **0.980 ± 0.001** (+0.228). Self-training keeps about **10.4%** of the gain real labels give.
- The verifier does help: accepted labels are cleaner than the average prediction. At round 1, generation accuracy is 0.754 and verified accuracy is 0.897 with MC dropout (gap **+0.144**). The loop gains a little each round.
- The filter's accuracy falls as rounds go on (0.899 → 0.816) while the accepted count grows (36,791 → 55,425), and class skew grows as the threshold rises (1.89× → 2.70× → 5.00×). This is the confirmation-bias and class-skew effect.

---

## 2. Method

### 2.1 Data

| Item | Value |
|---|---|
| Dataset | MNIST (torchvision download, no transforms needed) |
| Normalisation | x / 255, then (x − 0.1307) / 0.3081 (same as ToTensor + Normalize) |
| Labelled seed | 100 images, 10 per class, chosen with `make_splits(n_per_class=10, seed=seed)` |
| Unlabelled pool | 59,900 images, held in `UnlabelledPool` (stores **image tensors only**, no labels) |
| Test set | 10,000 images, used for measurement only |
| Seeds | 42, 123, 2026 |

Pool labels (`u_audit`) are kept for logging only. They never enter training, the filter, the threshold, or the stopping rule.

### 2.2 Model and training

| Item | Value |
|---|---|
| Model | MLP 784 → 256 → 128 → 64 → 10, ReLU, dropout 0.2 (242,762 parameters) |
| Optimiser | Adam, lr = 0.001 |
| Loss | Cross-entropy |
| Batch size | 32 (round 0), 256 (rounds with more than 500 training examples) |
| Epochs | 60 (round 0 and small sets), 12 (large sets) |
| Weight reset | A fresh `MLP` is built and trained from scratch every round, with seed `seed + 1000 * round` |
| Pretrained weights / semi-supervised libraries | None |

### 2.3 The self-training loop

Each round has four steps, as the slide "The self-training loop" asks:

```
Round 0: train model on 100 real labels            -> baseline

for round in 1..5:
    1. GENERATE  preds = model.predict(pool)       # softmax over all 59,900 images
    2. VERIFY    keep  = filter(preds)             # uses model outputs only
    3. COMMIT    data  = (100 real) + (pool[keep], preds[keep])
    4. DISTILL   model = train_from_scratch(data)  # new model every round
```

The filter (`verify_mask`) has three settings, all using **model outputs only**:

| Method | Rule | Used for |
|---|---|---|
| `confidence` | max softmax ≥ τ | failure-case sweep |
| `margin` | top1 − top2 probability ≥ τ | diagnostic |
| `mc_dropout` | max softmax ≥ τ **and** at least 80% of 5 MC-dropout passes agree | main run |

MC dropout keeps dropout ON at prediction time for 5 passes, averages the softmax, and measures how often each pass agrees with the majority class.

**Stopping rule (model-only):** after each round, compare the accepted count `n_kept` with the previous round. If the relative change is below 0.5% (`min_accept_delta = 0.005`), set `stopped_early = True` and break. In the failure-case sweep, the stop rule is disabled so that all three thresholds run 5 full rounds.

**What goes back in:** hard predicted labels. The accepted set is rebuilt from the full pool every round by the current model; pseudo-labels are not accumulated from older rounds. The 100 real labels stay in every round (`keep_real_labels = True`).

**Ground-truth quarantine:**
- `verify_mask` sees only confidence, margin, and agreement.
- The stop rule sees only `n_kept`.
- `u_audit` is used only after the training decision, for logging pseudo-label accuracy and true class counts.
- Test accuracy is never used to make a decision.

---

## 3. Results

All numbers are copied from the notebook outputs.

### 3.1 Round 0 baseline (3 seeds)

| Seed | Train acc | Test acc |
|---|---:|---:|
| 42 | 1.000 | 0.759 |
| 123 | 1.000 | 0.767 |
| 2026 | 1.000 | 0.729 |
| **Mean ± std** | **1.000 ± 0.000** | **0.752 ± 0.017** |

Per-class test accuracy (mean over 3 seeds):
0: 0.894, 1: 0.960, 2: 0.679, 3: 0.807, 4: 0.687, 5: 0.615, 6: 0.822, 7: 0.744, 8: 0.645, 9: 0.625.

Train accuracy is 1.000 on 100 images, so the model overfits the tiny seed. Classes 5, 9, 8, and 2 are the weakest.

### 3.2 Filter diagnostic (seed 42, Round 0 model)

Generation accuracy on all 59,900 predictions: **0.754**.

| Filter | Accepted | Share | Verified acc | Gap (verified − generation) |
|---|---:|---:|---:|---:|
| Confidence ≥ 0.90 | 43,825 | 73.2% | 0.870 | +0.116 |
| Margin ≥ 0.80 | 44,590 | 74.4% | 0.863 | +0.110 |
| MC dropout (p ≥ 0.85, ≥ 4/5 passes) | 37,649 | 62.9% | 0.897 | +0.144 |

All three filters find a subset that is cleaner than the average prediction. The gap is positive (+0.11 to +0.14), so the condition for self-improvement is met at Round 0. MC dropout gives the cleanest subset and keeps the fewest examples.

### 3.3 Main run (MC-dropout filter, τ = 0.85, agreement ≥ 80%, 5 passes)

| Round | Test acc (mean ± std) | Pseudo-label acc (audit) | Accepted count |
|---|---:|---:|---:|
| 0 | 0.752 ± 0.017 | — | 0 |
| 1 | 0.765 ± 0.016 | 0.899 ± 0.020 | 36,791 |
| 2 | 0.767 ± 0.016 | 0.821 ± 0.017 | 51,829 |
| 3 | 0.770 ± 0.019 | 0.806 ± 0.016 | 54,385 |
| 4 | 0.774 ± 0.018 | 0.804 ± 0.018 | 54,793 |
| 5* | 0.789 ± 0.004 | 0.816 ± 0.007 | 55,425 |

\* Round 5 has **n = 2** seeds. Seed 2026 hit the stop rule after Round 4.

Per-seed detail:

| Seed | R0 | R1 | R2 | R3 | R4 | R5 | Pseudo acc R1 → final | Kept R1 → final |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.759 | 0.772 | 0.774 | 0.783 | 0.789 | 0.793 | 0.897 → 0.809 | 37,649 → 55,696 |
| 123 | 0.767 | 0.780 | 0.782 | 0.784 | 0.786 | 0.785 | 0.925 → 0.822 | 35,893 → 55,154 |
| 2026 | 0.729 | 0.742 | 0.746 | 0.743 | 0.749* | stopped | 0.876 → 0.780 | 36,831 → 54,468 |

\* Stopped by the model-only rule at Round 4 (accepted count changed by 0.43%, below 0.5%).

Observations:
- Test accuracy rises every round for 2 of 3 seeds. The gain is small: +0.024 on the mean.
- Pseudo-label accuracy **falls** from about 0.90 to about 0.81, while the accepted count rises from about 36.8k to about 55.4k. Early rounds keep only the cleanest examples; later rounds accept almost the whole pool.
- Per-class test accuracy from Round 0 to the final round: biggest gains are digit 5 (+0.065), digit 4 (+0.058), digit 7 (+0.050). Digit 9 falls (−0.015) and digit 6 falls slightly (−0.003).
- R1 accepted class counts (predicted vs true, mean of 3 seeds): class 1 is over-accepted (+499), class 5 (−288), class 2 (−217), and class 8 (−214) are under-accepted. The accepted set is not class-balanced.

### 3.4 Matched control

For each seed, `rng.choice(u_idx, size=n_matched, replace=False)` picks the same number of pool images with their **real** labels. It is trained with the same schedule as the final self-training model (12 epochs, batch 256).

| Condition | Test acc (3 seeds) | Gain over Round 0 |
|---|---:|---:|
| Round 0 (100 real labels) | 0.752 ± 0.017 | — |
| Self-training (100 real + ~55,100 pseudo) | 0.775 ± 0.019 | +0.024 |
| Control (100 real + ~55,100 **real**) | 0.980 ± 0.001 | +0.228 |

Per seed: 42: 0.759 / 0.793 / 0.980 (N = 55,696); 123: 0.767 / 0.785 / 0.980 (N = 55,154); 2026: 0.729 / 0.749 / 0.979 (N = 54,468).

**Fraction of the real-label gain captured by self-training: 10.4%.**

So the gain is real but small. Most of it comes from adding examples at all: the same number of real labels gives 0.980. The pseudo-labels are far below the real labels, so the loop gets a small part of the gain.

### 3.5 Failure case: one variable (threshold τ), three settings

Filter fixed to `confidence`; 5 rounds; early stopping disabled; 3 seeds.

| τ | Round | Test acc | Pseudo-label acc (audit) | Accepted | R1 class skew (max/min) |
|---:|---|---:|---:|---:|---:|
| 0.00 | R1 | 0.757 ± 0.018 | 0.750 ± 0.016 | 59,900 | 1.89× |
| 0.00 | R3 | 0.759 ± 0.017 | 0.753 ± 0.017 | 59,900 | |
| 0.00 | R5 | 0.763 ± 0.021 | 0.757 ± 0.015 | 59,900 | |
| 0.90 | R1 | 0.762 ± 0.017 | 0.873 ± 0.024 | 42,719 | 2.70× |
| 0.90 | R3 | 0.768 ± 0.016 | 0.789 ± 0.015 | 56,143 | |
| 0.90 | R5 | 0.772 ± 0.021 | 0.790 ± 0.016 | 56,693 | |
| 0.995 | R1 | 0.761 ± 0.011 | 0.961 ± 0.013 | 26,155 | 5.00× |
| 0.995 | R3 | 0.769 ± 0.017 | 0.832 ± 0.018 | 50,568 | |
| 0.995 | R5 | 0.767 ± 0.020 | 0.829 ± 0.020 | 50,976 | |

All three start from the same Round 0 = 0.752 ± 0.017.

What the sweep shows:
- **τ = 0.00 (no filter):** every prediction is accepted. Pseudo-label accuracy stays at about 0.75, the same as the model's own accuracy, so the filter adds no information. Test accuracy still rises slightly (0.763) because the 100 real labels stay in and the loop sees more data, but there is no cleaning effect.
- **τ = 0.90 (middle):** the accepted set is cleaner (R1 0.873) and test accuracy peaks at 0.772. Class skew is 2.70×.
- **τ = 0.995 (too strict):** R1 pseudo-label accuracy is very high (0.961), but only 26,155 of 59,900 images pass (about 44%). Class skew jumps to 5.00×: digit 1 gets 5,649 accepted labels and digit 5 gets 1,129. The filter drops the hard classes first. Final test accuracy (0.767) is slightly **lower** than τ = 0.90.
- **Prediction:** lowering τ accepts noisy labels and loses the cleaning effect; raising τ keeps only easy classes and starves the hard classes. Both effects appear in the data. The middle threshold is the best trade-off here.
- No full collapse happens in 5 rounds because the 100 real labels stay in every round. The damage shows as lower pseudo-label accuracy and higher class skew, not as a crash in test accuracy.

Runtime: main run about 21 s per seed on a T4; control 13.8 s; sweep 57–77 s per threshold.

---

## 4. The six questions from the slides

### 01. The self-training loop in pseudocode, with its four steps

```
model = train(seed_100)

for r in 1..5:
    preds, conf, agree = predict(pool)             # GENERATE
    keep = (conf >= 0.85) & (agree >= 0.80)        # VERIFY
    data = seed_100 + (pool[keep], preds[keep])    # COMMIT
    model = train_from_scratch(data)               # DISTILL
```

In the notebook these steps are `predict_pool()` (Cell 2), `verify_mask()` (Cell 2), the `torch.cat` in Cell 3, and `train_from_scratch()` (Cell 1). A fresh model is trained from scratch each round so the previous round's mistakes are not baked into the weights.

### 02. Condition for self-improvement: generating vs verifying

Self-improvement needs the **generation–verification gap** to be positive: the filter must pick a subset that is more accurate than the model's average output. If verification is no better than generation, the filter is just a random sample of the model's predictions and adds no new information.

Own evidence: at Round 0, the model's generation accuracy is 0.754. After filtering, verified accuracy is 0.870 (confidence ≥ 0.90), 0.863 (margin ≥ 0.80), and 0.897 (MC dropout). The gap is +0.11 to +0.14, so the filter adds information. That is why test accuracy rises.

### 03. Measure two curves, and why only one is visible to the model

The notebook records both curves every round: test accuracy (visible) and pseudo-label accuracy on the accepted set (audit only). See the table in Section 3.3. In the main run, test accuracy rises 0.752 → 0.775 while pseudo-label accuracy falls 0.899 → 0.816.

The model can see only its own outputs: confidence, margin, dropout agreement, and loss on the 100 labelled images. Pseudo-label accuracy, test accuracy, and the true class distribution of accepted images need the withheld labels. So the model cannot use them to choose τ or decide when to stop. The code keeps this rule: `UnlabelledPool` stores images only, `verify_mask` reads only `conf`, `margins`, and `agreements`, and the stop rule reads only `n_kept`. The audit values are printed only after the round's training is done.

### 04. Control: did self-training help, or did more data help?

The control gives the same number of **real** labels (about 55,100, chosen at random from the same pool) and trains with the same schedule as the final self-training model. Result: Round 0 0.752, self-training 0.775, real-label control 0.980. Self-training captures 10.4% of the gain that real labels give. This separates "self-training worked" from "more data would have worked anyway".

### 05. Threshold sweep: prediction and demonstration

Prediction: a lower τ accepts more examples but they are dirtier; a higher τ accepts cleaner examples but only from easy classes, so the accepted set becomes skewed and the hard classes get worse. The sweep (Section 3.5) shows both effects: τ = 0.00 has pseudo-label accuracy 0.750 (same as generation), τ = 0.995 has R1 pseudo-label accuracy 0.961 but only 26,155 accepted and a 5.00× class skew, and τ = 0.90 gives the best final test accuracy (0.772).

### 06. Confirmation bias and class skew in these results

**Confirmation bias:** a wrong pseudo-label that passes the filter becomes a training target, so the model gets more confident about that error and the error is easier to accept next round. Evidence: from Round 1 to the final round, the accepted count grows from about 36,800 to about 55,400, while pseudo-label accuracy falls from 0.899 to 0.816 (per seed: 0.897 → 0.809; 0.925 → 0.822; 0.876 → 0.780). The model keeps more of its own predictions and more of them are wrong. Test accuracy still rises slowly, which is why the two curves must be read together.

**Class skew:** confidence filtering is not class-neutral. With τ = 0.995 at Round 1, digit 1 has 5,649 accepted labels and digit 5 has 1,129 (5.00×). With τ = 0.90 the skew is 2.70×, and with τ = 0.00 it is 1.89×. Even in the main run, R1 predicted counts over-represent digit 1 (+499 vs true) and under-represent digits 5 (−288), 2 (−217), and 8 (−214). After training, digit 9 test accuracy falls (−0.015) and digit 6 falls slightly (−0.003), while classes that were easy (1, 0) stay high.

---

## 5. Assignment requirements checklist

### Fixed rules (slides "Fixed: what makes results comparable and honest")

| Requirement | Where | Status |
|---|---|---|
| Ground truth quarantined (never in training, threshold, or stopping) | `UnlabelledPool`, `verify_mask`, stop rule; `u_audit` used only for logs | Met |
| Write the loop yourself; no semi-supervised libraries, no pretrained weights | Cells 1–3 | Met |
| Measure both curves each round | `test_acc` and `pseudo_acc` in `history` | Met |
| Acceptance counts and class distribution each round | `accepted`, `pred_counts`, `true_counts` | Met |
| Three seeds, report mean and spread | Seeds 42, 123, 2026; mean ± std printed | Met (but Round 5 has n = 2; see Section 6) |
| One control compared against Round 0 and justified | Cell 6, matched real-label control | Met |
| One failure case: one variable, three settings, all else fixed | Cell 7, τ = 0.00 / 0.90 / 0.995, confidence filter | Met |

### Design choices (slide "Yours to decide and to defend")

| Choice | Value | Reason |
|---|---|---|
| Dataset | MNIST | Small, fast, standard; 10 classes to show class skew |
| Labelled seed | 100 (10 per class) | Small enough that Round 0 is weak (~75%), so self-training has room to help |
| Model | MLP 784→256→128→64→10, dropout 0.2 | No pretrained weights; enough capacity for MNIST, small enough to train from scratch each round |
| Filter | MC dropout: conf ≥ 0.85 and agreement ≥ 0.80 over 5 passes | Uses only model outputs; stronger than raw confidence in the Round 0 diagnostic |
| Rounds and stopping | 5 rounds; stop when accepted count changes by < 0.5% | Stop rule uses only `n_kept` (model-visible) |
| What goes back in | Hard pseudo-labels, rebuilt from the pool each round; 100 real labels stay in | Simple and matches the standard self-training setup |

### What the intern should be able to do afterwards (slide 22)

| Ask | Covered |
|---|---|
| 01 Loop in pseudocode with four named steps | Section 2.3 and 4.01 |
| 02 Condition for self-improvement | Section 4.02 |
| 03 Two curves and why only one is visible | Section 4.03 |
| 04 Control | Sections 3.4 and 4.04 |
| 05 Threshold prediction and demonstration | Sections 3.5 and 4.05 |
| 06 Confirmation bias and class skew with own evidence | Section 4.06 |

---

## 6. Deviations, gaps, and things to fix before submission

Compare the notebook with `Readme.md` (the project plan):

| Item | Readme plan | Notebook | Note |
|---|---|---|---|
| Model | 784 → 256 → 128 → 10 | 784 → 256 → 128 → 64 → 10 | Extra hidden layer; report it as the chosen architecture |
| Batch size | 64 | 32 (Round 0), 256 (large rounds, control) | Changed for speed and stability |
| Training length | 2,000 steps (starting value) | ~240 steps (Round 0), ~1,700–2,600 steps (later rounds) | Round 0 is short by plan |
| Main filter | softmax max > 0.95 | MC dropout: conf ≥ 0.85, agreement ≥ 0.80, 5 passes | Allowed by the slides, but differs from the plan |
| Seeds | 0, 1, 2 | 42, 123, 2026 | Same idea; state it clearly |
| Failure thresholds | 0.50, 0.95, 0.999 | 0.00, 0.90, 0.995 | One variable, three settings is still met |
| Fraction of pool predictions changed | Recorded each round | **Not recorded** | Missing metric from the plan |
| Round 5 | 5 rounds for all seeds | Seed 2026 stops after Round 4 | Round 5 mean uses 2 seeds only |
| Results files | CSV files and figures | Shown in notebook, not saved to CSV | Add CSV export if the plan requires it |

Notes on the gaps:

1. **Missing metric:** "fraction of pool predictions that changed from the previous round" is not logged. You can add it in `run_self_training` by keeping the previous `preds` tensor and computing `(preds != prev_preds).float().mean()` each round. It is model-visible and does not need audit labels.
2. **Round 5 has only 2 seeds:** the stop rule fires on seed 2026. For the main run, either set `min_accept_delta=0.0` so all 3 seeds run 5 rounds (as the sweep does), or report the Round 5 number as n = 2 and use each seed's last round for comparisons (Cell 6 already does this). The control table's 0.775 uses the last available round of all 3 seeds.
3. **Filter choice and the audit:** the MC-dropout setting is chosen in the main run, and the diagnostic prints its verified accuracy. Keep the justification label-free (confidence + dropout agreement uses only model outputs), and do not present the diagnostic gap as a reason for the choice. The gap table is an audit of what the filter did, not a tuning table.
4. **Round 0 is weak but overfits:** train accuracy is 1.000 with test accuracy 0.752, because 100 images are tiny. This is why the real-label control is so high (0.980): 55k labels give the model what it is missing, and self-labels cannot replace that.
5. **No collapse in 5 rounds:** the failure case shows the mechanism through falling pseudo-label accuracy and rising class skew, not through a crash. Say this in the report, and say why (real labels stay in every round).

---

## 7. Conclusion

The notebook implements a complete self-training loop and meets the fixed rules of the assignment: it keeps the ground truth out of every decision, measures both curves and per-class counts each round, uses three seeds, a matched control, and a one-variable failure sweep. The filter does find a cleaner subset than the model's average prediction (gap about +0.14), and the loop improves test accuracy from 0.752 to 0.775. But it captures only 10.4% of the gain that the same number of real labels gives (0.980), and the warning signs appear in the audit curve: pseudo-label accuracy falls and class skew grows with the threshold. Self-training helps a little here, and the size of that help depends on the verifier.

---

## Appendix — Key code from the notebook

### Model and training (Cell 1)

```python
class MLP(nn.Module):
    def __init__(self, dropout_p=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256), nn.ReLU(), nn.Dropout(dropout_p),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout_p),
            nn.Linear(128, 64),  nn.ReLU(), nn.Dropout(dropout_p),
            nn.Linear(64, 10),
        )
```

### Generate and verify (Cell 2)

```python
def predict_pool(model, pool, batch_size=4096, mc_passes=1):
    x_pool = pool.images
    n = x_pool.size(0)
    if mc_passes == 1:
        model.eval()
        probs = torch.cat([
            torch.softmax(model(x_pool[s:s + batch_size]), dim=1)
            for s in range(0, n, batch_size)
        ], dim=0)
        agreements = torch.ones(n, device=device)
    else:
        model.train()                      # MC Dropout: Dropout ON
        all_probs, all_agree = [], []
        for s in range(0, n, batch_size):
            xb = x_pool[s:s + batch_size]
            stacked = torch.stack([
                torch.softmax(model(xb), dim=1) for _ in range(mc_passes)
            ], dim=0)
            mean_probs = stacked.mean(dim=0)
            maj_pred = mean_probs.argmax(dim=1)
            agree = (stacked.argmax(dim=2) == maj_pred.unsqueeze(0)).float().mean(dim=0)
            all_probs.append(mean_probs)
            all_agree.append(agree)
        probs = torch.cat(all_probs, dim=0)
        agreements = torch.cat(all_agree, dim=0)
    conf, preds = probs.max(dim=1)
    top2 = torch.topk(probs, k=2, dim=1).values
    return {"probs": probs, "preds": preds, "conf": conf,
            "margins": top2[:, 0] - top2[:, 1], "agreements": agreements}

def verify_mask(out, method="confidence", threshold=0.90, min_agree=0.80):
    if method == "confidence":
        return out["conf"] >= threshold
    elif method == "margin":
        return out["margins"] >= threshold
    elif method == "mc_dropout":
        return (out["conf"] >= threshold) & (out["agreements"] >= min_agree)
```

### Commit and distill (Cell 3)

```python
for r in range(1, num_rounds + 1):
    out = predict_pool(model, u_pool, batch_size=4096, mc_passes=mc_passes)  # GENERATE
    mask = verify_mask(out, method=method, threshold=threshold, min_agree=min_agree)  # VERIFY
    kept_idx = torch.where(mask)[0]
    kept_preds = out["preds"][kept_idx]
    n_kept = kept_idx.numel()

    stopped_early = False
    if n_kept == 0:
        stopped_early = True
    elif prev_accepted is not None:
        rel_change = abs(n_kept - prev_accepted) / max(prev_accepted, 1)
        if rel_change < min_accept_delta:
            stopped_early = True
    prev_accepted = n_kept

    if n_kept > 0:
        kept_imgs = u_pool.images[kept_idx]            # no true labels
        train_x = torch.cat([l_x, kept_imgs], dim=0)   # COMMIT
        train_y = torch.cat([l_y, kept_preds], dim=0)
        bs = 256 if train_y.size(0) > 500 else 32
        ep = 12  if train_y.size(0) > 500 else 60
        model = train_from_scratch(train_x, train_y, seed=seed + r * 1000,
                                   epochs=ep, batch_size=bs, lr=lr,
                                   dropout_p=dropout_p)  # DISTILL
    test_acc, cls_acc = evaluate(model, TEST_X, TEST_Y)
    if n_kept > 0:                                     # audit only, after decisions
        pseudo_acc = (kept_preds == u_audit[kept_idx]).float().mean().item()
```

### Experiment settings (Cells 4, 6, 7)

```python
# Main run (Cell 4)
METHOD, THRESHOLD, MC_PASSES, MIN_AGREE, NUM_ROUNDS = "mc_dropout", 0.85, 5, 0.80, 5
for seed in [42, 123, 2026]:
    main_results[seed] = run_self_training(seed=seed, method=METHOD,
        threshold=THRESHOLD, mc_passes=MC_PASSES, min_agree=MIN_AGREE,
        num_rounds=NUM_ROUNDS)

# Matched control (Cell 6)
chosen = rng.choice(u_idx, size=n_matched, replace=False)
ctrl_x = torch.cat([l_x, ALL_TRAIN_X[chosen_t]], dim=0)
ctrl_y = torch.cat([l_y, ALL_TRAIN_Y[chosen_t]], dim=0)
ctrl_model = train_from_scratch(ctrl_x, ctrl_y, seed=seed + 5000,
                                epochs=12, batch_size=256, lr=1e-3, dropout_p=0.2)

# Failure case (Cell 7)
for tau in [0.00, 0.90, 0.995]:
    for seed in [42, 123, 2026]:
        sweep_results[tau][seed] = run_self_training(seed=seed, method="confidence",
            threshold=tau, mc_passes=1, num_rounds=5, min_accept_delta=0.0)
```

### Reproduce

Run the notebook top to bottom on Kaggle with a GPU (Tesla T4). Cells must run in order: Cell 4 builds `main_results`, Cell 5 and Cell 6 use it, Cell 7 is independent. Full runtime is about 3–4 minutes. Seed settings: `SEEDS = [42, 123, 2026]`.
