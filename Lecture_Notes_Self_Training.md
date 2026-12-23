# Teaching Itself — Lecture Notes and Speaker Script

**Topic:** Self-training, pseudo-labels, and the generation–verification gap
**Source:** `Self_Improvement_Training.pptx` (25 slides) + the six references listed on the last slide
**Use:** Read a section, then say it in your own words. Each section has a **Short version** (what to say), a **Deeper background** (what the reference says), and numbers to put on the board.

---

## 0. The one-sentence thesis

> A model can learn from its own labels, but only when the model can check answers better than it can produce them. That difference is the generation–verification gap. The filter in the self-training loop is what turns the gap into better accuracy. A weak filter turns the same loop into confirmation bias and model collapse.

Everything in the lecture is a consequence of that sentence.

**The story arc (tell this to the audience first):**

1. We have many images and few labels. (Slides 2–3)
2. So let the model label the rest itself. (Slides 4–5)
3. That loop can make the model better or worse. (Slide 6)
4. The difference is whether the model can tell its good outputs from its bad ones. (Slides 7–10)
5. Checking is easier than generating, when the gap is positive. (Slides 8–9)
6. The obvious checker — confidence — is weak. (Slides 11–13)
7. If the filter fails completely and real data leaves, you get model collapse. (Slide 14)
8. So your verifier is your ceiling. (Slide 15)
9. Measure the right two curves, keep ground truth out of decisions, and use a control. (Slides 16–18)
10. The same loop runs at frontier scale. (Slides 19–20)
11. Your job is to build it, test it, and break it. (Slides 21–24)

---

## 1. Opening (Slide 1)

**Short version:**
"Today we look at a very simple question. Can a model learn from its own predictions? And when does that help? The method is called self-training. It is the oldest idea in semi-supervised learning, and it is also the idea behind modern synthetic data and reasoning pipelines. We will see that the method is simple and the danger is simple. Everything depends on how the model decides which of its own labels to trust."

---

## 2. The setting — labels are expensive, data is not (Slide 2)

**Short version:**
- You have **100 labelled images** and **59,900 unlabelled images**. This is the MNIST train set split into a small seed and a large pool.
- Labelled images cost money and time. A person must look at each image and give the class.
- Unlabelled images are already there. You have them for free.
- Normal supervised learning uses the first group and throws the second group away.
- **Semi-supervised learning** uses both. Self-training is the simplest way to do that.

**Definition to give:**
Supervised learning learns a function from inputs to labels using labelled pairs `(x, y)`. Semi-supervised learning uses a small labelled set `L` and a large unlabelled set `U` and tries to do better than training on `L` alone.

**Explanation that lands well:**
"Suppose you want a student to learn to read digits. You can pay a teacher to mark 100 papers. Or you have 60,000 unmarked papers sitting in a box. Self-training says: let the student write answers on the 60,000 papers, keep the answers the student is sure about, and study those."

**Numbers for the board:**
| Set | Size | Used for |
|---|---|---|
| Labelled seed | 100 (10 per class) | Training every round |
| Unlabelled pool | 59,900 (labels hidden) | Pseudo-label source |
| Test set | 10,000 | Measurement only |

**Why 100 labels makes the experiment interesting:**
100 labels (10 per class) is too small for a good model but large enough to train something better than chance. If the seed is 10 labels, the model is close to random and self-training has nothing to bootstrap. If the seed is 10,000 labels, the model is already good and the unlabelled data adds little. The seed must leave room to improve.

---

## 3. The idea (Slide 3)

**Short version:**
"The model labels its own data, then learns from it. That sounds circular. A student who marks their own exam and then studies their own marks cannot become smarter. Why can a neural network?"

**Answer preview (do not give it fully yet):**
Because the loop is not "generate and accept everything." It is "generate, **verify**, and accept only what passes a filter." The filter is the only thing that adds information. If the filter is good, the accepted set is cleaner than the model's average output. If the filter is bad, the loop only repeats the model's own errors with more confidence.

**A second, honest point:**
Even a perfect filter cannot teach the model a new fact about the world that it never saw. What self-training can do is:
1. Use the structure of the **unlabelled inputs** (the images themselves), and
2. Remove some of the model's own mistakes when the verifier can see a mistake that the generator made.
So "learning from its own predictions" really means "using unlabelled inputs plus a filter that is better than the generator."

---

## 4. The mechanism (Slides 4–5)

### The four steps

1. **GENERATE** — the current model predicts a label for every image in the unlabelled pool.
2. **VERIFY** — decide which predictions to trust. The deck says: *this is the only real choice*.
3. **COMMIT** — add the accepted images with their predicted labels to the training set.
4. **DISTILL** — train a new model on the real labels plus the accepted pseudo-labels.
5. **REPEAT** — each round re-labels the pool with a model that has changed.

**Board pseudocode (write it with line breaks, not as one block):**

```
model = train(labelled)
for round in 1..N:
    preds = model.predict(unlabelled)             # generate
    keep  = [p for p in preds if trust(p)]        # verify
    data  = labelled + keep                       # commit
    model = train(data)                           # distill
```

**The two details that people get wrong:**
- **`labelled` stays in every round.** The pseudo-labels are added to the real labels. They do not replace them. Slide 14 shows what happens if you drop the real labels: model collapse.
- **`train()` is usually from scratch each round**, not continued from the last model. Say which one you do and why. Starting from scratch gives a clean, controlled test of "what does the new dataset do?" Continuing from the last model confounds the result with more training steps. STaR also restarts from the original pretrained model each round for this reason.

### Deeper background: where the loop comes from

- **Self-training / self-labelling** is old. David Yarowsky (1995) used it for word-sense disambiguation: train a classifier on a few seeds, label the most confident examples, retrain. The pattern is the same.
- **Pseudo-label (Lee, 2013)** is the deep-learning version. Lee trains on labelled and unlabelled data at the same time. The pseudo-label is the argmax class of the network output:
  - `y'_i = 1` for the class with maximum predicted probability, `0` otherwise.
  - The loss mixes both parts: `L = L_labelled + α(t) · L_unlabelled`.
  - `α(t)` starts at 0 and ramps up to a cap (Lee uses 3). If it rises too fast, the noisy labels disturb the labelled data. If it rises too slowly, the unlabelled data has no effect.
  - Lee calls it fine-tuning with dropout, not full retraining each round. That is a difference from the loop on the slide: Lee keeps one network and updates it.
- **Pseudo-labelling and self-training** are used almost as synonyms in common speech. Strictly, "pseudo-label" often means the model keeps training on all unlabelled data with soft or hard targets, while "self-training" often means filter some examples and retrain. The four-step loop on the slide covers both: `trust(p)` decides which style you run.

**Explain the choice of `train()` and `trust()` as the two design decisions:**
"Everything except `trust()` is ordinary supervised training. So the method lives in two lines: what do you trust, and what do you do with it."

---

## 5. Two outcomes from one loop (Slide 6)

**Short version:**
The same algorithm, same data, same model can go in two directions.

| | Self-improvement | Model collapse |
|---|---|---|
| Filter keeps | a subset cleaner than average | errors along with the rest |
| Each round trains on | better data than the last | the previous round's mistakes, stated with more confidence |
| What goes first | nothing (accuracy climbs) | the tails: rare classes, odd examples, edge cases |
| Example | STaR, rejection-sampling fine-tuning, most synthetic-data pipelines | Shumailov et al., Nature 2024 |

**The key line to repeat:**
"SAME ALGORITHM, SAME DATA, SAME MODEL — THE DIFFERENCE IS THE FILTER."

**Caution for the explanation:**
Self-improvement does not mean accuracy climbs without limit. With no new information, most self-training methods stop improving after a few rounds. Song et al. (2025) report saturation after about 2–3 rounds. The diagram is a trend, not a promise.

---

## 6. The deciding question (Slide 7)

**Short version:**
"Can the system tell its own good outputs from its bad ones?"

**Make it concrete:**
Two students take a test.
- Student A cannot solve a problem, but can tell a wrong answer from a right one when shown both.
- Student B cannot solve a problem and also cannot tell if an answer is right.
Student A can improve by checking and retrying. Student B cannot. The rest of the lecture is about making a model more like Student A.

---

## 7. The generation–verification gap (Slide 8)

**Definition (simple):**
Generating means producing an answer. Verifying means judging a given answer. The **generation–verification gap** is the size of the asymmetry between the two: how much better the model is at checking than at producing.

**Formal version (Song et al., 2025 — "Mind the Gap"):**
- Let `f` be the generator and `g` be the verifier.
- Let `û_g` be a generation with a verification score from `g`, and `w` be the rule that selects or reweights generations using that score.
- Then `gap(f, g) := J(f[w(û_g)]) − J(f)`.
- In words: the accuracy you get when you filter or reweight the model's own answers by its own verification score, minus the accuracy before filtering.
- When `f = g`, this is the self-improvement gap: `gap(f) := gap(f, f)`.

**Why the deck says "the condition is `gap > 0`":**
- If `gap > 0`, the filter keeps a subset that is more accurate than the model's average output. That subset carries information the average did not.
- If `gap ≤ 0`, filtering is no better than random sampling. The loop adds nothing and errors accumulate.

**Where the gap is large and where it is not:**

| Task | Generation | Verification | What happens |
|---|---|---|---|
| Sudoku | hard | trivial | Big positive gap. A filled grid is easy to check. Self-training can help. |
| A mathematical proof | hard to find | easy to check line by line | Big positive gap. |
| "Is this a 7?" (blurry image) | hard | hard | No gap. The verifier is as blind as the generator. |

The third row is the important one. On noisy perception tasks like blurry digits, a model's confidence is not a real verifier. The gap can be zero or negative, even when a human could verify.

**What Song et al. found (ICLR 2025, arXiv:2412.02674):**
1. They define the gap as above and study it with no model update first, so they can separate "verification helps" from "the update confounds it."
2. **Scaling:** for some verifiers, the relative gap rises monotonically with the model's pre-training compute. Bigger models have more room to bootstrap. This is an observed pattern, not a proven law.
3. **Small models often have no gap.** Qwen-1.5 0.5B, Qwen-2 0.5B and Llama-2 7B show non-positive gaps for nearly all verifiers. Do not expect self-training to help a tiny model on a hard task.
4. **Cross-verification (Qwen-2, GSM8K, multiple-choice verifier):**
   - Fixed 0.5B generator; verifier grows 0.5B → 7B → 32B → 72B: gap = 3.39% → 8.41% → 13.38% → 24.91%.
   - Fixed 72B verifier; generator grows 0.5B → 7B → 32B → 72B: gap = 24.91% → 21.60% → 11.48% → 2.38%.
   - Reading: a stronger verifier finds more signal; a stronger generator leaves less to find.
5. **Task dependence:** on Natural Questions the gaps stay within about ±1%, so the task is effectively unimprovable under this framework. On 4×4 Sudoku only large models show a useful gap.
6. **Iteration:** with new information absent, repeated self-improvement saturates after 2–4 rounds. The gap shrinks each round because the model absorbs the signal it can find.

**Why this matters for the audience:**
Before you run self-training, ask two questions: (1) can a model like mine check this task better than it can solve it? (2) Is my model big enough and trained enough to have a positive gap? If the answer is no, the loop will not help. It may hurt.

---

## 8. Where the new information comes from (Slide 9)

**The question to ask the audience:**
"A model cannot learn new facts about the world by thinking harder about data it has already seen. So if accuracy goes up, where did the new information come from?"

**The three-step answer from the slide (use the 70% / 95% example):**
1. The model's output as a whole is **70% correct**. Training on all of it teaches the model its own error rate.
2. The accepted subset is **95% correct**, because the filter removed cases the model was unsure about.
3. The difference between 95% and 70% is real information, supplied by the **filter**, not by the generator.

**Make the numbers honest:**
These numbers are illustrative. In a real experiment, measure them: the accuracy of all predictions and the accuracy of accepted predictions. If the accepted subset is not cleaner than the full output, your filter adds nothing.

**A deeper and more precise answer (good for advanced listeners):**
There are two sources of information in self-training:
1. **The unlabelled inputs.** The model never saw those images during training. Even without labels, their structure can sharpen the decision boundary (this is why methods like pseudo-labelling and consistency regularization work).
2. **The verifier's extra signal.** If the verifier uses something the generator does not — a known answer key (STaR), a consistency check across augmentations (FixMatch), or a stronger model — then acceptance encodes information. If the verifier only uses the generator's own confidence on the same input, the information comes mostly from the model's uncertainty estimate, which is why calibrated confidence matters.
So "the filter supplies information" is true only when the filter is not just a copy of the generator's belief.

---

## 9. When the gap is zero (Slide 10)

**Short version:**
"If verification is no better than generation, the filter is just a random sample of the model's own output. Nothing is added. The loop resamples its own distribution. Errors stop cancelling and start accumulating."

**Four ways the gap becomes zero in practice:**

| Cause | What it looks like | Fix |
|---|---|---|
| Threshold too low | Everything is accepted; no filter at all | Raise τ; test a sweep |
| Badly calibrated model | Confidence 0.99 but only 60% correct; the filter sorts on the wrong signal | Calibrate (mixup, temperature scaling, ensembles) or use a better score |
| Ambiguous task | No label is right or wrong, or the blur makes two answers equally valid | Do not self-train on it; no filter can fix ambiguity |
| Real labels discarded | Only pseudo-labels are used; the only anchor to the truth is gone | Keep the labelled seed in every round |

**Say this:**
"All four have the same symptom: pseudo-label accuracy does not rise above the model's average accuracy, or it falls. You can see this only if you measure the hidden labels. That is why measurement is on slide 16."

---

## 10. The verifier — confidence is the default, and it is weak (Slide 11)

**The formula:**
`trust(p) = softmax_max(p) > τ`
- `p` is the vector of class probabilities from the softmax layer.
- `softmax_max(p)` is the largest probability. In plain words: the model's confidence in its top class.
- `τ` (tau) is the threshold. Accept the prediction only if confidence is above it.

**Why people use it:**
"It is free — the softmax is already there." There is no extra model and no extra cost. That is the only strong argument.

**The four weaknesses (explain each with an example):**
1. **Overconfidence.** Neural networks are systematically overconfident. A softmax of 0.99 does not mean a 99% chance of being right, especially for a small network trained on 100 images. The output is not a calibrated probability.
2. **It ranks by easiness.** Confidence tracks how typical an example is. Easy, common examples get high confidence whether the label is right or wrong. The filter accepts the easy cases first, which is not the same as the correct ones.
3. **It is self-reinforcing.** A model is most confident on data that resembles its training set. So the filter keeps feeding it more of what it already knows. The distribution narrows.
4. **One number, no structure.** A single scalar cannot say whether the model is unsure between two classes (concept confusion) or unsure about everything (out-of-distribution). Both get the same low score.

**Alternatives to name (and how they work):**
- **Margin:** accept if the top probability minus the second is large: `p1 − p2 ≥ τ`. It measures how far the model is from a boundary, not just how big the top score is.
- **Entropy:** accept if `H(p) = −Σ_c p_c log p_c` is small. Low entropy means the distribution is peaked.
- **Ensemble agreement:** train 2–5 models (different seeds) and accept only if they agree. This is a different signal from a single model's confidence.
- **Augmentation consistency:** accept if the prediction is stable under small changes to the input (flip, crop, noise). FixMatch uses this idea.
- **Calibration tricks (Arazo et al.):** mixup, dropout, and a minimum number of labelled examples in each batch reduce overconfidence.

**Modern variants worth one line each:**
- **FixMatch (Sohn et al., 2020):** pseudo-label from a weakly augmented image, impose it on a strongly augmented version, keep only if confidence > τ (0.95 on standard CIFAR settings). It combines filtering with consistency.
- **FlexMatch (Zhang et al., 2021):** class-wise adaptive thresholds. Hard classes get a lower threshold so they are not starved.
- **FreeMatch (Wang et al., 2023):** adaptive class-wise thresholds plus a fairness regularization to stop easy classes from dominating.
- **Soft pseudo-labels:** do not commit to one hard class; train on the full probability vector. Arazo et al. use this.

**The point to make:**
"A scalar threshold is the simplest possible verifier. It is a starting point, not the best choice. Your assignment asks you to choose a filter and defend it."

---

## 11. Confirmation bias (Slide 12)

**Definition:**
Confirmation bias in this context means the model overfits to its own wrong pseudo-labels. A wrong pseudo-label is not merely kept — it is amplified.

**The four-step spiral:**
1. A wrong label passes the filter (the model was confidently wrong).
2. It becomes a training target.
3. The model is trained to be **more** confident about that error.
4. It now clears the threshold more easily next round.
→ Back to step 1 with a larger error.

**Why the loop amplifies rather than cancels errors:**
In ordinary training, a wrong example is averaged against many right ones. In self-training, the wrong example agrees with the model's current bias, so gradient descent moves the boundary toward it instead of away from it.

**The reference that named it (Arazo et al., 2020, IJCNN, arXiv:1908.02983):**
- Setting: image classification (CIFAR-10/100, SVHN, Mini-ImageNet) with a small labelled set.
- Finding: naive pseudo-labelling overfits to incorrect pseudo-labels. This is confirmation bias.
- Fix offered:
  - **Soft pseudo-labels** instead of hard labels (use the full predicted distribution).
  - **Mixup augmentation** (blend pairs of images and labels). Mixup calibrates the network, which reduces confident errors.
  - **A minimum number of labelled samples in each mini-batch** so the real labels always anchor the gradient.
  - Dropout and data augmentation help too.
- Claimed result: pseudo-labelling with these regularizers reached state-of-the-art results at the time, despite being simpler than consistency regularization methods.
- Limit: mixup alone does not always prevent confirmation bias when labels are very few or the architecture is specific. That is why the combination matters.

**What to measure in your own run:**
Pseudo-label accuracy per round. If it falls while test accuracy is flat or rising, confirmation bias is present. Arazo et al. show this with the two-moons picture: wrong labels pull the boundary wrong.

---

## 12. Class skew (Slide 13)

**Short version:**
"Confidence filtering is not class-neutral. Easy classes clear the threshold in bulk. Hard classes contribute almost nothing."

**The compounding spiral from the slide:**
1. The accepted set becomes imbalanced.
2. The model's prior shifts toward the easy classes (it sees them more often).
3. The hard classes get worse (less training signal).
4. They become even less likely to be accepted.
5. **Overall accuracy can still be rising while this happens.** That is what makes it dangerous.

**Example:**
Suppose digits 0, 1, 6 and 8 are easy for the model and 4, 5 and 9 are hard. With τ = 0.95, almost all accepted images are 0, 1, 6, 8. Round 2 trains on a set that is 60% easy digits. Overall accuracy may rise because the easy classes improve. The accuracy on 4s, 5s and 9s falls. A single accuracy number hides this.

**Fixes:**
- **Class-wise quotas** in the accepted set (cap each class, or accept a fixed number per class).
- **Class-wise adaptive thresholds** (FlexMatch, FreeMatch): hard classes get a lower threshold.
- **Importance weighting** or prior correction so the training prior does not drift.
- **Monitor per-class acceptance counts and per-class accuracy** every round.

**What the assignment expects you to record:**
"Accepted pseudo-labels per class" and "fraction of pool predictions that changed." The deck shows an illustrative bar chart from 0 to 9. Your own chart should be the evidence.

---

## 13. Model collapse (Slide 14)

**Definition (Shumailov et al., Nature 2024, "AI models collapse when trained on recursively generated data"):**
Model collapse is a degenerative process where the data that one generation of models generates pollutes the training set of the next generation. The new model is trained on polluted data and misperceives reality.

**Two stages:**
- **Early collapse:** the tails of the distribution disappear. Rare classes, unusual examples, minority patterns are low-probability, so the generator samples them rarely or never. After a few generations they are gone.
- **Late collapse:** the distribution narrows to a confident, bland core. Modes may merge. The model converges to a distribution that looks little like the original and has much smaller variance.

**Why it happens — three sources of error (from the paper):**
1. **Finite sampling:** each generation sees only a finite sample of the previous one. Rare events are missed by chance.
2. **Functional expressivity:** the model family cannot represent the true distribution perfectly.
3. **Functional approximation:** the learning procedure finds a worse approximation.
The paper shows that even with almost ideal conditions (no function estimation error), the process is inevitable, because finite resampling alone adds error at every generation. The error behaves like a random walk that drifts away from the original distribution.
The paper shows examples for Gaussian mixtures, VAEs, and language models.

**What prevents it (from the slide and the paper):**
- **Keep real data in every round.** The loop replaces the real set with synthetic data; the fix is to keep it and add to it.
- **Accumulate rather than replace.** "Accumulating real and synthetic data" prevents collapse in the experiments that compare workflows.
- **Use a filter that actually rejects things.**
- **None of these are optional.**

**Extra evidence and nuance:**
- **Shumailov et al. (Nature 2024):** the research is about training generative models on their own outputs, generation after generation. It is not exactly the same as one model doing five rounds of self-training while keeping real labels. In your project, the 100 real labels stay every round. That is why your loop is in the "self-improvement" regime, not the pure collapse regime.
- **Strong Model Collapse (Dohmatob, Feng, Subramonian, Kempe; ICLR 2025; arXiv:2410.04840):** in a supervised regression setting, even a tiny fraction of synthetic data (as little as **1 per 1000**) can make larger training sets stop helping. Larger models can sometimes amplify collapse, though beyond the interpolation threshold larger models may partially mitigate it. This is the "1 in 1,000" result mentioned on the slide.
- **Analogy from the authors (MIT Technology Review):** taking a photo, scanning it, printing it, and repeating. Noise takes over and you end with a dark square. For a model, the dark square is incoherent output.
- **Golden retriever example (from the press coverage):** a model trained on generated dog images keeps producing golden retrievers and forgets other breeds. Rare breeds vanish first.

**Warning about the analogy:**
Do not say "any synthetic data causes collapse." The result depends on the setup: is the real data replaced or accumulated? Is there a filter? Is the model large and trained from scratch? State the conditions.

---

## 14. The rule (Slide 15)

**Short version:**
"Your verifier is your ceiling."

**Why:**
The model cannot learn past what the filter can recognise. If the filter accepts an answer, the model treats it as a target. If the filter rejects a correct answer, the model never learns from it. So choosing the filter is choosing the maximum accuracy the system can ever reach.
- A perfect verifier (answer key) lets the loop reach the accuracy that the labels would give.
- A random verifier adds nothing.
- A verifier that is better than random but biased can lock in the bias.

**Practical translation:**
If your filter is confidence on a noisy task, your ceiling is "the accuracy of the cases the model is confident about." That ceiling may be high on easy classes and low on hard ones. The filter sets the ceiling per class, not only overall.

---

## 15. Measurement — measure two things, not one (Slides 16–17)

### Slide 16 — the two curves

**Say this while showing the chart:**
"From the green line alone you would conclude: it works for three rounds, then it gets worse. The red line explains the green one — and the red line started falling at round one."

**The chart data (from the file):**

| Round | R0 | R1 | R2 | R3 | R4 | R5 |
|---|---|---|---|---|---|---|
| Test accuracy (green) | 70 | 78 | 81 | 80 | 76 | 71 |
| Pseudo-label accuracy (red) | — | 91 | 88 | 81 | 72 | 63 |

Numbers are percentages. R0 has no pseudo-label accuracy because round 0 uses only real labels and produces no pseudo-labels.

**What to explain:**
- Test accuracy turns over at R2–R3. By then, pseudo-label accuracy has been falling since R1.
- The warning was available the whole time. The pseudo-label accuracy is the leading indicator.
- **Why it happens:** the filter accepts fewer good examples each round as the easy ones are exhausted, or the wrong labels accumulate. By the time test accuracy drops, the damage has been building for rounds.
- **Action:** stop when pseudo-label accuracy (or the accepted count) starts to fall, not when test accuracy falls. This uses only what the model can see? Careful: pseudo-label accuracy needs hidden labels. See the next point.

### Slide 17 — what the model can see and what only you can see

| The model can see | Only you can see (needs hidden labels or test set) |
|---|---|
| Its own confidence on each example | Pseudo-label accuracy |
| Its loss on the labelled seed | Test accuracy |
| Agreement between its own predictions | True class distribution of accepted examples |
| Nothing that needs a correct answer it does not have | Everything that needs the withheld ground truth |

**The hard rule from the assignment (read it out slowly):**
Withheld labels are for measurement only. They must never enter training, never choose the threshold, and never decide when to stop.
- If you use pool labels to pick τ, you are tuning on the test set. The result is not an honest semi-supervised result.
- If you use pool labels to stop a round early, you have let ground truth into a decision the model makes.
- When ground truth touches any decision, you are running a supervised experiment with extra steps.

**Then how do you choose τ and the stopping rule honestly?**
Use only signals the model has:
- Validation accuracy on a held-out part of the **labelled seed** (split 100 into e.g. 80 train + 20 validation).
- Confidence statistics: accepted fraction, entropy of the accepted set, agreement across seeds or augmentations.
- A fixed schedule (e.g. stop after N rounds, or stop when the accepted fraction falls below a floor).
Then measure test accuracy and pseudo-label accuracy **afterwards** to report what happened.

**How to report honestly:**
State clearly which quantities were used for decisions and which were used only for reporting. If you report a failure case (the threshold sweep), the threshold is a hyperparameter; you can show all three settings and say which one you would have picked without test labels.

---

## 16. The control — did self-training help, or did data help? (Slide 18)

**Short version:**
"Self-training adds examples. Adding examples helps on its own. Those two effects must be separated, or the result means nothing."

**The three numbers from the slide:**
| Run | Training data | Accuracy |
|---|---|---|
| Round 0 baseline | 100 real labels only | 70% |
| Self-training | 100 real + 4,000 pseudo-labels | 81% |
| Control | 100 real + 4,000 random **real** labels | 95% |

**How to read this (it is the most important slide for the assignment):**
- Self-training gained +11 points over the baseline (81 vs 70).
- But 4,000 extra real labels gained +25 points (95 vs 70).
- So most of the gain came from **having more examples**, not from the filter.
- The control shows the ceiling. The gap between 95% and 81% measures how much the pseudo-labels' noise cost you.
- The honest conclusion is not "self-training failed." It is "self-training helped a little, and a better filter could close more of the gap."
- "A number without a control is not a result."

**Design your own control (ideas to defend one):**
1. **Random pseudo-labels:** keep the same number of accepted examples, but pick them at random from the pool and give them their predicted labels? Careful: that still uses the model's labels. A cleaner control is random selection with the same labels — it isolates the effect of *selection* from the effect of *more data*. Or give random labels to random images; that isolates label quality.
2. **Same number of real labels (oracle):** 100 real + 4,000 random real labels. This is the upper bound the slide uses.
3. **Always accept:** keep every prediction (τ = 0). This isolates the effect of filtering.
4. **Hard labels vs soft labels:** same selector, different target.
5. **No-update control:** a second model trained on the same 4,000 pseudo-labels with the same rounds but no re-filtering (fixed pseudo-labels). This isolates iteration from data.
Pick one, compare it to round 0, and explain what it rules out. The assignment says: "One control, designed by you, compared against round 0, and justified."

---

## 17. Broader context — the same loop at frontier scale (Slide 19)

**The four frontier examples:**

1. **STaR — Self-Taught Reasoner (Zelikman, Wu, Mu, Goodman; NeurIPS 2022; arXiv:2203.14465)**
   - Task: arithmetic, math word problems, commonsense reasoning (CommonsenseQA).
   - Loop:
     1. Prompt the model with a few worked examples (question, rationale, answer).
     2. Generate a rationale and answer for every training question.
     3. Keep the rationales whose final answer is correct.
     4. Fine-tune on the kept rationales.
     5. Repeat. Each round restarts from the original pretrained model, not the last one.
   - **Rationalization:** if the model gets a question wrong, show it the correct answer as a hint and ask for a rationale again. If the hinted rationale reaches the answer, keep it **without the hint** in the training data. This lets the model learn from problems it cannot yet solve. This removes the loop's structural ceiling: without it, problems the model always fails never enter the training set.
   - Results on CommonsenseQA: STaR with rationalization ≈ 72.5%, close to a GPT-3 175B fine-tuned on answers (73.0%). It improves over the few-shot baseline by about 36 points and over direct fine-tuning by about 12 points.
   - **Important nuance:** the verifier in STaR is the **known answer key**, not the model's own confidence. The slide says it: "the verifier is the known answer key — a very strong filter." That is why STaR works. It is a strong verifier, and a strong filter.
   - **Limit:** STaR needs a model with some few-shot reasoning ability to start. It works poorly when answers can be guessed by luck. The rationales are not guaranteed to be faithful; they are only guaranteed to reach the right answer.

2. **Rejection-sampling fine-tuning (standard post-training)**
   - Sample many answers, score them with a reward model or a verifier, keep the best, train on those. It is exactly generate–verify–commit–distill. Used widely in RLHF and reasoning post-training.

3. **Synthetic data pipelines (most modern LLM training)**
   - A model writes training data for the next model. The filter quality decides whether this is bootstrapping or contamination. If the writer and the judge share the same blind spots, the student inherits them.

4. **Test-time scaling (self-consistency, best-of-N)**
   - Same filter, but applied at inference. Sample N answers; pick the one the verifier likes most, or the most common one. No weights change. The gap is still what makes it work.
   - If you cannot verify, best-of-N with random selection does nothing.

**A sentence to tie it together:**
"All four are the same four steps. The only thing that changes is who the verifier is: an answer key, a reward model, another model, or the model itself."

---

## 18. Two findings worth knowing (Slide 20)

These two papers post-date most textbook treatments. They answer the question "where is the field now?"

### 1. "The Future of Facts: Tracing the Factual Generation-Verification Gap" (arXiv:2605.27564, 2026)

What they did:
- Fine-tuned four open model families (Gemma 3, Llama 3.2, Phi-4, Qwen 3, two sizes each) on synthetic facts like "The cure for Blue Striped Axzazari disease is Hoibalbali."
- Three phases: acquisition (learn a new fact), continual learning (train on other facts), updating (change the fact to a new answer).
- Also ran natural experiments on frontier models.

Three findings:
1. **Verification is consistently learned before generation.** During training, accuracy on "is this true?" rises before accuracy on "produce the answer." There is a window where the model can reliably verify facts it cannot generate. Larger models close the gap faster. The gap is **invisible in the training loss curve** — loss falls smoothly while the gap opens, peaks and closes.
   - Why, on their explanation: verification is a decision over a small token space (True/False), while generation samples a sequence from the full vocabulary and each step compounds difficulty.
2. **Verification is more robust to continual learning than generation.** Trained on unrelated facts, generation collapses sharply while verification stays at a higher floor.
3. **Factual updates create a "multi-verse" state.** After updating a fact, the model generates the new answer but still verifies the old answer as true (and sometimes both). This persists in frontier models. The training loss does not show it. Distillation can make affirmation bias worse.

**Why this matters for the lecture:**
It is direct evidence that the generation–verification gap is a real training phenomenon, not a metaphor. And it says the loss curve will not tell you the gap is there.

### 2. "Learning to Self-Verify Makes Language Models Better Reasoners" (arXiv:2602.07594, 2026)

What they did:
- Studied the asymmetry between generation and self-verification during training.
- Trained models with reinforcement learning with verifiable rewards (RLVR; GRPO) in three modes: generation only, self-verification only, and a multi-task mix.

Three findings:
1. **Improving generation does not improve self-verification.** Training the model to solve problems better does not make it a better judge of its own answers. The asymmetry is one-way.
2. **The reverse works.** Training the model **only to judge** whether its own sampled solutions are correct improved its generation accuracy to a level comparable to standard generation training, with shorter, more efficient reasoning traces.
   - Method: sample candidate solutions, label them with a rule-based checker, train with GRPO on the verification reward only (balanced correct/incorrect per batch, filtered, diversity-aware).
3. **Combine both.** A multi-task RL framework (generation and verification as separate but complementary objectives) gives gains in both abilities. Two schedules: **Verify-Init** (train to verify first, then generate) and **Verify-Alter** (alternate generation and verification).

**The one-line takeaway:**
"Don't just use the verifier as a filter. You can train the verifier. A better verifier raises the ceiling for the whole loop."

---

## 19. The assignment (Slides 21–24)

### What you are building (Slide 21)

"Build a self-training system where a model learns from its own predictions. Decide how it chooses what to trust. Find out when that helps."

### What you should be able to do afterwards (Slide 22) — with the answer for each

1. **Write the self-training loop in pseudocode and name the four steps.**
   Generate → Verify → Commit → Distill. (Section 4 above.)
2. **State the condition under which self-improvement is possible, in terms of generating versus verifying.**
   Self-improvement is possible only where verification beats generation: `gap > 0`. The accuracy after reweighting by the verifier must exceed the accuracy before. (Section 7.)
3. **Measure test accuracy and pseudo-label accuracy separately, and explain why only the first is visible to the model.**
   Test accuracy needs hidden labels. Pseudo-label accuracy needs hidden labels too. The model sees confidence and training loss only. "Explain why only the first is visible" is a slip in the slide: strictly, the model sees neither curve; "only you can see" both. In your talk, say: the model sees neither; the experimenter sees both; the model can only use confidence-based proxies. (Sections 15–17.)
4. **Design a control that separates "self-training worked" from "more data would have worked anyway."**
   Compare against round 0 and against the same amount of random real labels (or random selection, or always-accept). (Section 16.)
5. **Predict, then demonstrate, the effect of raising and lowering the acceptance threshold.**
   - Low τ (e.g. 0.50): accept almost everything. Pseudo-label accuracy falls toward the model's average. Errors accumulate. Confirmation bias.
   - High τ (e.g. 0.999): accept very few, mostly easy classes. Pseudo-label accuracy is high but the accepted set is small and skewed. The model gets little new data, and hard classes get none.
   - Middle τ (e.g. 0.95): balance between quality and quantity.
   - Predict the direction of each curve first, then show the numbers. (Sections 9–12.)
6. **Explain confirmation bias and class skew, pointing to evidence of both in your own results.**
   Evidence for confirmation bias: pseudo-label accuracy falls while test accuracy is flat or rising; the errors are repeated in the next round. Evidence for class skew: the per-class accepted counts are imbalanced; per-class accuracy on hard classes falls. (Sections 11–13.)

### Yours to decide and defend (Slide 23)

| Choice | Options | What "defend" means |
|---|---|---|
| Dataset | Any image classification dataset you can justify and run in budget | MNIST is fine: small, fast, 10 classes. |
| Labelled seed | How many labels to start from, and why | 100 = 10 per class. Small enough that the model needs help; large enough that it is better than chance. |
| Model | Architecture and capacity. **No pretrained weights.** | The project uses a 784→256→128→10 MLP with dropout 0.2. |
| The filter | How the model decides which of its own labels to trust | Confidence threshold τ > 0.9 is the obvious choice. Explain why it is not the best (slide 11). |
| Rounds and stopping | How many rounds, and what tells you to stop — using only information the model has | Use a fixed number of rounds, or stop on accepted fraction / seed-validation accuracy. Never on test accuracy. |
| What goes back in | Hard labels, soft labels, weighted examples, per-class quotas, all accepted or a subset | State it and keep it fixed across seeds. |

### Fixed rules (Slide 24)

1. **Ground truth is quarantined.** Never in training, never in threshold selection, never in the stopping rule.
2. **Write the loop yourself.** PyTorch or TensorFlow. No semi-supervised libraries. No pretrained weights.
3. **Measure both curves.** Test accuracy and pseudo-label accuracy every round, plus acceptance counts and their class distribution.
4. **Three seeds.** Every reported number: mean and spread (e.g. mean ± std).
5. **One control.** Designed by you, compared against round 0, and justified.
6. **One failure case.** One variable, three settings, everything else fixed. Find where it breaks and explain the mechanism.

**Say this at the end:**
"A submission with no failure case is incomplete. Every method has a regime where it breaks. Not finding one means you did not look."

### Suggested experiment plan for the MNIST project (mapping to the repo settings)

- **Data:** MNIST train 60,000 → seed 100 (10 per class) + pool 59,900 (hide pool labels). Test 10,000 for measurement only.
- **Model:** MLP 784→256→128→10, ReLU, dropout 0.2, Adam lr 0.001, batch 64.
- **Filter:** accept if max softmax > 0.95. Hard pseudo-labels, rebuilt every round.
- **Rounds:** 0–5 (round 0 = trained on the seed only).
- **Seeds:** 0, 1, 2. Report mean and spread.
- **Main run:** τ = 0.95. Question: does self-training beat round 0?
- **Control:** same number of accepted pseudo-labels, chosen at random; and an optional upper bound with 4,000 random real labels.
- **Failure case:** τ = 0.50, 0.95, 0.999; everything else fixed. Predict the three curves before running.
- **Record each round:** test accuracy, pseudo-label accuracy, accepted count, per-class accepted count, fraction of pool predictions that changed.
- **Keep fixed:** labelled seed in every round; no test labels in any decision.

---

## 20. Questions the audience may ask — short answers

**Q: Isn't this just training on your own predictions?**
A: It is training on the accepted subset of your own predictions. The filter is the method. Without a filter, you are just duplicating your errors.

**Q: Why not label all 59,900 with the model and train once?**
A: Because a wrong label on the whole pool is a wrong target with weight 1. You could do this with soft labels or with a very good filter. The loop exists to re-label with a model that improved.

**Q: Why not use only the most confident 10%?**
A: You can. A high threshold gives cleaner labels but fewer of them, and it skews the classes toward the easy ones. The threshold is a trade-off between quality, quantity, and class balance.

**Q: Why is 0.95 not a real probability?**
A: Neural networks are overconfident. Softmax output is not calibrated. A 0.99 score can be right only 70% of the time on a small model trained on 100 images.

**Q: How do we know the gap is positive on MNIST?**
A: You do not know before the experiment. You measure pseudo-label accuracy on the accepted set against the model's accuracy on all pool predictions. If the accepted set is cleaner, the filter has a positive gap. If not, it does not. Song et al. also suggest that small models often have non-positive gaps; an MLP on MNIST with 100 labels is small, so test it.

**Q: If we keep the 100 real labels, can collapse happen?**
A: Not in the pure Shumailov sense, where the real data is replaced. Accuracy can still degrade through confirmation bias and class skew. The real labels anchor the model, not the tails if the tail classes never get accepted. So keep the labels and watch the per-class counts.

**Q: Why three seeds?**
A: With 100 labels, one run is noisy. An improvement of 1–2 points can be random. Three seeds give a mean and a spread so the audience sees whether the effect is larger than the variation.

**Q: What is a failure case?**
A: One variable, three settings, everything else fixed. For example, the threshold at 0.50, 0.95 and 0.999. Predict what happens, run it, and explain the mechanism. It can also be a very high threshold, a low threshold, discarding the real labels, or no filter at all.

**Q: Why do you say ground truth cannot choose the threshold?**
A: If hidden labels choose τ, you are optimizing on the test data. The reported result is then optimistic and not reproducible on unseen data. Choose τ with seed-validation data or a fixed rule; report the test curves afterwards.

**Q: Where is the "new information" if the model only sees its own outputs?**
A: From the unlabelled inputs and from the verifier. If the verifier is better than the generator, acceptance encodes info. If the verifier is just the generator's confidence, the info is only the model's uncertainty estimate, and the gain is small or zero.

**Q: Why does STaR work if its verifier is the model itself?**
A: Its verifier is the answer key, not the model. The model generates rationales; the dataset checks the final answer. That is a near-perfect verifier. That is why it is a strong filter.

**Q: Is self-training the same as RL?**
A: No. Self-training is supervised learning on pseudo-labels. RL uses a reward. The two meet in RLVR and rejection-sampling fine-tuning, where a verifier scores samples. The loop on the slide is the supervised version.

**Q: What is the difference between pseudo-labelling and consistency regularization?**
A: Pseudo-labelling trains on the model's predicted labels. Consistency regularization trains the model to give the same prediction for different augmented views of the same input. Modern methods like FixMatch combine both.

**Q: Why use soft labels?**
A: A soft label carries the model's uncertainty. A hard label throws it away and pretends the argmax is certain. Soft labels reduce overconfidence (Arazo et al.).

**Q: What should the stopping rule be?**
A: Something the model can see: a fixed number of rounds, or stop when the accepted fraction falls below a floor, or when seed-validation accuracy stops improving. Not test accuracy.

**Q: Can accuracy go up while the model gets worse?**
A: Yes. Overall accuracy can rise while rare classes collapse, because the easy classes dominate. Per-class accuracy reveals it.

**Q: What is the ceiling if the filter is confidence on a hard task?**
A: The accuracy of the examples the model is confident about. If the model is confidently wrong, the ceiling is below the current accuracy.

---

## 21. Numbers to remember (cheat sheet)

| Item | Value |
|---|---|
| Labelled seed / pool / test (MNIST) | 100 / 59,900 / 10,000 |
| Self-training loop | Generate → Verify → Commit → Distill |
| Confidence filter | accept if max softmax > τ |
| Lee 2013 loss | `L = L_labelled + α(t) · L_unlabelled`, α ramps to 3 |
| Arazo 2020 fixes | soft labels + mixup + min labelled per batch |
| FixMatch threshold | 0.95 (standard settings) |
| Two curves | test accuracy (lags), pseudo-label accuracy (leads) |
| Control numbers (slide 18) | 70% baseline, 81% self-training, 95% real-label control |
| Collapse fraction | as little as 1 in 1,000 synthetic (Dohmatob et al., ICLR 2025) |
| STaR CommonsenseQA | 72.5% with rationalization vs 73.0% GPT-3 175B fine-tuned |
| GV-gap definition | accuracy after verifier reweighting minus accuracy before |
| Small-model gap (Song et al.) | often ≤ 0; train bigger or pick an easier-to-verify task |

---

## 22. Before you present — fixes to the deck

The deck is mostly clean. Change these small points or correct them out loud:

- Slide 5: `you'r` → `your`. The pseudocode is one long line; break it into lines (use the block in Section 4).
- Slide 8 table: the "Is this a 7?" row has "Hard when blurry" in both the generate and verify columns. The verify column should say something like "Also hard when blurry — no gap."
- Slide 23: it says "slide 10 says why [confidence] is not the best one." Confidence is on slide 11; slide 10 is "when the gap is zero." Say "slide 11."
- Slide 22: "explain why only the first is visible to the model" — strictly, the model sees neither test nor pseudo-label accuracy. Say "why the model cannot see either curve directly."
- Slide 14 mentions "Research presented at ICLR 2025 found 1 in 1,000…" — name it: **Dohmatob et al., "Strong Model Collapse," ICLR 2025**.
- The deck's page numbers miss two slides: it jumps from 24/27 to 26—REFERENCES / 27/27. If you present, do not call out slide numbers; use the section titles.

---

## 23. References (with links)

1. **Lee, D.-H. (2013).** Pseudo-Label: The Simple and Efficient Semi-Supervised Learning Method for Deep Neural Networks. ICML Workshop on Challenges in Representation Learning.
   https://storage.googleapis.com/kaggle-forum-message-attachments/8924/pseudo_label_final.pdf
2. **Arazo, E., Ortego, D., Albert, P., O'Connor, N. E., & McGuinness, K. (2020).** Pseudo-Labeling and Confirmation Bias in Deep Semi-Supervised Learning. IJCNN. arXiv:1908.02983.
   https://arxiv.org/abs/1908.02983
3. **Zelikman, E., Wu, Y., Mu, J., & Goodman, N. D. (2022).** STaR: Self-Taught Reasoner — Bootstrapping Reasoning With Reasoning. NeurIPS 35. arXiv:2203.14465.
   https://arxiv.org/abs/2203.14465
4. **Shumailov, I., et al. (2024).** AI models collapse when trained on recursively generated data. Nature. DOI 10.1038/s41586-024-07566-y.
   https://www.nature.com/articles/s41586-024-07566-y
5. **Song, Y., Zhang, H., Eisenach, C., Kakade, S. M., Foster, D., & Ghai, U. (2025).** Mind the Gap: Examining the Self-Improvement Capabilities of Large Language Models. ICLR 2025. arXiv:2412.02674.
   https://arxiv.org/abs/2412.02674
6. **Chen, Y., et al. (2026).** Learning to Self-Verify Makes Language Models Better Reasoners. arXiv:2602.07594.
   https://arxiv.org/abs/2602.07594

**Extra sources mentioned in these notes:**
- **Dohmatob, E., Feng, Y., Subramonian, A., & Kempe, J. (2025).** Strong Model Collapse. ICLR 2025. arXiv:2410.04840. https://arxiv.org/abs/2410.04840
- **Sohn, K., et al. (2020).** FixMatch: Simplifying Semi-Supervised Learning with Consistency and Confidence. NeurIPS 2020. https://arxiv.org/abs/2001.07685
- **Zhang, B., et al. (2021).** FlexMatch: Boosting Semi-Supervised Learning with Curriculum Pseudo Labeling. NeurIPS 2021. https://arxiv.org/abs/2110.08263
- **Wang, Y., et al. (2023).** FreeMatch: Self-adaptive Thresholding for Semi-supervised Learning. ICLR 2023. https://arxiv.org/abs/2205.07246
- **The Future of Facts: Tracing the Factual Generation-Verification Gap (2026).** arXiv:2605.27564. https://arxiv.org/abs/2605.27564
- **Yarowsky, D. (1995).** Unsupervised Word Sense Disambiguation Rivaling Supervised Methods. ACL. (The original self-training paper.)
