# MS&E 226 Oral Presentation — Outline

15 minutes + 5 minutes Q&A. Stakeholder is smart but not a data scientist.
All three of us present. Graded on: Motivation · Evidence · Recommendations · Technical literacy.

---

## The one-sentence version

We built a model of where California's private market *chose* to put DC fast chargers, so the
Energy Commission can find the places where the market should have built one but didn't — and
send subsidy dollars there.

If you remember nothing else from the talk, remember that the useful output is not the
prediction. It's the **gap** between the prediction and reality.

---

## 1. Motivation — why anyone should care

**The decision on the table.** The CEC runs the Fast Charge California Project. They have limited
money and more applicants than they can fund. Someone has to decide which sites get it.

**Why that's hard today.** Reviewing applications tells you who applied. It doesn't tell you where
a charger *would* work but nobody has asked. Those are the places public money is most justified —
if the market was already going to build there, a subsidy just pays for something that was
happening anyway.

**What we built.** A model that learns the private market's own siting logic from the 9,106
California census tracts and where chargers actually are today. Feed it a tract and it returns a
number between 0 and 1: how attractive this tract looks to a commercial operator.

**The move that makes it useful.** Compare that number to what's actually on the ground. Four
cases, and the interesting ones are off the diagonal:

| | Model says likely | Model says unlikely |
|---|---|---|
| **Has a charger** | Market working — leave alone | Corridor outlier — interesting, rare |
| **No charger** | **Market failure — fund here** | Structurally unserved — subsidy may not be enough |

The bottom-left box is the deliverable.

**Say out loud:** we are not predicting the future. We're measuring market attractiveness as it
exists, and flagging mismatches.

---

## 2. Data — one slide, don't linger

- **One row = one California census tract**, 2020 boundaries. 9,106 rows.
- **Outcome:** does the tract contain at least one public DC fast charger? Yes/no. 18% do.
  - Why DC fast and not all charging: a fast-charging site is a standalone commercial
    investment. Level 2 is often a building amenity, which is a different decision.
  - Why a yes/no cutoff of "one or more": fixed in advance, not derived from the data.
- **Covariates:** pollution and demographics (CalEnviroScreen, ACS), plus distance to highway,
  distance to substation, and urban/suburban/rural class.
- **Missing data:** tiny — under 1% on the worst column. Filled with training-set medians, income
  filled from the tract's own county. Flagged which rows were filled.
- **The split:** 80% development (7,285 tracts) / 20% holdout (1,821). Set aside with a fixed
  seed before we looked at anything, and not opened until Part 2.

---

## 3. Methods — in plain language

**What we were optimizing.** Log-loss, chosen before we compared anything. In words: it rewards
being *right about how confident you are*, not just getting the yes/no call right.

- Why not accuracy: always guessing "no charger" is right 82% of the time. Useless.
- Why log-loss specifically: the CEC reads our output as a score and ranks tracts by it. The
  number itself has to be trustworthy, not just the ordering.

**The honest baseline.** A model that ignores every covariate and guesses 18% for every tract.
Everything has to beat it, or the tract characteristics are telling us nothing.

**Four algorithms, two covariate lists, same five folds.** Logistic regression, one decision tree,
random forest, XGBoost. Everything scored on identical splits so comparisons are fair by
construction, not by convention.

**Two covariate lists:** Set A is everything (19). Set B is a trimmed version (12) with one
variable kept from each group of near-duplicates, built to be interpretable.

**The one thing we added on purpose:** population density relates to chargers *differently*
depending on whether a tract is urban, suburban or rural — it even flips sign. So we let the
model have a different density slope per class. We found this in exploration and predicted it
before fitting.

---

## 4. Results

### 4a. Prediction — what we're confident about

| Model | log-loss (lower better) | ROC AUC |
|---|---|---|
| **XGBoost (Set A)** | **0.4158** | 0.735 |
| Random forest (Set A) | 0.4184 | 0.734 |
| Ridge logistic + interaction (Set A) | 0.4351 | 0.694 |
| Single tree (Set B) | 0.4410 | 0.688 |
| Baseline (guess 18%) | 0.4715 | 0.500 |

- Everything beats the baseline. The tract characteristics genuinely carry signal.
- Non-linear models win, so the relationship isn't a straight line.
- **Set A vs Set B barely matters** — the trimmed list costs almost nothing. Good news: the
  interpretable model is nearly as good as the complicated one.

**The holdout result (the real test):**

| | Cross-validation | Holdout |
|---|---|---|
| XGBoost log-loss | 0.4158 | 0.3824 |
| Baseline log-loss | 0.4715 | 0.4383 |
| **Gap to baseline** | **0.0557** | **0.0559** |
| ROC AUC | 0.735 | 0.756 |

**The point to make carefully:** the holdout log-loss looks *better*, but that's because the
holdout happened to have fewer chargers (15.8% vs 18.0%), which makes the baseline easier too.
The honest comparison is the **gap to baseline — 0.0557 vs 0.0559, essentially identical.**
The model did not overfit. It performs on data it had never seen exactly as advertised.

Resist saying "our model improved on the holdout." A grader will pounce.

### 4b. Inference — what drives siting

Fit a logistic regression (not the best predictor, but the one whose coefficients mean something)
on the development data. 13 of 16 coefficients significant at the 5% level.

**The three findings worth presenting:**

1. **Single-family homes predict *fewer* public chargers.** Going from a tract that's 37%
   detached houses to one that's 83% roughly **halves** the odds. Makes sense: driveways mean
   home charging, which undercuts the commercial case for public fast charging.

2. **Highway access matters; this is corridor infrastructure.** Further from a highway, less
   likely — consistent with fast chargers serving trips, not neighborhoods.

3. **Density cuts both ways depending on where you are.** Positive in rural and suburban tracts,
   **negative in urban ones.** A single "density" number would have been wrong everywhere. This is
   the finding we predicted from exploration and then confirmed.

**The equity finding — this is the one the CEC will care about most:**

On its own, the SB 535 disadvantaged-community flag has *no* relationship with having a charger.
But once you hold density, road access, housing type and income constant, disadvantaged
communities have about **17% lower odds** of containing a fast charger.

Why the simple view missed it: DAC tracts are denser (which goes with fewer chargers) *and* closer
to highways (which goes with more). The two cancel out. Only when you account for both does the
gap appear.

**Be honest:** this is one of our weakest significant results (p = 0.030 with robust standard
errors). It survives a Benjamini-Hochberg correction (adjusted p = 0.040) but not a Bonferroni one
(0.48), so it is suggestive rather than settled.

### 4c. What's ambiguous — say this explicitly, the rubric rewards it

- **Income and car ownership show nothing.** Not significant at any stage.
- **Refitting on the holdout, only 4 of 16 coefficients stay significant.** But we tested this
  properly: **not one coefficient actually changed.** Standard errors are 2.04× wider on a sample
  one-quarter the size — almost exactly the 2.00 theory predicts. Losing significance is not the
  same as finding no effect.
- **Tract size is a measurement artifact, not a finding.** A tract counts as "has a charger" if a
  charger sits inside it, so physically bigger tracts win automatically. We control for it; we
  don't interpret it.
- **Pollution variables are entangled with the outcome.** Traffic causes diesel pollution *and*
  attracts chargers. We use them to predict, not to explain.

---

## 5. Recommendations — the rubric wants both halves

**What to do now, with the evidence in hand:**

1. **Use the model as a screen, not a decision rule.** Rank tracts by predicted attractiveness,
   subtract what exists, and give reviewers the top mismatches as a shortlist. A human still
   decides.
2. **Prioritize dense urban tracts with low single-family share.** That's where the model says
   demand exists but the market under-delivers.
3. **Treat the DAC gap as a reason to look, not as a proven fact.** It's suggestive and it's
   directionally what equity policy anticipates, but it's one marginal result.
4. **Don't fund on predicted probability alone.** A high score means "the market would plausibly
   build here," which is also a reason it might not need subsidy.

**What additional data would reduce uncertainty:**

1. **Charger utilization** — how much each existing charger is actually used. We can only see
   presence/absence, so we can't tell a thriving site from a stranded one.
2. **Applications the CEC rejected or never received** — would tell us whether a gap is lack of
   demand or lack of applicants.
3. **Timing data.** We have one snapshot. Knowing when each charger opened would let us say
   something about direction of causality.
4. **Grid interconnection cost and queue times.** Our substation-distance variable turned out to
   predict nothing (AUC 0.50), almost certainly because distance is a bad proxy for the thing that
   actually matters — cost and wait time to connect.
5. **A larger confirmation sample.** Our holdout is 1,821 tracts, which is why so much lost
   significance. More data would sharpen the equity finding specifically.

---

## 6. Limitations — raise these before you're asked

- **Neighboring tracts aren't independent.** Chargers cluster geographically, so our error bars
  are a bit too narrow and a random holdout is slightly easier than a truly fresh region.
- **Post-selection inference.** We chose the model's shape partly by looking at the data, so the
  development p-values overstate the evidence. The holdout fit is the honest one, and it's what we
  lean on.
- **We can't claim causality.** Everything is association. We never ran an experiment.
- **Snapshot in time.** One cross-section; the market is moving fast.

---

## 7. Likely Q&A — prep answers

**"Why log-loss instead of accuracy?"**
Accuracy is 82% for a model that always says no. Log-loss scores how good the probability is, and
the probability is what the CEC actually uses to rank.

**"Your best model is XGBoost but you did inference on a logistic regression. Why?"**
Different jobs. XGBoost predicts better; a logistic regression gives interpretable coefficients
with error bars. The handout allows this, and the two agree on which variables matter.

**"Why did significance collapse on the holdout?"**
Sample size, not substance. Four times fewer rows means roughly twice-wider error bars. We tested
whether the coefficients actually differed — none did, smallest p-value 0.084.

**"Isn't the rural/urban difference just tract size?"**
Largely yes, and we checked. Comparing tracts of similar area shrinks an 11-point gap to a few
points. Suburban is the one gap that survives the size check.

**"How do you know you didn't overfit?"**
The gap to baseline is identical in cross-validation and on a holdout we opened exactly once:
0.0557 vs 0.0559.

**"What would change your recommendation?"**
Utilization data. If high-scoring tracts without chargers turn out to have been tried and failed,
the gap means something different.

---

## 8. Suggested time budget (15 min)

| Section | Minutes | Who |
|---|---|---|
| Motivation + the 2×2 framing | 3 | — |
| Data + method in plain terms | 3 | — |
| Prediction results incl. holdout | 3 | — |
| Inference: the three findings + equity | 4 | — |
| Recommendations + what we'd collect next | 2 | — |

Leave the limitations on a backup slide and raise them verbally — they count toward technical
literacy, but they shouldn't eat presentation time.

---

## Still to finish before this is final

- ~~Part 2 (c) bootstrap confidence intervals~~ — done (`inference/inference_bootstrap.ipynb`)
- ~~Part 2 (d) multiple-testing correction~~ — done; the DAC result survives BH, not Bonferroni.
  Needs re-running on the robust p-values, which barely changes it.
- Part 2 (e) post-selection inference write-up
