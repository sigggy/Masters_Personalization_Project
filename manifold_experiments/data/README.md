# Experiment Data Guide

This directory stores generated summaries for experiment runs. The same plot
filenames appear in multiple run folders, so the right way to read the data is
"by filename," not "by folder name."

Most run outputs live under directories like:

- `rag/data/<run>_data/`
- `lora/data/<run>_data/`
- `main_experiment/data/<run>_data/`
- `persistent_experiment/data/<run>_data/`
- `persistent_experiment/data/<run>_strongest_user_analysis/`

Not every run produces every artifact. Some plots only exist for persistent
experiments, and some only appear when there is enough per-user data.

## Shared Math

Most plots are built from a per-round numeric `score`, usually on a `0` to `1`
scale.

- Per-user accuracy: `sum(user scores) / number of that user's rounds`
- Per-round accuracy: `sum(scores at round r) / number of users observed at round r`
- Split-half improvement: `avg(second half) - avg(first half)`

Two important details:

- `cumulative_rounds.png` is a historical filename. It is not a cumulative sum.
  It shows average score at each round index.
- Several user-level comparison plots only include users with at least `100`
  rounds so that a handful of bets do not dominate the picture.

## Common Plots

### `cumulative_rounds.png`

High-level math:

- For each round index `r`, compute the mean score for each method over all
  users who reached round `r`.
- Discard rounds where fewer than a strict majority of users are still present.
- Draw both the raw per-round series and a centered moving average with a
  15-round window.

What it shows:

- How method quality changes as the sequence of bets progresses.
- Whether a method is consistently strong or only looks good because of a few
  noisy rounds.
- The gap between raw and smoothed lines gives a quick sense of volatility.

### `user_comment_correlation.png`

High-level math:

- Each point is one user: `x = comment_count`, `y = that user's average score
  for the run's primary method`.
- The red line is a simple least-squares linear fit of the form `y = a*x + b`.

What it shows:

- Whether users who comment more tend to be easier or harder for the primary
  retrieval/personalization method being summarized.
- A positive slope means higher comment activity is associated with higher
  accuracy. A flat or noisy cloud means comment count is not very predictive by
  itself.

### `user_method_scores.png`

High-level math:

- Each plotted point is a `(user, method, average score)` triple.
- The y-value is the user's mean score for that method.
- The x-axis is just the user index after sorting user IDs; it is a display
  axis, not a meaningful numeric variable.

What it shows:

- How method performance varies user by user.
- Whether gains are broad across the cohort or concentrated in a small number
  of users.
- Whether two methods are tightly clustered or clearly separated for the same
  users.

### `method_accuracy_distribution.png`

High-level math:

- Keep only users with at least `100` rounds.
- For each method, collect the per-user average scores.
- Show those values as a boxplot:
  - center line = median
  - box = interquartile range
  - whiskers = non-outlier range used by matplotlib
- Overlay jittered points so each user is still visible.

What it shows:

- The typical user-level performance of each method, not just the global mean.
- Whether a method wins because it helps most users or because it helps a few
  users a lot.
- The spread of the box and points shows how stable or user-dependent the
  method is.

### `method_split_half_improvement.png`

High-level math:

- Keep only users with at least `100` rounds.
- For each user and method, split that user's rounds into an early half and a
  late half.
- Compute:
  `delta = avg score in second half - avg score in first half`
- Plot the distribution of those deltas by method with boxplots and jittered
  points.

What it shows:

- Whether a method tends to improve later in a user's history or fade over
  time.
- Positive values mean the method does better in later rounds.
- Negative values mean later-round performance is worse than early-round
  performance.

## Persistent Experiment Plots

These plots focus on three persistent-experiment methods:

- `gemini_baseline`
- `persistent_adapter`
- `llm_agent`

Some views also include `random_baseline` as a reference.

### `persistent_total_accuracy.png`

High-level math:

- For each method, compute one overall mean score across the full run.
- When available, include the random baseline's overall mean as a benchmark.

What it shows:

- The headline accuracy ranking across methods.
- Which method is best if you ignore cost and only ask, "Who predicts most
  accurately overall?"

### `persistent_total_timing.png`

High-level math:

- For each method, sum timing subcomponents into a stacked bar.
- The exact segments differ by method:
  - Gemini baseline: inference only
  - Persistent adapter: training + inference
  - Agent: compactor + agent loop

What it shows:

- Total wall-clock cost per method.
- Which parts of the pipeline are responsible for that cost.
- Whether a method is expensive because of one dominant phase or several medium
  phases.

### `persistent_total_tokens.png`

High-level math:

- For each method, sum token subcomponents into a stacked bar.
- Segments again depend on the method:
  - Gemini baseline: prompt tokens
  - Persistent adapter: training + inference tokens
  - Agent: compactor + tool tokens

What it shows:

- Total token budget per method.
- Where that token budget is being spent.
- Whether a method's resource cost comes from setup/training, inference, or
  agent/tool overhead.

### `persistent_per_user_accuracy.png`

High-level math:

- For each user and method, plot that user's average score as a grouped bar.

What it shows:

- Whether method gains are consistent across users.
- Which users are helped most or least by each personalization approach.
- Whether the overall winner is also the winner for most individuals.

### `persistent_per_user_timing.png`

High-level math:

- For each user, show grouped stacked bars of timing segments by method.
- Each bar height is the sum of that user's timing components for that method.

What it shows:

- Whether runtime cost is uniform across users or concentrated in a few cases.
- Which method phases dominate per-user latency.

### `persistent_per_user_tokens.png`

High-level math:

- For each user, show grouped stacked bars of token segments by method.
- Each bar height is the sum of that user's token components for that method.

What it shows:

- How token cost varies by user, not just in aggregate.
- Whether some users trigger unusually large token budgets for a specific
  method.

### `persistent_total_tradeoff.png`

High-level math:

- Accuracy is converted to a relative `0` to `1` scale with min-max
  normalization:
  `accuracy_relative = (accuracy - min_accuracy) / (max_accuracy - min_accuracy)`
- Token efficiency is measured relative to the cheapest method:
  `token_efficiency = min_total_tokens / method_total_tokens`
- Time efficiency is measured relative to the fastest method:
  `timing_efficiency = min_total_seconds / method_total_seconds`

What it shows:

- A side-by-side comparison of quality, token cost, and time cost on a common
  relative scale.
- The best token-efficient or time-efficient method gets a value of `1.0` on
  that axis.
- This is a tradeoff chart, not an absolute metric chart. It is best for
  comparing methods against each other, not for reading exact costs.

## Strongest-User Analysis Images

These artifacts live under
`persistent_experiment/data/<run>_strongest_user_analysis/`. They are built by
joining persistent-experiment scores with static user features from the DB.

### `strongest_user_analysis_table.png`

High-level math:

- Each row is one strongest user.
- Score columns are averages of that user's method scores.
- The table is sorted by `avg_score_all_methods`, which is the mean of:
  - random baseline
  - Gemini baseline
  - persistent adapter
  - agent
- Several feature columns are ratios, for example:
  - `comment_per_bet = comment_count / total_bets`
  - `unique_contract_share = unique_contracts_bet_on / total_bets`
  - outcome-type shares = `bets of that type / total_bets`

What it shows:

- A cohort-wide side-by-side view of user behavior and model performance.
- Which kinds of heavy users look easy or difficult across the full method set.
- Whether high-performing users are distinguished by activity level, market
  mix, answer-space size, or breadth of participation.

### `strongest_user_analysis_avg_model_table.png`

High-level math:

- Same table idea, but the ranking focus is
  `avg_score_non_random_methods`, the mean of:
  - Gemini baseline
  - persistent adapter
  - agent

What it shows:

- The same strongest-user picture with the random baseline removed from the
  headline score.
- A cleaner view of how the actual model-driven methods compare across users.

### `strongest_user_regression_importance_avg_score_all_methods.png`

High-level math:

- First compute Pearson correlations between candidate user features and the
  target score.
- Select the strongest features while avoiding highly redundant pairs.
- Standardize the selected features with z-scores.
- Fit a ridge regression:
  `predicted score = intercept + sum(beta_j * standardized_feature_j)`
- Plot the standardized coefficients `beta_j`.

What it shows:

- Which user traits are most associated with average score across all methods
  after accounting for the other selected traits.
- Positive bars mean the feature pushes the predicted score upward.
- Negative bars mean the feature pushes the predicted score downward.
- Larger magnitude means a stronger modeled association.

### `strongest_user_regression_importance_avg_score_non_random_methods.png`

High-level math:

- Same ridge-regression pipeline as above, but the target is
  `avg_score_non_random_methods` instead of the all-method average.

What it shows:

- Which user traits are most associated specifically with model performance once
  the random baseline is removed from the target.

### `strongest_user_regression_fit_avg_score_all_methods.png`

High-level math:

- Each point is one user: `x = actual score`, `y = ridge-regression predicted
  score`.
- The diagonal line is perfect prediction.

What it shows:

- How much of the variation in all-method average score is explained by the
  selected user features.
- Points close to the diagonal are well explained by the regression.
- Points far from the diagonal are users whose performance is not well captured
  by the chosen static features.

### `strongest_user_regression_fit_avg_score_non_random_methods.png`

High-level math:

- Same predicted-vs-actual plot, but for the non-random average score target.

What it shows:

- How well the selected user features explain the variation in actual model
  performance once the random baseline is excluded.

## CSV Companions

Most PNGs have a CSV file with the same base name beside them. Those CSVs are
the easiest place to inspect the exact aggregated numbers behind each image.
