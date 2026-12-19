# Methodology notes

## Market and target definitions

- CarDekho target: `selling_price`, reported in Indian rupees (INR).
- Bama and Divar target: `price_toman`, reported in Iranian toman.
- These are advertised/asking prices, not verified transaction prices.
- Bama's market analysis is restricted to eligible cash listings. Divar's `Unspecified` price type is retained as the default asking-price class when the source does not identify a selling method.

## Data quality

Cleaning rules preserve exclusion reasons and audit artifacts where available. Outliers are flagged for investigation rather than indiscriminately deleted. Missing, invalid, censored and placeholder values are conceptually distinct.

## Statistical analysis

Spearman rank correlation is used for monotonic associations. Multiple testing is adjusted with Benjamini-Hochberg FDR. Mann-Whitney and Kruskal-Wallis tests are used for non-parametric group comparisons, with Cliff's delta reported as an effect-size measure where implemented. PSI describes distribution shift; it does not by itself establish concept drift.

## CarDekho modeling

The target is transformed with `log1p` during fitting and predictions are inverse-transformed for metrics in INR. Numeric imputation/scaling and categorical imputation/one-hot encoding are kept inside scikit-learn pipelines. The training set is used for cross-validation and hyperparameter search; the held-out test set is reserved for final evaluation.

## Interpretation limits

- Cross-sectional age-price curves are not causal depreciation estimates.
- Nominal price differences across Divar scrape waves are not inflation-adjusted real-price changes.
- Feature importance is predictive, not causal.
- A model selected on CarDekho must be retrained and re-evaluated independently on Bama and Divar; it should not be transferred directly across markets.
- The currently supplied model experiments do not constitute a completed Iranian-market model comparison.
