# Demo analysis results

**Dataset:** `demo_customers.csv` — 600 simulated customer records. It is generated for demonstration and is not real customer information.

## Business questions

1. Which available customer characteristics are associated with sales, and how accurate is a simple model on held-out data?
2. How well does logistic regression rank churn risk, and what does the default 0.50 cutoff classify?
3. Do channel and region appear associated in this simulated sample?
4. Which predictors are worth keeping in the sales model (variable selection)?
5. What do customers say in their feedback, and does its sentiment match their satisfaction rating?

## EDA snapshot

- 600 rows and 11 columns; 0 missing cells and 0 duplicate rows.
- Churn rate: 47.5%. Mean sales: $255.56; median sales: $250.00.
- Strongest numeric correlation with sales: marketing spend (r = 0.62). This is an association in constructed sample data.

## Linear regression: sales

- Predictors: marketing spend, promotion, tenure, satisfaction, and channel.
- Reserved holdout: 150 rows; training: 450 rows.
- Training R² = 0.846; adjusted R² = 0.844; F = 347.8; AIC = 4203.8; BIC = 4236.7.
- Holdout R² = 0.847; MSPE = 625.5; RMSE = $25.01; MAE = $20.37.
- Coefficients and 95% confidence intervals are in the app. Numeric predictors are standardized, so their coefficients describe a one-standard-deviation change, holding other terms fixed.

## Logistic regression: churn

- Predictors: tenure, satisfaction, marketing spend, and channel. Positive outcome: 1. Cutoff: 0.50.
- Holdout AUC = 0.767; accuracy = 0.733; sensitivity = 0.746; specificity = 0.722.
- Confusion matrix (rows are actual class; columns are predicted positive/negative):

                 Predicted positive  Predicted negative
Actual positive                  53                  18
Actual negative                  22                  57

- Changing the cutoff changes false-positive and false-negative counts. Select it based on the business costs of each error, not accuracy alone.

## Variable selection: sales

- Stepwise selection (both directions, AIC) from 7 candidates keeps: age, tenure_months, channel, marketing_spend, promotion, satisfaction; drops: region.
- AIC with all candidates = 5596.6; selected model = 5591.2.
- 5-fold cross-validated RMSE: all candidates = 25.66; stepwise = 25.51.

## Text analysis: customer feedback

- Most frequent words: checkout, delivery, order, support, easy. Most frequent two-word phrases: customer support, product quality, order arrived, good selection, reliable service.
- VADER sentiment: 72% positive, 10% neutral, 18% negative; mean compound score 0.372.
- Mean sentiment by satisfaction band: 1-2: 0.18; 2-3: 0.24; 3-4: 0.38; 4-5: 0.52. Sentiment rises with satisfaction, so the text and the rating broadly agree.

## Categorical association

- Channel vs. region: chi-square = 5.46, df = 9, p = 0.7926, Cramér's V = 0.055.
- This association is expected to be absent by construction; sampling variation can still produce a nonzero estimate. The minimum expected cell count is 18.7.

## Decision notes

The data are simulated with outcomes partly generated from the listed predictors, so this example demonstrates workflow rather than validating a business policy. Association does not establish causation. Treat model metrics as sample-dependent, inspect residual plots, and confirm definitions and costs with domain experts before action.
