"""Generate the repeatable presentation output for the included demo data."""
from pathlib import Path
import pandas as pd
import tools

root=Path(__file__).resolve().parent
out=root/'output'; out.mkdir(exist_ok=True)
df=pd.read_csv(root/'demo_customers.csv')
p=tools.profile_data(df)
lin=tools.linear_analysis(df,'sales',['marketing_spend','promotion','tenure_months','satisfaction','channel'])
log=tools.logistic_analysis(df,'churn',['tenure_months','satisfaction','marketing_spend','channel'],cutoff=.5)
table,assoc=tools.categorical_association(df,'channel','region')
cands=['age','tenure_months','region','channel','marketing_spend','promotion','satisfaction']
sel=tools.stepwise_selection(df,'sales',cands,'linear','stepwise','AIC')
cv=tools.cross_validate(df,'sales',{'All candidates':cands,'Stepwise (AIC)':sel['selected']},'linear')
sent=tools.sentiment_scores(df.feedback); words,_=tools.top_terms(df.feedback,1,5); bigrams,_=tools.top_terms(df.feedback,2,5)
by_sat=tools.group_summary(sent.compound,pd.cut(df.satisfaction,[0,2,3,4,5],labels=['1-2','2-3','3-4','4-5']),'compound')
lin['predictions'].to_csv(out/'demo_linear_holdout_predictions.csv',index=False)
log['predictions'].to_csv(out/'demo_logistic_holdout_predictions.csv',index=False)
text=f'''# Demo analysis results\n\n**Dataset:** `demo_customers.csv` — {p['rows']} simulated customer records. It is generated for demonstration and is not real customer information.\n\n## Business questions\n\n1. Which available customer characteristics are associated with sales, and how accurate is a simple model on held-out data?\n2. How well does logistic regression rank churn risk, and what does the default 0.50 cutoff classify?\n3. Do channel and region appear associated in this simulated sample?\n4. Which predictors are worth keeping in the sales model (variable selection)?\n5. What do customers say in their feedback, and does its sentiment match their satisfaction rating?\n\n## EDA snapshot\n\n- {p['rows']} rows and {p['columns']} columns; {p['missing']} missing cells and {p['duplicates']} duplicate rows.\n- Churn rate: {df.churn.mean():.1%}. Mean sales: ${df.sales.mean():,.2f}; median sales: ${df.sales.median():,.2f}.\n- Strongest numeric correlation with sales: marketing spend (r = {df[['sales','marketing_spend']].corr().iloc[0,1]:.2f}). This is an association in constructed sample data.\n\n## Linear regression: sales\n\n- Predictors: marketing spend, promotion, tenure, satisfaction, and channel.\n- Reserved holdout: {lin['metrics']['test_rows']} rows; training: {lin['metrics']['train_rows']} rows.\n- Training R² = {lin['metrics']['train_r2']:.3f}; adjusted R² = {lin['metrics']['adj_r2']:.3f}; F = {lin['metrics']['f_stat']:.1f}; AIC = {lin['metrics']['aic']:.1f}; BIC = {lin['metrics']['bic']:.1f}.\n- Holdout R² = {lin['metrics']['test_r2']:.3f}; MSPE = {lin['metrics']['test_mspe']:.1f}; RMSE = ${lin['metrics']['test_rmse']:.2f}; MAE = ${lin['metrics']['test_mae']:.2f}.\n- Coefficients and 95% confidence intervals are in the app. Numeric predictors are standardized, so their coefficients describe a one-standard-deviation change, holding other terms fixed.\n\n## Logistic regression: churn\n\n- Predictors: tenure, satisfaction, marketing spend, and channel. Positive outcome: {log['positive_class']}. Cutoff: {log['metrics']['cutoff']:.2f}.\n- Holdout AUC = {log['metrics']['auc']:.3f}; accuracy = {log['metrics']['accuracy']:.3f}; sensitivity = {log['metrics']['sensitivity']:.3f}; specificity = {log['metrics']['specificity']:.3f}.\n- Confusion matrix (rows are actual class; columns are predicted positive/negative):\n\n{log['confusion'].to_string()}\n\n- Changing the cutoff changes false-positive and false-negative counts. Select it based on the business costs of each error, not accuracy alone.\n\n## Variable selection: sales

- Stepwise selection (both directions, AIC) from {len(cands)} candidates keeps: {', '.join(sel['selected'])}; drops: {', '.join(sel['dropped']) or 'none'}.
- AIC with all candidates = {sel['full_score']:.1f}; selected model = {sel['steps']['AIC'].iloc[-1]:.1f}.
- 5-fold cross-validated RMSE: all candidates = {cv.cv_rmse.iloc[0]:.2f}; stepwise = {cv.cv_rmse.iloc[1]:.2f}.

## Text analysis: customer feedback

- Most frequent words: {', '.join(words.term)}. Most frequent two-word phrases: {', '.join(bigrams.term)}.
- VADER sentiment: {(sent.sentiment=='Positive').mean():.0%} positive, {(sent.sentiment=='Neutral').mean():.0%} neutral, {(sent.sentiment=='Negative').mean():.0%} negative; mean compound score {sent.compound.mean():.3f}.
- Mean sentiment by satisfaction band: {'; '.join(f"{r.group}: {r.mean:.2f}" for r in by_sat.itertuples())}. Sentiment rises with satisfaction, so the text and the rating broadly agree.

## Categorical association\n\n- Channel vs. region: chi-square = {assoc['chi2']:.2f}, df = {assoc['dof']}, p = {assoc['p_value']:.4g}, Cramér's V = {assoc['cramers_v']:.3f}.\n- This association is expected to be absent by construction; sampling variation can still produce a nonzero estimate. The minimum expected cell count is {assoc['expected_min']:.1f}.\n\n## Decision notes\n\nThe data are simulated with outcomes partly generated from the listed predictors, so this example demonstrates workflow rather than validating a business policy. Association does not establish causation. Treat model metrics as sample-dependent, inspect residual plots, and confirm definitions and costs with domain experts before action.\n'''
(out/'demo_results.md').write_text(text,encoding='utf-8')
print(text)

