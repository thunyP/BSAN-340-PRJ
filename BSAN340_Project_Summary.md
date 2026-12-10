# Analytics Copilot — BSAN 340 Final Project Summary

## 1. App description

**Analytics Copilot** is a Streamlit business analytics toolbox for students and practitioners who need to go from a business question to an analysis they can explain. A user uploads a CSV or Excel file (or starts with the included simulated customer dataset), writes down the decision or question they are exploring, and then works through six tabs that follow the course's model-building procedure: understand the problem and data, specify and estimate a model, check its diagnostics, compare alternatives, and interpret the result.

| Tab | What the user can do | Course topic |
|---|---|---|
| **Explore (EDA)** | Row/column counts, missing cells, duplicates; summary statistics; histograms of numeric variables; bar charts of category counts; a correlation matrix; contingency tables with a chi-square test and Cramér's V | Lectures 2–3: EDA |
| **Text analysis** | Words per record (review length); a document-term matrix of the most frequent words and two-word phrases (stop words removed, optional extra words to ignore); VADER sentiment scores labelled positive / neutral / negative; sentiment and length compared across a rating or group; search for records with similar wording (TF-IDF cosine similarity) | Lecture 4: Text EDA; Lecture 5: similarity-based applications |
| **Linear model** | Multiple regression with numeric and categorical predictors (dummy variables against a stated reference category) and optional interaction terms; coefficient t-tests and 95% confidence intervals; R², adjusted R², F-test, AIC, BIC; residual-vs-fitted and residual-distribution plots; holdout MSPE, RMSE, MAE and R² | Lectures 6–7: linear regression, categorical variables, interactions, diagnostics, prediction error |
| **Logistic model** | Logistic regression for any two-valued outcome with a user-chosen positive class; coefficients, z-tests, odds ratios with confidence intervals; AIC, BIC, pseudo R²; adjustable probability cutoff; confusion matrix, accuracy, sensitivity, specificity, precision; ROC curve and AUC | Lectures 8–9: classification and logistic regression |
| **Variable selection** | Forward selection, backward elimination, or stepwise selection using AIC or BIC, with the full selection path; LASSO with the penalty chosen by 5-fold cross-validation; a cross-validated comparison of the full, stepwise, and LASSO predictor sets; one click copies the chosen predictors into the model tab | Lecture 10: variable selection |
| **Ask Copilot** | An AI assistant (OpenAI) that answers questions about the results the app has computed, tied to the user's business question | AI assistant requirement |

Design choices that came from the course material:

- **Testing error is emphasized over training fit.** Every model reports metrics on a holdout sample kept out of fitting, and the variable-selection tab compares models with cross-validation.
- **Interpretation guidance sits next to every output.** Examples: reference categories are named, numeric predictors are standardized so coefficients are "per one standard deviation", odds ratios above or below 1 are explained, and residual-plot patterns (curves, funnels) are described.
- **Cautions are explicit.** Association is not causation; the cutoff should reflect the cost of false positives versus false negatives; VADER drifts toward ±1 on long texts and does not understand sarcasm.
- **The analysis does not depend on the AI.** All statistics are computed by the app; the assistant only explains results that were actually computed, so it cannot invent numbers.

## 2. Example business questions (demo dataset)

The included `demo_customers.csv` contains 600 simulated customer records (age, tenure, region, channel, marketing spend, promotion, satisfaction, sales, churn, and free-text feedback). The presentation walks through:

1. **What is associated with sales, and how well can we predict it?** Marketing spend, tenure, promotion, satisfaction, and channel are all significant; holdout R² ≈ 0.85 with RMSE ≈ $25.
2. **Which predictors are worth keeping?** Stepwise selection by AIC drops `region`, and the smaller model has slightly lower cross-validated error than using every candidate.
3. **Which customers may churn, and where should the cutoff be?** Longer tenure and higher satisfaction lower the odds of churn; AUC ≈ 0.77, and moving the cutoff trades sensitivity against specificity.
4. **What do customers say?** "Customer support", "product quality", and "checkout" dominate the feedback; about 72% of comments are positive, and mean sentiment rises steadily with the satisfaction rating.
5. **Are channel and region related?** The chi-square test shows no meaningful association (Cramér's V ≈ 0.06).

Full numbers are in `output/demo_results.md`. Because the data are simulated, they demonstrate the workflow rather than support a real business decision.

## 3. How I developed the app

**Starting point.** I began with the starter prompt from the project guide, asking an AI coding agent for a Streamlit toolbox focused on EDA and linear/logistic regression with an embedded AI assistant. The first version had a sidebar to load data and frame a question, an EDA tab, the two regression tabs, a TF-IDF similarity search, and the assistant. The code was split into three files: `app.py` for the interface, `tools.py` for the analysis functions, and `agent.py` for the AI assistant. That split made it easy to ask the AI for changes to one part without breaking another.

**Refining the design through prompts.** Much of my time went into making the app look and feel like a product I would want to use. I directed every change in plain language and checked the result in the browser after each step:

- I started small, asking for specific text (sidebar labels, the question box, a caption) to be changed to black. I learned to name exactly which element I meant, because "make the text black" can mean many things.
- I then asked for a full redesign inspired by the Claude Code interface (dark terminal look, monospace font). After seeing it, I changed direction to a white background with black lettering, gold borders, and green (#006400) charts and KPI numbers, with a range of green shades for the correlation gradient.
- I asked for an inverted-color cursor. When I noticed it turned back into the normal arrow while dragging the scrollbar, I described the problem and the AI explained why: the browser's built-in scrollbar ignores page styles. It replaced the scrollbars with custom gold-and-green ones that match the design.

Seeing the result after each prompt, rather than asking for everything at once, was the most effective way to work. When something wasn't right, I could point at exactly what was wrong.

**Checking the app against the requirements.** Near the end I asked the AI to compare my app with the project guide and the lecture slides. That review found real gaps: there was no variable selection (Lecture 10), no text exploration or sentiment analysis (Lecture 4), and no interaction terms, adjusted R², F-test, or AIC/BIC (Lecture 7). It also caught that my earlier summary claimed variable selection even though the app did not have it. I then had the AI add these features one at a time:

- the Variable selection tab;
- the Text analysis tab using VADER, the lexicon from the lecture;
- rebuilding the regressions on `statsmodels`, so the output matches the OLS table format from class.

I also had the demo feedback regenerated with more varied comments so the text tools show a clear pattern. Each feature was tested on the demo data before moving on. For example, I confirmed that VADER gives the same scores as the lecture slide ("good" = 0.4404, "not good" = −0.3412).

**What I learned.**

- **Vibe coding is fast, but I still have to be the analyst.** The AI can build a stepwise-selection feature in minutes. I still had to understand AIC versus BIC, why cross-validation is the fairer comparison, and why LASSO might keep every variable, so that I can explain the output and support users.
- **Clear, specific prompts and quick visual checks work better than long requests.**
- **Asking the AI to audit my work against the requirements was one of the most valuable prompts.** It found gaps I had missed.

*[Optional — add a sentence in your own words about what surprised you or what you found hardest.]*

## 4. How to use the app

Open the app link (or run `streamlit run app.py` locally after `pip install -r requirements.txt`). Leave "Use included customer demo" checked, or upload your own CSV/Excel file. Then:

1. Start in **Explore (EDA)** to understand the data.
2. Use **Text analysis** if the data has a text column.
3. Use **Variable selection** to choose predictors, then click "Use these predictors…".
4. Fit the model in the **Linear model** or **Logistic model** tab.
5. Ask the **Copilot** to help interpret the results.

The AI assistant uses an OpenAI API key stored in the app's secrets settings (or typed into the sidebar). All other features work without a key.

## 5. Limitations

- Each model uses a single random train/test split, so holdout numbers vary somewhat between samples.
- Stepwise selection searches one variable at a time and can miss the best overall subset.
- Coefficients describe associations, not causal effects.
- VADER is a general-purpose lexicon that may misread domain-specific language or sarcasm.
- The chi-square test needs adequate expected cell counts.
