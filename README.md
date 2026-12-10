# Analytics Copilot | BSAN 340

A Streamlit business analytics toolbox built around the BSAN 340 project guide. It helps a user frame a question, explore numeric, categorical, and text data (including VADER sentiment), choose predictors with stepwise/LASSO variable selection, fit interpretable linear and logistic regression models (with interactions, AIC/BIC, holdout and cross-validated error), and explain results with appropriate caveats.

## Start the app

1. Install Python 3.10 or later.
2. In a terminal, change to this folder.
3. Create and activate a virtual environment (optional but recommended).
4. Run `pip install -r requirements.txt`.
5. Run `streamlit run app.py` and open the local address printed in the terminal.

The included `demo_customers.csv` is synthetic and can be used without an API key. CSV and Excel upload are supported. Core analysis is local. An OpenAI API key is optional and is used only for free-form explanations; set `OPENAI_API_KEY` in the environment, in Streamlit secrets (`.streamlit/secrets.toml` locally, or the app's Secrets settings on Streamlit Community Cloud), or enter it in the sidebar. The key is not written to project files.

## Demo questions

- Which observed customer characteristics are associated with sales, and how well does the linear model predict held-out sales?
- Which customers may churn, and how do sensitivity and specificity change as the probability cutoff changes?
- Are channel and region independent in this sample?
- Which predictors are worth keeping in the sales model (stepwise AIC/BIC, LASSO, cross-validation)?
- What do customers say in their feedback, and does its sentiment track their satisfaction rating?
- Which feedback records use language similar to a search phrase?

## Files

- `app.py`: Streamlit user interface.
- `agent.py`: optional AI explanation layer and guardrails.
- `tools.py`: data loading, EDA, association tests, regression models (statsmodels), variable selection, text EDA/sentiment, and text similarity.
- `ui_effects.js`, `.streamlit/config.toml`: visual theme, custom cursor, and scrollbars.
- `demo_customers.csv`: reproducible simulated presentation dataset.
- `output/demo_results.md`: precomputed sample analysis for presentation planning, with CSV holdout predictions and PNG charts.
- `generate_demo_data.py`, `run_demo.py`, and `make_demo_charts.py`: reproduce the demo data and output artifacts.
- `BSAN340_Project_Summary.md`: submission document (within five pages in typical Markdown print settings).

## Deploy (Streamlit Community Cloud)

1. Push this folder to a GitHub repository (the `.gitignore` keeps `.env` and secrets out).
2. At share.streamlit.io choose **Create app**, pick the repository, branch `main`, main file `app.py`.
3. Under **Advanced settings → Secrets** add `OPENAI_API_KEY = "sk-..."`, then deploy.

## Interpretation

Linear model coefficients use standardized numeric predictors and reference-coded categorical predictors. Logistic odds ratios use the same scaling. Holdout metrics estimate performance on a reserved subset, not future certainty. Statistical association is not causation. Check variable definitions, missingness, sample size, residual behavior, class balance, cutoff costs, and business context before recommending action.
