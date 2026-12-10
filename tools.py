"""Reusable analytics functions for the BSAN 340 Analytics Copilot."""
from pathlib import Path
from itertools import combinations
import re
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold
from sklearn.linear_model import LassoCV, LogisticRegressionCV
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
    confusion_matrix, accuracy_score, precision_score, recall_score, roc_auc_score,
    roc_curve, log_loss)
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent
SOURCE_FOLDER = str(BASE_DIR / "sources")
OUTPUT_FOLDER = str(BASE_DIR / "output")
DEMO_FILE = BASE_DIR / "demo_customers.csv"
Path(SOURCE_FOLDER).mkdir(exist_ok=True)
Path(OUTPUT_FOLDER).mkdir(exist_ok=True)


def load_data(file):
    """Read a user-uploaded CSV or Excel file into a dataframe."""
    name = getattr(file, "name", str(file)).lower()
    if name.endswith(".csv"):
        return pd.read_csv(file)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file)
    raise ValueError("Upload a CSV or Excel workbook.")


def profile_data(df):
    numeric = df.select_dtypes(include="number")
    return {
        "rows": len(df), "columns": len(df.columns),
        "missing": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "types": df.dtypes.astype(str),
        "missing_by_column": df.isna().sum().sort_values(ascending=False),
        "numeric_summary": numeric.describe().T,
        "categorical_summary": df.select_dtypes(exclude="number").describe().T,
        "correlation": numeric.corr(),
    }


def categorical_association(df, first, second):
    table = pd.crosstab(df[first], df[second])
    chi2, p, dof, expected = stats.chi2_contingency(table)
    n = table.to_numpy().sum()
    denom = n * min(table.shape[0]-1, table.shape[1]-1)
    cramers_v = float(np.sqrt(chi2 / denom)) if denom else 0.0
    return table, {"chi2": float(chi2), "p_value": float(p), "dof": int(dof), "cramers_v": cramers_v,
                  "expected_min": float(expected.min())}


# ---------------------------------------------------------------------------
# Regression helpers
# ---------------------------------------------------------------------------
def _split_columns(data, features):
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(data[c]) and not pd.api.types.is_bool_dtype(data[c])]
    return numeric, [c for c in features if c not in numeric]


def _impute(train, others, numeric, categorical):
    """Fill missing predictor values using statistics from the training rows only."""
    train = train.copy(); others = [o.copy() for o in others]
    for c in numeric:
        fill = train[c].median()
        train[c] = train[c].fillna(fill)
        for o in others: o[c] = o[c].fillna(fill)
    for c in categorical:
        mode = train[c].mode()
        fill = mode.iloc[0] if len(mode) else "(Missing)"
        train[c] = train[c].fillna(fill).astype(str)
        for o in others: o[c] = o[c].fillna(fill).astype(str)
    return train, others


class _Design:
    """Builds the regression design matrix: standardized numeric predictors, reference-coded
    dummy variables for categories (first level = reference), optional interaction terms."""

    def __init__(self, train, features, numeric, categorical, interactions=()):
        self.features, self.numeric, self.categorical = list(features), numeric, categorical
        self.interactions = [tuple(i) for i in interactions if i[0] in features and i[1] in features]
        self.mean = {c: float(train[c].mean()) for c in numeric}
        self.sd = {c: float(train[c].std(ddof=0)) or 1.0 for c in numeric}
        self.levels = {c: sorted(train[c].astype(str).unique()) for c in categorical}

    def _blocks(self, d):
        blocks = {}
        for c in self.features:
            if c in self.numeric:
                blocks[c] = pd.DataFrame({c: (d[c].astype(float) - self.mean[c]) / self.sd[c]}, index=d.index)
            else:
                lv = self.levels[c]
                blocks[c] = pd.DataFrame({f"{c}[{l}]": (d[c].astype(str) == l).astype(float) for l in lv[1:]}, index=d.index)
        return blocks

    def transform(self, d):
        blocks = self._blocks(d)
        parts = [pd.DataFrame({"Intercept": 1.0}, index=d.index)] + [blocks[c] for c in self.features]
        for a, b in self.interactions:
            parts.append(pd.DataFrame({f"{ca} × {cb}": blocks[a][ca] * blocks[b][cb]
                                       for ca in blocks[a] for cb in blocks[b]}, index=d.index))
        return pd.concat(parts, axis=1)

    def references(self):
        return {c: self.levels[c][0] for c in self.categorical if self.levels[c]}


def _drop_constant(X):
    """Remove design columns with no variation in the fitting rows (e.g., an unused category)."""
    return X.loc[:, X.std(ddof=0).gt(0) | (X.columns == "Intercept")]


def _binary_target(y):
    labels = pd.Series(y).dropna().unique().tolist()
    if len(labels) != 2:
        raise ValueError("The selected outcome must have exactly two classes.")
    try: labels = sorted(labels)
    except TypeError: labels = sorted(labels, key=str)
    return labels[0], labels[1]


def _fit(kind, y, X):
    if kind == "linear":
        return sm.OLS(y.astype(float), X).fit()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sm.Logit(y.astype(float), X).fit(disp=0, maxiter=300)


def _prepare(df, target, features, test_size, seed, binary, interactions=()):
    if not features: raise ValueError("Select at least one predictor.")
    data = df[list(features) + [target]].copy().dropna(subset=[target])
    if len(data) < 12: raise ValueError("Use at least 12 rows with a non-missing outcome.")
    numeric, categorical = _split_columns(data, features)
    y = data[target]
    stratify = y if binary and y.nunique() == 2 and y.value_counts().min() >= 2 else None
    train, test = train_test_split(data, test_size=test_size, random_state=seed, stratify=stratify)
    train, (test,) = _impute(train, [test], numeric, categorical)
    design = _Design(train, features, numeric, categorical, interactions)
    return train, test, design


def linear_analysis(df, target, features, test_size=0.25, seed=340, interactions=()):
    """OLS on a training split: coefficient tests, overall fit (R², adjusted R², F, AIC, BIC),
    plus holdout prediction error (MSPE/RMSE/MAE) on rows kept out of fitting."""
    if not pd.api.types.is_numeric_dtype(df[target]):
        raise ValueError("Linear regression needs a numeric outcome.")
    train, test, design = _prepare(df, target, features, test_size, seed, False, interactions)
    X_train = _drop_constant(design.transform(train))
    X_test = design.transform(test).reindex(columns=X_train.columns, fill_value=0.0)
    fit = _fit("linear", train[target], X_train)
    pred = fit.predict(X_test).to_numpy()
    y_test = test[target].to_numpy(dtype=float)
    ci = fit.conf_int()
    coeff = pd.DataFrame({"term": fit.params.index, "coefficient": fit.params.values, "std_error": fit.bse.values,
                          "t_value": fit.tvalues.values, "p_value": fit.pvalues.values,
                          "ci_lower": ci[0].values, "ci_upper": ci[1].values})
    residual_test = y_test - pred
    mspe = float(mean_squared_error(y_test, pred))
    return {"fit": fit, "coefficients": coeff, "references": design.references(),
        "metrics": {"test_r2": float(r2_score(y_test, pred)), "test_mspe": mspe, "test_rmse": float(np.sqrt(mspe)),
                    "test_mae": float(mean_absolute_error(y_test, pred)), "train_r2": float(fit.rsquared),
                    "adj_r2": float(fit.rsquared_adj), "f_stat": float(fit.fvalue), "f_pvalue": float(fit.f_pvalue),
                    "aic": float(fit.aic), "bic": float(fit.bic), "train_mse": float(fit.mse_resid),
                    "train_rows": len(train), "test_rows": len(test), "parameters": int(len(fit.params))},
        "predictions": pd.DataFrame({"actual": y_test, "predicted": pred, "residual": residual_test}),
        "train_residuals": pd.DataFrame({"fitted": fit.fittedvalues.to_numpy(), "residual": fit.resid.to_numpy()}),
        "diagnostics": {"residual_mean": float(np.mean(residual_test)), "residual_sd": float(np.std(residual_test, ddof=1))}}


def logistic_analysis(df, target, features, cutoff=0.5, test_size=0.25, seed=340, interactions=(), positive=None):
    """Maximum-likelihood logistic regression with coefficient tests, odds ratios, AIC/BIC,
    and holdout classification metrics at the chosen probability cutoff."""
    negative, default_positive = _binary_target(df[target])
    if positive is None or positive == default_positive: positive = default_positive
    elif positive == negative: negative = default_positive
    else: raise ValueError("The positive class must be one of the outcome's two values.")
    train, test, design = _prepare(df, target, features, test_size, seed, True, interactions)
    X_train = _drop_constant(design.transform(train))
    X_test = design.transform(test).reindex(columns=X_train.columns, fill_value=0.0)
    y_train = (train[target] == positive).astype(int)
    fit = _fit("logistic", y_train, X_train)
    prob = fit.predict(X_test).to_numpy()
    pred = (prob >= cutoff).astype(int)
    truth = (test[target].to_numpy() == positive).astype(int)
    tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0, 1]).ravel()
    ci = fit.conf_int()
    coef = pd.DataFrame({"term": fit.params.index, "log_odds_coefficient": fit.params.values,
                         "std_error": fit.bse.values, "z_value": fit.tvalues.values, "p_value": fit.pvalues.values,
                         "odds_ratio": np.exp(np.clip(fit.params.values, -30, 30)),
                         "or_ci_lower": np.exp(np.clip(ci[0].values, -30, 30)),
                         "or_ci_upper": np.exp(np.clip(ci[1].values, -30, 30))})
    fpr, tpr, thresholds = roc_curve(truth, prob)
    return {"fit": fit, "coefficients": coef, "positive_class": str(positive), "references": design.references(),
        "metrics": {"accuracy": float(accuracy_score(truth, pred)), "precision": float(precision_score(truth, pred, zero_division=0)),
                    "sensitivity": float(recall_score(truth, pred, zero_division=0)),
                    "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
                    "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
                    "auc": float(roc_auc_score(truth, prob)) if len(np.unique(truth)) == 2 else float("nan"),
                    "aic": float(fit.aic), "bic": float(fit.bic), "pseudo_r2": float(fit.prsquared),
                    "cutoff": float(cutoff), "train_rows": len(train), "test_rows": len(test)},
        "confusion": pd.DataFrame([[tp, fn], [fp, tn]], index=["Actual positive", "Actual negative"],
                                  columns=["Predicted positive", "Predicted negative"]),
        "roc": pd.DataFrame({"false_positive_rate": fpr, "true_positive_rate": tpr, "threshold": thresholds}),
        "predictions": pd.DataFrame({"actual": test[target].to_numpy(), "probability_positive": prob,
                                     "predicted": np.where(pred == 1, positive, negative)})}


# ---------------------------------------------------------------------------
# Variable selection (Lecture 10)
# ---------------------------------------------------------------------------
def _full_data(df, target, candidates, kind):
    data = df[list(candidates) + [target]].copy().dropna(subset=[target])
    numeric, categorical = _split_columns(data, candidates)
    data, _ = _impute(data, [], numeric, categorical)
    if kind == "logistic":
        _, positive = _binary_target(data[target])
        y = (data[target] == positive).astype(int)
    else:
        if not pd.api.types.is_numeric_dtype(data[target]): raise ValueError("Linear regression needs a numeric outcome.")
        y = data[target].astype(float)
    return data, y, numeric, categorical


def stepwise_selection(df, target, candidates, kind="linear", direction="stepwise", criterion="AIC", max_steps=40):
    """Forward, backward, or stepwise (both directions) subset selection.
    Each step adds/drops one whole variable (all of a category's dummies together) and keeps
    the move that lowers AIC or BIC the most; it stops when no move lowers the criterion."""
    if not candidates: raise ValueError("Select at least one candidate predictor.")
    data, y, numeric, categorical = _full_data(df, target, candidates, kind)
    cache = {}

    def score(feats):
        key = frozenset(feats)
        if key not in cache:
            feats = [c for c in candidates if c in key]
            design = _Design(data, feats, [c for c in numeric if c in key], [c for c in categorical if c in key])
            try:
                fit = _fit(kind, y, _drop_constant(design.transform(data)))
                cache[key] = float(fit.aic if criterion == "AIC" else fit.bic)
            except Exception:
                cache[key] = float("inf")
        return cache[key]

    current = [] if direction in ("forward", "stepwise") else list(candidates)
    best = score(current)
    steps = [{"step": 0, "action": "Start (" + ("no predictors" if not current else "all predictors") + ")",
              "variables_in_model": len(current), criterion: best}]
    for step in range(1, max_steps + 1):
        moves = []
        if direction in ("forward", "stepwise"):
            moves += [("Add", c, current + [c]) for c in candidates if c not in current]
        if direction in ("backward", "stepwise"):
            moves += [("Remove", c, [x for x in current if x != c]) for c in current]
        if not moves: break
        action, var, feats = min(moves, key=lambda m: score(m[2]))
        new = score(feats)
        if not new < best - 1e-9: break
        current, best = feats, new
        steps.append({"step": step, "action": f"{action} {var}", "variables_in_model": len(current), criterion: best})
    selected = [c for c in candidates if c in current]
    return {"selected": selected, "dropped": [c for c in candidates if c not in current],
            "steps": pd.DataFrame(steps), "criterion": criterion, "full_score": score(list(candidates))}


def lasso_selection(df, target, candidates, kind="linear", seed=340):
    """LASSO (L1 penalty) chosen by 5-fold cross-validation; coefficients shrunk to exactly zero
    are dropped. Predictors are standardized so the penalty treats them equally."""
    if not candidates: raise ValueError("Select at least one candidate predictor.")
    data, y, numeric, categorical = _full_data(df, target, candidates, kind)
    X = _drop_constant(_Design(data, candidates, numeric, categorical).transform(data)).drop(columns="Intercept")
    if kind == "linear":
        model = LassoCV(cv=5, random_state=seed, max_iter=20000).fit(X, y)
        coef, strength = model.coef_, float(model.alpha_)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = LogisticRegressionCV(Cs=20, l1_ratios=(1.0,), solver="saga", cv=5, max_iter=5000,
                                         scoring="neg_log_loss", random_state=seed).fit(X, y)
        coef, strength = model.coef_[0], float(1 / np.ravel(model.C_)[0])
    table = pd.DataFrame({"term": X.columns, "lasso_coefficient": coef})
    table["kept"] = table["lasso_coefficient"].abs() > 1e-8
    owner = {}
    for c in candidates:
        for term in table["term"]:
            if term == c or term.startswith(f"{c}["): owner[term] = c
    table["variable"] = table["term"].map(owner)
    kept_vars = [c for c in candidates if table.loc[table.variable == c, "kept"].any()]
    return {"coefficients": table[["variable", "term", "lasso_coefficient", "kept"]], "selected": kept_vars,
            "dropped": [c for c in candidates if c not in kept_vars], "penalty": strength}


def cross_validate(df, target, feature_sets, kind="linear", folds=5, seed=340):
    """Out-of-sample comparison of several predictor sets with k-fold cross-validation."""
    rows = []
    for name, feats in feature_sets.items():
        if not feats: continue
        data = df[list(feats) + [target]].copy().dropna(subset=[target]).reset_index(drop=True)
        numeric, categorical = _split_columns(data, feats)
        if kind == "logistic":
            _, positive = _binary_target(data[target]); y_all = (data[target] == positive).astype(int)
            splitter = StratifiedKFold(folds, shuffle=True, random_state=seed).split(data, y_all)
        else:
            y_all = data[target].astype(float); splitter = KFold(folds, shuffle=True, random_state=seed).split(data)
        scores = []
        for tr, te in splitter:
            train, (test,) = _impute(data.iloc[tr], [data.iloc[te]], numeric, categorical)
            design = _Design(train, feats, numeric, categorical)
            Xtr = _drop_constant(design.transform(train)); Xte = design.transform(test).reindex(columns=Xtr.columns, fill_value=0.0)
            fit = _fit(kind, y_all.iloc[tr], Xtr); p = fit.predict(Xte).to_numpy()
            if kind == "linear": scores.append(mean_squared_error(y_all.iloc[te], p))
            else: scores.append((roc_auc_score(y_all.iloc[te], p), log_loss(y_all.iloc[te], np.clip(p, 1e-9, 1 - 1e-9))))
        if kind == "linear":
            rows.append({"model": name, "variables": len(feats), "cv_mspe": float(np.mean(scores)), "cv_rmse": float(np.sqrt(np.mean(scores)))})
        else:
            rows.append({"model": name, "variables": len(feats), "cv_auc": float(np.mean([s[0] for s in scores])),
                         "cv_log_loss": float(np.mean([s[1] for s in scores]))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Text EDA and sentiment (Lecture 4)
# ---------------------------------------------------------------------------
def word_counts(texts):
    """Tokenize on words and count tokens per document (review length)."""
    return pd.Series(texts).fillna("").astype(str).str.findall(r"[A-Za-z0-9']+").str.len()


def top_terms(texts, ngram=1, top_n=20, extra_stop_words=()):
    """Document-term matrix (lower-cased, English stop words removed), then total counts per term.
    ngram=1 gives single words; ngram=2 gives two-word phrases (bigrams)."""
    clean = pd.Series(texts).fillna("").astype(str)
    clean = clean[clean.str.strip() != ""]
    if clean.empty: return pd.DataFrame(columns=["term", "count"]), (0, 0)
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    stop = list(ENGLISH_STOP_WORDS.union(w.lower() for w in extra_stop_words))
    vec = CountVectorizer(stop_words=stop, ngram_range=(ngram, ngram), lowercase=True, token_pattern=r"(?u)\b[A-Za-z][A-Za-z']+\b")
    try: matrix = vec.fit_transform(clean)
    except ValueError: return pd.DataFrame(columns=["term", "count"]), (len(clean), 0)
    counts = np.asarray(matrix.sum(axis=0)).ravel()
    table = pd.DataFrame({"term": vec.get_feature_names_out(), "count": counts}).sort_values(["count", "term"], ascending=[False, True])
    return table.head(top_n).reset_index(drop=True), matrix.shape


_VADER = None
def sentiment_scores(texts):
    """VADER lexicon + rules -> compound score in [-1, 1].
    Labels: > 0.05 positive, < -0.05 negative, otherwise neutral."""
    global _VADER
    if _VADER is None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        _VADER = SentimentIntensityAnalyzer()
    clean = pd.Series(texts).fillna("").astype(str)
    compound = clean.map(lambda t: _VADER.polarity_scores(t)["compound"] if t.strip() else np.nan)
    label = np.select([compound > 0.05, compound < -0.05], ["Positive", "Negative"], default="Neutral")
    label = pd.Series(label, index=clean.index).where(compound.notna(), "No text")
    return pd.DataFrame({"compound": compound, "sentiment": label})


def group_summary(values, groups, name):
    """Count / mean / median / standard deviation of a measure within each group."""
    frame = pd.DataFrame({"group": pd.Series(groups).astype(str), name: values}).dropna()
    return frame.groupby("group")[name].agg(n="count", mean="mean", median="median", standard_deviation="std").reset_index()


def recommend_similar(texts, query, top_n=5):
    """TF-IDF cosine similarity for a small set of text records."""
    clean = pd.Series(texts).fillna("").astype(str)
    if len(clean) == 0 or not query.strip(): return pd.DataFrame(columns=["text","similarity"])
    vec = TfidfVectorizer(stop_words="english", max_features=5000)
    matrix = vec.fit_transform(list(clean) + [query])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    ids = np.argsort(scores)[::-1][:min(top_n, len(scores))]
    return pd.DataFrame({"text":clean.iloc[ids].to_numpy(),"similarity":scores[ids]})
