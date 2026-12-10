"""Streamlit front end for BSAN 340 Analytics Copilot."""
import io
from itertools import combinations
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import matplotlib.pyplot as plt
import agent
import tools

st.set_page_config(page_title="Analytics Copilot | BSAN 340", page_icon="📊", layout="wide")
# White background, black lettering, gold trim (base colors live in .streamlit/config.toml)
GOLD="#C9A227"; KPI="#006400"; BG="#FFFFFF"; TEXT="#000000"
ACCENT="#006400"; DIM="#66A266"; PANEL=BG; RULE=GOLD  # chart colors: dark green bars/lines, lighter green reference lines
from matplotlib.colors import LinearSegmentedColormap
# Correlation gradient in greens: -1 lime/yellow-green -> 0 white -> +1 dark green
GREEN_CMAP=LinearSegmentedColormap.from_list("greens_div",["#9ACD32","#D9F0C0","#FFFFFF","#7FBF7F","#006400"])
plt.rcParams.update({"figure.facecolor":BG,"axes.facecolor":BG,"savefig.facecolor":BG,"axes.edgecolor":GOLD,"axes.prop_cycle":plt.cycler(color=["#006400","#2E8B57","#66A266","#9ACD32","#A8D5A2"]),"axes.labelcolor":TEXT,"text.color":TEXT,"xtick.color":TEXT,"ytick.color":TEXT,"axes.titlecolor":TEXT,"grid.color":GOLD,"font.family":"monospace","legend.facecolor":BG,"legend.edgecolor":GOLD,"axes.spines.top":False,"axes.spines.right":False})
st.markdown("""<style>
html,body,[class*="css"],.stApp,textarea,input,button{font-family:ui-monospace,"SF Mono",Menlo,Consolas,"Liberation Mono",monospace !important}
.stApp,.stApp p,.stApp label,.stApp li,.stApp h1,.stApp h2,.stApp h3,.stApp h4,textarea,input{color:#000 !important}
div[data-testid="stCaptionContainer"],div[data-testid="stCaptionContainer"] *,div[data-testid="stFileUploaderDropzoneInstructions"] *,.stTabs [data-baseweb="tab"] *{color:#000 !important;opacity:1 !important}
.block-container{padding-top:2rem;max-width:1200px}
section[data-testid="stSidebar"]{background:#FFF;border-right:2px solid #C9A227}
h1,h2,h3{font-weight:600 !important;letter-spacing:0 !important}
.stApp h2,.stApp h3{border-bottom:1px solid #C9A227;padding-bottom:.3rem}
section[data-testid="stSidebar"] h2{font-size:.95rem !important;text-transform:lowercase}
section[data-testid="stSidebar"] h2::before{content:"> ";color:#C9A227}
.welcome{border:2px solid #C9A227;outline:1px solid #C9A227;outline-offset:3px;border-radius:8px;padding:1rem 1.4rem;margin:4px 4px 1.1rem;line-height:1.7}
.welcome .title{color:#000;font-weight:600;font-size:1.05rem}.welcome .star{color:#C9A227}
.welcome .dim{color:#000;font-size:.9rem;padding-left:1.6rem}
.tips{color:#000;font-size:.85rem;margin:0 0 1.2rem .2rem}.tips b{color:#000;font-weight:600}
.cmd{display:inline-block;border:1px solid #C9A227;border-radius:4px;padding:1px 8px;margin:2px 4px 2px 0;color:#000;background:#FFF}
.stTabs [data-baseweb="tab-list"]{gap:.25rem;border-bottom:1px solid #C9A227}
.stTabs [data-baseweb="tab"] p{color:#000 !important}
div[data-testid="stMetric"]{border:2px solid #C9A227;border-radius:6px;padding:.6rem .9rem}
div[data-testid="stMetric"] *{color:#006400 !important}
textarea,input,div[data-baseweb="select"]>div,div[data-baseweb="input"],div[data-testid="stFileUploaderDropzone"]{border:1px solid #C9A227 !important;border-radius:6px !important}
div[data-testid="stExpander"] details,div[data-testid="stDataFrame"]{border:1px solid #C9A227 !important;border-radius:6px}
.stButton>button,.stDownloadButton>button{border:1px solid #C9A227;color:#000;background:#FFF;border-radius:6px}
.stButton>button:hover,.stDownloadButton>button:hover{background:#C9A227;color:#000;border-color:#C9A227}
div[data-testid="stChatInput"]{border:1px solid #C9A227;border-radius:8px}
</style>""",unsafe_allow_html=True)
st.markdown('<div class="welcome"><div class="title"><span class="star">✻</span> Welcome to <b>Analytics Copilot</b>!</div>'
            '<div class="dim">Turn business data into evidence you can explain and act on.</div>'
            '<div class="dim">cwd: BSAN 340 / customer analytics</div></div>',unsafe_allow_html=True)
st.markdown('<div class="tips"><b>※ Tip:</b> try '+"".join(f'<span class="cmd">/{c}</span>' for c in ["explore","relationships","linear","logistic","similarity"])+'</div>',unsafe_allow_html=True)

# Inverted-color cursor + gold/green custom scrollbars (see ui_effects.js)
from pathlib import Path
components.html("<script>"+Path(__file__).with_name("ui_effects.js").read_text(encoding="utf-8")+"</script>",height=0)

with st.sidebar:
    st.header("1 · Choose your data")
    uploaded=st.file_uploader("Upload CSV or Excel",type=["csv","xlsx","xls"])
    demo=st.checkbox("Use included customer demo",value=uploaded is None)
    if uploaded is not None:
        try: df=tools.load_data(uploaded)
        except Exception as e: st.error(str(e)); df=pd.read_csv(tools.DEMO_FILE)
    elif demo: df=pd.read_csv(tools.DEMO_FILE)
    else: df=pd.DataFrame()
    st.markdown('<p style="color:#000;font-size:0.8rem;margin-bottom:1rem">Demo rows are simulated for teaching; they are not real customer records.</p>',unsafe_allow_html=True)
    st.header("2 · Frame the question")
    question=st.text_area("What decision or question are you exploring?",value="What factors are associated with sales, and which customers may churn?",height=90)
    st.header("Optional AI assistant")
    api_key=st.text_input("OpenAI API key (optional)",type="password",help="Used only for the explainer. The analysis tools work without a key.")
    if not api_key and agent.configured_api_key(): st.caption("✓ An API key is already configured for the AI assistant.")

if df.empty:
    st.info("Upload a CSV/Excel file or turn on the demo dataset to begin.")
    st.stop()
if len(df.columns)<2: st.error("The data needs at least two columns."); st.stop()
profile=tools.profile_data(df)

m=st.columns(4)
m[0].metric("Rows",f"{profile['rows']:,}"); m[1].metric("Variables",profile['columns']); m[2].metric("Missing cells",f"{profile['missing']:,}"); m[3].metric("Duplicate rows",f"{profile['duplicates']:,}")
st.caption(f"Business question: {question}")

num_cols=df.select_dtypes(include="number").columns.tolist()
binary_cols=[c for c in df.columns if df[c].nunique(dropna=True)==2]
# columns that are unlikely to be useful predictors: row IDs and free text
id_like=[c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique()>=0.9*len(df)]
text_like=[c for c in df.select_dtypes(exclude="number").columns if df[c].astype(str).str.split().str.len().mean()>=3]
def default_predictors(target): return [c for c in df.columns if c!=target and c not in id_like and c not in text_like]

def interaction_picker(features,key):
    pairs=[f"{a} × {b}" for a,b in combinations(features,2)]
    chosen=st.multiselect("Interaction terms (optional)",pairs,key=key,
        help="An interaction lets the effect of one predictor depend on another, e.g. does marketing spend pay off differently during a promotion?")
    return [tuple(p.split(" × ")) for p in chosen]

def keep_valid(key,options,fallback):
    """Initialise / clean a multiselect's saved value so it only holds valid options."""
    if key not in st.session_state: st.session_state[key]=[c for c in fallback if c in options]
    else: st.session_state[key]=[c for c in st.session_state[key] if c in options]

def show_fig(fig): st.pyplot(fig); plt.close(fig)

eda_tab, text_tab, linear_tab, logistic_tab, select_tab, assistant_tab = st.tabs(["Explore (EDA)","Text analysis","Linear model","Logistic model","Variable selection","Ask Copilot"])
with eda_tab:
    st.subheader("Understand the data before modeling")
    with st.expander("Data preview",expanded=True): st.dataframe(df.head(30),width="stretch")
    a,b=st.columns(2)
    with a:
        st.markdown("**Numeric distributions**")
        numeric=df.select_dtypes(include="number").columns.tolist()
        if numeric:
            col=st.selectbox("Numeric variable",numeric,key="hist")
            values=pd.to_numeric(df[col],errors="coerce").dropna()
            fig,ax=plt.subplots(); ax.hist(values,bins="auto",color=ACCENT,edgecolor=BG); ax.set_title(f"Distribution of {col}"); ax.set_ylabel("Count"); st.pyplot(fig); plt.close(fig)
            st.dataframe(df[numeric].describe().T,width="stretch")
        else: st.info("No numeric variables found.")
    with b:
        st.markdown("**Categorical counts**")
        cats=df.select_dtypes(exclude="number").columns.tolist()
        if cats:
            col=st.selectbox("Categorical variable",cats,key="cat")
            counts=df[col].fillna("(Missing)").astype(str).value_counts().head(20)
            st.bar_chart(counts,color=ACCENT)
            st.dataframe(counts.rename("count"),width="stretch")
        else: st.info("No categorical variables found.")
    st.markdown("**Relationships**")
    if numeric:
        st.dataframe(profile["correlation"].style.background_gradient(cmap=GREEN_CMAP,vmin=-1,vmax=1),width="stretch")
    if len(cats)>=2:
        c1,c2=st.columns(2)
        ca=c1.selectbox("First categorical variable",cats,key="cross1"); cb=c2.selectbox("Second categorical variable",[x for x in cats if x!=ca],key="cross2")
        table,test=tools.categorical_association(df.dropna(subset=[ca,cb]),ca,cb)
        st.dataframe(table,width="stretch")
        st.write(f"Chi-square = {test['chi2']:.2f}; p = {test['p_value']:.4g}; Cramér's V = {test['cramers_v']:.2f}; minimum expected count = {test['expected_min']:.1f}.")
        st.caption("A small p-value is evidence of association, not proof of causation. Check expected cell counts and business context.")
    st.markdown("**Data quality**")
    missing=profile["missing_by_column"]; st.dataframe(missing[missing>0].rename("missing"),width="stretch")
    if not (missing>0).any(): st.success("No missing cells detected.")

with linear_tab:
    st.subheader("Linear regression · continuous outcome")
    if num_cols:
        target=st.selectbox("Outcome (Y)",num_cols,index=num_cols.index("sales") if "sales" in num_cols else 0,key="lin_target")
        choices=[c for c in df.columns if c!=target]
        keep_valid("lin_features",choices,[c for c in ["marketing_spend","promotion","tenure_months","satisfaction","channel"] if c in choices] or default_predictors(target)[:5])
        feat=st.multiselect("Predictors (X)",choices,key="lin_features")
        inter=interaction_picker(feat,"lin_inter")
        hold=st.slider("Holdout share",.15,.4,.25,.05,key="lin_split")
        if st.button("Fit linear regression",key="fit_linear"):
            try: st.session_state.linear_result=tools.linear_analysis(df,target,feat,hold,interactions=inter)
            except Exception as e: st.error(str(e))
        result=st.session_state.get("linear_result")
        if result:
            m=result["metrics"]
            st.markdown("**Training fit** (rows used to estimate the model)")
            c=st.columns(5)
            for col,(label,val,fmt) in zip(c,[("R²",m["train_r2"],"{:.3f}"),("Adjusted R²",m["adj_r2"],"{:.3f}"),("F-statistic",m["f_stat"],"{:.1f}"),("AIC",m["aic"],"{:.1f}"),("BIC",m["bic"],"{:.1f}")]): col.metric(label,fmt.format(val))
            st.caption(f"F-test p-value = {m['f_pvalue']:.3g} (tests whether the predictors jointly explain the outcome). Lower AIC/BIC is better when comparing models on the same data.")
            st.markdown("**Holdout prediction** (rows kept out of fitting — the more important test)")
            c=st.columns(4)
            for col,(label,val) in zip(c,[("Holdout R²",m["test_r2"]),("MSPE",m["test_mspe"]),("RMSE",m["test_rmse"]),("MAE",m["test_mae"])]): col.metric(label,f"{val:,.3f}")
            refs=", ".join(f"{k} = {v}" for k,v in result["references"].items())
            st.caption("Numeric predictors are standardized (coefficient = change in Y for a one-standard-deviation increase, holding others fixed). "
                       + (f"Reference categories: {refs}. " if refs else "") + "Coefficients describe associations, not causal effects.")
            st.markdown("**Coefficient estimates, t-tests, and 95% confidence intervals**")
            st.dataframe(result["coefficients"].style.format({"coefficient":"{:.3f}","std_error":"{:.3f}","t_value":"{:.2f}","p_value":"{:.4g}","ci_lower":"{:.3f}","ci_upper":"{:.3f}"}),width="stretch",hide_index=True)
            p=result["predictions"]; tr=result["train_residuals"]
            g1,g2,g3=st.columns(3)
            with g1:
                fig,ax=plt.subplots(); ax.scatter(tr.fitted,tr.residual,alpha=.55,color=ACCENT,s=14); ax.axhline(0,color=DIM,ls="--"); ax.set(xlabel="Fitted value",ylabel="Residual",title="Residuals vs fitted (training)"); show_fig(fig)
            with g2:
                fig,ax=plt.subplots(); ax.hist(tr.residual,bins="auto",color=ACCENT,edgecolor=BG); ax.set(xlabel="Residual",ylabel="Count",title="Residual distribution"); show_fig(fig)
            with g3:
                fig,ax=plt.subplots(); ax.scatter(p.actual,p.predicted,alpha=.65,color=ACCENT,s=14); lo=min(p.actual.min(),p.predicted.min()); hi=max(p.actual.max(),p.predicted.max()); ax.plot([lo,hi],[lo,hi],"--",color=DIM); ax.set(xlabel="Actual",ylabel="Predicted",title="Holdout: actual vs predicted"); show_fig(fig)
            st.caption("Ideal residual plot: a random band around 0. A curve suggests a missing nonlinear term; a funnel suggests non-constant variance (Lecture 7 model diagnostics).")
            st.download_button("Download holdout predictions (CSV)",p.to_csv(index=False),"linear_holdout_predictions.csv","text/csv")
    else: st.info("A numeric outcome is needed for linear regression.")

with logistic_tab:
    st.subheader("Logistic regression · binary outcome")
    if binary_cols:
        target=st.selectbox("Binary outcome (Y)",binary_cols,index=binary_cols.index("churn") if "churn" in binary_cols else 0,key="log_target")
        values=sorted(df[target].dropna().unique().tolist(),key=str)
        positive=st.selectbox("Positive class (the event to predict)",values,index=len(values)-1,key="log_positive")
        choices=[c for c in df.columns if c!=target]
        keep_valid("log_features",choices,[c for c in ["tenure_months","satisfaction","marketing_spend","channel"] if c in choices] or default_predictors(target)[:5])
        feat=st.multiselect("Predictors (X)",choices,key="log_features")
        inter=interaction_picker(feat,"log_inter")
        cutoff=st.slider("Probability cutoff",.05,.95,.5,.05,key="log_cutoff")
        if st.button("Fit logistic regression",key="fit_logistic"):
            try: st.session_state.logistic_result=tools.logistic_analysis(df,target,feat,cutoff,interactions=inter,positive=positive)
            except Exception as e: st.error(str(e))
        result=st.session_state.get("logistic_result")
        if result:
            m=result['metrics']
            st.caption(f"Positive class: {result['positive_class']}. Cutoff = {m['cutoff']:.2f}: customers at or above this predicted probability are classified as positive.")
            st.markdown("**Holdout classification**")
            c=st.columns(5)
            for col,(label,val) in zip(c,[("AUC",m['auc']),("Accuracy",m['accuracy']),("Sensitivity",m['sensitivity']),("Specificity",m['specificity']),("Precision",m['precision'])]): col.metric(label,f"{val:.3f}")
            st.markdown("**Training fit**")
            c=st.columns(3)
            for col,(label,val,fmt) in zip(c,[("AIC",m['aic'],"{:.1f}"),("BIC",m['bic'],"{:.1f}"),("McFadden pseudo R²",m['pseudo_r2'],"{:.3f}")]): col.metric(label,fmt.format(val))
            st.markdown("**Confusion matrix**"); st.dataframe(result['confusion'],width="stretch")
            refs=", ".join(f"{k} = {v}" for k,v in result["references"].items())
            st.markdown("**Coefficients, z-tests, and odds ratios**")
            st.caption("Odds ratio > 1 raises the odds of the positive class; < 1 lowers them. Numeric predictors are per one standard deviation. " + (f"Reference categories: {refs}." if refs else ""))
            st.dataframe(result['coefficients'].style.format({"log_odds_coefficient":"{:.3f}","std_error":"{:.3f}","z_value":"{:.2f}","p_value":"{:.4g}","odds_ratio":"{:.3f}","or_ci_lower":"{:.3f}","or_ci_upper":"{:.3f}"}),width="stretch",hide_index=True)
            roc=result['roc']; fig,ax=plt.subplots(figsize=(5,4)); ax.plot(roc.false_positive_rate,roc.true_positive_rate,color=ACCENT,lw=2,label=f"AUC {m['auc']:.3f}"); ax.plot([0,1],[0,1],"--",color=DIM); ax.set(xlabel="False positive rate",ylabel="True positive rate",title="ROC curve"); ax.legend(); show_fig(fig)
            st.caption("AUC summarizes ranking across all cutoffs; choose the operating cutoff from the relative cost of false positives and false negatives.")
            st.download_button("Download holdout probabilities (CSV)",result['predictions'].to_csv(index=False),"logistic_holdout_predictions.csv","text/csv")
    else: st.info("Logistic regression needs an outcome column with exactly two values (e.g., churned / stayed).")

def use_selection(kind,target,features):
    """Button callback: copy the selected predictors into the matching model tab."""
    prefix="lin" if kind=="linear" else "log"
    st.session_state[f"{prefix}_target"]=target; st.session_state[f"{prefix}_features"]=list(features)
    st.session_state[f"{prefix}_inter"]=[]
    st.session_state.pop("linear_result" if kind=="linear" else "logistic_result",None)
    st.session_state.selection_applied=f"Copied {len(features)} predictors to the {'Linear' if kind=='linear' else 'Logistic'} model tab — open it and click Fit."

with select_tab:
    st.subheader("Variable selection · find the best subset of predictors")
    st.caption("Extra predictors can add noise and collinearity. Subset selection adds or drops one variable at a time using AIC or BIC (lower is better); "
               "LASSO shrinks weak coefficients to exactly zero; cross-validation checks which set predicts best on unseen rows.")
    kind_label=st.radio("Model type",["Linear (numeric outcome)","Logistic (binary outcome)"],horizontal=True,key="vs_kind")
    kind="linear" if kind_label.startswith("Linear") else "logistic"
    outcomes=num_cols if kind=="linear" else binary_cols
    if outcomes:
        pref="sales" if kind=="linear" else "churn"
        target=st.selectbox("Outcome (Y)",outcomes,index=outcomes.index(pref) if pref in outcomes else 0,key=f"vs_target_{kind}")
        options=[c for c in df.columns if c!=target]
        keep_valid(f"vs_cands_{kind}",options,default_predictors(target))
        cands=st.multiselect("Candidate predictors",options,key=f"vs_cands_{kind}")
        c1,c2=st.columns(2)
        method=c1.selectbox("Subset method",["Stepwise (both directions)","Forward selection","Backward elimination"],key="vs_method")
        crit=c2.selectbox("Criterion",["AIC","BIC"],key="vs_crit",help="BIC penalizes extra variables more heavily than AIC, so it tends to pick smaller models.")
        if st.button("Run variable selection",key="run_selection"):
            direction={"Stepwise (both directions)":"stepwise","Forward selection":"forward","Backward elimination":"backward"}[method]
            try:
                with st.spinner("Comparing models…"):
                    sel=tools.stepwise_selection(df,target,cands,kind,direction,crit)
                    las=tools.lasso_selection(df,target,cands,kind)
                    sets={"All candidates":cands,f"{method.split(' ')[0]} ({crit})":sel["selected"],"LASSO":las["selected"]}
                    cv=tools.cross_validate(df,target,sets,kind)
                st.session_state.selection_result={"kind":kind,"target":target,"method":method,"sel":sel,"lasso":las,"cv":cv,"cands":list(cands)}
                st.session_state.pop("selection_applied",None)
            except Exception as e: st.error(str(e))
        res=st.session_state.get("selection_result")
        if res and res["kind"]==kind and res["target"]==target:
            sel,las,cv=res["sel"],res["lasso"],res["cv"]
            c=st.columns(4)
            c[0].metric("Candidates",len(res["cands"])); c[1].metric("Selected",len(sel["selected"]))
            c[2].metric(f"{sel['criterion']} · all candidates",f"{sel['full_score']:.1f}"); c[3].metric(f"{sel['criterion']} · selected",f"{sel['steps'][sel['criterion']].iloc[-1]:.1f}")
            st.success(f"**{res['method']} ({sel['criterion']}) keeps:** " + (", ".join(sel["selected"]) or "no predictors (intercept only)"))
            if sel["dropped"]: st.write("**Dropped:** " + ", ".join(sel["dropped"]))
            a,b=st.columns([3,2])
            with a:
                st.markdown("**Selection path**"); st.dataframe(sel["steps"].style.format({sel["criterion"]:"{:.2f}"}),width="stretch",hide_index=True)
            with b:
                fig,ax=plt.subplots(figsize=(5,3.6)); ax.plot(sel["steps"]["step"],sel["steps"][sel["criterion"]],marker="o",color=ACCENT); ax.set(xlabel="Step",ylabel=sel["criterion"],title=f"{sel['criterion']} at each step"); ax.grid(alpha=.3); show_fig(fig)
            st.button(f"Use these predictors in the {'Linear' if kind=='linear' else 'Logistic'} model tab",on_click=use_selection,args=(kind,target,sel["selected"]),key="apply_selection",disabled=not sel["selected"])
            if st.session_state.get("selection_applied"): st.info(st.session_state.selection_applied)
            st.markdown("**LASSO (penalized regression)**")
            st.caption(f"Penalty strength chosen by 5-fold cross-validation = {las['penalty']:.4g}. Terms with a coefficient of exactly 0 are removed. "
                       + ("Here LASSO kept every variable: at the best penalty, none of them is weak enough to drop." if not las["dropped"] else "Dropped by LASSO: " + ", ".join(las["dropped"]) + "."))
            st.dataframe(las["coefficients"].style.format({"lasso_coefficient":"{:.4f}"}),width="stretch",hide_index=True)
            st.markdown("**Out-of-sample check · 5-fold cross-validation**")
            fmt={"cv_mspe":"{:,.2f}","cv_rmse":"{:,.3f}"} if kind=="linear" else {"cv_auc":"{:.3f}","cv_log_loss":"{:.3f}"}
            st.dataframe(cv.style.format(fmt),width="stretch",hide_index=True)
            st.caption("Lower CV MSPE/RMSE (linear) or log loss, and higher CV AUC (logistic), mean better prediction on unseen data. A simpler model that predicts about as well is usually preferred.")
    else: st.info("No suitable outcome column for this model type.")

@st.cache_data(show_spinner=False)
def cached_sentiment(texts): return tools.sentiment_scores(pd.Series(texts))

def hbar(table,title,color):
    fig,ax=plt.subplots(figsize=(5,max(2.5,.28*len(table)+1)))
    ax.barh(table["term"][::-1],table["count"][::-1],color=color); ax.set(title=title,xlabel="Number of occurrences"); ax.tick_params(axis="y",labelsize=8); show_fig(fig)

with text_tab:
    st.subheader("Explore text data · length, frequent terms, sentiment")
    text_options=text_like+[c for c in df.select_dtypes(exclude="number").columns if c not in text_like and c not in id_like]
    if text_options:
        t1,t2=st.columns(2)
        tcol=t1.selectbox("Text column",text_options,index=text_options.index("feedback") if "feedback" in text_options else 0,key="textcol")
        group_options=[c for c in df.columns if c!=tcol and c not in id_like and c not in text_like and (df[c].nunique()<=12 or pd.api.types.is_numeric_dtype(df[c]))]
        gcol=t2.selectbox("Compare across (optional rating or group)",["(none)"]+group_options,index=(group_options.index("satisfaction")+1) if "satisfaction" in group_options else 0,key="text_group",
                          help="Numeric columns with many values are grouped into 5 equal-width bins.")
        texts=df[tcol].fillna("").astype(str)
        groups=None
        if gcol!="(none)":
            g=df[gcol]
            if pd.api.types.is_numeric_dtype(g) and g.nunique()>12:
                bins=pd.cut(g,5,precision=1)
                groups=bins.map(lambda iv: f"{iv.left:.1f}–{iv.right:.1f}" if pd.notna(iv) else "(Missing)").astype(str)
                groups=groups.str.replace(r"^\S+?–",lambda m: f"{max(float(m.group(0)[:-1]),g.min()):.1f}–",regex=True)
            else: groups=g.astype(str)
        lengths=tools.word_counts(texts)
        scores=cached_sentiment(tuple(texts))
        st.caption("Process: tokenize into words → lower-case and remove stop words (the, and, is…) → document-term matrix → count. Sentiment uses the VADER lexicon (about 7,500 rated words plus rules for negation, intensifiers, and punctuation).")

        st.markdown("**1 · How long is the text?** (words per record)")
        a,b=st.columns([2,3])
        a.dataframe(lengths.describe().rename("word_count").to_frame().style.format("{:.1f}"),width="stretch")
        with b:
            fig,ax=plt.subplots(figsize=(5,3)); ax.hist(lengths,bins="auto",color=ACCENT,edgecolor=BG); ax.set(xlabel="Words per record",ylabel="Records",title="Distribution of text length"); show_fig(fig)
        if groups is not None:
            st.dataframe(tools.group_summary(lengths,groups,"word_count").rename(columns={"group":gcol}).style.format({"mean":"{:.1f}","median":"{:.1f}","standard_deviation":"{:.1f}"}),width="stretch",hide_index=True)

        st.markdown("**2 · Most frequent words and two-word phrases**")
        subset_label="All records"
        if groups is not None:
            subset_label=st.selectbox(f"Show terms for",["All records"]+sorted(groups.unique().tolist()),key="text_subset")
        sub=texts if subset_label=="All records" else texts[groups==subset_label]
        extra=st.text_input("Extra words to ignore (comma-separated, optional)",key="text_stop",placeholder="e.g., product, customer")
        stops=[w.strip() for w in extra.split(",") if w.strip()]
        words,shape=tools.top_terms(sub,1,15,stops); bigrams,shape2=tools.top_terms(sub,2,15,stops)
        a,b=st.columns(2)
        with a:
            if len(words): hbar(words,"Most frequent words",ACCENT)
            st.caption(f"Document-term matrix: {shape[0]:,} documents × {shape[1]:,} terms")
        with b:
            if len(bigrams): hbar(bigrams,"Most frequent two-word phrases",GOLD)
            st.caption(f"Bigram matrix: {shape2[0]:,} documents × {shape2[1]:,} phrases")

        st.markdown("**3 · Sentiment (VADER compound score, −1 to +1)**")
        counts=scores["sentiment"].value_counts().reindex(["Positive","Neutral","Negative","No text"]).dropna()
        c=st.columns(4)
        c[0].metric("Mean compound score",f"{scores['compound'].mean():.3f}")
        for col,lab in zip(c[1:],["Positive","Neutral","Negative"]): col.metric(f"{lab} ({counts.get(lab,0)/max(1,scores['compound'].notna().sum()):.0%})",f"{int(counts.get(lab,0)):,}")
        a,b=st.columns(2)
        with a:
            fig,ax=plt.subplots(figsize=(5,3.2)); ax.hist(scores["compound"].dropna(),bins=20,color=ACCENT,edgecolor=BG); ax.axvline(.05,color=DIM,ls="--"); ax.axvline(-.05,color=DIM,ls="--"); ax.set(xlabel="Compound score",ylabel="Records",title="Sentiment distribution"); show_fig(fig)
        with b:
            if groups is not None:
                order=sorted(groups.unique().tolist())
                data=[scores["compound"][(groups==g).to_numpy()].dropna() for g in order]
                fig,ax=plt.subplots(figsize=(5,3.2)); bp=ax.boxplot(data,patch_artist=True,showfliers=False)
                for box in bp["boxes"]: box.set(facecolor="#A8D5A2",edgecolor=ACCENT)
                for med in bp["medians"]: med.set(color=ACCENT,lw=2)
                ax.set_xticks(range(1,len(order)+1)); ax.set_xticklabels(order,rotation=30,ha="right",fontsize=8); ax.axhline(0,color=DIM,ls=":")
                ax.set(ylabel="Compound score",title=f"Sentiment by {gcol}"); show_fig(fig)
            else: st.info("Pick a rating or group above to compare sentiment across groups.")
        if groups is not None:
            st.dataframe(tools.group_summary(scores["compound"],groups,"compound").rename(columns={"group":gcol}).style.format({"mean":"{:.3f}","median":"{:.3f}","standard_deviation":"{:.3f}"}),width="stretch",hide_index=True)
            st.caption("If sentiment and the rating disagree (e.g., negative text with a high rating), look at those records: they may reveal sarcasm, mixed opinions, or problems the rating hides.")
        st.caption("Watch out: long texts drift toward ±1 because word scores add up; VADER is built for everyday language and does not understand sarcasm.")
        scored=pd.DataFrame({tcol:texts,"word_count":lengths,"compound":scores["compound"],"sentiment":scores["sentiment"]})
        if groups is not None: scored.insert(0,gcol,df[gcol])
        with st.expander("Scored records"):
            st.dataframe(scored,width="stretch",hide_index=True)
        st.download_button("Download scored text (CSV)",scored.to_csv(index=False),"text_sentiment_scores.csv","text/csv")

        st.markdown("**4 · Find records with similar wording** (TF-IDF cosine similarity)")
        query=st.text_input("Search phrase",placeholder="e.g., delivery took too long",key="text_query")
        if query:
            try:
                matches=tools.recommend_similar(texts,query,top_n=8)
                st.dataframe(matches.style.format({"similarity":"{:.3f}"}),width="stretch",hide_index=True)
                st.caption("Similarity ranks wording overlap with your phrase (1 = identical wording, 0 = no shared terms).")
            except ValueError: st.info("Add more than one non-empty text value to compare similarity.")
    else: st.info("Add a text column (e.g., reviews or feedback) to explore text data.")

with assistant_tab:
    st.subheader("Ask about your question and current evidence")
    st.caption("Computed analyses run locally. Add an API key in the sidebar only if you want free-form AI explanations.")
    if "messages" not in st.session_state: st.session_state.messages=[]
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]): st.write(msg["content"])
    prompt=st.chat_input("What does this result mean for the business question?")
    if prompt:
        st.session_state.messages.append({"role":"user","content":prompt})
        context=f"Business question: {question}. Dataset columns: {list(df.columns)}. EDA: {profile['rows']} rows, {profile['missing']} missing cells."
        if st.session_state.get("linear_result"):
            r=st.session_state.linear_result; context+=f" Linear model holdout metrics {r['metrics']}; coefficients {r['coefficients'].head(12).to_dict(orient='records')}."
        if st.session_state.get("logistic_result"):
            r=st.session_state.logistic_result; context+=f" Logistic metrics {r['metrics']}; coefficients {r['coefficients'].head(12).to_dict(orient='records')}."
        if st.session_state.get("selection_result"):
            r=st.session_state.selection_result; context+=f" Variable selection ({r['method']}, {r['sel']['criterion']}) for {r['target']}: kept {r['sel']['selected']}, dropped {r['sel']['dropped']}; LASSO kept {r['lasso']['selected']}; cross-validation {r['cv'].to_dict(orient='records')}."
        answer=agent.run_agent(prompt,st.session_state.messages[:-1],df,context,api_key or None)
        st.session_state.messages.append({"role":"assistant","content":answer}); st.rerun()
