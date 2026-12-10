from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tools
root=Path(__file__).resolve().parent
out=root/'output'; out.mkdir(exist_ok=True)
df=pd.read_csv(root/'demo_customers.csv')
# Distribution and relationship figures for the presentation output bundle.
fig,ax=plt.subplots(figsize=(7,4)); ax.hist(df.sales,bins=24,color='#176b70',edgecolor='white'); ax.set(title='Simulated customer sales distribution',xlabel='Sales',ylabel='Customers'); fig.tight_layout(); fig.savefig(out/'sales_distribution.png',dpi=160); plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4)); ax.scatter(df.marketing_spend,df.sales,alpha=.55,s=20,color='#176b70'); ax.set(title='Sales and marketing spend',xlabel='Marketing spend',ylabel='Sales'); fig.tight_layout(); fig.savefig(out/'sales_vs_marketing_spend.png',dpi=160); plt.close(fig)
linear=tools.linear_analysis(df,'sales',['marketing_spend','promotion','tenure_months','satisfaction','channel'])
fig,ax=plt.subplots(figsize=(6,5)); p=linear['predictions']; ax.scatter(p.actual,p.predicted,alpha=.65,color='#176b70'); lo=min(p.actual.min(),p.predicted.min()); hi=max(p.actual.max(),p.predicted.max()); ax.plot([lo,hi],[lo,hi],'--',color='#d28c32'); ax.set(title='Holdout sales: actual vs predicted',xlabel='Actual sales',ylabel='Predicted sales'); fig.tight_layout(); fig.savefig(out/'sales_holdout_fit.png',dpi=160); plt.close(fig)
log=tools.logistic_analysis(df,'churn',['tenure_months','satisfaction','marketing_spend','channel'])
fig,ax=plt.subplots(figsize=(6,5)); roc=log['roc']; ax.plot(roc.false_positive_rate,roc.true_positive_rate,color='#176b70',lw=2,label=f"AUC {log['metrics']['auc']:.3f}"); ax.plot([0,1],[0,1],'--',color='gray'); ax.set(title='Churn risk ROC curve',xlabel='False positive rate',ylabel='True positive rate'); ax.legend(); fig.tight_layout(); fig.savefig(out/'churn_roc.png',dpi=160); plt.close(fig)
