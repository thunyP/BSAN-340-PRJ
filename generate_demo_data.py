"""Recreate the deterministic teaching dataset (no real customer data)."""
import numpy as np
import pandas as pd
from pathlib import Path
rng=np.random.default_rng(340)
n=600
age=rng.integers(18,71,n)
tenure=np.clip(rng.gamma(2.4,13,n),1,72).round(1)
region=rng.choice(['Central','East','South','West'],n,p=[.28,.24,.22,.26])
channel=rng.choice(['Email','Search','Social','Referral'],n,p=[.32,.30,.23,.15])
spend=np.clip(rng.normal(82,24,n),20,180).round(2)
promo=rng.binomial(1,.36,n)
satisfaction=np.clip(rng.normal(3.6,.8,n),1,5).round(1)
sales=(18+1.65*spend+22*promo+2.4*tenure+4.2*satisfaction+np.select([channel=='Search',channel=='Social',channel=='Referral'],[9,3,13],default=0)+rng.normal(0,25,n)).round(2)
logit=1.8-.06*tenure-.01*spend+1.2*(satisfaction<3)+.7*(channel=='Social')+.4*(channel=='Email')
prob=1/(1+np.exp(-logit))
churn=rng.binomial(1,prob)
# Free-text feedback whose tone tracks satisfaction, so text EDA and sentiment analysis have signal.
positive=['Fast delivery and helpful service.','Easy checkout and great value.','Love the product quality, will order again.',
          'Customer support was friendly and quick to help.','Reliable service and a good selection.','Great prices and the order arrived early.',
          'Excellent experience from start to finish.','The app is easy to use and checkout was smooth.','Very happy with my purchase.',
          'Helpful staff answered every question.','Good value for the money.','Packaging was neat and delivery was on time.']
neutral=['The order arrived as expected.','Product is okay, nothing special.','Delivery took about a week.','Prices are similar to other stores.',
         'Checkout works but has a few extra steps.','I have not contacted customer support yet.','Average experience overall.','The selection is fine.']
negative=['Customer support took too long to respond.','Product quality could improve.','Delivery was late and the box was damaged.',
          'Checkout kept failing, very frustrating.','Too expensive for what you get.','I am disappointed with the quality.',
          'The item broke after one week.','Support never answered my email.','Terrible experience, I want a refund.',
          'Shipping costs were higher than expected.','The website is confusing and slow.','Wrong item was delivered.']
p_pos=np.clip((satisfaction-1)/4,0.05,0.95)
feedback=[]
for i in range(n):
    u=rng.random()
    pool=positive if u<p_pos[i]*0.85 else (neutral if u<p_pos[i]*0.85+0.2 else negative)
    text=pool[rng.integers(len(pool))]
    if rng.random()<0.45:  # some customers write a second sentence
        extra=(positive if rng.random()<p_pos[i] else negative)
        text+=' '+extra[rng.integers(len(extra))]
    feedback.append(text)
df=pd.DataFrame({'customer_id':[f'C{i:04d}' for i in range(1,n+1)],'age':age,'tenure_months':tenure,'region':region,'channel':channel,'marketing_spend':spend,'promotion':promo,'satisfaction':satisfaction,'sales':sales,'churn':churn,'feedback':feedback})
df.to_csv(Path(__file__).resolve().parent/'demo_customers.csv',index=False)

