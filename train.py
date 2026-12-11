import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from xgboost import XGBRegressor
from core import load_data,features,FEATURES

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='data/demo.csv'); a=p.parse_args()
    raw=load_data(a.data); d=features(raw); cutoff=d.date.max()-pd.Timedelta(days=30)
    tr=d[d.date<=cutoff]; te=d[d.date>cutoff]
    if tr.empty or te.empty: raise ValueError('Need more than 58 days of data')
    models={'Linear Regression':LinearRegression(),'Random Forest':RandomForestRegressor(n_estimators=60,max_depth=14,n_jobs=-1,random_state=42),'XGBoost':XGBRegressor(n_estimators=150,max_depth=6,n_jobs=4,random_state=42)}
    scores=[]
    def score(name,pred):
        y=te.sales; pred=np.maximum(0,pred); denom=y.abs().sum()
        scores.append(dict(model=name,MAE=mean_absolute_error(y,pred),RMSE=mean_squared_error(y,pred)**.5,WAPE=100*abs(y-pred).sum()/denom if denom else np.nan,R2=r2_score(y,pred)))
    score('Seasonal naive (lag 7)',te.lag7)
    for name,m in models.items():
        m.fit(tr[FEATURES],tr.sales); score(name,m.predict(te[FEATURES]))
    metrics=pd.DataFrame(scores).sort_values('MAE'); print(metrics.to_string(index=False))
    best=metrics[metrics.model.isin(models)].iloc[0].model; model=models[best]; model.fit(d[FEATURES],d.sales)
    Path('models').mkdir(exist_ok=True); joblib.dump({'model':model,'name':best,'metrics':metrics,'history':raw},'models/bundle.joblib')
if __name__=='__main__': main()
