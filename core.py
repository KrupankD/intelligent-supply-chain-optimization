import math
import numpy as np
import pandas as pd
FEATURES=['store','item','dow','month','lag1','lag7','lag14','mean7','mean28']
def load_data(path):
    d=pd.read_csv(path,parse_dates=['date'])[['date','store','item','sales']]
    if d.isna().any().any() or (d.sales<0).any() or d.duplicated(['date','store','item']).any():
        raise ValueError('Missing, negative or duplicate observations')
    d=d.sort_values(['store','item','date']).reset_index(drop=True)
    gaps=d.groupby(['store','item']).date.diff().dropna()
    if not gaps.eq(pd.Timedelta(days=1)).all():
        raise ValueError('Each store-item series must have consecutive daily observations')
    return d

def features(d):
    d=d.copy()
    d['dow']=d.date.dt.dayofweek; d['month']=d.date.dt.month
    g=d.groupby(['store','item']).sales
    for n in [1,7,14]: d[f'lag{n}']=g.shift(n)
    for n in [7,28]: d[f'mean{n}']=g.transform(lambda s:s.shift(1).rolling(n).mean())
    return d.dropna(subset=FEATURES)

def forecast(model,history,days):
    h=history.sort_values('date').copy(); values=h.sales.tolist(); date=h.date.iloc[-1]
    if len(values)<28: raise ValueError('Need at least 28 days of history')
    rows=[]
    for _ in range(days):
        date+=pd.Timedelta(days=1)
        x=pd.DataFrame([[h.store.iloc[-1],h.item.iloc[-1],date.dayofweek,date.month,values[-1],values[-7],values[-14],np.mean(values[-7:]),np.mean(values[-28:])]],columns=FEATURES)
        y=max(0,float(model.predict(x)[0])); values.append(y); rows.append((date,y))
    return pd.DataFrame(rows,columns=['date','forecast'])

def inventory(pred, daily_std, lead, review, stock, inbound, backorders, z):
    safety=math.ceil(z*daily_std*math.sqrt(lead))
    reorder=math.ceil(sum(pred[:lead])+safety)
    target=math.ceil(sum(pred[:lead+review])+z*daily_std*math.sqrt(lead+review))
    position=stock+inbound-backorders
    return {'safety_stock':safety,'reorder_point':reorder,'target_stock':target,'inventory_position':position,'order_quantity':max(0,target-position) if position<=reorder else 0}
