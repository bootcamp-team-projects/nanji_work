"""Leakage-aware one-hour-ahead occupancy benchmark for an hourly series.

Use observed occupancy when available. A modeled hourly_share is a proxy,
not observed parking occupancy. No full-day totals or future covariates are used.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

def make_examples(data, time='datetime', target='hourly_share'):
    d = data[[time, target]].copy()
    d[time] = pd.to_datetime(d[time], errors='raise')
    d[target] = pd.to_numeric(d[target], errors='coerce')
    if d[time].isna().any() or d[time].duplicated().any():
        raise ValueError('Missing/duplicate timestamps: use one hourly series')
    if not d[target].dropna().between(0, 1).all():
        raise ValueError('Occupancy share must be in [0,1]')
    d = d.sort_values(time).set_index(time)[target].asfreq('h')
    # Features available at t; target is the observation exactly one hour later.
    x = pd.DataFrame({'current': d, 'lag1': d.shift(1), 'lag24': d.shift(24),
                      'target': d.shift(-1)}, index=d.index)
    next_time = x.index + pd.Timedelta(hours=1)
    x['hour_sin'] = np.sin(2*np.pi*next_time.hour/24)
    x['hour_cos'] = np.cos(2*np.pi*next_time.hour/24)
    x['weekend'] = (next_time.dayofweek >= 5).astype(int)
    return x.dropna()

def split_examples(x):
    if len(x) < 100:
        raise ValueError('At least 100 complete hourly examples required')
    # Purge any training target overlapping the held-out interval.
    a,b = int(len(x)*.7), int(len(x)*.85)
    train = x.iloc[:a]
    val = x.iloc[a:b]
    test = x.iloc[b:]
    train = train[train.index + pd.Timedelta(hours=1) < val.index[0]]
    val = val[val.index + pd.Timedelta(hours=1) < test.index[0]]
    if min(len(train),len(val),len(test)) < 2:
        raise ValueError('Insufficient non-overlapping samples')
    return train,val,test

def metrics(y,p):
    return {'mae_share': float(mean_absolute_error(y,p)),
            'rmse_share': float(np.sqrt(mean_squared_error(y,p)))}

def run(data, time='datetime', target='hourly_share', data_kind='proxy'):
    x=make_examples(data,time,target)
    train,val,test=split_examples(x)
    cols=[c for c in x.columns if c!='target']
    model=RandomForestRegressor(n_estimators=80,max_depth=8,random_state=42,n_jobs=1)
    model.fit(train[cols],train.target)
    def evaluate(part):
        return {'rows':len(part),'prediction_origin_start':str(part.index[0]),
                'prediction_origin_end':str(part.index[-1]),
                'persistence':metrics(part.target,part.current),
                'random_forest':metrics(part.target,model.predict(part[cols]))}
    return {'data_kind':data_kind,'target':target,'horizon_hours':1,
            'features':cols,'training_rows':len(train),'validation':evaluate(val),'test':evaluate(test),
            'note':'Synthetic/proxy metrics do not establish accuracy on real-world occupancy.'}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv',type=Path)
    p.add_argument('--timestamp',default='datetime')
    p.add_argument('--target',default='hourly_share')
    p.add_argument('--data-kind',choices=['proxy','synthetic','observed'],default='proxy')
    p.add_argument('--output',type=Path,default=Path('benchmark.json'))
    a=p.parse_args()
    result=run(pd.read_csv(a.csv),a.timestamp,a.target,a.data_kind)
    a.output.write_text(json.dumps(result,indent=2),encoding='utf-8')

if __name__=='__main__':
    main()
