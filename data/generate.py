"""Synthetic delivery orders; no network or private data."""
import numpy as np
import pandas as pd

PERIODS = ('train','valid','test','replay')

def generate(cfg):
    rng = np.random.default_rng(cfg['seed'])
    n = cfg['rows_per_period']; days = cfg['period_days']; start = pd.Timestamp(cfg['start_utc'])
    orders, events = [], []
    for i, period in enumerate(PERIODS):
        ids = np.arange(i*n, (i+1)*n)
        t = start + pd.to_timedelta(i*days + np.arange(n)*days/n, unit='D')
        dist = rng.uniform(0,1000,n)
        if period == 'replay':
            # Known covariate drift during second half, same outcome law.
            dist[n//2:] = 1000*rng.beta(4,1,n-n//2)
        load = rng.uniform(0,1,n); rain = rng.binomial(1,cfg['rain_probability'],n)
        y = np.clip(12+.04*dist+18*load+6*rain+rng.normal(0,cfg['noise_sd_hours'],n),1,168)
        label_event = t + pd.to_timedelta(y,unit='h')
        orders.append(pd.DataFrame(dict(order_id=ids,user_id=['u'+str(x) for x in ids],period=period,
            predicted_at=t,event_at=t,ingested_at=t,distance_km=dist,delivery_hours=y,
            label_event_at=label_event,label_available_at=label_event+pd.Timedelta(hours=1))))
        late = rng.random(n)<cfg['late_update_probability']
        # Prior snapshot exists; latest observation may arrive after decision.
        for age,arrive,loads,rains in [(60,-30,rng.uniform(0,1,n),rng.binomial(1,cfg['rain_probability'],n)),
             (10,np.where(late,5,-2),load,rain)]:
            events.append(pd.DataFrame(dict(order_id=ids,event_at=t-pd.Timedelta(minutes=age),
              ingested_at=t+pd.to_timedelta(arrive,unit='m'),warehouse_load=loads,rain=rains)))
    return pd.concat(orders,ignore_index=True),pd.concat(events,ignore_index=True)
