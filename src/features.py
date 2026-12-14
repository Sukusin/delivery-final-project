import numpy as np
import pandas as pd

FEATURES=['distance_km','warehouse_load','rain']

def assemble(orders,events):
    """Use only events both occurred and ingested by decision time, latest eligible event."""
    if orders.order_id.duplicated().any(): raise ValueError('duplicate order')
    merged=orders[['order_id','predicted_at']].merge(events,on='order_id',how='left')
    eligible=merged[(merged.event_at<=merged.predicted_at)&(merged.ingested_at<=merged.predicted_at)]
    latest=eligible.sort_values(['event_at','ingested_at'],kind='stable').drop_duplicates('order_id',keep='last')
    out=orders.merge(latest[['order_id','warehouse_load','rain']],on='order_id',how='left',validate='one_to_one')
    return out

def mature(frame,cutoff,hours=169):
    return (frame.predicted_at+pd.Timedelta(hours=hours)<=cutoff)&(frame.label_available_at<=cutoff)

def feature_vector(distance, snapshot):
    return np.array([distance, snapshot['warehouse_load'],snapshot['rain']],dtype=np.float64)

def valid_snapshot(s):
    try:
        load=float(s['warehouse_load']); rain=float(s['rain'])
        return np.isfinite(load) and 0<=load<=1 and rain in (0,1)
    except (TypeError,KeyError,ValueError): return False
