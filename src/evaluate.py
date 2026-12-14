import numpy as np
from src.train import y,predict

def metrics(target,pred,r):
    e=target-pred; lo=np.maximum(1,pred-r); hi=np.minimum(168,pred+r)
    return dict(n=int(len(e)),positive_underestimates=int((e>0).sum()),mae=float(np.abs(e).mean()),underestimate_rate=float((e>0).mean()),mean_underestimate_hours=float(np.maximum(e,0).mean()),conditional_underestimate_hours=float(e[e>0].mean()) if (e>0).any() else 0.,coverage=float(((target>=lo)&(target<=hi)).mean()),width=float((hi-lo).mean()))

def slices(frame,cfg):
    s=cfg['slices']; return {'all':np.ones(len(frame),bool),'far':frame.distance_km>=s['far'],'near':frame.distance_km<s['near'],'high_load':frame.warehouse_load>=s['high_load'],'rain':frame.rain==1}

def report(model,frame,r,cfg):
    p=predict(model,frame); target=y(frame)
    return {k:metrics(target[np.asarray(mask)],p[np.asarray(mask)],r) for k,mask in slices(frame,cfg).items() if np.any(mask)}

def paired_ci(base,candidate,frame,cfg):
    d=np.abs(y(frame)-predict(base,frame))-np.abs(y(frame)-predict(candidate,frame)); rng=np.random.default_rng(cfg['seed'])
    vals=[d[rng.integers(len(d),size=len(d))].mean() for _ in range(cfg['bootstrap_repeats'])]
    return dict(delta=float(d.mean()),lo=float(np.quantile(vals,.025)),hi=float(np.quantile(vals,.975)),n=len(d),repeats=len(vals),unit='order (independent user)')
