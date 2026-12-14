import pandas as pd
import numpy as np
from src.features import mature
from src.train import predict,y

def cohorts(frame,model,r,cutoff,cfg):
    p=predict(model,frame); data=frame.assign(pred=p,day=frame.predicted_at.dt.floor('D'))
    out=[]; ready_errors=[]
    for day,g in data.groupby('day'):
        closed=g.predicted_at+pd.Timedelta(hours=cfg['maturity_hours'])<=cutoff
        delivered=g.label_available_at<=cutoff
        status='immature' if not closed.all() else ('incomplete' if not delivered.all() else 'ready')
        err=np.abs(g.delivery_hours-g.pred); val=float(err.mean()) if status=='ready' else None
        if status=='ready': ready_errors.extend(err.tolist())
        out.append(dict(day=str(day),n=len(g),label_coverage=float(delivered.mean()),closed=int(closed.sum()),status=status,mae=val,denominator=len(g) if status=='ready' else 0))
    return out,{'ready_n':len(ready_errors),'mae':float(np.mean(ready_errors)) if ready_errors else None,'cutoff':str(cutoff)}

def served_cohorts(requests,frame,cutoff,cfg):
    """Use actually served responses (including fallback); errors have no forecast."""
    logged=pd.DataFrame([r for r in requests if not r['shadow']]).drop(columns=['predicted_at'])
    joined=logged.merge(frame[['order_id','predicted_at','label_available_at','delivery_hours']],on='order_id',validate='one_to_one')
    joined['day']=joined.predicted_at.dt.floor('D'); out=[]; errors=[]
    for (day,version),g in joined.groupby(['day','assigned']):
        closed=g.predicted_at+pd.Timedelta(hours=cfg['maturity_hours'])<=cutoff; delivered=g.label_available_at<=cutoff
        status='immature' if not closed.all() else ('incomplete' if not delivered.all() else 'ready')
        successful=(g.status==200)&g.hours.notna(); e=np.abs(g.loc[successful,'delivery_hours']-g.loc[successful,'hours']) if status=='ready' else pd.Series(dtype=float)
        errors.extend(e.tolist()); out.append(dict(day=str(day),version=version,n=len(g),label_coverage=float(delivered.mean()),successful=int(successful.sum()),technical_errors=int((~successful).sum()),status=status,denominator=len(e),mae=float(e.mean()) if len(e) else None))
    return out,{'ready_successful_n':len(errors),'mae':float(np.mean(errors)) if errors else None,'cutoff':str(cutoff),'scope':'actual non-shadow responses including fallback; technical failures counted separately'}
