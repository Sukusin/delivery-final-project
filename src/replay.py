import hashlib,json,time
import numpy as np
from fastapi.testclient import TestClient
from src.service import Store,create_app,load_bundle
from src.evaluate import metrics

def route(user,share): return int.from_bytes(hashlib.sha256(user.encode()).digest()[:8],'big')<share*2**64

def psi(ref,cur):
    edges=np.r_[-np.inf,np.unique(np.quantile(ref,np.arange(1,10)/10)),np.inf]
    a=np.histogram(ref,edges)[0]+.5; b=np.histogram(cur,edges)[0]+.5; a=a/a.sum(); b=b/b.sum()
    return float(np.sum((b-a)*np.log(b/a)))

def summary(rows):
    if not rows:return {'n':0,'errors':0,'error_rate':None,'p95_ms':None,'degraded_rate':None}
    return dict(n=len(rows),errors=sum(r['status']!=200 for r in rows),error_rate=sum(r['status']!=200 for r in rows)/len(rows),p95_ms=float(np.quantile([r['latency_ms'] for r in rows],.95)),degraded_rate=sum(r.get('degraded',False) for r in rows)/len(rows))

def controller(previous,st,can,rules):
    if min(st['n'],can['n'])<rules['min_per_version']:return 0,'insufficient_data'
    # Common dependency problem must hold traffic, not misattribute to candidate.
    if max(st['degraded_rate'],can['degraded_rate'])>rules['missing_limit']:return 0,'data_quality_hold'
    bad=can['error_rate']>rules['error_limit'] or can['p95_ms']>rules['p95_ms']
    if bad:
        count=previous+1
        return count,'rollback' if count>=rules['consecutive'] else 'hold_regression'
    return 0,'healthy_hold'

def replay(frame,reference,records,v1,v2,cfg):
    rules=cfg['rollout']; w=rules['window_size']; app1=create_app(v1,Store(records)); app2=create_app(v2,Store(records));
    # Use distinct early and later orders; later distribution is intentionally changed.
    blocks=[frame.iloc[i*w:(i+1)*w] for i in range(3)]+[frame.iloc[len(frame)//2+i*w:len(frame)//2+(i+1)*w] for i in range(4)]
    state='stable'; streak=0; shadow_ok=False; events=[]; windows=[]; requests=[]
    with TestClient(app1) as c1,TestClient(app2) as c2:
        for idx,block in enumerate(blocks):
            previous=state
            if idx==0: state='shadow'
            if idx==1 and shadow_ok: state='canary'
            elif idx==1: state='stable'
            # Known common input failure; modify both stores through closure via records.
            broken=idx==2; failure=idx in (4,5); app2.state.inject_failure=failure
            rows=[]; shadows=[]
            for o in block.itertuples():
                req={'order_id':int(o.order_id),'distance_km':float(o.distance_km)}; key=req['order_id']; old=records[key]
                if broken: records[key]={'warehouse_load':-1,'rain':2}
                version='v2' if state=='canary' and route(o.user_id,rules['share']) else 'v1'
                def send(client,version):
                    t=time.perf_counter(); response=client.post('/predict',json=req); elapsed=(time.perf_counter()-t)*1000; b=response.json()
                    return dict(order_id=key,request_id=f'{idx}-{key}-{version}',assigned=version,served=b.get('version') if response.status_code==200 else version,status=response.status_code,latency_ms=elapsed,degraded=b.get('degraded',False),reason=b.get('reason') if response.status_code==200 else b.get('detail'),hours=b.get('hours'),lo=b.get('lo'),hi=b.get('hi'),predicted_at=str(o.predicted_at),source=b.get('source'))
                try:
                    r=send(c2 if version=='v2' else c1,version); rows.append(r); requests.append(dict(window=idx,shadow=False,**r))
                    if state=='shadow':
                        s=send(c2,'v2'); shadows.append(s); requests.append(dict(window=idx,shadow=True,**s))
                finally: records[key]=old
            st=summary([r for r in rows if r['assigned']=='v1']); can=summary(shadows if state=='shadow' else [r for r in rows if r['assigned']=='v2']); drift=psi(reference.distance_km,block.distance_km)
            action='observe'; signal='distance_drift' if drift>rules['psi_limit'] else 'none'
            if broken: signal='data_quality'
            if state=='shadow':
                _,act=controller(0,st,can,rules); shadow_ok=act=='healthy_hold'; action='shadow_pass' if shadow_ok else act
            elif state=='canary':
                streak,action=controller(streak,st,can,rules)
                if action=='rollback':
                    load_bundle(v1) # integrity and feature order checked before changing route
                    assert c1.get('/ready').json()['ready']; state='rolled_back'
            elif state=='rolled_back': action='recovery_confirmed' if st['n']>=rules['min_per_version'] and st['error_rate']<=rules['error_limit'] and st['p95_ms']<=rules['p95_ms'] and st['degraded_rate']<=rules['missing_limit'] else 'recovery_not_confirmed'
            windows.append(dict(window=idx,stable=st,canary=can,psi_distance=drift,signal=signal,action=action,state=state,actual_v2=sum(r['assigned']=='v2' for r in rows)/len(rows)))
            events.append(dict(window=idx,previous=previous,new=state,action=action,signal=signal,stable=st,canary=can,limits=rules))
    return windows,events,requests
