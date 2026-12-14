import json,copy
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from data.generate import generate
from src.features import assemble,mature,FEATURES
from src.train import fit_ladder,radius,fast_params,fast_predict,predict,x
from src.service import save_bundle,load_bundle,create_app,Store
from src.replay import controller,route,psi
from src.monitor import cohorts

CFG=json.loads((Path(__file__).parents[1]/'configs/base.json').read_text())
@pytest.fixture(scope='module')
def dataset():
    cfg={**CFG,'rows_per_period':600}; orders,events=generate(cfg); return cfg,orders,events,assemble(orders,events)
@pytest.fixture(scope='module')
def bundles(dataset,tmp_path_factory):
    cfg,_,_,f=dataset; train=f[f.period=='train']; valid=f[f.period=='valid']; model=fit_ladder(train,valid,cfg)[0]['linear']; r=radius(model,valid,cfg); path=tmp_path_factory.mktemp('bundles'); params=fast_params(model)
    save_bundle(path/'v1',model,r,'v1','sklearn',train,cfg); save_bundle(path/'v2',model,r,'v2','fast',train,cfg,params)
    return path,model,r,params,f

def test_point_in_time(dataset):
    cfg,orders,events,f=dataset; o=orders.iloc[:1]; t=o.predicted_at.iloc[0]; late=pd.DataFrame([{'order_id':o.order_id.iloc[0],'event_at':t-pd.Timedelta(seconds=1),'ingested_at':t+pd.Timedelta(seconds=1),'warehouse_load':999,'rain':7}]); future=late.assign(event_at=t+pd.Timedelta(seconds=1),ingested_at=t)
    assert np.array_equal(x(assemble(o,events)),x(assemble(o,pd.concat([events,late,future]))))

def test_determinism(dataset):
    cfg,o,e,_=dataset; a,b=generate(cfg); pd.testing.assert_frame_equal(a,o); pd.testing.assert_frame_equal(b,e)
    assert o.order_id.is_unique and o.user_id.is_unique and not set(['delivery_hours','label_event_at'])&set(FEATURES)

def test_maturity_exact(dataset):
    cfg,_,_,f=dataset; o=f.iloc[:1]; cutoff=o.predicted_at.iloc[0]+pd.Timedelta(hours=169)
    assert mature(o,cutoff).all(); assert not mature(o,cutoff-pd.Timedelta(seconds=1)).any(); assert not mature(o.assign(label_available_at=cutoff+pd.Timedelta(seconds=1)),cutoff).any()

def test_parity_and_schema(bundles):
    path,model,r,params,f=bundles; g=f.iloc[:20]; records={int(a.order_id):{'warehouse_load':float(a.warehouse_load),'rain':float(a.rain)} for a in g.itertuples()}
    np.testing.assert_allclose(predict(model,f),fast_predict(params,x(f)),atol=1e-10,rtol=0)
    for version in ('v1','v2'):
        with TestClient(create_app(path/version,Store(records))) as c:
            for i,a in enumerate(g.itertuples()):
                res=c.post('/predict',json={'order_id':int(a.order_id),'distance_km':float(a.distance_km)}); assert res.status_code==200
                b=res.json(); assert b['version']==version and b['hours']==pytest.approx(predict(model,g)[i],abs=1e-10) and not b['degraded']
            assert c.post('/predict',json={'order_id':0}).status_code==422
            assert c.post('/predict',json={'order_id':0,'distance_km':20,'rain_mode':'unknown'}).status_code==422
            assert c.post('/predict',json={'order_id':0,'distance_km':20,'warehouse_load':.9}).status_code==422
            assert c.post('/predict',json={'order_id':0,'distance_km':-1}).status_code==422

def test_missing_timeout_and_rollback_bundle(bundles):
    path,_,_,_,f=bundles; store=Store({0:{'warehouse_load':.3,'rain':0}}); req={'order_id':0,'distance_km':100.}
    with TestClient(create_app(path/'v1',store)) as c:
        store.delay=.2; b=c.post('/predict',json=req).json(); assert b['degraded'] and b['reason']=='feature_timeout' and b['source']=='fallback'
        store.delay=0; store.broken=True; assert c.post('/predict',json=req).json()['reason']=='feature_missing_or_invalid'
        store.broken=False; assert not c.post('/predict',json=req).json()['degraded']
    assert load_bundle(path/'v1')[0]['version']=='v1'

def test_reordered_artifact(bundles,tmp_path):
    import shutil
    path,*_=bundles; shutil.copytree(path/'v1',tmp_path/'bad'); p=tmp_path/'bad/manifest.json'; m=json.loads(p.read_text()); m['features']=m['features'][::-1]; p.write_text(json.dumps(m))
    with pytest.raises(ValueError,match='incompatible'):load_bundle(tmp_path/'bad')

def test_controller_and_hash():
    rules=CFG['rollout']; ok={'n':100,'error_rate':0,'p95_ms':40,'degraded_rate':0}; bad={**ok,'error_rate':.02}; slow={**ok,'p95_ms':101}
    assert controller(0,ok,{**bad,'n':2},rules)==(0,'insufficient_data')
    assert controller(0,{**ok,'degraded_rate':1},{**ok,'degraded_rate':1},rules)==(0,'data_quality_hold')
    for b in (bad,slow):
        n,a=controller(0,ok,b,rules); assert a=='hold_regression'; assert controller(n,ok,b,rules)==(2,'rollback')
    assert controller(1,ok,ok,rules)==(0,'healthy_hold')
    assert all(not route(str(i),.1) or route(str(i),.3) for i in range(1000))

def test_drift_and_mature_cohorts(bundles):
    _,model,r,_,f=bundles; ref=f[f.period=='train']; s=f[f.period=='replay']; assert psi(ref.distance_km,ref.distance_km)==pytest.approx(0); assert psi(ref.distance_km,s.iloc[len(s)//2:].distance_km)>.2
    c,total=cohorts(s,model,r,pd.Timestamp(CFG['start_utc'])+pd.Timedelta(days=120),CFG)
    assert total['ready_n']==sum(row['n'] for row in c if row['status']=='ready') and any(row['status']=='immature' and row['mae'] is None for row in c)

def test_served_cohort_excludes_shadow_errors_and_immature(dataset):
    from src.monitor import served_cohorts
    _,_,_,f=dataset; g=f.iloc[:3]; records=[]
    for i,o in enumerate(g.itertuples()):
        records.append(dict(order_id=int(o.order_id),predicted_at=str(o.predicted_at),assigned='v1',status=200 if i!=1 else 503,hours=float(o.delivery_hours+2) if i!=1 else None,shadow=i==2))
    cutoff=g.predicted_at.max()+pd.Timedelta(hours=169)
    rows,total=served_cohorts(records,g,cutoff,CFG)
    assert total['ready_successful_n']==1 and total['mae']==pytest.approx(2)
    assert sum(r['technical_errors'] for r in rows)==1
    _,total=served_cohorts(records,g,g.predicted_at.min(),CFG); assert total['ready_successful_n']==0

def test_actual_replay_rollback(bundles):
    from src.replay import replay
    path,_,_,_,f=bundles; stream=f[f.period=='replay']; records={int(a.order_id):{'warehouse_load':float(a.warehouse_load),'rain':float(a.rain)} for a in f.itertuples()}; cfg=copy.deepcopy(CFG); cfg['rollout'].update(window_size=60,min_per_version=5)
    wins,events,req=replay(stream,f[f.period=='train'],records,path/'v1',path/'v2',cfg)
    assert wins[0]['action']=='shadow_pass' and wins[2]['action']=='data_quality_hold'
    assert wins[4]['action']=='hold_regression' and wins[5]['action']=='rollback' and wins[6]['action']=='recovery_confirmed'
    assert wins[6]['actual_v2']==0 and wins[6]['stable']['errors']==0 and wins[6]['stable']['degraded_rate']==0
    assert len({r['request_id'] for r in req})==len(req)
    assert all(r['assigned']==r['served'] for r in req)
