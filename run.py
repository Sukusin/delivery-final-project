import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import argparse,hashlib,importlib.metadata as md,json,platform,sys
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from data.generate import generate
from src.features import assemble,mature
from src.train import fit_ladder,radius,fast_params,fast_predict,predict,x
from src.evaluate import report,paired_ci
from src.service import save_bundle
from src.benchmark import benchmark,micro
from src.replay import replay
from src.monitor import cohorts

ROOT=Path(__file__).resolve().parent
R=ROOT/'reports'; A=ROOT/'artifacts'
def dump(name,obj): (R/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False,default=str)+'\n')
def csv(name,rows): pd.DataFrame(rows).to_csv(R/name,index=False)
def jsonl(name,rows): (R/name).write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False,default=str)+'\n' for r in rows))
def main(quick=False):
    cfg=json.loads((ROOT/'configs/base.json').read_text()); R.mkdir(exist_ok=True); A.mkdir(exist_ok=True)
    if quick: cfg['rows_per_period']=2000; cfg['bootstrap_repeats']=99; cfg['benchmark'].update(requests=20,repeats=1,warmup=5); cfg['rollout'].update(window_size=100,min_per_version=10)
    dump('effective_config.json',cfg)
    orders,events=generate(cfg); frame=assemble(orders,events)
    hashes={k:hashlib.sha256(v.to_csv(index=False).encode()).hexdigest() for k,v in [('orders',orders),('events',events),('features',frame)]}
    code=hashlib.sha256(); files=[ROOT/'run.py',*sorted((ROOT/'src').glob('*.py')),*sorted((ROOT/'data').glob('*.py')),*sorted((ROOT/'configs').glob('*.json'))]
    for f in files: code.update(str(f.relative_to(ROOT)).encode()+b'\0'+f.read_bytes())
    env={'python':sys.version,'platform':platform.platform(),'cpu':next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),'unknown') if Path('/proc/cpuinfo').exists() else platform.processor(),'threads':1,'packages':{k:md.version(k) for k in ['numpy','pandas','scikit-learn','scipy','joblib','fastapi','uvicorn','httpx','pydantic','threadpoolctl','pytest']},'code_sha256':code.hexdigest(),'data_sha256':hashes}
    dump('manifest.json',env)
    start=pd.Timestamp(cfg['start_utc']); delta=pd.Timedelta(days=cfg['period_days']); parts={}; split=[]
    for i,k in enumerate(['train','valid','test','replay']):
        g=frame[frame.period==k]; cutoff=start+(i+1)*delta; keep=mature(g,cutoff,cfg['maturity_hours']); parts[k]=g[keep].copy() if k!='replay' else g.copy()
        split.append(dict(period=k,start=str(start+i*delta),end=str(cutoff),raw=len(g),mature=int(keep.sum()),excluded_immature=int((~keep).sum()),used=len(parts[k])))
    csv('splits.csv',split)
    train,valid,test,stream=[parts[k] for k in ['train','valid','test','replay']]
    sel=valid.iloc[:len(valid)//2]; cal=valid.iloc[len(valid)//2:]; dump('validation.json',{'selection_n':len(sel),'calibration_n':len(cal),'selection_last':str(sel.predicted_at.max()),'calibration_first':str(cal.predicted_at.min())})
    models,vals,chosen=fit_ladder(train,sel,cfg); model=models[chosen]; base=models['median']; r=radius(model,cal,cfg); br=radius(base,cal,cfg)
    dump('selection.json',{'validation_mae':vals,'selected':chosen,'tolerance':cfg['selection_tolerance_mae'],'radius':r,'baseline_radius':br})
    if chosen!='linear': raise RuntimeError('Optimization contract expects linear selection; keep incumbent and adapt explicitly')
    params=fast_params(model); save_bundle(A/'v1',model,r,'v1','sklearn',train,cfg); save_bundle(A/'v2',model,r,'v2','fast',train,cfg,params)
    offline={'baseline':report(base,test,br,cfg),'selected':report(model,test,r,cfg),'paired_ci':paired_ci(base,model,test,cfg),'max_optimization_diff':float(np.max(np.abs(predict(model,test)-fast_predict(params,x(test)))))}; dump('offline.json',offline)
    records={int(o.order_id):{'warehouse_load':float(o.warehouse_load),'rain':float(o.rain)} for o in frame.itertuples()}; req=[{'order_id':int(o.order_id),'distance_km':float(o.distance_km)} for o in sel.head(cfg['benchmark']['requests']).itertuples()]
    mic,micraw=micro(model,params,sel); csv('micro_raw.csv',micraw)
    benches={}
    for version in ('v1','v2'):
        print('benchmark',version,flush=True); b,raw=benchmark(A/version,records,req,cfg); b['artifact_bytes']=sum(p.stat().st_size for p in (A/version).iterdir()); benches[version]=b; csv(f'benchmark_{version}.csv',raw)
    valid_diff=float(np.max(np.abs(predict(model,sel)-fast_predict(params,x(sel)))))
    admitted=valid_diff<1e-10 and all(b['p95_ms']<=cfg['service']['p95_ms'] and b['errors']==0 for b in benches.values())
    dump('benchmark.json',{'http':benches,'micro':mic,'validation_max_abs_diff':valid_diff,'optimization_admissible':admitted})
    if not admitted: raise RuntimeError('Release admission failed: keep v1, no canary')
    print('replay',flush=True); wins,ev,requests=replay(stream,train,records,A/'v1',A/'v2',cfg); dump('rollout.json',wins); jsonl('events.jsonl',ev); jsonl('requests.jsonl',requests)
    csv('windows.csv',[{**{k:v for k,v in w.items() if k not in ('stable','canary')},**{f'{v}_{k}':value for v in ('stable','canary') for k,value in w[v].items()}} for w in wins])
    c,overall=cohorts(stream,model,r,start+4*delta,cfg); csv('cohorts.csv',c); dump('cohort_summary.json',overall)
    from src.monitor import served_cohorts
    served,served_total=served_cohorts(requests,stream,start+4*delta,cfg); csv('served_cohorts.csv',served); dump('served_cohort_summary.json',served_total)
    s=start+3*delta; newtrain=stream[stream.predicted_at<s+pd.Timedelta(days=5)]; newcal=stream[(stream.predicted_at>=s+pd.Timedelta(days=12,hours=1))&(stream.predicted_at<s+pd.Timedelta(days=14))]; hold=stream[(stream.predicted_at>=s+pd.Timedelta(days=21,hours=1))&mature(stream,start+4*delta,cfg['maturity_hours'])]
    assert mature(newtrain,newcal.predicted_at.min(),cfg['maturity_hours']).all() and mature(newcal,hold.predicted_at.min(),cfg['maturity_hours']).all()
    from sklearn.base import clone
    combined=pd.concat([train,newtrain]); update=clone(model).fit(x(combined),combined.delivery_hours); ur=radius(update,newcal,cfg)
    old=report(model,hold,r,cfg); new=report(update,hold,ur,cfg); rules=cfg['update']; reasons=[]
    if new['all']['mae']>old['all']['mae']+rules['max_mae_regression']: reasons.append('mae')
    if any(k not in new or new[k]['mae']>old[k]['mae']+rules['max_slice_mae_regression'] for k in old): reasons.append('slice')
    if new['all']['coverage']<rules['min_coverage']: reasons.append('coverage')
    if new['all']['width']>old['all']['width']+rules['max_interval_width_regression']: reasons.append('width')
    save_bundle(A/'v3',update,ur,'v3','fast',combined,cfg,fast_params(update))
    print('benchmark update',flush=True); ub,raw=benchmark(A/'v3',records,req,cfg); csv('benchmark_v3.csv',raw)
    if ub['p95_ms']>cfg['service']['p95_ms'] or ub['errors']: reasons.append('service')
    if np.max(np.abs(predict(update,newcal)-fast_predict(fast_params(update),x(newcal))))>1e-10: reasons.append('parity')
    dump('update.json',{'train_added':len(newtrain),'calibration_n':len(newcal),'holdout_n':len(hold),'incumbent':old,'candidate':new,'benchmark':ub,'reasons':reasons,'decision':'reject_keep_v1' if reasons else 'eligible_for_shadow_keep_v1_until_approval','active':'v1'})
    print('done',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--quick',action='store_true'); a=p.parse_args()
    with threadpool_limits(limits=1): main(a.quick)
