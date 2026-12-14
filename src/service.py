import asyncio, json, time, hashlib
from pathlib import Path
from typing import Literal
import joblib
import numpy as np
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,ConfigDict,Field
from src.features import FEATURES,feature_vector,valid_snapshot
from src.train import fast_predict

class Request(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True,allow_inf_nan=False)
    order_id:int=Field(ge=0)
    distance_km:float=Field(ge=0,le=1000)
    rain_mode:Literal['online']='online' # unknown category explicitly rejected

class Store:
    def __init__(self,records): self.records=records; self.delay=0; self.broken=False
    async def get(self,key):
        await asyncio.sleep(self.delay)
        return {} if self.broken else self.records.get(key)

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save_bundle(path,model,r,version,runtime,train_frame,cfg,params=None):
    path=Path(path); path.mkdir(parents=True,exist_ok=True)
    if runtime=='fast':
        file='model.json'; (path/file).write_text(json.dumps(params,sort_keys=True))
    else:
        file='model.joblib'; joblib.dump(model,path/file)
    manifest={'version':version,'features':FEATURES,'runtime':runtime,'file':file,'sha256':sha(path/file),'radius':r,'fallback_hours':float(train_frame.delivery_hours.median()),'fallback_radius':float(np.quantile(np.abs(train_frame.delivery_hours-train_frame.delivery_hours.median()),.9)), 'timeout_ms':cfg['service']['timeout_ms']}
    (path/'manifest.json').write_text(json.dumps(manifest,indent=2)); return manifest

def load_bundle(path):
    path=Path(path); m=json.loads((path/'manifest.json').read_text())
    if m['features']!=FEATURES or m['runtime'] not in ('fast','sklearn') or sha(path/m['file'])!=m['sha256']: raise ValueError('incompatible artifact')
    model=json.loads((path/m['file']).read_text()) if m['runtime']=='fast' else joblib.load(path/m['file'])
    if m['runtime']=='fast' and (len(model['coef'])!=len(FEATURES) or len(model['fill'])!=len(FEATURES) or not np.isfinite([*model['coef'],*model['fill'],model['intercept']]).all()): raise ValueError('invalid model')
    return m,model

def create_app(path,store,max_inflight=32):
    manifest,model=load_bundle(path); app=FastAPI(); semaphore=asyncio.Semaphore(max_inflight); app.state.inject_failure=False
    @app.get('/ready')
    async def ready(): return {'ready':True,'version':manifest['version']}
    @app.post('/predict')
    async def predict(req:Request):
        if semaphore.locked(): raise HTTPException(503,'overloaded')
        async with semaphore:
            if app.state.inject_failure: raise HTTPException(503,'injected_runtime_fault')
            start=time.perf_counter(); reason=None
            try:
                s=await asyncio.wait_for(store.get(req.order_id),manifest['timeout_ms']/1000)
                if not valid_snapshot(s): reason='feature_missing_or_invalid'
            except TimeoutError: reason='feature_timeout'
            except Exception: reason='feature_unavailable'
            if reason:
                p=manifest['fallback_hours']; r=manifest['fallback_radius']; source='fallback'
            else:
                a=feature_vector(req.distance_km,s); r=manifest['radius']; source='model'
                p=float(fast_predict(model,a)) if manifest['runtime']=='fast' else float(np.clip(model.predict(a.reshape(1,-1))[0],1,168))
            return {'order_id':req.order_id,'version':manifest['version'],'hours':p,'lo':max(1,p-r),'hi':min(168,p+r),'degraded':reason is not None,'reason':reason,'source':source,'handler_ms':(time.perf_counter()-start)*1000}
    return app
