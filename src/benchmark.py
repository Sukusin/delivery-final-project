"""Loopback HTTP, fixed offered rate, latency from scheduled arrival to full HTTP response."""
import concurrent.futures as cf
import socket,threading,time,tracemalloc
import httpx,uvicorn
import numpy as np
from src.service import create_app,Store
from src.train import fast_predict,x,predict
from fastapi.testclient import TestClient

def benchmark(path,records,requests,cfg):
    app=create_app(path,Store(records),cfg['service']['max_inflight'])
    sock=socket.socket(); sock.bind(('127.0.0.1',0)); sock.listen(128)
    port=sock.getsockname()[1]; server=uvicorn.Server(uvicorn.Config(app,log_level='error',access_log=False,lifespan='off'))
    thread=threading.Thread(target=server.run,kwargs={'sockets':[sock]},daemon=True); thread.start()
    try:
        until=time.monotonic()+10
        while not server.started:
            if not thread.is_alive() or time.monotonic()>until: raise RuntimeError('server not started')
            time.sleep(.01)
        rows=[]; summary=[]; n=cfg['benchmark']['requests']; qps=cfg['service']['target_qps']
        with httpx.Client(base_url=f'http://127.0.0.1:{port}',timeout=5,limits=httpx.Limits(max_connections=32)) as client, cf.ThreadPoolExecutor(max_workers=32) as pool:
            for rep in range(cfg['benchmark']['repeats']):
                for i in range(cfg['benchmark']['warmup']): client.post('/predict',json=requests[i%len(requests)]).raise_for_status()
                t0=time.perf_counter()+.02
                def call(i,due):
                    st=time.perf_counter()
                    try:
                        res=client.post('/predict',json=requests[i%len(requests)]); ok=res.status_code==200
                        h=res.json().get('handler_ms') if ok else None
                    except httpx.HTTPError: ok=False; h=None
                    end=time.perf_counter()
                    return dict(rep=rep,request=i,ok=ok,latency_ms=(end-due)*1000,http_ms=(end-st)*1000,handler_ms=h,ended=end)
                fut=[]
                for i in range(n):
                    due=t0+i/qps; time.sleep(max(0,due-time.perf_counter())); fut.append(pool.submit(call,i,due))
                batch=[f.result() for f in fut]; elapsed=max(r['ended'] for r in batch)-t0
                lat=[r['latency_ms'] for r in batch]; summary.append(dict(rep=rep,n=n,p50_ms=float(np.median(lat)),p95_ms=float(np.quantile(lat,.95)),errors=sum(not r['ok'] for r in batch),completed_qps=sum(r['ok'] for r in batch)/elapsed,offered_qps=qps))
                for r in batch: r.pop('ended'); rows.append(r)
        # Separate Python allocations diagnostic, not a latency trial or native RSS.
        with TestClient(app) as c:
            tracemalloc.start()
            for req in requests[:20]: c.post('/predict',json=req).raise_for_status()
            _,peak=tracemalloc.get_traced_memory(); tracemalloc.stop()
        return {'runs':summary,'p95_ms':float(np.quantile([r['latency_ms'] for r in rows],.95)),'p50_ms':float(np.median([r['latency_ms'] for r in rows])),'errors':sum(not r['ok'] for r in rows),'python_peak_bytes':peak},rows
    finally:
        server.should_exit=True; thread.join(10); sock.close()

def micro(model,params,frame):
    a=x(frame)[:1]; out={}; raw=[]
    for name,fn in [('sklearn',lambda: model.predict(a)),('fast',lambda:fast_predict(params,a))]:
        for rep in range(3):
            for _ in range(20): fn()
            times=[]
            for _ in range(200):
                t=time.perf_counter_ns(); fn(); times.append((time.perf_counter_ns()-t)/1e6)
            raw.extend({'runtime':name,'rep':rep,'ms':v} for v in times)
        ts=[r['ms'] for r in raw if r['runtime']==name]; out[name]={'p50_ms':float(np.median(ts)),'p95_ms':float(np.quantile(ts,.95))}
    return out,raw
