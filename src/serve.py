import argparse,json
from pathlib import Path
import uvicorn
from data.generate import generate
from src.features import assemble
from src.service import Store,create_app

def main():
    p=argparse.ArgumentParser(); p.add_argument('--version',choices=['v1','v2','v3'],default='v1'); p.add_argument('--port',type=int,default=8000); args=p.parse_args()
    root=Path(__file__).resolve().parents[1]; cfg=json.loads((root/'reports/effective_config.json').read_text()); frame=assemble(*generate(cfg)); records={int(o.order_id):{'warehouse_load':float(o.warehouse_load),'rain':float(o.rain)} for o in frame.itertuples()}
    uvicorn.run(create_app(root/'artifacts'/args.version,Store(records)),host='127.0.0.1',port=args.port)
if __name__=='__main__': main()
