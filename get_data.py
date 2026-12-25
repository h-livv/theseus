"""Downloads the brain wiring used by Shiu et al. (FlyWire version 630, about 90 MB) and checks it. usage: python get_data.py"""
import hashlib,urllib.request
from pathlib import Path
URL='https://raw.githubusercontent.com/philshiu/Drosophila_brain_model/91bdd1e7dcf193f3e7ca5a8933497fcef63b7960/'; D=Path(__file__).resolve().parent/'data/brain'
FILES={'completeness_630.csv':('2023_03_23_completeness_630_final.csv','e6b71e17671a9bdb05f55e4bc6774640a1418cb7a05125e0fc994ad40f9bfdfb'),'connectivity_630.parquet':('2023_03_23_connectivity_630_final.parquet','94db8c650533bc36ffa3223f2e62325d5648b8d6bd31c3a4e1c804628c7557b3')}
D.mkdir(parents=True,exist_ok=True)
for name,(remote,sha) in FILES.items():
    f=D/name
    if not f.exists(): print('downloading',name,flush=True); urllib.request.urlretrieve(URL+remote,str(f)+'.part'); Path(str(f)+'.part').rename(f)
    if hashlib.sha256(f.read_bytes()).hexdigest()!=sha: raise SystemExit(f'{name} is damaged or has changed: delete it and try again')
    print(name,'ok')
