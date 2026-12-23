"""仅验证组。索引和求解前资料与真值读取分开。"""
import os,sys,time,hashlib,json,csv
from pathlib import Path
from collections import Counter
import numpy as np
BASE=Path(__file__).resolve().parent
RUNS=Path('Z:/willis/cfd_runs')
ARCH=RUNS/'CFD82_20261222'
CODE=RUNS.parent/'code'
CURRENT=RUNS/'中心线兼容_20261222/当前框架_SHA256.txt'
PRED=BASE/'pred'
REG=BASE/'regions'
SCO=BASE/'results'
CACHE=BASE/'work'
MESH_PY=Path('D:/software/anaconda/envs/L/python.exe')
NAMES=('CT015','CT027','CT029','CT040','CT064','IS0017')
def check(c,s='inconsistent input'):
    if not c:raise ValueError(s)
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def obj(p):return json.loads(Path(p).read_bytes())
def stamp():return time.strftime('%Y-%m-%dT%H:%M:%S%z')
def table(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def put(p,data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8') as f:json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)
def write_csv(p,data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def register():
    recipe=obj(CODE/'WillisFlow/weights/recipe.json')
    check(tuple(recipe['split']['validation'])==NAMES)
    for k in ['train','public','private']:check(not set(recipe['split'][k]).intersection(NAMES))
    paths=[line.split('  ',1) for line in CURRENT.read_text(encoding='utf-8-sig').splitlines()]
    check(len(paths)==34 and all(digest(p)==k for k,p in paths),'code/weight digest')
    af=obj(ARCH/'核验完成.json')['files']
    for path in ['病例索引.csv','流场与网格校验.csv']:check(digest(ARCH/path)==af[path],path)
    return recipe
def inputs(n):
    check(n in NAMES)
    return RUNS/'Public62_20261214'/n
def sha_files(parent,files):return {str(k):digest(parent/k) for k in files}
def phase_rows(n):
    return table(inputs(n)/'cycles/data/selected_frames_by_phase.csv')
def verify_seal():
    p=BASE/'seal.json';check(p.is_file(),'先封存全部六例')
    data=obj(p);check(data['protocol']==digest(BASE/'protocol.md') and list(data['cases'])==list(NAMES),'seal')
    return data
