"""Invoke the packaged CLI in isolated processes. Capture only its native prior."""
import sys, os, time
from pathlib import Path
BASE=Path(__file__).resolve().parent
CODE=Path('Z:/willis/code')
sys.path[:0]=[str(CODE),str(BASE)]
from WillisFlow.__main__ import main
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ.setdefault(key,'1')
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import torch
from WillisFlow.model import load_models
from WillisFlow import predict as pred
from WillisFlow.physics import physcal
from common import *
from zipfile import ZipFile
import tempfile
RELEASE=BASE/'release'

def single(n):
    check(n in NAMES)
    start=time.monotonic()
    captured=[];state={}
    init=pred.Patient.__init__
    def init_tap(d,case,mesh):
        init(d,case,mesh)
        state.update(patient=d,case=case,ready=time.monotonic())
    pred.Patient.__init__=init_tap
    baseline=pred.windows.baseline
    def record(x):
        prior=baseline(x)
        if sys._getframe(1).f_code.co_name=='infer':
            captured.append(prior.detach().clone())
        return prior
    pred.windows.baseline=record
    check(pred.windows.LATE==.5)
    RELEASE.mkdir(exist_ok=True)
    spec=obj(BASE/'pin.json')['lock']
    print(stamp(),n,'CLI release',flush=True)
    with tempfile.TemporaryDirectory(dir=RELEASE) as td:
        dest=Path(td)/n
        sys.argv=['run.py',str(CACHE/n),'--output',str(dest)]
        main()
        run=obj(dest/'run.json');d=state['patient'];case=state['case']
        check(run['case']==n and run['weights']==spec['weights'])
        h,flow=physcal.solve(case.line,case.front,case.areas)
        check(sum(map(len,captured))==len(d.ids))
        with torch.inference_mode():
            B=d.B.cuda()
            u=np.empty((40,len(d.ids),3),'f4')
            start_cell=0
            for a in captured:
                u[:,start_cell:start_cell+len(a)]=torch.einsum('tk,nkc->tnc',B,a.cuda()).cpu().numpy()
                start_cell+=len(a)
        check(np.isfinite(u).all())
        np.save(dest/'cycle.npy',u,allow_pickle=False)
        fields=['points_m','graph_nodes_m','node_deg','pt_branch','radius_m','s_frac_pt','arc_len_b','tangents','end_nodes']
        np.savez(dest/'geometry.npz',**{k:np.asarray(h[k]) for k in fields},Q=flow['Q'].cpu().numpy(),
            flux=flow['q_tgt9_64'].cpu().numpy(),dw=d.wall[d.ids])
        if n=='IS0017':
            ref=obj(CODE/'WillisFlow/weights/recipe.json')['reference']
            with ZipFile(dest/'velocity.npz') as z,z.open('velocity_m_s.npy') as v:
                sig=hashlib.file_digest(v,'sha256').hexdigest()
            frozen=obj(RUNS/'WillisFlow/verify_20261222/recheck/IS0017/run.json')
            exact=sig==ref['velocity_npy_sha256']
            print('reference',exact,sig,run['velocity_sha256'],flush=True)
            check(exact and run['velocity_sha256']==frozen['velocity_sha256'] and run['inputs']==ref['inputs'],'CLI reference')
            check(hashlib.sha256(d.ids.astype('i8').data).hexdigest()==ref['native_index_int64_sha256'])
            check(digest(CACHE/'cli_IS0017/velocity.npz')==run['velocity_sha256'],'untapped CLI')
            control=dict(at=stamp(),exact_reference=exact,selected_npy=sig,reference=ref,
                frozen_npz=frozen['velocity_sha256'],stock_npz=digest(CACHE/'cli_IS0017/velocity.npz'),
                selected_npz=run['velocity_sha256'],configuration='packaged CLI, MKL_THREADING_LAYER=SEQUENTIAL, isolated Python',
                preliminary_npz=obj(PRED/n/'run.json')['velocity_sha256'])
            if not (BASE/'control.json').exists():put(BASE/'control.json',control)
        files=sha_files(dest,sorted(p.name for p in dest.iterdir()))
        put(dest/'finished.json',dict(at=stamp(),files=files,source=digest(__file__),
            wall_s=time.monotonic()-start,weights=run['weights'],protocol=spec['protocol'],mesh_input_s=state['ready']-start,
            peak_allocated_GiB=torch.cuda.max_memory_allocated()/1024**3,device=torch.cuda.get_device_name(0)))
        dest.rename(RELEASE/n)
    print(stamp(),n,'released',round(time.monotonic()-start,1),'s',flush=True)

if __name__=='__main__':
    if len(sys.argv)>1:single(sys.argv[1])
    else:
        import subprocess
        for n in ('IS0017','CT064','CT015','CT027','CT029','CT040'):
            if (RELEASE/n/'finished.json').exists():continue
            while not (PRED/n/'finished.json').exists():time.sleep(3)
            subprocess.run([sys.executable,'-I','-B','-X','utf8','-u',__file__,n],check=True)
