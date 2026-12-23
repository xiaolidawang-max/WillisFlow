"""Run stock inference with a read-only capture of the deployed native prior."""
from common import *
import shutil,tempfile,inspect
from time import monotonic
sys.path.insert(0,str(CODE))
import torch
from WillisFlow import predict as pred
from WillisFlow.case import verify_weights,read_case,load_mesh,save_prediction,HASHES
from WillisFlow.physics.physcal import solve

def stage(n):
    s=inputs(n);dst=CACHE/n
    meta=obj(s/'qc/preflight.json')
    fields=['qc/'+x for x in ('preflight.json','input.json','identity.json','centerline.npz','offline.json')]
    if n=='CT064':fields.append('qc/centerline_at_export.npz')
    fields+=[meta['mesh'],n+'.vtp']
    for name in fields:
        p=dst/name;source=s/name
        p.parent.mkdir(parents=True,exist_ok=True)
        if p.exists() and p.stat().st_size==source.stat().st_size:
            if name==meta['mesh'] and digest(p)==meta['mesh_sha256']:continue
        shutil.copyfile(source,p)
    return dst

def snapshot(n,recipe):
    folder=PRED/n
    if (folder/'finished.json').exists():
        record=obj(folder/'finished.json')
        check(record['files']==sha_files(folder,record['files']));print('verified',n);return
    check(not folder.exists(),'已有未完成结果 '+n)
    print(stamp(),n,'staging',flush=True)
    t=monotonic();case=read_case(stage(n))
    check(case.name==n)
    verify_weights()
    torch.set_num_threads(3)
    mesh=load_mesh(case,MESH_PY)
    d=pred.Patient(case,mesh)
    h,w=solve(case.line,case.front,case.areas)
    t1=monotonic()
    print(stamp(),n,'input + mesh OK',len(d.ids),'cells',round(t1-t,2),'s',flush=True)
    captured=[]
    original=pred.windows.baseline
    def record(x):
        out=original(x)
        if sys._getframe(1).f_code.co_name=='infer':
            check(out.device.type=='cpu')
            captured.append(out.detach().clone())
        return out
    check(pred.windows.LATE==0.5)
    with pred.gpu_slot():
        wait=monotonic()-t1
        check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'CUDA/BF16')
        torch.set_float32_matmul_precision('highest')
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.allow_tf32=False
        torch.cuda.reset_peak_memory_stats()
        pred.windows.baseline=record
        try:
            y=pred.infer(d)
        finally:
            pred.windows.baseline=original
        end=monotonic()
        check(sum(len(c) for c in captured)==len(d.ids),'native priors')
        with torch.inference_mode():
            B=d.B.cuda()
            u=np.empty_like(y);start=0
            for c in captured:
                u[:,start:start+len(c)]=torch.einsum('tk,nkc->tnc',B,c.cuda()).cpu().numpy()
                start+=len(c)
        peak=torch.cuda.max_memory_allocated()/1024**3
    check(np.isfinite(u).all() and np.isfinite(y).all() and y.shape==u.shape==(40,len(d.ids),3))
    check(np.array_equal(np.flatnonzero(mesh['anat_cell']),d.ids))
    stats=dict(pipeline=['PhysCal 1D','CycleNet','RotorNet'],windows=len(d.mat),anchor_seed=d.seed,
        max_port_imbalance_rel=d.imbalance,queue_s=wait,compute_s=end-t-wait,torch=str(torch.__version__),
        mesh_input_s=t1-t,infer_s=end-t1-wait,peak_allocated_GiB=peak,device=torch.cuda.get_device_name(0))
    print(stamp(),n,'native pair ready',y.shape,stats['compute_s'],flush=True)
    with tempfile.TemporaryDirectory(dir=PRED) as tmp:
        dest=Path(tmp)/n
        save_prediction(dest,case,mesh,y,stats)
        np.save(dest/'cycle.npy',u,allow_pickle=False)
        keys=['points_m','graph_nodes_m','node_deg','pt_branch','radius_m','s_frac_pt','arc_len_b','tangents','end_nodes']
        np.savez(dest/'geometry.npz',**{k:np.asarray(h[k]) for k in keys},
            Q=w['Q'].cpu().numpy(),flux=w['q_tgt9_64'].cpu().numpy(),dw=mesh['cell_dw_m'][d.ids])
        if n=='IS0017':
            ref=recipe['reference']
            check(case.hashes==ref['inputs'] and list(y.shape)==ref['shape'],'IS0017 inputs')
            z=dest/'velocity.npz'
            from zipfile import ZipFile
            with ZipFile(z) as f, f.open('velocity_m_s.npy') as fp:
                npy=hashlib.file_digest(fp,'sha256').hexdigest()
            comp=dict(npy=npy,raw=hashlib.sha256(y.data).hexdigest(),
                native=hashlib.sha256(d.ids.astype('i8').data).hexdigest(),reference=ref,
                historic=obj(RUNS/'WillisFlow/verify_20261222/recheck/IS0017/run.json')['velocity_sha256'],
                current=digest(z))
            print('IS0017 checks',comp['npy']==ref['velocity_npy_sha256'],comp['current']==comp['historic'],comp['native']==ref['native_index_int64_sha256'],flush=True)
            put(dest/'refcheck.json',comp)
        files=sha_files(dest,sorted(p.name for p in dest.iterdir()))
        put(dest/'finished.json',dict(at=stamp(),files=files,source=digest(__file__),
            wall_s=monotonic()-t,protocol=digest(BASE/'protocol.md'),weights=HASHES))
        dest.rename(folder)
    print(stamp(),n,'OK',round(monotonic()-t,1),'s',flush=True)

if __name__=='__main__':
    recipe=register();PRED.mkdir(exist_ok=True)
    pin=BASE/'pin.json'
    spec=dict(protocol=digest(BASE/'protocol.md'),source=digest(CURRENT),weights=HASHES,groups=recipe['split']['validation'])
    if not pin.exists():put(pin,dict(at=stamp(),lock=spec))
    check(obj(pin)['lock']==spec)
    for n in sys.argv[1:] or ('IS0017','CT064','CT015','CT027','CT029','CT040'):
        check(n in NAMES)
        snapshot(n,recipe)
        import gc
        gc.collect()
        torch.cuda.empty_cache()
