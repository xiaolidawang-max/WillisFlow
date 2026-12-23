"""Post-seal extraction of selected velocity fields only. No model imports."""
from common import *
from concurrent.futures import ProcessPoolExecutor,as_completed
import h5py
ROOT=CACHE/'velocity'
IDS={}
def field(f,component,count,ids):
    group=f['results/1/phase-1/cells/SV_'+component]
    at=0;x=np.empty(count,'f4')
    for ds in sorted(group.values(),key=lambda z:int(np.asarray(z.attrs['minId']).flat[0])):
        lo=int(np.asarray(ds.attrs['minId']).flat[0])-1
        hi=int(np.asarray(ds.attrs['maxId']).flat[0])
        if lo>=count:continue
        check(lo==at and len(ds)==hi-lo and np.dtype(ds.dtype).kind=='f','array bounds')
        at=min(count,hi)
        x[lo:at]=ds[:at-lo].reshape(-1)
    check(at==count and np.isfinite(x).all(),component+' field')
    return x[ids]

def job(row):
    start=time.monotonic();n=row['case'];t=int(row['phase_ms'])//20-1
    check(n in NAMES and 0<=t<40)
    p=Path(row['path'])
    check(p.parent==inputs(n)/'frames' and p.name==f"step_{int(row['step']):04d}.dat.h5")
    target=ROOT/n/f'{t:02}.npy';mark=target.with_suffix('.json')
    def verify():
        st=p.stat()
        check(st.st_size==int(row['bytes']) and st.st_mtime_ns==int(row['mtime']),p)
    verify()
    if mark.exists():
        record=obj(mark)
        check(record['sha256']==digest(target) and record['file']==row['archived_sha256'])
        return record
    if n not in IDS:
        d=BASE/'release'/n
        with np.load(d/'velocity.npz') as z:
            IDS[n]=obj(d/'run.json')['cells'],z['native_index_zero_based']
    count,ids=IDS[n]
    with h5py.File(p,'r') as f:
        y=np.stack([field(f,c,count,ids) for c in 'UVW'],axis=-1)
    verify()
    check(y.shape==(len(ids),3) and np.isfinite(y).all(),'velocity shape')
    np.save(target,y,allow_pickle=False)
    r=dict(case=n,phase_ms=(t+1)*20,step=int(row['step']),cells=len(ids),file=row['archived_sha256'],
         sha256=digest(target),seconds=round(time.monotonic()-start,3))
    put(mark,r)
    return r

def main():
    seal=verify_seal();check(seal['frames']==digest(BASE/'frames.csv'))
    order=['IS0017','CT064','CT015','CT027','CT029','CT040']
    phases={n:obj(REG/n/'qc.json')['peak_ms'] for n in order}
    for n,s in seal['cases'].items():
        (ROOT/n).mkdir(parents=True,exist_ok=True)
        check(s['pred']==sha_files(BASE/'release'/n,s['pred']) and s['regions']==sha_files(REG/n,s['regions']),n)
    def rank(row):
        n=row['case'];t=int(row['phase_ms']);off=(t-phases[n])%800
        return (0 if off==0 else 1 if off==60 else 2,order.index(n),t)
    rows=sorted(table(BASE/'frames.csv'),key=rank)
    check(len(rows)==240)
    print(stamp(),'sealed reads start',digest(BASE/'seal.json'),flush=True)
    start=time.monotonic();done=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        todo={pool.submit(job,row):row for row in rows}
        for k,fut in enumerate(as_completed(todo),1):
            try:record=fut.result()
            except Exception as e:
                print('failed',todo[fut],str(e),flush=True)
                raise
            done.append(record)
            if k<15 or k%10==0:print(stamp(),k,record['case'],record['phase_ms'],record['seconds'],'elapsed',round(time.monotonic()-start,1),flush=True)
    check(len(done)==len(set((r['case'],r['phase_ms']) for r in done))==240)
    write_csv(BASE/'extraction.csv',sorted(done,key=lambda a:(a['case'],a['phase_ms'])))
    print(stamp(),'240 frames complete',flush=True)
if __name__=='__main__':main()
