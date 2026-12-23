from common import *
from zipfile import ZipFile
PRED=BASE/'release'
def phase_manifest():
    ix={(r['病例'],int(r['入选相位_ms'])):r for r in table(ARCH/'流场与网格校验.csv') if r['入选相位_ms'] and r['病例'] in NAMES}
    check(len(ix)==240,'frame count')
    manifest=[]
    for n in NAMES:
        rr=sorted(phase_rows(n),key=lambda r:float(r['phase_s']))
        check(len(rr)==40)
        paths=set()
        for j,r in enumerate(rr):
            ms=round(float(r['phase_s'])*1000)
            check(ms==20*(1+j) and np.isclose(ms/1000,float(r['phase_s'])))
            step=int(r['step'])
            check((step-1)%400+1==ms//2 and abs(float(r['flow_time_s'])-step*.002)<2e-7,n)
            dst=inputs(n)/'frames'/f'step_{step:04d}.dat.h5'
            paths.add(dst)
            a=ix[n,ms];check(dst==Path(a['当前绝对路径'])==Path(r['file']),'path')
            st=dst.stat()
            check(st.st_size==int(r['bytes'])==int(a['字节数']) and st.st_mtime_ns==int(a['归档mtime_ns']),'archived file stat '+str(dst))
            manifest.append(dict(case=n,phase_ms=ms,step=step,window_ms=round(1000*float(r['window_phase_s'])),path=dst.as_posix(),bytes=st.st_size,mtime=st.st_mtime_ns,archived_sha256=a['SHA256']))
        check(len(paths)==40)
    return manifest
def seal():
    recipe=register();lock=obj(BASE/'pin.json')['lock']
    check(lock['protocol']==digest(BASE/'protocol.md') and lock['source']==digest(CURRENT))
    check(not (BASE/'seal.json').exists())
    cases={}
    for n in NAMES:
        d=PRED/n;z=REG/n;test=obj(d/'finished.json')
        check(test['files']==sha_files(d,test['files']),n)
        check(test['source']==digest(BASE/'release.py'),n+' source')
        check(test['weights']==lock['weights'] and test['protocol']==lock['protocol'])
        meta=obj(d/'run.json');qc=obj(z/'qc.json')
        check(meta['case']==n==qc['case'] and meta['weights']==lock['weights'])
        check(meta['velocity_sha256']==test['files']['velocity.npz'])
        check(qc['geometry_digest']==digest(d/'geometry.npz'))
        check(qc['source']==sha_files(BASE,qc['source']))
        check(meta['inputs']['centerline_sha256']==digest(inputs(n)/'qc/centerline.npz'))
        check(meta['inputs']['mesh_sha256']==digest(CACHE/n/obj(CACHE/n/'qc/preflight.json')['mesh']))
        native=meta['anatomical']
        with np.load(d/'velocity.npz') as ps:
            ids=ps['native_index_zero_based']
            check(len(ids)==native==qc['cells'] and np.all(np.diff(ids)>0) and ids.min()>=0 and ids.max()<meta['cells'])
            check(hashlib.sha256(ids.data).hexdigest()==qc['idx_hash'])
            check(np.array_equal(ps['phase_ms'],np.arange(20,801,20)))
            y=ps['velocity_m_s']
            check(np.isfinite(y).all() and y.shape==(40,native,3))
        u=np.load(d/'cycle.npy',mmap_mode='r')
        check(np.isfinite(u).all() and u.shape==y.shape)
        reg=sha_files(z,['masks.npz','cuts.npz','qc.json'])
        with np.load(z/'masks.npz') as a:
            check(np.all((a['node']>=0)==(a['kind']==0)))
            check(np.all(a['tip']<=(a['kind']==0)))
        cases[n]=dict(pred=test['files'],regions=reg,finished=digest(d/'finished.json'),anatomical=native,total=meta['cells'])
        print(n,native,'sealed inputs OK',flush=True)
    ref=recipe['reference']
    with ZipFile(PRED/'IS0017/velocity.npz') as f, f.open('velocity_m_s.npy') as v:
        actual=hashlib.file_digest(v,'sha256').hexdigest()
    control=obj(BASE/'control.json')
    check(control['selected_npy']==actual and control['exact_reference'] and actual==ref['velocity_npy_sha256'],'IS0017 reference')
    write_csv(BASE/'frames.csv',phase_manifest())
    put(BASE/'seal.json',dict(at=stamp(),cases=cases,protocol=digest(BASE/'protocol.md'),
        frames=digest(BASE/'frames.csv'),weights=lock['weights'],code=digest(CURRENT),control=digest(BASE/'control.json'),
        scripts=sha_files(BASE,['common.py','seal.py','generate.py','release.py','regions.py','cuts.py'])))
    print(stamp(),'seal',digest(BASE/'seal.json'),flush=True)
if __name__=='__main__':seal()
