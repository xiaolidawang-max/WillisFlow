from common import *
from cuts import Cuts,norm
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d

def smoothbranch(h,b):
    ids=np.flatnonzero(h['pt_branch']==b)
    ids=ids[np.argsort(h['s_frac_pt'][ids])]
    s=h['s_frac_pt'][ids]*h['arc_len_b'][b]
    x=h['points_m'][ids];r=h['radius_m'][ids]
    check(np.allclose(x[[0,-1]],h['graph_nodes_m'][h['end_nodes'][b]],atol=3e-5),'endpoint orientation '+str(b))
    check(s[-1]>0 and min(r)>0 and len(x)>=2)
    u=np.linspace(0,s[-1],max(10,int(np.ceil(s[-1]/.00009))+1))
    y=np.stack([np.interp(u,s,a) for a in x.T],axis=1)
    rad=np.interp(u,s,r)
    def at(a):return np.stack([np.interp(a,u,j) for j in y.T],axis=-1)
    tang=at(u+.65*rad)-at(u-.65*rad)
    tang/=np.maximum(norm(tang)[:,None],1e-15)
    def vec(a):
        q=np.stack([np.interp(a,u,j) for j in tang.T],axis=-1)
        return q/np.maximum(norm(q)[:,None],1e-15)
    turn=np.degrees(np.arccos(np.clip((vec(u+rad)*vec(u-rad)).sum(1),-1,1)))
    return dict(y=y,r=rad,s=u,t=tang,turn=turn,ends=h['end_nodes'][b],b=b)

def make(n):
    print(stamp(),'geometry',n,flush=True)
    folder=PRED/n
    h=dict(np.load(folder/'geometry.npz',allow_pickle=False))
    with np.load(folder/'velocity.npz') as z:
        x=z['cell_xyz_m'];ids=z['native_index_zero_based'];v=z['cell_vol_m3']
        check(np.array_equal(z['phase_ms'],np.arange(20,801,20)))
    m=Cuts(n,ids,x)
    nn=len(v);g=h['graph_nodes_m'];deg=h['node_deg'].astype(int)
    edges=h['end_nodes'].astype(int)
    branches=[smoothbranch(h,b) for b in range(len(edges))]
    R=np.asarray([np.median([b['r'][0 if j==b['ends'][0] else -1] for b in branches if j in b['ends']]) for j in range(len(g))])
    center=np.concatenate([b['y'] for b in branches])
    near=cKDTree(center).query(x,workers=3)[1]
    turn=np.concatenate([b['turn'] for b in branches])[near]
    arm=np.concatenate([np.full(len(b['s']),b['b'],dtype='i2') for b in branches])[near]
    dmin=np.full(nn,np.inf);node=np.full(nn,-1,dtype='i2')
    core=np.zeros(nn,bool);tight=core.copy();main=core.copy();wide=core.copy();tip=core.copy()
    info=[]
    for j in np.flatnonzero(deg>=3):
        z=g[j];r=R[j]
        radial,seed=m.tree.query(z)
        check(radial < 0.8*r,'junction outside lumen '+n+' '+str(j))
        rings=[]
        for k,mk in [(1.,core),(1.5,tight),(2.,main),(2.5,wide)]:
            ii=np.asarray(m.tree.query_ball_point(z,k*r))
            _,lab=connected_components(m.graph[ii,:][:,ii],directed=False)
            keep=ii[lab==lab[np.flatnonzero(ii==seed)[0]]]
            mk[keep]=True;rings.append(int(len(keep)))
            if k==2:
                rr=norm(x[keep]-z)/r
                update=rr<dmin[keep]
                node[keep[update]]=j;dmin[keep[update]]=rr[update]
        info.append(dict(node=int(j),degree=int(deg[j]),radius_mm=float(1e3*r),ring_counts=rings,seed_distance_R=float(radial/r)))
    check(np.all(core<=tight) and np.all(tight<=main) and np.all(main<=wide))
    for j in np.flatnonzero(deg>=3):
        r=R[j];z=g[j]
        # A near-wall divider proxy. Pick the two like-signed arms by
        # mean 1D flux. Do not force a local axis on the junction field.
        ids_here=np.flatnonzero((node==j)&(h['dw']<=.25*r))
        if not len(ids_here):continue
        arms=np.flatnonzero((edges==j).any(1))
        flow=h['Q'][:,arms].mean(0)*np.where(edges[arms,0]==j,1.,-1.)
        pair=arms[flow>0] if np.count_nonzero(flow>0)==2 else arms[flow<0]
        if len(pair)!=2:continue
        ok=np.ones(len(ids_here),bool)
        pos=x[ids_here]-z;dist=[]
        for a in pair:
            b=branches[a]
            s=b['s'] if b['ends'][0]==j else b['s'][-1]-b['s']
            q=b['y'][np.argmin(abs(s-1.45*r))]-z
            ok&=(pos@(q/norm(q)))>.05*r
            sub=(s>=min(.55*r,.35*s.max()))&(s<=3.5*r)
            if not sub.any():ok[:]=False;dist.append(np.zeros(len(ok)));continue
            D,I=cKDTree(b['y'][sub]).query(x[ids_here])
            dist.append(D/b['r'][sub][I])
        ok&=np.abs(dist[0]-dist[1])<=.40
        tip[ids_here[ok]]=True
    kind=np.where(main,0,np.where(turn<10,1,2)).astype('i1')
    check(set(kind)=={0,1,2})
    sec=[];slabs={};branch_log=[]
    for b in branches:
        a=b['b'];s=b['s'];end=b['ends']
        _,closest=m.tree.query(b['y'])
        dd=norm(x[closest]-b['y'])
        native=np.flatnonzero(dd<np.minimum(.4*b['r'],.00040))
        msg='缺少穿过解剖区的中心线'
        if len(native):
            mid=(s[native[0]]+s[native[-1]])/2
            k=native[np.argmin(abs(s[native]-mid))]
            clear=min([l/R[j] for l,j in zip([s[k],s[-1]-s[k]],end) if deg[j]>=3]+[100.])
            if clear<1.5:msg='距分岔不足 1.5R'
            else:
                res,msg=m.section(b['y'][k],b['t'][k],b['r'][k])
                if res is not None:
                    sec.append(a)
                    for fld,arr in res.items():slabs[f'{a}_{fld}']=arr
        row=dict(branch=a,start=int(end[0]),end=int(end[1]),decision=msg)
        if len(native):row.update(distance_R=float(clear),s_frac=float(s[k]/s[-1]))
        if a in sec:row.update(cells=int(len(res['ids'])),area_mm2=float(1e6*res['area'].sum()),area_ratio=res['ratio'],closure_m=res['closure'])
        branch_log.append(row)
    flux=h['flux'][:,:3].sum(1)
    peak=int(np.argmax(flux))
    phase=np.where(np.roll(flux,-1)>np.roll(flux,1),0,2).astype('i1')
    phase[(peak+np.arange(-1,2))%40]=1
    post=(peak+np.arange(1,4))%40
    check(flux.mean()>0 and 0<len(sec)<=len(edges) and np.all(v>0))
    print(n,'N',nn,'J',len(info),'cells',np.bincount(kind),'ridge',tip.sum(),'sections',len(sec),'/',len(edges),'peak',20*(peak+1),flush=True)
    z=REG/n;z.mkdir(parents=True,exist_ok=True)
    np.savez(z/'masks.npz',kind=kind,node=node,turn=turn.astype('f4'),arm=arm,
        core=core,tight=tight,wide=wide,tip=tip,phase=phase,post=post,flux=flux,peak=peak)
    np.savez(z/'cuts.npz',valid=np.array(sec),**slabs)
    put(z/'qc.json',dict(at=stamp(),case=n,cells=nn,mm3=float(1e9*v.sum()),peak_ms=20*(peak+1),
        nodes=info,sections=branch_log,source=sha_files(BASE,['regions.py','cuts.py']),
        idx_hash=hashlib.sha256(ids.data).hexdigest(),geometry_digest=digest(folder/'geometry.npz')))

if __name__=='__main__':
    for n in sys.argv[1:] or ('IS0017','CT064','CT015','CT027','CT029','CT040'):
        check(n in NAMES)
        if (REG/n/'qc.json').exists():continue
        while not (PRED/n/'finished.json').exists():time.sleep(3)
        make(n)
