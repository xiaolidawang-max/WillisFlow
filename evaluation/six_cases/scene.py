"""Fix views purely from geometry and inlet signals, independent of CFD or errors."""
from common import *
from scipy.spatial import cKDTree
REL=BASE/'release'
VIZ=BASE/'figures'
TRUTH=CACHE/'velocity'
def unit(x):return x/np.linalg.norm(x)
def pose(n,j=None):
    d=REL/n;g=dict(np.load(d/'geometry.npz'))
    info=obj(REG/n/'qc.json')
    m=dict(np.load(REG/n/'masks.npz'));t=int(m['peak'])
    # Largest smaller outward daughter flow at the PhysCal peak, before any label access.
    def incident(node):
        b,s=np.where(g['end_nodes']==node)
        return b,s,g['Q'][t,b]*(1-2*s)
    def balanced(node):
        q=incident(node)[-1];q=q[q>0]
        return min(q) if len(q)==2 else -1
    if j is None:j=max([r['node'] for r in info['nodes']],key=balanced)
    b,s,flow=incident(j)
    z=g['graph_nodes_m'][j]
    r=next(i['radius_mm'] for i in info['nodes'] if i['node']==j)/1000
    rays=[]
    for i,side in zip(b,s):
        ix=np.flatnonzero(g['pt_branch']==i)
        dist=np.abs(g['s_frac_pt'][ix]-side)*g['arc_len_b'][i]
        rays.append(unit(g['points_m'][ix[np.argmin(abs(dist-2*r))]]-z))
    ray=np.array(rays)
    _,_,vh=np.linalg.svd(ray)
    normal=vh[-1]
    up=-ray[np.argmax(abs(flow))]
    y=unit(up-normal*(normal@up))
    x=unit(np.cross(y,normal))
    if np.dot(x,[.96,.24,.15])<0:x=-x
    rot=np.stack((x,y,np.cross(x,y)))
    return d,g,m,t,int(j),z,float(r),rot
def plane(n,j=None):
    d,g,m,t,j,z,r,rot=pose(n,j)
    with np.load(d/'velocity.npz') as data:
        xyz=data['cell_xyz_m'];v=data['cell_vol_m3']
    x=(xyz-z)@rot.T/r
    bound=2.75
    valid=np.flatnonzero((abs(x[:,2])<.65)&(np.max(abs(x[:,:2]),axis=1)<bound+.5))
    tree=cKDTree(x[valid])
    a=np.linspace(-bound,bound,470)
    I,J=np.meshgrid(a,a)
    p=np.stack((I,J,I*0),axis=-1)
    D,ix=tree.query(p,k=4,workers=3);idx=valid[ix]
    vis=D[...,0] < 1.02*np.cbrt(v[idx[...,0]])/r
    # Remove detached vessels in the plane, keeping the plane component through the junction.
    from scipy.ndimage import label,binary_fill_holes
    cc,_=label(vis);mid=len(a)//2
    check(cc[mid,mid]>0)
    vis=binary_fill_holes(cc==cc[mid,mid])
    weights=1/(D+1.e-6)**2
    weights/=weights.sum(-1,keepdims=True)
    return d,g,m,t,j,z,r,rot,idx,weights,I,J,vis
