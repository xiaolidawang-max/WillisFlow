"""Sections of connected polyhedral lumina. SI units; piecewise-constant cell fields."""
from common import *
import h5py
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

def dot(a,b):return np.einsum('ij,ij->i',a,b)
norm=lambda a:np.linalg.norm(a,axis=-1)
def unpack(ds,total):
    v=np.full(total,-1,dtype='i4');i=int(np.asarray(ds.attrs['minId']).flat[0])-1
    v[i:i+len(ds)]=ds[:].reshape(-1).astype('i4')-1
    return v

class Cuts:
    def __init__(self,n,ids,xyz):
        m=obj(CACHE/n/'qc/preflight.json'); self.ncell=m['cells']
        with h5py.File(CACHE/n/m['mesh'],'r') as f:
            mesh=f['meshes/1'];nf=m['faces']
            self.pts=next(iter(mesh['nodes/coords'].values()))[:].astype('f8')
            faces=mesh['faces/nodes/1']
            self.count=faces['nnodes'][:].astype('i4')
            self.vi=faces['nodes'][:].astype('i4')-1
            self.off=np.r_[0,self.count.cumsum()]
            self.o=unpack(mesh['faces/c0/1'],nf)
            self.v=unpack(mesh['faces/c1/1'],nf)
        self.ids=ids;self.idx=np.full(self.ncell,-1,'i4');self.idx[ids]=np.arange(len(ids))
        self.xyz=xyz;self.tree=cKDTree(xyz)
        check(self.o.min()>=0 and len(self.vi)==self.off[-1] and self.pts.shape[1]==3)
        self.own=self.idx[self.o];self.nbr=np.where(self.v>=0,self.idx[self.v],-1)
        internal=(self.own>=0)&(self.nbr>=0)
        i=self.own[internal];j=self.nbr[internal]
        self.graph=csr_matrix((np.ones(len(i),'i1'),(i,j)),shape=(len(ids),len(ids)))
        self.graph=self.graph+self.graph.T

    def section(self,x,t,r):
        # Reconstruct each mesh face as triangles about its centroid, intersect
        # it with the plane, then accumulate oriented boundary integrals.
        rad=max(4.5*r,.002)
        ii=np.asarray(self.tree.query_ball_point(x,rad),dtype='i4')
        ii=ii[np.abs((self.xyz[ii]-x)@t)<max(.00085,r)]
        if len(ii)<3:return None,'附近解剖单元不足'
        chosen=np.zeros(self.ncell+1,bool);chosen[self.ids[ii]]=True
        f=np.flatnonzero(chosen[self.o] | chosen[self.v])
        cnt=self.count[f];beg=np.r_[0,cnt.cumsum()[:-1]]
        group=np.repeat(np.arange(len(f)),cnt)
        j=np.arange(len(group))-beg[group];base=self.off[f][group]
        p=self.pts[self.vi[base+j]]-x
        z=p@t
        both=(np.minimum.reduceat(z,beg)<=0)&(np.maximum.reduceat(z,beg)>0)
        if not both.any():return None,'无相交面'
        sel=both[group]
        a=(np.add.reduceat(p,beg,axis=0)/cnt[:,None])[group[sel]]
        b=p[sel]
        c=self.pts[self.vi[base[sel]+(j[sel]+1)%cnt[group[sel]]]]-x
        ff=f[group[sel]]
        tri=np.stack((a,b,c),axis=1);z=tri@t
        ok=(z.min(1)<=0)&(z.max(1)>0)
        tri=tri[ok];z=z[ok];ff=ff[ok]
        pos=z>0
        ii,jj=np.nonzero(pos!=np.roll(pos,-1,axis=1));kk=(jj+1)%3
        q=tri[ii,jj]+(tri[ii,kk]-tri[ii,jj])*(z[ii,jj]/(z[ii,jj]-z[ii,kk]))[:,None]
        s,e=q[0::2],q[1::2]
        # Determine outward orientation from adjacent cell centroids, independent
        # of Fluent's face ordering, including cells adjacent to the anatomy cut.
        oo=self.own[ff]; vv=self.nbr[ff]
        jj=np.where(oo>=0,oo,vv);check(jj.min()>=0)
        normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        d=tri[:,0]-(self.xyz[jj]-x)
        sign=np.sign(dot(d,normal))*np.where(oo>=0,1.,-1.)
        sign*=np.sign(dot(np.cross(t,normal),e-s))
        delta=(e-s)*sign[:,None]
        area=.5*(np.cross(s,e)@t)*sign
        # Signed winding of each cell around the origin picks the lumen
        # through the branch center, not an adjacent artery.
        angle=np.arctan2(np.cross(s,e)@t,dot(s,e))*sign
        cells,inv=np.unique(np.r_[oo,vv],return_inverse=True)
        n=len(cells)
        def accum(v):return np.bincount(inv,np.r_[v,-v],minlength=n)
        ar=accum(area);wind=accum(angle)
        gap=norm(np.stack([accum(d0) for d0 in delta.T],axis=1))
        seed=np.flatnonzero((cells>=0)&(wind>np.pi))
        if len(seed)!=1:return None,'中心线不在唯一截面内'
        left,right=np.split(inv,2)
        internal=(oo>=0)&(vv>=0)&(norm(delta)>1e-12)
        adj=csr_matrix((np.ones(internal.sum()),(left[internal],right[internal])),shape=(n,n))
        _,lab=connected_components(adj,directed=False)
        inside=lab==lab[seed[0]]
        boundary=(self.v[ff]>=0)&((oo<0)|(vv<0))&(inside[left]|inside[right])
        if boundary.any():return None,'截面穿过解剖裁剪边界'
        if np.max(gap[inside])>2e-8 or np.min(ar[inside])< -1e-14:return None,'交线未闭合'
        ii=inside&(ar>1e-18);ids=cells[ii];w=ar[ii]
        if len(ids)<12:return None,'截面单元不足'
        if norm(self.xyz[ids]-x).max()>3.7*r:return None,'横截面延伸过长'
        ratio=w.sum()/(np.pi*r*r)
        if not 0.45<=ratio<=2.2:return None,'截面面积与半径不符'
        return dict(ids=ids,area=w,norm=t,x=x,ratio=float(ratio),closure=float(np.max(gap[inside]))),'纳入'
