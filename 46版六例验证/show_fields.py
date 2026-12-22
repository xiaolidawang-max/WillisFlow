from scene import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm,colors as col
from matplotlib.ticker import FuncFormatter
font=fm.FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
bold=fm.FontProperties(fname='C:/Windows/Fonts/msyhbd.ttc')
ink='#102e43';sub='#455f70';teal='#087d7a'
cmap=col.LinearSegmentedColormap.from_list('flow',['#151c42','#254789','#1f83aa','#15afa5','#70cd8b','#e6db65','#ff9b44','#d14033'])
def line(fig,x,y,text,size=12,color=ink,strong=False,**kwargs):
    fig.text(x,y,text,fontproperties=bold if strong else font,fontsize=size,color=color,va='center',**kwargs)
def draw(n,truth=False,when=None,j=None):
    VIZ.mkdir(exist_ok=True)
    d,g,m,peak,j,z,r,rot,idx,weights,I,J,vis=plane(n,j)
    t=peak if when is None else when
    sample=lambda field:(field[idx]*weights[...,None]).sum(2)@rot.T
    v1=sample(np.load(d/'cycle.npy',mmap_mode='r')[t])
    with np.load(d/'velocity.npz') as f:v2=sample(f['velocity_m_s'][t])
    fields=[('CycleNet','双快照先验',v1),('RotorNet','最终预测',v2)]
    if truth:
        verify_seal()
        ref=sample(np.load(TRUTH/n/f'{t:02d}.npy',mmap_mode='r'))
        fields+=[('CFD','参考速度',ref)]
    k=len(fields)
    fig=plt.figure(figsize=(5.55*k+.6,7.35),dpi=155,facecolor='white')
    left=.34/(5.55*k+.6)
    line(fig,left,.947,f'{n}   /   分岔 {j:02d}     ·     三维速度场',17,strong=True)
    tag='入口流量峰值' if t==peak else '峰后' if t in m['post'] else '周期相位'
    line(fig,left,.891,f'{tag}  {(t+1)*20} ms     /     局部半径  {r*1000:.2f} mm     /     中心切面',10.5,sub)
    # Ring locator. Project the real centerlines in their first two principal directions.
    pts=g['points_m'];cent=pts.mean(0);_,_,V=np.linalg.svd(pts-cent,full_matrices=False)
    loc=fig.add_axes([.795,.819,.177,.162])
    for bi in range(len(g['end_nodes'])):
        a=np.flatnonzero(g['pt_branch']==bi);a=a[np.argsort(g['s_frac_pt'][a])]
        q=(pts[a]-cent)@V[:2].T
        loc.plot(*q.T,color='#97adba',lw=1.75,solid_capstyle='round')
    loc.scatter(*((z-cent)@V[:2].T),s=68,facecolors='none',edgecolors='#c74928',lw=1.7,zorder=5)
    loc.set_aspect('equal');loc.axis('off')
    limit=2.75
    vmax=max(.6,np.ceil(np.percentile(np.linalg.norm(v2[vis],axis=1),99.9)/.20)*.20)
    from scipy.ndimage import gaussian_filter
    vis=gaussian_filter(vis.astype(float),2.5)>.54
    for i,(title,subtitle,field) in enumerate(fields):
        start=left+i*(1-2*left+.012)/k
        width=(1-2*left+.012)/k-.012
        line(fig,start,.802,title+'   ·   '+subtitle,12,strong=True)
        ax=fig.add_axes([start,.138,width,.631]);ax.set_facecolor('#f1f5f7')
        s=np.linalg.norm(field,axis=-1)
        im=ax.imshow(np.ma.masked_where(~vis,s),origin='lower',extent=(-limit,limit,-limit,limit),vmin=0,vmax=vmax,cmap=cmap,interpolation='bilinear')
        ax.contour(I,J,vis.astype(float),[.5],linewidths=.55,colors='#35576c')
        sl=np.s_[9::21,9::21]
        keep=vis[sl]&(s[sl]>.024)
        a,b=I[sl][keep],J[sl][keep];ux,uy=field[sl][keep,:2].T
        length=np.hypot(ux,uy)
        # Scale projection with one common soft saturation, avoiding overlapping tails.
        factor=.21/np.sqrt(.18**2+length**2)
        ax.quiver(a,b,ux*factor,uy*factor,color='white',edgecolor='#162a4390',linewidth=.34,
                  pivot='mid',angles='xy',scale_units='xy',scale=1,width=.0042,
                  headwidth=3.4,headlength=4.2,minlength=.45,alpha=.96)
        ax.set_xlim(-limit,limit);ax.set_ylim(-limit,limit);ax.set_xticks([]);ax.set_yticks([])
        for sp in ax.spines.values():sp.set_visible(False)
        ax.plot([-2.42,-2.42+.001/r],[-2.38]*2,color=ink,lw=2.1)
        ax.text(-2.42,-2.22,'1 mm',color=ink,fontsize=9)
    line(fig,left,.096,'速度大小  (m/s)',10.5,strong=True)
    cax=fig.add_axes([left+.14,.090,.458,.017])
    bar=fig.colorbar(im,cax=cax,orientation='horizontal',extend='max',ticks=np.arange(0,vmax+.01,.2))
    bar.outline.set_visible(False);bar.ax.tick_params(length=2,colors=sub,labelsize=8,pad=2)
    line(fig,.68,.093,'箭头表示面内方向，长度经压缩',9.5,sub)
    line(fig,left,.024,'同位置、同尺度。切面按邻近单元插值，仅用于展示。三维误差按原生单元计算。',9,sub)
    name=f'{n}_J{j:02d}_{(t+1)*20:03d}ms_'+('CFD' if truth else '模型')
    fig.savefig(VIZ/(name+'.png'),dpi=146)
    fig.savefig(CACHE/(name+'_view.png'),dpi=74)
    plt.close(fig);print(name,flush=True)
if __name__=='__main__':
    for n in sys.argv[1:]:
        if n in NAMES:draw(n,'--cfd' in sys.argv)
