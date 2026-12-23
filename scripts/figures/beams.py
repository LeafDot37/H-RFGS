"""Relative beam patterns and true channel losses, evaluated from recorded weights."""
from draw import *
E=np.load(DATA/'comparison_maps.npz',allow_pickle=False)
M=np.load(DATA/'weights.npz',allow_pickle=False)
results=pd.read_csv(DATA/'heldout.csv').set_index(['tx','view'])
W,H=251,109
f,a=board(W,H)
cmap=mpl.colormaps['viridis']
for l,r,s in [(0,29,'Link'),(34,152,'TX array factor'),(159,251,'Beam loss (dB)')]:
 text(a,(l+r)/2,H-4.7,s,8.15,INK,True)
 line(a,[(l,H-11),(r,H-11)],LINE,.57)
for x,s in [(14,'TX / RX'),(52,'Geometric'),(93,'Optimal'),(134,'H-RFGS'),(175,'Geom.'),(206,r'$\mathbf{w}^\prime$'),(237,'2 probes')]:
 text(a,x,H-18.6,s,6.95 if s=='H-RFGS' else 7.25,TEAL if x in [134,206] else INK,x in [134,206])
p_y,p_z=np.meshgrid((np.arange(4)-1.5)*.5,(1.5-np.arange(4))*.5,indexing='ij')
u=np.linspace(-1,1,161)
U,V=np.meshgrid(u,-u)
basis=np.exp(2j*np.pi*(U[...,None]*p_y.ravel()+V[...,None]*p_z.ravel()))/4
def loss(w,q):
 top=np.linalg.eigvalsh(q)[-1]
 return float(10*np.log10(top*np.vdot(w,w).real/np.vdot(w,q@w).real))
for r,i in enumerate([2,5]):
 y=H-26-34-r*36
 if r:line(a,[(0,y+35),(251,y+35)],LINE,.4)
 key=f'k{i}_'
 tx,view=map(int,M[key+'id'])
 vals=results.loc[tx,view]
 text(a,14,y+22,str(tx),8.1,INK,True)
 text(a,14,y+12,'%05d'%view,7.4,MUT)
 if i==5:
  t0,x0,yaw=D['tail_tx'],D['tail_rx'],D['tail_pitch'].item()
 else:
  t0,x0,yaw=E[f'f{i}_tx'],E[f'f{i}_rx'],E[f'f{i}_yaw'].item()
 direction=(x0-t0)/np.linalg.norm(x0-t0)
 vy=np.cos(yaw)*direction[1]-np.sin(yaw)*direction[0]
 direct=np.exp(-2j*np.pi*(vy*p_y.ravel()+direction[2]*p_z.ravel()))/4
 best=M[key+'ref'];ours=M[key+'w'];q=M[key+'Q']
 phases=np.exp(1j*np.angle(ours))/4
 for w,label in [(direct,'los'),(best,'optimum'),(ours,'w'),(phases,'phase')]:
  value=loss(w,q)
  expected=vals[label+'_panel'] if label!='optimum' else 0
  assert abs(value-expected)<.004,(tx,value,expected)
 for xc,w in zip([52,93,134],[direct,best,ours]):
  db=20*np.log10(np.maximum(1e-6,np.abs(basis@w)/np.linalg.norm(w)))
  rgb=cmap((db+24)/24)
  rgb[U**2+V**2>1]=1
  raster(a,(rgb[:,:,:3]*255).round().astype('uint8'),xc-16.5,y+.5,33,33)
  a.add_patch(Circle((xc,y+17),16.5,fc='none',ec=MUT,lw=.35,zorder=3))
  for uu,vv in [(1,0),(-1,0),(0,1),(0,-1)]:
   line(a,[(xc+16.5*uu,y+17+16.5*vv),(xc+17.3*uu,y+17+17.3*vv)],MUT,.46)

 for xc,col in zip([175,206,237],['los','w','two']):
  val=float(vals[col+'_panel'])
  text(a,xc,y+17,f'{val:.2f}',7.85,TEAL if col=='w' else INK,col=='w')
cb=f.add_axes([36/W,2/H,112/W,5/H])
c=f.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(-24,0),cmap=cmap),cax=cb,orientation='horizontal',ticks=[])
c.outline.set_visible(False)
text(a,32,4.6,'−24 dB',7.5,MUT,False,ha='right')
text(a,152,4.6,'0 dB',7.5,MUT,False,ha='left')
write(f,'beams')
