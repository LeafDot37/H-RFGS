"""Relative beam patterns and true channel losses, evaluated from recorded weights."""
from draw import *
E=np.load(DATA/'comparison_maps.npz',allow_pickle=False)
M=np.load(DATA/'weights.npz',allow_pickle=False)
results=pd.read_csv(DATA/'heldout.csv').set_index(['tx','view'])
W,H=516,289
f,a=board(W,H)
cmap=mpl.colormaps['viridis']
def rule(x1,x2,label):
 text(a,.5*(x1+x2),H-5,label,8.7,INK,True)
 line(a,[(x1,H-11.8),(x2,H-11.8)],LINE,.58)
rule(0,42,'Link')
rule(50,239,'TX array factor (dB)')
rule(246,311,'Excitation')
rule(319,516,'Loss under the reference channel (dB)')
for xp,lab in [(21,'TX / RX'),(76,'Geometric'),(145,'Optimal'),(211,'H-RFGS'),(279,r'Predicted $\mathbf{w}^{\prime}$'),
               (343,'Geometric'),(390,'Phase only'),(437,'Full'),(490,'2 probes')]:
 text(a,xp,H-20,lab,7.55,TEAL if xp in (211,437) else INK,xp in (211,437))
p_y,p_z=np.meshgrid((np.arange(4)-1.5)*.5,(1.5-np.arange(4))*.5,indexing='ij')
u=np.linspace(-1,1,161)
U,V=np.meshgrid(u,-u)
basis=np.exp(2j*np.pi*(U[...,None]*p_y.ravel()+V[...,None]*p_z.ravel()))/4
def loss(w,q):
 top=np.linalg.eigvalsh(q)[-1]
 return float(10*np.log10(top*np.vdot(w,w).real/np.vdot(w,q@w).real))
for r,i in enumerate([0,1,2,3,5]):
 y=H-26-46-r*47
 if r==4:y-=6
 if r:
  h=y+46+(3.5 if r==4 else .5)
  line(a,[(0,h),(W,h)],MUT if r==4 else LINE,.68 if r==4 else .38)
 key=f'k{i}_'
 tx,view=map(int,M[key+'id'])
 vals=results.loc[tx,view]
 text(a,21,y+28,str(tx),8.1,INK,True)
 text(a,21,y+17,'%05d'%view,7.4,MUT)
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
 for xc,w in zip([76,145,211],[direct,best,ours]):
  db=20*np.log10(np.maximum(1e-6,np.abs(basis@w)/np.linalg.norm(w)))
  rgb=cmap((db+24)/24)
  rgb[U**2+V**2>1]=1
  raster(a,(rgb[:,:,:3]*255).round().astype('uint8'),xc-21.8,y+1.2,43.6,43.6)
  a.add_patch(Circle((xc,y+23),21.82,fc='none',ec=MUT,lw=.35,zorder=3))
  for uu,vv in [(1,0),(-1,0),(0,1),(0,-1)]:
   line(a,[(xc+21.82*uu,y+23+21.82*vv),(xc+22.85*uu,y+23+22.85*vv)],MUT,.46)
 # Remove the irrelevant common phase so the largest component points right.
 w=ours*np.exp(-1j*np.angle(ours[np.argmax(np.abs(ours))]))
 w=w/np.max(np.abs(w))
 for j,v in enumerate(w):
  cx=264+(j%4)*10;cy=y+38-(j//4)*10
  a.add_patch(Circle((cx,cy),4.3,fc=PAPER,ec=LINE,lw=.33,zorder=3))
  tip=(cx+3.8*v.real,cy+3.8*v.imag)
  line(a,[(cx,cy),tip],TEAL,1.04,4)
  a.add_patch(Circle(tip,.76,fc=TEAL,ec='none',zorder=5))
 for xc,col in zip([343,390,437,490],['los','phase','w','two']):
  val=float(vals[col+'_panel'])
  text(a,xc,y+23,'<0.01' if val<.005 else f'{val:.2f}',8.5,TEAL if col=='w' else INK,col=='w')
# Down to -24 dB in the steering disk.
cb=f.add_axes([55/W,10.5/H,178/W,5.7/H])
c=f.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(-24,0),cmap=cmap),cax=cb,orientation='horizontal',ticks=[-24,-18,-12,-6,0])
c.outline.set_visible(False);cb.tick_params(labelsize=7.1,colors=MUT,length=1.7,pad=1.05)
text(a,250,11.8,'All factors share the same scale. Higher is brighter.',7.5,MUT,False,ha='left')
write(f,'weights')
