"""Command-dependent MVDR and delay at one TX/RX. Clock marks are complex weights."""
from draw import *
E=np.load(DATA/'comparison_maps.npz',allow_pickle=False)
cfg=json.loads((DATA/'selection.json').read_text())['crossed']
d=pd.read_csv(DATA/'crossed.csv')
d=d.loc[(d.view==cfg['view'])&(d.tx==cfg['tx'])].set_index(['beam','yaw'])
W,H=516,214
f,a=board(W,H)
w=60
h=w*2/3
gap=2.3
def header(x,y,s):
 text(a,(x+y)/2,H-5,s,8.5,INK,True)
 line(a,[(x,H-11.7),(y,H-11.7)],LINE,.58)
header(0,70,'Panel command')
text(a,19,H-21,'Beam',7.6,INK)
text(a,55,H-21,r'$\mathbf{w}$',9,INK)
for z in (0,1):
 x=76+222*z
 header(x,x+218,'TX yaw offset  '+('0°' if z==0 else '+60°'))
 text(a,x+w/2,H-21,'MVDR ref.',7.6,INK)
 text(a,x+w+w/2+2,H-21,'H-RFGS',7.4,TEAL,True)
 text(a,x+177,H-21,'Cumulative power',7.5,INK)
for b,(key,label) in enumerate(zip(('continuous','random_phase','dft','two_lobe'),('Steered','Random\nphase','DFT','Two-lobe'))):
 y=H-29-h-b*(h+gap)
 text(a,18.5,y+h/2,label,7.55,INK,True)
 if b:line(a,[(0,y+h+gap/2),(70,y+h+gap/2)],LINE,.55)
 # Common scale on all commands. Element indices in stored order.
 for n,t in enumerate(E['weights'][b]):
  x0=42.1+8.45*(n%4);y0=y+h/2+12.75-8.5*(n//4)
  a.add_patch(Circle((x0,y0),3.62,fc=PAPER,ec='#b4c6cf',lw=.36))
  tip=(x0+9.65*t.real,y0+9.65*t.imag)
  line(a,[(x0,y0),tip],A,1.02,4)
  a.add_patch(Circle(tip,.75,fc=A,ec='none',zorder=5))
 for j in [1,2]:
  x=76+222*(j-1)
  for k,z in enumerate(['gt','ours']):
   raster(a,E[f'c{j}_{b}_mv_{z}'],x+k*(w+2),y,w,h)
  v=E[f'c{j}_{b}_profile'].astype(float)
  c=(v/v.sum(axis=1,keepdims=True)).cumsum(axis=1)
  w1=np.abs(c[0]-c[1]).sum()*.5
  archived=float(d.loc[(key,(j-1)*60),'w1_ns'])
  assert abs(w1-archived)<.0005 and f'{w1:.1f}'==f'{archived:.1f}'
  ax=f.add_axes([(x+143)/W,(y+2.6)/H,68.7/W,(h-5.2)/H])
  q=np.arange(256)*.5
  ax.set(ylim=(-.012,1.028),xlim=(0,128),yticks=[0,1],yticklabels=['0','1'],xticks=[0,32,64,96,128])
  ax.axhline(.5,c=LINE,lw=.45,ls=(0,(2,1.5)))
  ax.fill_between(q,c[0],c[1],step='post',color='#efdfc8',linewidth=0)
  ax.step(q,c[0],where='post',c=INK,lw=1.14,zorder=3)
  ax.step(q,c[1],where='post',c=TEAL,lw=1.26,ls=(0,(2.2,1.35)),zorder=4)
  ax.tick_params(labelleft=True,labelbottom=b==3,colors=MUT,labelsize=6.9,pad=1.25,length=1.75)
  for s in ax.spines.values():s.set_color(LINE)
  if b==3:ax.set_xlabel('Delay (ns)',fontsize=7.5,va='top',labelpad=1.6)
  ax.text(3,.87,f'{w1:.1f} ns',fontsize=7.15,va='top',ha='left',color='#8a4c21')
for xx,s,c,ls in [(3,'Reference',INK,'-'),(60,'H-RFGS',TEAL,(0,(2.2,1.35)))]:
 line(a,[(xx,8),(xx+12,8)],c,1.3,3,ls=ls)
 text(a,xx+15,8,s,7.4,c,False,ha='left')
rect(a,126,5,8,6,'#efdfc8')
text(a,138,8,r'Area = $W_1$',7.4,INK,False,ha='left')
write(f,'excitation')
