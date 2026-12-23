"""Examples with one fixed receiver and four transmitters. No cell-wise rescaling."""
from draw import *
E=np.load(DATA/'comparison_maps.npz',allow_pickle=False)
rows=json.loads((DATA/'selection.json').read_text())['frozen']['rows']
w=53.5
h=w*2/3
g=1.65
W=516
H=41+4*(h+g)-g+.3
f,a=board(W,H)
xs=W-(w*8+4*g+4*2+7)
def X(j):
 return xs+j*w+(j+1)//2*g+(j//2)*4+(j//4)*3
def bar(l,r,label,top=5.2,fs=8.5,clr=INK):
 text(a,(l+r)/2,H-top,label,fs,clr,True)
 line(a,[(l,H-top-6.3),(r,H-top-6.3)],LINE,.59)
bar(0,xs-5,'Geometry')
for k,label in enumerate(['Single antenna','4 × 4 panel']):
 bar(X(4*k),X(4*k+3)+w,label)
 for j,kind in enumerate(['CBF','MVDR']):
  t=4*k+j*2
  bar(X(t),X(t+1)+w,kind,18,8.05)
  for n,z in enumerate(['Reference','H-RFGS']):
   text(a,X(t+n)+w/2,H-32,z,7.0 if n else 7.55,TEAL if n else INK,bool(n))
text(a,15,H-19,'TX',7.9,INK,True)
text(a,15,H-30,'Panel yaw',7.1,MUT)
text(a,48.8,H-19,'Plan',7.9,INK,True)
text(a,48.8,H-30,'(x, y)',7.2,MUT)
txs=np.array([E[f'f{i}_tx'] for i in range(4)])
rx=E['f0_rx']
for i,r in enumerate(rows):
 y=H-41-h-i*(h+g)
 assert np.allclose(rx,E[f'f{i}_rx'])
 if i:line(a,[(0,y+h+g/2),(xs-5,y+h+g/2)],LINE,.52)
 text(a,15,y+h/2+5.3,str(int(r['tx'])),8.45,INK,True)
 yaw=np.degrees(float(E[f'f{i}_yaw'].item()))
 text(a,15,y+h/2-5.3,('%+.1f°'%yaw).replace('-','−'),7.5,MUT)
 def loc(pt):
  return 41+(pt[0]-rx[0])*3.4, y+13.4+(pt[1]-rx[1])*3.4
 px,py=loc(rx)
 tx,ty=loc(txs[i])
 line(a,[(px,py),(tx,ty)],MUT,.56)
 for j,tt in enumerate(txs):
  x1,y1=loc(tt)
  if i!=j:a.add_patch(Circle((x1,y1),1.12,fc=LINE,ec='none'))
 rect(a,px-1.65,py-1.65,3.3,3.3,A,WHITE,.45,0,4)
 dx,dy=np.cos(np.radians(yaw)),np.sin(np.radians(yaw))
 line(a,[(tx,ty),(tx+5*dx,ty+5*dy)],B,1,6)
 a.add_patch(Circle((tx,ty),2.05,fc=B,ec=WHITE,lw=.43,zorder=7))
 for j,kind in enumerate(['iso','panel']):
  for op,k in enumerate(['cb','mv']):
   for q,z in enumerate(['gt','ours']):
    raster(a,E[f'f{i}_{kind}_{k}_{z}'],X(4*j+op*2+q),y,w,h)
write(f,'transmitters')
