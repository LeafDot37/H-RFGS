"""Paired RGB scans for all four commands and both panel headings at a single link."""
from draw import *
e=np.load(DATA/'comparison_maps.npz')
cfg=json.loads((DATA/'selection.json').read_text())['crossed']
q=pd.read_csv(DATA/'crossed.csv')
q=q.loc[(q.view==cfg['view']) & (q.tx==cfg['tx'])].set_index(['yaw','beam'])
W=516;w=72.5;h=w*2/3;g=1.8;H=h*8+g*7+38
f,a=board(W,H)
def x(j): return 79+j*(w+g)+4.1*(j//2)
for lo,hi,txt in [(0,73,'Panel command'),(x(0),x(1)+w,'CBF'),(x(2),x(3)+w,'MVDR'),(390,448,'PSNR (dB)'),(457,516,'Peak error (px)')]:
 text(a,(lo+hi)/2,H-5,txt,8.5,INK,True)
 line(a,[(lo,H-11.4),(hi,H-11.4)],LINE,.6)
for xp,l in [(12,'Yaw'),(49,'Beam'),(405,'CBF'),(433,'MVDR'),(471,'CBF'),(501,'MVDR')]:
 text(a,xp,H-20,l,7.4,INK)
for j in range(4):
 text(a,x(j)+w/2,H-20,['Reference','H-RFGS'][j%2],7.5,TEAL if j%2 else INK,bool(j%2))
for j in range(2):
 for i,n in enumerate(['continuous','random_phase','dft','two_lobe']):
  k=j*4+i
  y=H-h-28-k*(h+g)-j*7.5
  if k and k!=4:line(a,[(0,y+h+.9),(74,y+h+.9)],LINE,.45)
  if k==4:line(a,[(0,y+h+4.8),(516,y+h+4.8)],MUT,.76)
  text(a,12,y+h/2,'+60°' if j else '0°',7.8,MUT)
  text(a,49,y+h/2,['Steered','Random\nphase','DFT','Two-lobe'][i],7.6,INK,True)
  r=q.loc[(60*j,n)]
  for z,s in enumerate(['cb','mv']):
   for b,key in enumerate(['gt','ours']):
    raster(a,e[f'c{j+1}_{i}_{s}_{key}'],x(z*2+b),y,w,h)
   text(a,405+28*z,y+h/2,f"{r[s+'_rgb']:.2f}",8,INK)
   text(a,471+30*z,y+h/2,f"{r[s+'_peak']:.2f}",8,TEAL,True)
  if k and k!=4:line(a,[(390,y+h+.9),(516,y+h+.9)],LINE,.45)
write(f,'commands')
