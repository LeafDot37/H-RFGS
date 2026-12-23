"""Distribution-selected public spectra. No manual substitutions."""
from draw import *
p=json.loads((DATA/'examples.json').read_text())
stats=pd.read_csv(DATA/'public_paired.csv').sort_values(['mv_peak','view']).set_index('view')
W=516;w=67.0;h=w*2/3;gap=1.8;H=28+h*4+gap*3+1
f,a=board(W,H)
def x(j):return 39+(w+gap)*j+3.2*(j//3)
for l,r,name in [(0,32,'Rank'),(x(0),x(2)+w,'CBF'),(x(3),x(5)+w,'MVDR'),(x(5)+w+5,W,'H-RFGS')]:
 text(a,(l+r)/2,H-5,name,8.2,INK,True)
 line(a,[(l,H-11.6),(r,H-11.6)],LINE,.59)
text(a,16,H-20,'View ID',7.4,MUT)
for i,key in enumerate(['Reference','H-RFGS','RF-3DGS']*2):
 text(a,x(i)+w/2,H-20,key,7.4,TEAL if i%3==1 else INK,i%3==1)
text(a,469,H-20,'Peak',7.45,INK)
text(a,499,H-20,'PSNR',7.45,INK)
for i,r in enumerate(p):
 v=int(r['view']);tag=f"q{round(r['q']*100)}"
 assert stats.index[int(round(639*r['q']))]==v
 y=H-28-h-i*(h+gap)
 text(a,16,y+h/2+5.6,'P'+tag[1:],8.3,INK,True)
 text(a,16,y+h/2-5.6,r['view'],7.6,MUT)
 for j,op in enumerate(['CBF','MVDR']):
  for k,key in enumerate(['gt','pred','rf']):
   im=D[tag+'_'+op+'_'+key]
   raster(a,im,x(j*3+k),y,w,h)
   if k:
    psnr=-10*np.log10(np.mean(((im.astype(float)-D[tag+'_'+op+'_gt'].astype(float))/255)**2))
    assert abs(psnr-stats.loc[v,op[:2].lower()+('_' if k==1 else '_rf_')+'rgb'])<.005
 for xx,value,unit in [(469,f"{r['peak']:.1f}",'px'),(499,f"{r['psnr']:.1f}",'dB')]:
  text(a,xx,y+h/2+5,value,7.7,INK,True)
  text(a,xx,y+h/2-5,unit,7.3,MUT)
write(f,'quantiles')
