"""Paired official views. No retouching or local contrast enhancement."""
from draw import *
E=np.load(DATA/'comparison_maps.npz',allow_pickle=False)
V=np.load(DATA/'optical_views.npz',allow_pickle=False)
rows=json.loads((DATA/'selection.json').read_text())['public']['rows']
w=57.6
h=w*2/3
gap=1.75
W=516
H=34+7*(h+gap)+6
f,ax=board(W,H)
x0=36
xs=[x0,x0+w+5]
for i in range(2,7):
 xs.append(xs[-1]+w+(5 if i==4 else gap))
def band(x,x2,title):
 text(ax,(x+x2)/2,H-5,title,8.4,INK,True)
 line(ax,[(x,H-12.5),(x2,H-12.5)],LINE,.68)
band(0,xs[0]+w,'RX view')
band(xs[1],xs[3]+w,'Conventional beamforming')
band(xs[4],xs[6]+w,'MVDR')
band(xs[6]+w+5,W,'ΔPSNR (dB)')
text(ax,16,H-21,'ID',7,MUT)
for i,z in enumerate(['Optical','Reference','H-RFGS','RF-3DGS','Reference','H-RFGS','RF-3DGS']):
 c=TEAL if z=='H-RFGS' else INK
 text(ax,xs[i]+w/2,H-21,z,7.0 if z=='H-RFGS' else 7.6,c,z=='H-RFGS')
for j,c in enumerate(['CBF','MVDR']):
 text(ax,475+j*27,H-21,c,7.2,INK,True)
for i,(letter,r) in enumerate(zip('ABCDEFG',rows)):
 y=H-29-h-i*(h+gap)-6*(i>=4)
 if i==4:line(ax,[(0,y+h+3.8),(W,y+h+3.8)],LINE,.7)
 id0=int(r['view'])
 color=TEAL if i<4 else (MUT if i<6 else B)
 text(ax,16,y+h/2+9,letter,9.0,color,True)
 text(ax,16,y+h/2,'%05d'%id0,7.35,INK)
 text(ax,16,y+h/2-9,('%d°'%int(r['yaw'])).replace('-','−'),7.2,MUT)
 raster(ax,V['v%05d'%id0],xs[0],y,w,h)
 for j,op in enumerate(('cb','mv')):
  for k,method in enumerate(('gt','ours','rf')):
   raster(ax,E[f'{letter}_{op}_{method}'],xs[j*3+1+k],y,w,h)
  val=r[op+'_gain_rgb']
  text(ax,475+j*27,y+h/2,f'{val:+.2f}'.replace('-','−'),7.35,TEAL if val>0 else B,True)
write(f,'spectra')

