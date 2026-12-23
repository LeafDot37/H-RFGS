from draw import *
f,ax=board(510,148)
title(ax,2,141,'(a)   Separate the coherent sum',151)
title(ax,164,141,'(b)   Project the delay residual',136)
title(ax,310,141,'(c)   One held-out array query',198)
text(ax,76,121,'One RX element, one TX basis',7.8,INK,True)
# Schematic signed real part at three delays.
values=[[.92,-.21,.37],[.36,.36,.36],[.56,-.57,.01]]
for x,v,lab,c in zip([5,59,114],values,[r'$h$',r'$\bar{h}\mathbf{1}$',r'$h_\perp$'],[MUT,A,TEAL]):
 line(ax,[(x,84),(x+32,84)],MUT,.5)
 for j,y in enumerate(v):
  xx=x+6+j*10
  line(ax,[(xx,84),(xx,84+y*22)],c,1.3)
  ax.add_patch(Circle((xx,84+y*22),1.8,fc=c,lw=0,zorder=4))
 text(ax,x+16,63,lab,10,INK)
text(ax,48,87,'=',12,INK,True)
text(ax,103,87,'+',12,INK,True)
text(ax,76,45,'Keep the delay sum',8.15,A,True)
text(ax,76,30,r'$\mathbf{H}\mathbf{1}$ determines CBF shape',8.3,INK)
text(ax,76,13,'Only active taps enter the projection',7.5,MUT)
text(ax,231,121,'Share the map across all beams',7.8,INK,True)
# The cross terms vanish between the coherent and zero-sum subspaces.
rect(ax,171,89,119,19,'#e7f3f0','#6fa99f',.6,2)
text(ax,230.5,98.5,'Predicted residual target',7.8,TEAL,True)
arrow(ax,(230.5,88),(230.5,77),MUT,.75,size=5.7)
text(ax,230.5,69,r'$\mathbf{Z}^{\mathrm{H}}\mathbf{Z}=\mathbf{X}^{\mathrm{H}}\mathbf{X}$',10,INK)
text(ax,230.5,57,'Preserve the TX Gram matrix',7.6,TEAL,True)
arrow(ax,(230.5,49),(230.5,40),MUT,.75,size=5.7)
text(ax,230.5,32,'Add the coherent term',7.85,INK)
text(ax,230.5,19,'Apply one common gain',7.85,INK)
for pos,lab in [(375,'CBF'),(431,'MVDR'),(485,r'$|\mathbf{Q}|/\mathrm{tr}\,\mathbf{Q}$')]:
 text(ax,pos,121,lab,8.0,INK,True)
for y,k,lbl in [(72,'p0','Before'),(30,'p','After')]:
 text(ax,309,y+17,lbl,7.75,INK,True,ha='left')
 for x,suf in [(349,'cb'),(405,'mv')]:
  raster(ax,D[k+'_'+suf],x,y,52)
 q=D[k+'_Q']
 raster(ax,np.abs(q)/q.trace().real,467,y,35,35,inkmap,0,.17)
text(ax,408,13,'Same commanded beam and display scale',7.4,MUT)
write(f,'invariants')

