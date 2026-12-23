from draw import *
f,ax=board(510,181)
title(ax,2,174,'(a)   Move the transmitter',207)
title(ax,222,174,'(b)   Forward evaluation',109)
title(ax,344,174,'(c)   Fixed receiver, two MVDR queries',164)
p=lobby(ax,1,9,205,151)
a=p(*D['a_tx'][:2],.94);b=p(*D['b_tx'][:2],.94);r=p(*D['a_rx'][:2],.94)
print(a,b,r,np.linalg.norm(D['a_tx']-D['b_tx']))
for k,c in [(a,A),(b,B)]:
 u=(r-k)/np.linalg.norm(r-k)
 arrow(ax,k+u*9,r-u*9,c,1.35,0,7,7,border=1.2)
arrow(ax,a+[2,10],b+[-7,3],INK,1.05,-.33,7.2,8,ls=(0,(3,2)),border=1)
for k,c,label in [(a,A,'TX A'),(b,B,'TX B')]:
 dish(ax,*k,1.09,c)
 badge(ax,k[0]-14 if c==A else k[0]+1,k[1]+10 if c==A else k[1]+16,label,c,25)
antenna(ax,*r,1.13)
badge(ax,r[0]+16,r[1]-6,'RX',TEAL,18)
text(ax,105,5,r'8.52 m separation  $\cdot$  2.4 GHz  $\cdot$  same RX pose',7.7,MUT)
# Cached support, illuminated once per location, queried at a fixed pose.
for x,c,lab in [(242,A,'A'),(310,B,'B')]:
 dish(ax,x-1,150,.8,c)
 text(ax,x-11,148,lab,8.3,c,True)
 arrow(ax,(x,138),(x,125),c,.88,0,6.3)
rect(ax,224,91,105,33,'#edf3f6','#74929f',.65,3)
text(ax,276.5,114,'Shared optical scene',8.35,INK,True)
text(ax,276.5,101,'Frozen geometry and weights',7.25,MUT)
arrow(ax,(276.5,91),(276.5,78),MUT,.85,size=6.8)
rect(ax,224,46,105,31,'#e3f4f0','#4a9f92',.75,3)
text(ax,276.5,67,'TX-conditioned field',8.3,TEAL,True)
text(ax,276.5,55,'Query at the same RX',7.6,INK)
for x,c,s in [(246,A,r'$\mathbf{H}_{\mathrm{A}}$'),(307,B,r'$\mathbf{H}_{\mathrm{B}}$')]:
 arrow(ax,(x,46),(x,35),c,.8,0,6.3)
 text(ax,x,26,s,11.5,c)
text(ax,276.5,5,'No fitting at A or B',7.8,TEAL,True)
for x,lab in [(360,'Prediction'),(437,'Simulation')]:
 text(ax,x+35.5,154,lab,8.2,INK,True)
for key,y,c in [('a',92,A),('b',29,B)]:
 text(ax,349,y+24,key.upper(),10,c,True)
 line(ax,[(355,y+1),(355,y+47)],c,1.6)
 for x,k in [(360,'mv'),(437,'truth_mv')]:
  raster(ax,D[key+'_'+k],x,y,71)
text(ax,432,12,'Same display scale and angular grid',7.55,MUT)
write(f,'application')

