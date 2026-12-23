from draw import *
from matplotlib.collections import LineCollection
f,ax=board(510,199)
for x,s,w in [(2,'(a)   Optical support',99),(111,'(b)   TX illumination',99),(220,'(c)   RX query and propagation',162),(392,'(d)   Readouts',116)]:
 title(ax,x,192,s,w)
def points(x0,y0,w,h,illum=False):
 p=D['surface_x']
 keep=(p[:,2]<1.26)&(p[:,2]>-1.85)&(p[:,0]<8.65)&(p[:,0]>-5.86)&(p[:,1]>-11.05)&(p[:,1]<2.4)
 x,y,z=p[keep].T
 a=.87*x+.60*y
 b=-.36*x+.55*y+.94*z
 depth=.6*x-.87*y+.75*z
 ind=np.argsort(depth)
 a=x0+(a-a.min())/(a.max()-a.min())*w
 b=y0+(b-b.min())/(b.max()-b.min())*h
 n=D['surface_normal'][keep]
 amt=np.log(D['a_incident'][keep])
 color=warm(((amt+2.4)/4.8).clip(0,1)) if illum else ocean((.57-.3*abs(n[:,2])+.20*(z+1.85)/3.1-.12*abs(n[:,0])).clip(0,1))
 xy=np.column_stack([a[ind],b[ind]])
 p=ax.scatter(xy[:,0],xy[:,1],s=.65,c=color[ind],alpha=.79,marker='o',lw=0,zorder=2,rasterized=True)
 return xy
points(4,76,94,69)
points(113,76,94,69,True)
text(ax,51,173,'Visual 3D Gaussians',8.1,INK,True)
text(ax,51,161,'Centers, opacity, normals',7.4,MUT)
text(ax,160,173,r'TX $\mathbf{t}$ and panel yaw',8.25,INK,True)
text(ax,160,161,'Shared point network',7.7,MUT)
arrow(ax,(99,111),(113,111),INK,1.05,size=7)
arrow(ax,(208,111),(221,111),INK,1.05,size=7)
# Local surface sketch at the input.
for i in range(3):
 for j in range(3):
  a=22+7*i+4*j;b=44+4*j-1*i
  ax.add_patch(Ellipse((a,b),8,2.85,angle=14,fc='#a3cbd2',ec='#396582',lw=.4,zorder=2))
ax.add_patch(Ellipse((33,47),11.5,4.2,angle=14,fc='#65a6be',ec='#17496b',lw=.5,zorder=3))
arrow(ax,(33,47),(29,61),INK,.75,size=5.4)
text(ax,22,60,r'$\mathbf{n}_i$',8)
text(ax,71,51,'8 cm cells',7.7,INK)
text(ax,71,41,'27 planes',7.7,INK)
text(ax,51,22,'73,662 surface cells',7.8,INK,True)
text(ax,51,9,'Precompute once',7.65,MUT)
raster(ax,np.linspace(0,1,151)[None],121,57,78,4,warm)
for x,l in [(121,r'$-2.4$'),(160,'0'),(199,r'$2.4$')]:text(ax,x,50,l,7.15,MUT)
text(ax,160,35,r'Log gain  $\log a_i(\mathbf{t})$',8.25,INK)
text(ax,160,22,'Incident RF field',7.9,TEAL,True)
text(ax,160,9,'Reuse across RX poses',7.65,MUT)
# Schematic propagation. The direct, plane and surface terms are parallel.
text(ax,301,173,r'Position $\mathbf{r}$ and RX yaw',8.25,INK,True)
poly(ax,[(232,101),(370,101),(361,90),(223,90)],'#f1f3f3','#c1cbce',.5,1)
poly(ax,[(232,101),(370,101),(370,150),(232,150)],'#f9f7f2','#c7ccc9',.4,1)
poly(ax,[(223,90),(232,101),(232,150),(223,139)],'#e1e9ec','#99aeb5',.5,1)
poly(ax,[(268,150),(333,150),(326,145),(261,145)],'#c2d1d5','#557581',.5,2)
line(ax,[(261,145),(326,145)],INK,.9,3)
p=(244,111);q=(352,111);mirror=(298,145);g=(282,91)
dish(ax,*p,.9,A,20)
antenna(ax,*q,1.)
line(ax,[(252,119),mirror],B,1.1)
arrow(ax,mirror,(346,115),B,1.1,size=6)
arrow(ax,(256,111),(345,111),INK,.9,size=6)
for ox,oy in [(-6,-1),(0,.6),(7,-.5),(2,-3)]:
 ax.add_patch(Ellipse((g[0]+ox,g[1]+oy),10,3.7,angle=13,fc='#6ab6aa',ec=TEAL,lw=.45,zorder=4))
line(ax,[(248,105),(282,93)],TEAL,1.0,3)
for dx in [-2,1,4]:arrow(ax,(284,93),(346,104+dx),TEAL,.8,size=4.5)
text(ax,242,131,'TX',7.7,A,True)
text(ax,353,130,'RX',7.7,TEAL,True)
text(ax,300,156,'Plane reflection',7.4,B)
text(ax,300,117,'Direct',7.15,INK)
text(ax,324,88,'Surface scattering',7.1,TEAL,zorder=13)
text(ax,300,76,'Sum complex paths by delay',7.9,INK,True)
arrow(ax,(301,69),(301,61),INK,.85,size=5.5)
# Display the actual response for a commanded beam.
h=np.abs(D['p_H'])
a=20*np.log10(np.maximum(h/h.max(),1.e-4))
raster(ax,a,229,24,144,34,'magma',-68,0)
text(ax,300,14,r'$\mathbf{H}(\mathbf{w})$   ·   100 elements $\times$ 256 taps',7.7,INK)
text(ax,300,4,'One corrected basis for all beams',7.3,MUT)
# Readouts are rendered from the same corrected channel.
for k,name,x in [('p_cb','CBF',394),('p_mv','MVDR',453)]:
 text(ax,x+26,173,name,8.25,INK,True)
 raster(ax,D[k],x,129,52)
text(ax,450,120,'One commanded beam',7.45,MUT)
line(ax,[(375,41),(384,41),(384,147)],INK,.82)
arrow(ax,(384,147),(392,147),INK,.82,size=5.5)
arrow(ax,(384,91),(403,91),INK,.82,size=5.5)
line(ax,[(384,41),(384,26)],INK,.82)
arrow(ax,(384,26),(397,26),INK,.82,size=5.5)
a=f.add_axes([410/510,77/199,91/510,26/199])
pdv=D['p_profile']/D['p_profile'].sum()
a.plot(np.arange(len(pdv))*.5,pdv,lw=.96,color=TEAL)
a.set_yticks([]);a.set_xticks([0,64,128]);a.set_xlim(0,128)
a.spines[['top','right','left']].set_visible(False);a.spines['bottom'].set_color(LINE)
text(ax,448,109,'Delay power',7.85,INK,True)
text(ax,449,58,'Delay (ns)',7.25,MUT)
line(ax,[(394,50),(507,50)],LINE,.5)
raster(ax,np.angle(D['p_w']).reshape(4,4),400,10,31,31,phase,-np.pi,np.pi)
text(ax,468,34,'Beam choice',7.95,INK,True)
text(ax,468,22,r"$\mathbf{w}'=\mathbf{v}_1(\mathbf{Q})$",9.35,INK)
text(ax,468,10,'Phase shown',7.1,MUT)
write(f,'architecture')

