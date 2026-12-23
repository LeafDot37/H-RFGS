"""A split map and two position-averaged differences on the public benchmark."""
from draw import *
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter
locs=np.load(DATA/'endpoint_map.npz')
q=pd.read_csv(DATA/'public_by_position.csv')
W,H=516,193
f,a=board(W,H)
points=D['surface_x']
normals=D['surface_normal']
choose=(np.abs(normals[:,2])<.65)
lo,hi=-5.6,8.50
bot,top=-11.35,2.75
hm,*_=np.histogram2d(points[choose,0],points[choose,1],bins=228,range=[[lo,hi],[bot,top]])
bg=gaussian_filter(hm.T,.82)
wheel=LinearSegmentedColormap.from_list('pair',['#953318','#e79d67','#faf8ee','#4ebbaa','#005955'])
sc=TwoSlopeNorm(0,-.26,.26)
for i,x in enumerate([20,191,362]):
 ax=f.add_axes([x/W,36/H,140/W,140/H])
 text(a,x+70,H-5.2,['(a)   Transmitter coverage','(b)   CBF, 160 / 160','(c)   MVDR, 150 / 160'][i],8.3,INK,True)
 ax.imshow(bg,origin='lower',cmap='Greys',vmin=0,vmax=2.4,extent=(lo,hi,bot,top),alpha=.32,interpolation='none')
 if i==0:
  for k,marker,c,s in [('training','o','#506379',6.6),('heldout','^',TEAL,25)]:
   ax.scatter(*locs[k][:,:2].T,marker=marker,fc=c,ec='white',s=s,lw=.35,zorder=4)
 else:
  k=['','cb_gain_lp','mv_gain_lp'][i]
  assert (q[k]>0).sum()==(160 if i==1 else 150)
  pts=ax.scatter(q.rx_x,q.rx_y,c=q[k],cmap=wheel,norm=sc,s=13.0,lw=.32,edgecolor='#253b43',zorder=3)
  if i==2:
   b=q[q[k]<0]
   ax.scatter(b.rx_x,b.rx_y,marker='s',facecolors=wheel(sc(b[k].to_numpy())),edgecolor='#a03919',s=19,lw=.65,zorder=4)
 ax.scatter(*locs['public'][:2],s=52,fc=GOLD,marker='*',ec='#492f06',lw=.47,zorder=5)
 ax.set(xlim=(lo,hi),ylim=(bot,top),xticks=[-4,0,4,8],yticks=[-10,-6,-2,2])
 ax.tick_params(colors=MUT,labelsize=7.2,pad=1.2)
 for spine in ax.spines.values():
  spine.set(visible=True,lw=.45,edgecolor=LINE)
 for u,v,lab in [(7.27,-9.98,'x'),(-4.59,1.75,'y')]:
  ax.text(u,v,lab,fontsize=7.6,color=MUT,ha='center',va='center',style='italic')
for x,m,c,s,lab in [(7,'o','#506379',4.6,'Train (152)'),(66,'^',TEAL,5.4,'Test (12)'),(118,'*',GOLD,7.2,'Public (1)')]:
 a.plot(x,12,marker=m,linestyle='none',mfc=c,mec=INK,mew=.25,ms=s)
 text(a,x+6.6,12,lab,7.3,INK,False,ha='left')
cbax=f.add_axes([267/W,14.5/H,172/W,5.2/H])
cb=f.colorbar(pts,cax=cbax,orientation='horizontal',ticks=[-.25,-.125,0,.125,.25])
cb.set_ticklabels(['−0.25','−0.125','0','0.125','0.25'])
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=7.0,colors=MUT,length=1.6,pad=1.2)
text(a,225,15,'RF-3DGS lower',7.5,B,True)
text(a,479,15,'H-RFGS lower',7.1,TEAL,True)
write(f,'spatial')
