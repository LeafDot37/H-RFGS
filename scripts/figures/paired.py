"""Paired public data with no clipping, subsampling or jitter."""
from draw import *
P=pd.read_csv(DATA/'public_paired.csv')
assert len(P)==640 and P.view.nunique()==640
W,H=516,147
f,a=board(W,H)
def pl(x,y,w,h):
 return f.add_axes([x/W,y/H,w/W,h/H])
for n,(prefix,name) in enumerate(zip(['cb','mv'],['CBF','MVDR'])):
 x=30+163*n
 ax=pl(x,26,141,105)
 title0='(a)   CBF' if not n else '(b)   MVDR'
 text(a,x+65,H-5.5,title0,8.6,INK,True)
 u=P[prefix+'_gain_rgb'].to_numpy()
 v=P[prefix+'_gain_lp'].to_numpy()
 ax.set(xlim=(-10.5,13.55),ylim=(-.2,.41),xticks=[-10,-5,0,5,10],yticks=[-.2,-.1,0,.1,.2,.3,.4])
 ax.axhline(0,color=MUT,lw=.63);ax.axvline(0,color=MUT,lw=.63)
 for k,where,c,loc,align,m in [(0,(v<0)&(u<0),B,(-.9,-.167),'right','v'),
            (1,(v>0)&(u<0),A,(-9.6,.362),'left','s'),
            (2,(v>0)&(u>0),TEAL,(1.0,.365),'left','o')]:
  assert where.sum()>0
  ax.scatter(u[where],v[where],c=c,s=6.2,linewidths=.08,edgecolors='white',alpha=.59,marker=m,zorder=2)
  ax.text(*loc,str(where.sum()),fontsize=7.9,fontweight='bold',ha=align,va='center',color=c,zorder=6)
 assert ((u>0)&(v<0)).sum()==0
 ax.text(1.,-.167,'0',fontsize=7.9,va='center',ha='left',color=MUT)
 ax.set_xlabel('PSNR gain (dB)')
 if not n:ax.set_ylabel('LPIPS reduction')
 else:ax.tick_params(labelleft=False)
 ax.spines[['top','right']].set_visible(True)
 for s in ax.spines.values():s.set_color(LINE)
 ax.tick_params(colors=INK)
text(a,448,H-5.5,'(c)   Peak displacement',8.6,INK,True)
ax=pl(382,26,125,105)
for y in [.25,.50,.75,1.]:ax.axhline(y,color='#dce4e7',lw=.53,zorder=1)
ax.axvline(10,color=MUT,lw=.56,ls=(0,(2,2)),zorder=1)
for p,name,c,ls in [('cb','CBF',A,'-'),('mv','MVDR',B,(0,(3.2,1.15)))]:
 q=np.r_[0,np.sort(P[p+'_peak'].to_numpy()),350.]
 ax.step(q,np.r_[np.arange(len(P)+1)/len(P),1],where='post',c=c,lw=1.36,label=name,zorder=3,ls=ls)
 d=(q[1:-1]<=10).mean()
 ax.scatter([10],[d],color=c,s=12,edgecolor='white',lw=.4,zorder=5)
ax.set_xscale('function',functions=(np.log1p,np.expm1))
ax.set(ylim=(0,1.015),xlim=(0,350),yticks=[0,.25,.5,.75,1],yticklabels=['0','25','50','75','100'],
       xticks=[0,1,3,10,30,100,300],xticklabels=['0','1','3','10','30','100','300'])
ax.set_ylabel('Cumulative share (%)')
ax.set_xlabel('Peak error (pixels)')
ax.tick_params(colors=INK)
ax.legend(loc='lower right',ncol=1,fontsize=7.6,labelcolor=INK,frameon=False,borderpad=.18,handlelength=1.8,labelspacing=.35)
write(f,'paired')
