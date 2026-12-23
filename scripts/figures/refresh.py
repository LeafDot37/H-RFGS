"""Reusing earlier output vs. recomputing after exactly one setting changes."""
from draw import *
vals=json.loads((DATA/'reconfiguration.json').read_text())
W,H=516,144
f,a=board(W,H)
def chart(x,w):
 ax=f.add_axes([x/W,27/H,w/W,86/H])
 ax.tick_params(colors=INK)
 for s in ax.spines.values():s.set_edgecolor(MUT)
 ax.grid(axis='y',color='#d9e3e8',lw=.5,zorder=0)
 ax.set_axisbelow(True)
 return ax
for j,(metric,xpos,ylab,tt) in enumerate([('cb',26,'CBF PSNR (dB)','(a)   Moving the TX'),('mv',170,'MVDR PSNR (dB)','(b)   Moving the TX')]):
 ax=chart(xpos,111)
 v=np.array([float(k) for k in vals['motion']['results']])
 text(a,xpos+54,H-6,tt,8.4,INK,True)
 for i,(key,which,lab,c,m,ls) in enumerate([
     ('reference','second','Old reference',MUT,'^',(0,(1,1.3))),
     ('old','second','Old prediction',B,'s',(0,(3.5,1.4))),
     ('old','first','Updated prediction',TEAL,'o','-')]):
  y=[t[metric+'_rgb_'+key][which] for t in vals['motion']['results'].values()]
  ax.plot(v,y,color=c,ms=4,mec='white',mew=.45,lw=1.23,marker=m,ls=ls,label=lab,zorder=i+2)
  if j==0:
   xx=(10,105,193)[i]
   line(a,[(xx,125),(xx+16,125)],c,1.25,3,ls=ls)
   a.plot(xx+8,125,marker=m,c=c,ms=4.5,mec='white',mew=.45,zorder=4)
   text(a,xx+20,125,lab,7.55,INK,False,ha='left')
 ax.set(ylabel=ylab,xlabel='TX displacement (m)',xlim=(.13,1.52),xticks=v,xticklabels=['0.25','0.60','1.40'])
 if not j:ax.set(ylim=(12.6,18.35),yticks=[13,14,15,16,17,18])
 else:ax.set(ylim=(17,23.85),yticks=[17,18,19,20,21,22,23])
text(a,411,H-6,'(c)   Gain over the old prediction',8.4,INK,True)
q=[(k+' m',v) for k,v in vals['motion']['results'].items()]
if vals['panel']:
 for key,lab in [('yaw','Yaw'),('beam','Beam')]:
  q.append((lab,vals['panel']['results'][key]))
ax=chart(317,196)
pos=np.arange(len(q),dtype=float)
if len(pos)==5:
 pos[-2:]+=.27
 ax.axvline(2.635,c=LINE,lw=.67,ls=(0,(3,1.5)))
for z,(name,k,c,sg) in enumerate([('CBF','cb',A,-1),('MVDR','mv',B,1)]):
 u=np.array([[v[k+'_rgb_old']['mean'],*v[k+'_rgb_old']['ci95']] for _,v in q])
 err=np.abs(u[:,0,None]-u[:,1:]).T
 ax.bar(pos+sg*.184,u[:,0],width=.34,fc=c,zorder=3,label=name)
 ax.errorbar(pos+sg*.184,u[:,0],yerr=err,fmt='none',capsize=2.2,elinewidth=.75,ecolor=INK,capthick=.75,zorder=5)
ax.axhline(0,color=INK,lw=.6)
ax.set_xticks(pos,labels=[t for t,v in q])
ax.set_xlim(-.53,pos[-1]+.53)
ax.set_xlabel('Changed parameter')
ax.set_ylabel('PSNR gain (dB)')
ax.legend(loc='lower center',bbox_to_anchor=(.5,.999),frameon=False,ncol=2,columnspacing=1.6,handletextpad=.45,handlelength=1.15,labelcolor=INK,fontsize=7.8)
write(f,'refresh')
