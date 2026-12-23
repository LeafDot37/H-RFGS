from draw import *
f,ax=board(510,155)
z=pd.read_csv(DATA/'power.csv')
r=pd.read_csv(DATA/'position_decisions.csv')
for x,lab,w in [(2,'(a)   Beam loss distribution',165),(180,'(b)   High-loss links by TX',151),(344,'(c)   Moving the transmitter',164)]:title(ax,x,148,lab,w)
def chart(x,y,w=126,h=92):
 a=f.add_axes([x/510,y/155,w/510,h/155])
 a.tick_params(colors=MUT,labelsize=7.3)
 a.spines[['bottom','left']].set_color('#778e9a')
 a.grid(axis='y',color='#dce4e8',lw=.5,zorder=0)
 a.set_axisbelow(True)
 return a
a=chart(31,27,129,95)
for k,c,ls,l in [('los','#8a9196',(0,(3,2)),'Geometric'),('dft16',PURPLE,(0,(3,1,1,1)),'16 DFT probes'),('w',TEAL,'-','H-RFGS'),('two',B,(0,(3.5,.9)),'Two probes')]:
 vals=np.sort(z[k].to_numpy())
 a.step(np.r_[0,vals,24.],100*np.r_[np.arange(len(vals)+1),len(vals)]/len(vals),where='post',color=c,lw=1.17,ls=ls,label=l)
a.axvline(3,ls=':',lw=.6,color=MUT)
a.set_xscale('function',functions=(np.log1p,np.expm1))
a.set_xlim(0,24);a.set_ylim(0,103)
a.set_xticks([0,.5,1,2,3,6,12,24],labels=['0','.5','1','2','3','6','12','24']);a.set_yticks([0,25,50,75,100])
a.set_ylabel('Links at or below (%)',color=INK);a.set_xlabel('Beam loss (dB)',color=INK)
a.legend(loc='lower right',fontsize=7.15,frameon=False,handlelength=1.85,labelspacing=.23,borderaxespad=.05)
b=chart(205,27,123,95)
idx=np.arange(12);w=.38
for val,cc,lab,off in [('w',TEAL,'0 probes',-.5),('two',B,'2 probes',.5)]:
 h=(z[val]>3).groupby(z.tx).sum().values
 b.bar(idx+off*w,h,color=cc,width=w,label=lab,zorder=3)
 b.text(6+off*1.25,h[6]+1.35,str(h[6]),ha='center',fontsize=7.4,c=cc,weight='bold')
b.set_xticks([0,2,4,6,8,10],labels=['1200','1202','1204','1206','1208','1210']);b.set_xlim(-.65,11.65);b.set_ylim(0,39);b.set_yticks([0,8,16,24,32])
b.set_xlabel('Transmitter ID');b.set_ylabel('Loss > 3 dB (of 64)')
b.legend(loc='upper left',frameon=False,handlelength=1,fontsize=7.1,borderaxespad=.15,labelspacing=.16)
c=chart(372,27,132,95)
x=r[r.method=='V22_energy'].groupby('tx')[['gain','stay']].mean()
c.axhline(0,color=INK,lw=.7)
for i,row in x.iterrows():
 c.plot([i,i],[row.gain,row.stay],lw=1,color=LINE)
c.scatter(x.index,x.stay,marker='o',fc='white',ec=MUT,s=16,lw=.74,zorder=3,label='Best of four')
c.scatter(x.index,x.gain,marker='o',c=TEAL,s=11,zorder=4,label='Predicted choice')
c.axhline(x.gain.mean(),color=TEAL,lw=.7,ls='--')
c.set_yticks([0,1,2,3,4,5]);c.set_xticks(range(10));c.set_ylim(-.72,5.18)
c.set_ylabel('Mean gain over staying (dB)');c.set_xlabel('Held-out route')
c.legend(loc='upper left',frameon=False,handlelength=1.1,fontsize=7.2,borderaxespad=.12,labelspacing=.17)
write(f,'decisions')

