"""Local horizontal cross sections and diagnostic counts from archived link scores."""
from draw import *
from matplotlib.collections import LineCollection
x=pd.read_csv(DATA/'failure_by_tx.csv').set_index('tx')
sections=np.load(DATA/'tx_sections.npz')
W,H=516,212
f,a=board(W,H)
for j,t in enumerate([1206,1202]):
    l=31+140*j
    ax=f.add_axes([l/W,58/H,125/W,125/H])
    ax.set_aspect("equal")
    ax.set_facecolor('#f7f9fa')
    u=x.loc[t]
    text(a,l+62,202,'('+('ab'[j])+')   TX '+str(t),9,INK,True)
    ax.add_patch(Circle((0,0),.4,fc='#fcefe0',ec=B,lw=0.9,linestyle=(0,(3,2))))
    ax.add_collection(LineCollection(sections['mesh'+str(t)],colors=MUT,linewidths=1.35,capstyle="round",zorder=2))
    q=sections['cells'+str(t)]
    ax.scatter(*q[:,:2].T,s=13,clip_on=True,facecolors=TEAL,ec='white',linewidths=.35,zorder=4)
    ax.annotate('',xy=(.54*np.cos(u.yaw),.54*np.sin(u.yaw)),xytext=(0,0),
                arrowprops=dict(arrowstyle='-|>',mutation_scale=10,lw=1.6,color=A,shrinkA=0,shrinkB=0),zorder=5)
    ax.scatter(0,0,s=28,facecolors=A,edgecolors='white',linewidths=.7,zorder=6)
    ax.set_xticks([-.6,0,.6])
    ax.set_yticks([-.6,0,.6])
    ax.set_xlim(-.72,.72)
    ax.set_ylim(-.72,.72)
    if j: ax.tick_params(labelleft=False)
    text(a,l+63,194,f'{int(u.cells)} excluded cells',8,MUT)
    ax.set_xlabel('x offset (m)')
    if not j: ax.set_ylabel('y offset (m)')
text(a,418,202,'(c)   Beam loss above 3 dB',9,INK,True)
ax=f.add_axes([348/W,58/H,156/W,125/H])
pos=np.arange(12)
ax.invert_yaxis()
ax.set_yticks(pos,[str(k) for k in x.index])
ax.set_xticks([0,8,16,24,32])
ax.set_xlim(0,32.2)
ax.set_ylim(11.55,-.55)
ax.set_xlabel('Failures per 32 headings')
ax.grid(axis='x',lw=.5,color='#d6e2e5')
ax.set_axisbelow(True)
for i,label in enumerate(ax.get_yticklabels()):
    if i in (2,6): label.set_weight('bold')
    if i==6: label.set_color(B)
for i,row in enumerate(x.itertuples()):
    ax.plot([row.away,row.facing],[i,i],color=LINE,lw=1.5)
    ax.scatter(row.away,i+(.16 if row.away==row.facing else 0),s=17,marker='o',fc=A,ec=A,linewidths=.6,zorder=3,clip_on=False)
    ax.scatter(row.facing,i-(.16 if row.away==row.facing else 0),s=20,marker='D',fc='none',ec=B,linewidths=1.05,zorder=4,clip_on=False)
    if i==6:
        for val,c in [(row.away,A),(row.facing,B)]:
            ax.text(val+1.2,i,str(val),va='center',ha='left',fontsize=8,color=c,fontweight='bold')
ax.set_ylabel('TX')
text(a,426,194,'Two headings per side at each RX',7.7,MUT)
a.plot([17,29],[15,15],color=MUT,lw=1.45)
text(a,33,15,'Mesh at TX height',7.9,ha='left')
a.scatter(114,15,s=16,color=TEAL)
text(a,120,15,'Cell center',7.9,ha='left')
a.plot([174,188],[15,15],color=B,lw=1,ls='--')
text(a,192,15,'0.40 m radius',7.9,ha='left')
a.annotate('',xy=(265,15),xytext=(249,15),arrowprops=dict(arrowstyle='-|>',color=A,mutation_scale=9,lw=1.6))
text(a,266,15,'Panel yaw',7.9,ha='left')
a.scatter(330,15,fc='white',ec=B,s=20,marker='D',linewidths=1.05)
text(a,337,15,'RX faces TX',7.9,ha='left')
a.scatter(416,15,s=16,color=A)
text(a,423,15,'RX faces away',7.9,ha='left')
write(f,'proximity')

