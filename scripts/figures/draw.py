"""Editable diagrams for H-RFGS. Dimensions are PostScript points."""
from pathlib import Path
import json
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon,Arc,Circle,Rectangle,FancyBboxPatch,Ellipse,PathPatch
from matplotlib.path import Path as MPath
from matplotlib import patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import font_manager
from matplotlib.lines import Line2D
import pandas as pd

import os
HERE=Path(__file__).resolve().parent
DATA=Path(os.environ.get('HRFGS_FIGURE_DATA', HERE/'numbers'))
OUT=Path(os.environ.get('HRFGS_FIGURE_OUT', HERE/'vector'))
OUT.mkdir(parents=True, exist_ok=True)
D=np.load(DATA/'panels.npz',allow_pickle=False)
family='Arial' if any(f.name=='Arial' for f in font_manager.fontManager.ttflist) else 'DejaVu Sans'
mpl.rcParams.update({'font.family':family,'font.size':8,'pdf.fonttype':42,'ps.fonttype':42,
    'svg.fonttype':'none','mathtext.fontset':'stix','axes.linewidth':.55,'lines.linewidth':1.1,
    'xtick.labelsize':7.5,'ytick.labelsize':7.5,'xtick.major.width':.5,'ytick.major.width':.5,
    'xtick.major.size':2.3,'ytick.major.size':2.3,'axes.spines.top':False,'axes.spines.right':False,
    'xtick.major.pad':2,'ytick.major.pad':2,'axes.labelpad':2,'axes.unicode_minus':True,
    'image.interpolation':'none','savefig.transparent':False,'svg.hashsalt':'radio-field'})
INK='#122e40'; MUT='#425c6d'; LINE='#b6c7ce'; WHITE='#ffffff'; PAPER='#f0f4f5'
A='#175d9c'; B='#b64a1c'; TEAL='#007969'; SKY='#61a5c4'; GOLD='#d79027'; PURPLE='#72569b'
inkmap=LinearSegmentedColormap.from_list('power',['#f5f7f5','#80c5b5','#07777d','#09374f'])
ocean=LinearSegmentedColormap.from_list('diagram',['#e9f1f2','#65b1bf','#115c79','#122d4d'])
warm=LinearSegmentedColormap.from_list('field',['#164970','#248699','#80cfb4','#f6dc8a','#e48034','#a73821'])
phase=LinearSegmentedColormap.from_list('phase',['#3c477c','#287e9c','#65c4b0','#eed587','#d37249','#a13d70','#3c477c'])
def board(w,h):
 f=plt.figure(figsize=(w/72,h/72),facecolor='white')
 ax=f.add_axes([0,0,1,1],xlim=(0,w),ylim=(0,h));ax.set_axis_off()
 return f,ax
def write(f,name):
 f.savefig(OUT/(name+'.pdf'),dpi=340,metadata={'Creator':'Scientific figure renderer','Author':'','CreationDate':None,'ModDate':None})
 f.savefig(OUT/(name+'.svg'),dpi=340,metadata={'Date':None})
 f.savefig(OUT/(name+'.png'),dpi=205)
 plt.close(f)
def text(ax,x,y,s,size=8,c=INK,bold=False,ha='center',va='center',**kw):
 return ax.text(x,y,s,fontsize=size,fontweight='bold' if bold else 'normal',color=c,ha=ha,va=va,**kw)
def line(ax,pts,c=INK,lw=.8,z=2,**kw):
 return ax.plot(*zip(*pts),lw=lw,c=c,zorder=z,solid_capstyle='round',solid_joinstyle='round',**kw)[0]
def poly(ax,pts,fc,ec='none',lw=.35,z=2,**kw):
 p=Polygon(pts,closed=True,facecolor=fc,edgecolor=ec,linewidth=lw,zorder=z,joinstyle='round',**kw)
 ax.add_patch(p);return p
def rect(ax,x,y,w,h,fc='none',ec='none',lw=.5,r=0,z=2,**kw):
 if r:q=FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',fc=fc,ec=ec,lw=lw,zorder=z,**kw)
 else:q=Rectangle((x,y),w,h,fc=fc,ec=ec,lw=lw,zorder=z,**kw)
 ax.add_patch(q);return q
def arrow(ax,p,q,c=INK,lw=1,rad=0,size=7,z=4,ls='solid',border=0):
 a=ax.annotate('',xy=q,xytext=p,annotation_clip=False,arrowprops=dict(arrowstyle='-|>',connectionstyle=f'arc3,rad={rad}',shrinkA=0,shrinkB=0,color=c,linewidth=lw,mutation_scale=size,linestyle=ls),zorder=z)
 if border:a.arrow_patch.set_path_effects([pe.Stroke(linewidth=lw+border,foreground='white'),pe.Normal()])
 return a
def title(ax,x,y,s,w=None):
 text(ax,x,y,s,9,INK,True,'left')
 if w:line(ax,[(x,y-8),(x+w,y-8)],LINE,.64)
def badge(ax,x,y,s,c,w,fs=8):
 rect(ax,x-w/2,y-5.3,w,10.6,WHITE,'none',r=2,z=15,alpha=.95)
 text(ax,x,y,s,fs,c,True,zorder=16)
def raster(ax,a,x,y,w,h=None,cmap=None,vmin=None,vmax=None,z=1):
 if h is None:h=w*a.shape[0]/a.shape[1]
 return ax.imshow(a,extent=(x,x+w,y,y+h),origin='upper',interpolation='none',cmap=cmap,vmin=vmin,vmax=vmax,aspect='auto',zorder=z)
def symbols(ax,x,y,n=4,c=TEAL,r=1,theta=.52):
 # A tilted array panel with actual lattice marks.
 for j in range(n):
  for i in range(n):
   xx,yy=x+(i-(n-1)/2)*r,y+(j-(n-1)/2)*r
   poly(ax,[(xx-.38*r,yy-.4*r),(xx+.38*r,yy-.4*r-.76*r*theta),(xx+.38*r,yy+.4*r-.76*r*theta),(xx-.38*r,yy+.4*r)],c,'none',z=10)
def dish(ax,x,y,s,c,angle=15,flip=1):
 # Parabolic TX icon on a short mast, feed at the focus and three radio arcs.
 z=11
 v=np.deg2rad(angle)
 def tr(q):
  a,b=q
  return (x+flip*s*(a*np.cos(v)-b*np.sin(v)),y+s*(a*np.sin(v)+b*np.cos(v)))
 ax.add_patch(Ellipse((x,y-9.7*s),13*s,3*s,fc='#173748',alpha=.19,ec='none',zorder=z))
 for k in [-1,1]:line(ax,[(x,y),(x+k*5.1*s,y-9*s)],INK,1*s,z)
 line(ax,[(x-6*s,y-9*s),(x+6*s,y-9*s)],INK,1.2*s,z)
 pts=[tr((.061*t*t-2.5,t)) for t in np.linspace(-6.9,6.9,30)]
 poly(ax,pts+[tr((-.9,6.7)),tr((-4.6,3.3)),tr((-4.9,0)),tr((-4.0,-3.8)),tr((-.9,-6.7))],c,INK,.52*s,12)
 for k in [0,-1]:line(ax,[pts[k],tr((4,0))],INK,.62*s,13)
 ax.add_patch(Circle(tr((4,0)),1.35*s,fc=c,ec=INK,lw=.45*s,zorder=13))
 for j in [3.,5.8,8.6]:
  xx=4+j
  line(ax,[tr((4+j*np.cos(u),j*np.sin(u))) for u in np.linspace(-.65,.65,16)],c,.98*s,13)
def antenna(ax,x,y,s=1.):
 # RX, front-facing panel on a desk stand.
 ax.add_patch(Ellipse((x,y-9*s),14*s,3*s,fc='#173748',alpha=.19,ec='none',zorder=10))
 line(ax,[(x,y-9*s),(x,y-3*s)],INK,1.3*s,11)
 line(ax,[(x-4*s,y-9*s),(x+4*s,y-9*s)],INK,1.2*s,11)
 def pt(i,j):return (x+s*(i-5),y+s*((j-5)+(i-5)*.28))
 poly(ax,[pt(-.6,-.6),pt(10.6,-.6),pt(10.6,10.6),pt(-.6,10.6)],WHITE,INK,.65*s,12)
 for j in range(10):
  for i in range(10):
   poly(ax,[pt(i+.12,j+.12),pt(i+.89,j+.12),pt(i+.89,j+.89),pt(i+.12,j+.89)],TEAL,'none',0,13)
def lobby(ax,x,y,w,h):
 # Schematic floor trace informed by the optical support. Orthographic axonometry.
 pp=np.array([[.87,.60,0.],[-.36,.55,.94]])
 outline=[(-5.7,-10.8),(3.8,-10.8),(3.8,-10.2),(8.5,-10.2),(8.5,2.2),(-5.7,2.2)]
 pts=np.array([pp@[i,j,k] for i,j in outline for k in [-.5,2.85]])
 lo,hi=pts.min(0),pts.max(0);sc=min(w/(hi-lo)[0],h/(hi-lo)[1])
 cen=np.array([x+w/2,y+h/2])-sc*(lo+hi)/2
 def p(i,j,k=0):return cen+sc*(pp@[i,j,k])
 def top(i,j,a,b,k=0):return [p(i,j,k),p(a,j,k),p(a,b,k),p(i,b,k)]
 def box(i,j,a,b,k,l,colors,ec='#667b83',lw=.32,z=3):
  light,front,side=colors
  poly(ax,[p(i,j,k),p(a,j,k),p(a,j,l),p(i,j,l)],front,ec,lw,z)
  poly(ax,[p(a,j,k),p(a,b,k),p(a,b,l),p(a,j,l)],side,ec,lw,z)
  poly(ax,top(i,j,a,b,l),light,ec,lw,z)
 def footprint(i,j,a,b,k=.02):
  poly(ax,top(i+.16,j-.22,a+.16,b-.22,k),'#173443','none',0,3,alpha=.14)
 # Plinth and floor joint grid.
 poly(ax,[p(i+.22,j-.26,-.44) for i,j in outline],'#e3e9eb','#e3e9eb',.5,0)
 for k in [0,1,2,3]:
  i,j=outline[k];a,b=outline[k+1]
  poly(ax,[p(i,j,-.38),p(a,b,-.38),p(a,b),p(i,j)],('#bfcbcf' if k==3 or k==1 else '#a1b2bc'),'#81939b',.45,1)
 poly(ax,[p(i,j) for i,j in outline],'#f4f1e8','#91a1a6',.6,2)
 for a in np.arange(-5.7,8.51,1.4):line(ax,[p(a,-10.8 if a<3.8 else -10.2),p(a,2.15)],'#d9d8cf',.24,2)
 for b in np.arange(-10.2,2.25,1.4):line(ax,[p(-5.7,b),p(8.49,b)],'#d9d8cf',.24,2)
 # Glazed back wall, structural piers, and recessed openings.
 wall=['#fcfbf6','#e4dccc','#d3d1c9'];edge='#758792'
 for a,b in [(-5.7,-1.4),(1.4,3.85),(4.8,8.45)]:
  box(a,1.93,b,2.23,0,.6,wall,edge,z=3)
  box(a,2.02,b,2.12,.6,2.36,('#e8f3f6','#b0cdd3','#92b6c1'),edge,z=3)
  for i in np.linspace(a,b,5):box(i-.05,1.9,i+.05,2.15,.58,2.5,wall,edge,z=3)
  box(a,1.86,b,2.28,2.32,2.62,wall,edge,z=3)
 for a,b in [(-10.8,-8.8),(-8.8,-5.24),(-5.24,-3.25),(-3.25,-.34),(-.34,2.2)]:
  i=-5.73 if b in [-8.8,-3.25,2.2] else -4.91
  poly(ax,top(i,a,i+.55,b,.01),'#a5a59c','none',z=3,alpha=.35)
  box(i,a,i+.26,b,0,2.65,wall,edge,z=3.2)
  if i< -5.3:
   box(i+.23,a+.17,i+.31,b-.17,.5,2.1,('#e9f7f8','#b6d3d5','#84aebf'),edge,z=3.3)
   for d in np.linspace(a+.15,b-.14,4):box(i+.3,d,i+.34,d+.06,.45,2.16,wall,edge,z=3.4)
   if a!=-10.8:box(i,a,i+1.05,a+.18,0,2.65,wall,edge,z=3.5)
   if b!=2.2:box(i,b-.18,i+1.05,b,0,2.65,wall,edge,z=3.5)
 # Furniture and a service counter.
 wood=['#f1d5a6','#cd9761','#b17c49'];cush=['#b2d1ce','#86aaa9','#6c9696']
 for j in [-3.9,-6.0]:
  footprint(-.86,j,.7,j+.82)
  box(-.84,j,.66,j+.8,0,.28,wood,z=3.7)
  box(-.85,j,.67,j+.82,.28,.54,cush,z=3.7)
  d=j+.65 if j>-5 else j
  box(-.85,d,.67,d+.16,.54,1.05,cush,z=3.7)
  box(-.84,j,-.71,j+.78,.54,.82,cush,z=3.7)
  box(.54,j,.67,j+.78,.54,.82,cush,z=3.7)
  line(ax,[p(-.09,j+.04,.55),p(-.09,j+.7,.55)],'#75999b',.34,4)
 footprint(-.57,-4.98,.47,-4.26)
 box(-.5,-4.9,.45,-4.29,0,.32,wall,z=4)
 box(-.63,-4.99,.56,-4.2,.32,.42,wood,z=4)
 for coords in [(3.85,-5.95,4.8,-1.85),(2.72,-6.1,4.83,-5.38)]:
  i,j,a,b=coords;footprint(*coords)
  box(i,j,a,b,0,1.07,wood,z=4)
  box(i-.05,j-.04,a+.05,b+.03,1.07,1.21,wall,z=4)
 for i,j in [(4.3,-3.4),(4.3,-4.5)]:
  box(i-.07,j-.13,i+.05,j+.15,1.2,1.46,wall,z=4)
  box(i-.09,j-.29,i+.09,j+.31,1.39,1.81,('#445f6a','#2a4653','#718e98'),INK,z=4)
 # Low cut walls near the viewer.
 for coords in [(-5.75,-10.84,-3.87,-10.57),(.4,-10.84,3.83,-10.57),(8.32,-4.18,8.52,2.25)]:
  box(*coords,0,.35,wall,edge,z=5)
 for i,j in [(-4.,.9),(3.32,-6.76),(7.76,1.17)]:
  footprint(i-.23,j-.23,i+.23,j+.23)
  box(i-.21,j-.21,i+.21,j+.21,0,.48,wall,z=4.2)
  for u in [.2,1.8,3.,4.5,5.45]:
   a=p(i,j,.4);b=p(i+.39*np.cos(u),j+.39*np.sin(u),1.12+.27*np.sin(4*u))
   line(ax,[a,b],'#427262',.45,5)
   ax.add_patch(Ellipse((a+b*3)/4,.27*sc,.58*sc,angle=np.degrees(.55*np.sin(u)),fc='#6b9583',ec='#3a705d',lw=.27,zorder=5))
 return p

