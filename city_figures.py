from audit60 import *
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
plt.rcParams.update({'font.size':13,'pdf.fonttype':42})
def panel(ax,v,j,label):
 g=plt.imread(f'urban/{v}_{int(j):03}.jpg')
 ax.imshow(g,cmap='gray',vmin=0,vmax=255)
 ax.set_title(label,pad=4);ax.axis('off')
def line(ax,p,c='#00ebcf',style='-',marker='o'):
 x,=ax.plot(*p[[0,1,2,3,0]].T,ls=style,marker=marker,color=c,lw=1.6,ms=4)
 x.set_path_effects([pe.Stroke(linewidth=3,foreground='#162432'),pe.Normal()])
fig,axes=plt.subplots(3,2,figsize=(7,7),gridspec_kw={'height_ratios':[410,200,288]})
for ax,(v,j),title in zip(axes.flat,R.items(),['Башня','Стеклянный фасад','Арка I','Арка II','Указатель','Рекламный щит']):
 panel(ax,v,j,title+' · '+v);line(ax,P[v,j])
fig.subplots_adjust(0,0,1,.95,.04,.22);fig.savefig('city_refs.pdf',bbox_inches='tight',pad_inches=.02)
fig,axes=plt.subplots(2,2,figsize=(7,5.25))
for row,k in enumerate([('3782','35','D13'),('3750','9','D9')]):
 v,j,t=k
 for ax,(e,r),name in zip(axes[row],A[k],['ORB','Семь опор']):
  panel(ax,v,j,name+' · '+f'{e:.2f}'.replace('.',',')+' пикс.')
  line(ax,P[v,j]);line(ax,project(r),'#ffb22d','--','s')
  ax.set_xlim(*[(55,460),(203,445)][row]);ax.set_ylim(*[(199,0),(392,143)][row])
fig.subplots_adjust(0,0,1,.94,.04,.16);fig.savefig('city_cases.pdf',bbox_inches='tight',pad_inches=.02)
fig,ax=plt.subplots(figsize=(7,3.8))
for i,c,name in [(0,'#394d72','Исходный ORB'),(1,'#007d70','Семь опор')]:
 e=np.array([a[i][0] for a in A.values()])
 t=np.linspace(0,15,601)
 ax.step(t,[(e<=x).mean()*100 for x in t],where='post',color=c,lw=2,ls=['-','--'][i],label=name)
ax.axvline(5,color='#995223',lw=1);ax.set(xlabel='Допуск, пикс.',ylabel='Успешные переносы, %',ylim=(0,100),xlim=(0,15));ax.grid(alpha=.2);ax.legend(loc='lower right',frameon=False)
fig.tight_layout();fig.savefig('city_threshold.pdf')
