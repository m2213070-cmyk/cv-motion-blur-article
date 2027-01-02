import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig,ax=plt.subplots(figsize=(6,3.55))
ax.set(xlim=(0,6),ylim=(0,3.55)); ax.axis('off')
def box(x,y,w,s,c='#e6eff8'):
 ax.add_patch(FancyBboxPatch((x,y),w,.64,boxstyle='round,pad=0.01,rounding_size=0.07',facecolor=c,edgecolor='#335672',lw=1.1))
 ax.text(x+w/2,y+.32,s,ha='center',va='center',fontsize=12,color='#102f44')
def arrow(x,y,u,v):ax.annotate('',(u,v),(x,y),arrowprops=dict(arrowstyle='-|>',lw=1.4,color='#335672'))
box(.05,2.85,3.37,'Опорный кадр и контур')
box(3.64,2.85,2.31,'Целевой кадр')
box(.05,1.9,3.37,'Признаки ORB для каждой\nиз семи версий опоры')
box(3.64,1.9,2.31,'Признаки ORB')
for x in (1.73,4.79):arrow(x,2.85,x,2.54);arrow(x,1.9,x,1.59)
box(.05,.95,5.9,'Сопоставление признаков и оценка\nгомографии для каждой версии','#e2f3ef')
arrow(3,.95,3,.65)
box(.05,.01,5.9,'Выбор гомографии и перенос четырёх вершин','#e2f3ef')
fig.savefig('scheme.pdf',bbox_inches='tight',pad_inches=.02)
