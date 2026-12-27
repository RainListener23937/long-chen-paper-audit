"""图 6-4 按档位错开的增量。用法 python3 plot64.py 读数 输出目录。"""
import sys,csv
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm
def draw(src,out):
    out.mkdir(exist_ok=True,parents=True)
    with (src/'图6-4错两档.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    F=np.array([int(r['红线'])for r in rows])
    L=np.array([int(r['蓝线'])for r in rows])
    f,l=np.diff(F),np.diff(L)
    z=94-2*l
    assert (f+2*l).tolist()==[94,96,93,93,95]
    names={x.name for x in fm.fontManager.ttflist}
    font=next(x for x in ['Heiti SC','SimHei','Noto Sans CJK SC','Source Han Sans SC','Hiragino Sans GB','PingFang SC'] if x in names)
    mpl.rcParams.update({'font.family':[font,'DejaVu Sans'],'font.size':10.4,'pdf.fonttype':42,'axes.linewidth':.65,'axes.unicode_minus':False})
    fig,ax=plt.subplots(figsize=(4.45,2.65))
    fig.subplots_adjust(left=.104,right=.96,top=.80,bottom=.24)
    xx=np.arange(5)
    ax.set_axisbelow(True)
    ax.set(xlim=(-.25,4.25),ylim=(3,61),xticks=xx,yticks=[10,20,30,40,50,60])
    ax.set_xticklabels([f'{i}→{i+1}' for i in xx])
    ax.tick_params(length=0,pad=5,labelcolor='#253542')
    ax.grid(axis='y',lw=.55,color='#d4dce0')
    for side in ['right','top','left']:ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color('#8395a0')
    ax.axvspan(2.5,4.25,color='#edf3f5',lw=0,zorder=0)
    ax.plot(xx,f,'o-',color='#b33628',ms=6.5,lw=2,markeredgewidth=.6,label='红线增量')
    ax.plot(xx,z,'D--',color='#135a94',ms=4.7,lw=1.4,markerfacecolor='white',markeredgewidth=1.35,label='94 减两倍蓝线增量')
    for i,v in enumerate(f):
        ax.text(i,v+4.1,str(v),color='#902920',ha='center',va='bottom',fontsize=10.2)
    for i,v in enumerate(z):
        ax.text(i,v-4.9,str(v),color='#10568f',ha='center',va='top',fontsize=10.2)
    ax.text(3.39,54,'末两段',ha='center',va='center',color='#48677d')
    ax.set_xlabel('相邻配对序号',labelpad=3)
    ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.50,1.035),columnspacing=1.4,frameon=False,handletextpad=.4,handlelength=1.8)
    fig.savefig(out/'满意度错位增量.pdf',metadata={'Title':'图 6-4 两组增量的对照','Creator':'Matplotlib','CreationDate':None,'ModDate':None})
    fig.savefig(out/'满意度错位增量.png',dpi=300)
    plt.close(fig)
if __name__=='__main__':draw(*map(Path,sys.argv[1:]))
