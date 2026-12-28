"""画图 6-3 两条曲线的垂直间距。python3 gen_fig_gap.py 读数目录 输出目录。
使用 matplotlib 与 numpy。建议系统安装冬青黑体、思源黑体或黑体。
"""
import csv,sys
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm

def draw(src,out):
    out.mkdir(exist_ok=True,parents=True)
    with (src/'两条执行时间曲线的间距.csv').open(encoding='utf-8-sig') as f:
        data=list(csv.DictReader(f))
    pts=[x for x in data if int(x['保留'])]
    assert len(pts)==180
    def col(field):return np.array([float(x[field]) for x in pts])
    n=100+30*(col('列')-744.54647177)/(824.57798845-744.54647177)
    g=col('实测行差')
    h=np.median(g[n<130]/(1+(n[n<130]-100)/30))
    assert np.max(np.abs(h*np.interp(n,[100,130,160,190],[1,2,2,3])-col('按首段估计的行差')))<1e-5
    names={x.name for x in fm.fontManager.ttflist}
    font=next(n for n in ['Heiti SC','SimHei','Noto Sans CJK SC','Source Han Sans SC','Hiragino Sans GB','PingFang SC'] if n in names)
    mpl.rcParams.update({'font.family':[font,'DejaVu Sans'],'font.size':10.8,'font.weight':'normal',
        'pdf.fonttype':42,'axes.linewidth':.7,'axes.unicode_minus':False,'lines.solid_capstyle':'round'})
    fig,ax=plt.subplots(figsize=(4.22,2.8))
    fig.subplots_adjust(left=.13,bottom=.222,right=.955,top=.845)
    ax.set(xlim=(99,191),ylim=(.57,3.47),xticks=[100,130,160,190],yticks=[1,2,3])
    ax.set_yticklabels(['1','2','3'])
    ax.axvspan(99,130,fc='#e8f1f6',ls='none',zorder=0)
    ax.grid(axis='y',color='#cad6dc',lw=.65)
    ax.axvline(130,ls=(0,(3,3)),color='#587186',lw=.8)
    ax.axvline(160,ls=':',color='#a3afb9',lw=.8)
    ax.text(114,3.21,'估计间距',ha='center',va='center',fontsize=9.8,color='#153a5c')
    ax.text(145,3.21,'核对后两段',ha='center',va='center',fontsize=9.8,color='#34434b')
    ax.scatter(n,g/h,s=11,edgecolor='none',color='#d55e00',label='原图行差',zorder=3)
    ax.plot([100,130,160,190],[1,2,2,3],c='#0072b2',lw=1.6,marker='o',mfc='white',
        mew=1.25,ms=4.7,label='按比例换算',zorder=4)
    ax.set_xlabel('请求数量',labelpad=1.5)
    ax.set_ylabel('间距倍数',labelpad=2.5)
    for s in ['top','right']:ax.spines[s].set_visible(False)
    for s in ['bottom','left']:ax.spines[s].set_color('#596e7f')
    ax.tick_params(direction='out',length=2.7,pad=3,colors='#23353f')
    ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1.003),handlelength=1.6,
              handletextpad=.48,frameon=False,borderaxespad=0,markerscale=1.15,columnspacing=1.6)
    fig.savefig(out/'执行时间间距.pdf',metadata={'CreationDate':None,'ModDate':None,'Title':'图 6-3 两条执行时间曲线的间距'})
    fig.savefig(out/'执行时间间距.png',dpi=300)
    plt.close(fig)
if __name__=='__main__':draw(Path(sys.argv[1]),Path(sys.argv[2]))

