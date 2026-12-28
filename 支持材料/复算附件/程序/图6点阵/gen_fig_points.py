"""从逐点复核表绘图，参数为输出目录和可选的 CSV 来源目录。"""
import csv,sys
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

folder=Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).resolve().parents[2]/'复算值'/'逐点核对'
def rows(file):
    with (folder/file).open(encoding='utf-8-sig') as f:
        return list(csv.reader(f))[1:]
a=np.array(rows('图6高点配对.csv'),float)
a=a[np.argsort(a[:,0])]
x=a[:,0].astype(int)
p=240+np.rint(43*(a[:,1]-74)/126)
d=a[:,-1]
assert np.array_equal(p,a[:,-2]) and np.array_equal(d,a[:,6])
lag=np.array(rows('图6高低点错位.csv'),int)[:,3]
assert len(lag)==912 and lag[0]==21
for name in ['STHeiti','Heiti SC','Songti SC','Noto Sans CJK SC','SimHei','Microsoft YaHei']:
    try:
        fm.findfont(name,fallback_to_default=False)
        break
    except ValueError:continue
else:
    raise RuntimeError('请安装中文字体 Noto Sans CJK SC')
mpl.rcParams.update({'pdf.fonttype':42,'font.family':['DejaVu Sans',name],'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'axes.unicode_minus':False,'xtick.major.size':2.8,'ytick.major.size':2.8})
fig,(ax,b)=plt.subplots(1,2,figsize=(6.52,2.02),gridspec_kw={'width_ratios':[2.1,1]})
fig.subplots_adjust(left=.085,bottom=.23,right=.982,top=.81,wspace=.32)
c='#165479'
r='#b23c20'
i=np.arange(len(x))
ax.grid(axis='y',lw=.5,color='#d7dce0',zorder=0)
ax.plot(i,p,'o',markersize=7.7,mec=c,mew=1.05,mfc='white',label='用 A 换算',zorder=2)
ax.plot(i,d,'s',markersize=3.2,color=r,label='D 实际格号',zorder=3)
ax.legend(loc='lower left',bbox_to_anchor=(.025,1.01),ncol=2,frameon=False,borderaxespad=0,handletextpad=.25)
ax.set(xlim=(-.8,20.8),ylim=(269.5,284.5),ylabel='D 高度（格）',yticks=[271,274,277,280,283])
ax.set_xticks(i[::3],x[::3],fontsize=8)
ax.set_xlabel('A 列号（按先后等距列出）',labelpad=2)
s=np.arange(len(lag))
s[s>455]-=912
b.scatter(s[abs(s)>1],lag[abs(s)>1],s=4,color='#677e89',alpha=.8,lw=0)
b.scatter(s[abs(s)==1],lag[abs(s)==1],s=14,color=c,lw=0)
b.scatter([0],[lag[0]],s=27,marker='D',color=r,lw=0)
b.set(xticks=[-400,0,400],yticks=[0,3,8,11,16,21],xlim=(-475,475),ylim=(-1.5,23),ylabel='重合点数')
b.set_xlabel('循环错开的格数',labelpad=2)
b.set_title('全部 912 个位置',fontsize=9.2,pad=6)
b.text(70,20.6,'21',ha='left',va='center',color=r,weight='normal')
b.text(73,5.2,'最多 3 个',fontsize=8,color='#344b58')
out=Path(sys.argv[1])
out.mkdir(exist_ok=True,parents=True)
for ext in ['pdf','png']:
    fig.savefig(out/('P4逐点.'+ext),dpi=300,bbox_inches='tight',pad_inches=.03)
