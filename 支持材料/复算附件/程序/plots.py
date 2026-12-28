"""在复算值目录中运行。图像标示的是论文图上的位置与估读量，并非原始样本。"""
import csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
fonts={s.name for s in fm.fontManager.ttflist}
cn=next((s for s in ['STHeiti','PingFang SC','Arial Unicode MS','Noto Sans CJK SC','Microsoft YaHei','SimHei','Source Han Sans SC'] if s in fonts),None)
if cn is None:raise RuntimeError('需要可用中文字体，例如 Noto Sans CJK SC')
plt.rcParams.update({'font.family':[cn,'DejaVu Sans'],'font.size':9,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'black','axes.linewidth':.6,'axes.labelcolor':'black','axes.unicode_minus':False,'axes.axisbelow':True,'xtick.color':'black','ytick.color':'black','axes.titleweight':'normal','axes.titlesize':10,'pdf.fonttype':42,'xtick.major.size':3,'ytick.major.size':3,'legend.frameon':False,'legend.fontsize':8.6,'text.color':'black'})
blue='black';orange='black';green='black';dgray='black'
def read(name):
 with open(name+'.csv',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def get(rows,key):return np.array([float(r[key]) for r in rows])
def finish(fig,name):
 for ax in fig.axes:ax.grid(False)
 fig.savefig(name+'.png',dpi=320,facecolor='white')
 fig.savefig(name+'.pdf',metadata={'CreationDate':None,'ModDate':None},facecolor='white');plt.close(fig)
def scatter():
 fig,axs=plt.subplots(1,2,figsize=(7.05,2.55),layout='constrained',gridspec_kw={'width_ratios':[1,1.25]})
 t=read('visible24');x=get(t,'A上沿');y=get(t,'D上沿');a=axs[0]
 a.set_title('A   两组散点的上沿坐标',loc='left')
 xp=np.arange(404,439);a.plot(xp,.32220694*xp+214.29022,lw=.7,color=orange,zorder=2)
 a.scatter(x,y,s=21,facecolor='none',linewidth=.95,edgecolors=blue,zorder=3)
 a.set(xlabel='图 6(a) 红色上沿（像素行）',ylabel='图 6(d) 绿色上沿（像素行）')
 a.text(.04,.9,'r = 0.987',transform=a.transAxes)
 t=read('edge_shifts');t=[s for s in t if int(s['起列'])==8]
 x=get(t,'循环平移列数');y=get(t,'相关');a=axs[1];a.set_title('B   下沿错位后，对应关系减弱',loc='left')
 a.plot(x,y,color=blue,lw=.7);a.scatter([0],[y[x==0][0]],color=orange,s=16,zorder=5)
 a.text(15,.68,'0.711',color=orange);a.set(xlim=(-335,335),ylim=(-.19,.81),xticks=[-300,-150,0,150,300],xlabel='横向循环平移（像素列）',ylabel='下沿相关系数')
 finish(fig,'P4对照')
def hgap():
 q=read('fig5_RISTI_trace');x=get(q,'interval');y=get(q,'approx_decline_minus_discover')
 f,a=plt.subplots(figsize=(7.04,2.08),layout='constrained')
 a.plot(x,y,color=blue,lw=.92)
 for t in [0.10,0.11,0.13]:a.axhline(t,color=dgray,lw=.55,ls=(0,(3,3)))
 for u,v,z in [(97,138,.13),(147,198,.1),(205,260,.13)]:
  a.plot([u,v],[z+.005,z+.005],color='black',lw=1.4)
 for k in [50,100,200]:
  a.scatter(k,y[k-1],color=orange,s=15,zorder=6);a.text(k+2,y[k-1]+(.0064 if k==100 else .002),str(k),color=orange,fontsize=8)
 a.set(xlim=(0,289),xticks=[0,24,48,72,96,120,144,168,192,216,240,264,288],xlabel='图 5 时段编号（每时段 5 分钟）',ylabel='两线的 H 值之差',ylim=(min(.078,y.min()-.002),max(.148,y.max()+.003)))
 finish(f,'P6间距')
def density():
 t=read('fig7_calibration');fig,a=plt.subplots(figsize=(7.04,2.42),layout='constrained')
 pos=np.array([[s*6+i for i in range(5)] for s in range(4)]).flatten()
 m=get(t,'frame_ms')-get(t,'printed_ms');lo=get(t,'all_methods_min_ms')-get(t,'printed_ms');hi=get(t,'all_methods_max_ms')-get(t,'printed_ms')
 a.axhline(0,lw=.9,color='black')
 for i in range(4):
  s=slice(i*5,i*5+5)
  a.errorbar(pos[s],m[s],yerr=[m[s]-lo[s],hi[s]-m[s]],fmt='o',lw=1.05,capsize=2,markersize=4,color=blue)
  a.text(i*6+2,.091,['1,024 B','4,096 B','8,192 B','16,384 B'][i],ha='center',fontsize=9)
 a.scatter(12,m[10],marker='D',s=23,color=orange,zorder=5)
 a.text(12.55,-.182,'−0.180 ms',color=orange)
 a.set(xlim=(-1,23),xticks=pos,xticklabels=['N','W','S','128','256']*4,ylim=(-.208,.113),ylabel='密度质心减表列均值（ms）')
 a.tick_params(axis='x',labelsize=8)
 finish(fig,'P4密度')
def qos():
 data=read('fig6-4');fig,a=plt.subplots(figsize=(7.04,2.52),layout='constrained')
 a.set_axisbelow(True)
 a.plot([0,190],[0,190],'--',color=green,lw=1.2,label='单次上限')
 for j,(key,col,symbol) in enumerate([('QoSbased',orange,'s'),('FCFS',blue,'o'),('LCFS',dgray,'^')]):
  r=[z for z in data if z['组别']==key];x=get(r,'推定横值');y=get(r,'线段估计纵值')
  a.plot(x,y,marker=symbol,color=col,label=key,markersize=3.8,markerfacecolor='white' if j==1 else 'black',lw=[1.3,.75,.85][j],linestyle=['-','-',':'][j])
  a.text(193,y[-1]+[0,-5,6][j],str(round(y[-1])),fontsize=8,color=col,va='center')
 a.text(97,35,'一次求和的允许范围',ha='center',color=green);a.set(xlabel='请求数量（约）',ylabel='系统总满意度',xlim=(0,213),ylim=(0,360),xticks=(0,30,50,70,110,130,160,190))
 a.legend(loc='upper left',ncols=2);finish(fig,'P1上界')
if __name__=='__main__':scatter();hgap();density();qos()
def local_density():
 t=read('density_8192_columns')
 x=get(t,'x_ms'); d=get(t,'visible_density')
 fig,a=plt.subplots(figsize=(3.65,2.9),layout='constrained')
 a.plot(x,d,color='black',lw=1.1)
 a.axvline(1.5039074516,color='black',lw=.95,linestyle='--')
 a.axvline(1.684,color='black',lw=1.15,linestyle=':')
 a.text(1.53,2.94,'积分均值 1.504',va='top',fontsize=8.4)
 a.text(1.71,2.34,'表列 1.684',va='top',fontsize=8.4)
 a.set(xlim=(1.08,2.23),xticks=[1.2,1.4,1.6,1.8,2.0,2.2],ylim=(0,3.1),xlabel='时延（ms）',ylabel='概率密度（1/ms）')
 finish(fig,'P4局部')
if __name__=='__main__':local_density()

def paired_edges():
 t=read('edge667')
 # 取去掉轴框后的最前 100 列，保持各自的原图像素标度。
 x=get(t,'相对横坐标')[:100]
 fig,axes=plt.subplots(2,1,sharex=True,figsize=(7.04,2.4),layout='constrained')
 for a,col,label in zip(axes,['A下沿','D下沿'],['图 6(a)    none','图 6(d)    SHA1RSA']):
  y=get(t,col)[:100]
  a.plot(x,y,color='black',lw=1,marker='.',markersize=1.9)
  a.set(ylabel='像素行',xlim=(8,107))
  a.invert_yaxis()
  a.set_title(label,loc='left',fontsize=9.5,pad=1.3)
 axes[1].set(xticks=[8,18,28,38,48,58,68,78,88,98,107],xlabel='相对各自纵轴的水平位置（像素列）')
 finish(fig,'P4下沿')

if __name__=='__main__':paired_edges()

def variations():
 t=read('fig5_RISTI_trace')
 u=get(t,'approx_H_DECLINE');v=get(t,'approx_H_DISCOVER')
 f,axes=plt.subplots(2,2,sharey=True,figsize=(7.1,3.32),layout='constrained')
 # 同一纵轴，横坐标取三点中间的时段。按整段编号标注，不做平移。
 pairs=[(10,60),(100,135),(150,195),(205,255)]
 for ax,(a,b) in zip(axes.flat,pairs):
  xx=np.arange(a+1,b)
  ax.axhline(0,lw=.4,ls=(0,(2,3)),color='black')
  ax.plot(xx,np.diff(u[a-1:b],n=2)*1e3,'k-',lw=.85,marker='o',markersize=2.3,markeredgewidth=.55,markerfacecolor='white',label='DECLINE')
  ax.plot(xx,np.diff(v[a-1:b],n=2)*1e3,lw=.9,ls=(0,(3,1.5)),color='black',label='DISCOVER')
  ax.set(ylim=(-17,17),yticks=[-15,0,15],xlim=(a,b),xticks=np.rint(np.linspace(a,b,6)).astype(int))
  ax.set_title('时段 '+str(a)+'–'+str(b),loc='left',fontsize=9.7,pad=2)
  ax.tick_params(labelsize=8)
 for ax in axes[:,0]:ax.set_ylabel('二阶差分 × 1000',fontsize=8.8)
 for ax in axes[1]:ax.set_xlabel('中间时段编号')
 finish(f,'P6起伏')
if __name__=='__main__':variations()
