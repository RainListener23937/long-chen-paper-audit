"""python3 check63.py 论文与专利/文献1*.pdf
读取文献[1]印刷第75页中的原始 JPEG，不重采样，不另存图像。仅需 pypdf 和 Pillow。
"""
from pathlib import Path
from io import BytesIO
from fractions import Fraction
from PIL import Image
from pypdf import PdfReader
import sys

WINDOWS = [(753,1612,1630), (818,1550,1560),
           (832,1537,1550), (897,1479,1490),
           (913,1452,1470), (978,1355,1372)]

def red_rows(img, threshold):
    spans = []
    for x, lo, hi in WINDOWS:
        rows=[]
        for y in range(lo,hi+1):
            r,g,b=img.getpixel((x,y))
            if r>b and 255000-299*r-587*g-114*b >= threshold*1000:
                rows.append(y)
        assert rows
        spans.append((min(rows),max(rows)))
    return spans

def verify_image(pdf):
    page=PdfReader(pdf).pages[88]
    obj,=page['/Resources']['/XObject'].get_object().values()
    stream=obj.get_object()
    assert str(stream['/Filter'])=='/DCTDecode'
    im=Image.open(BytesIO(stream.get_data())).convert('RGB')
    assert im.size==(1440,2036)
    for k in range(3):
        assert WINDOWS[2*k+1][0]-WINDOWS[2*k][0]==65
    for threshold in range(20,41):
        p=red_rows(im, threshold)
        low1=p[0][0]-p[1][1]-1
        up2=p[2][1]-p[3][0]+1
        low3=p[4][0]-p[5][1]-1
        assert up2<min(low1,low3)
        print(threshold, low1,up2,low3,p)

def verify_recurrence(m,lam,nu,N):
    """给定整数速率和台数的小例子，用到达与离开的直接枚举独立检查推导中的恒等式。"""
    zero=Fraction(0)
    d=[zero]+[Fraction(min(i,m)*nu,lam+min(i,m)*nu) for i in range(1,N+3)]
    prob=[Fraction(1)]
    q=[]; w=[]; z=[]
    for j in range(1,N+2):
        w.append(sum((p*max(i-m+1,0) for i,p in enumerate(prob)),zero)/(m*nu))
        z.append(sum(w,zero)/j)
        new=[zero]*(j+1)
        for i,p0 in enumerate(prob):
            # 从 i+1 个未完者起，逐次比较下一次到达和完成。
            p=p0
            for r in range(i+1,0,-1):
                new[r]+=p*(1-d[r])
                p*=d[r]
            new[0]+=p
        q.append([zero]+[sum(new[k:],zero)-sum(prob[k:],zero) for k in range(1,N+2)])
        prob=new
    for n in range(1,N):
        vn=q[n-1]
        assert all(x>=0 for x in vn)
        for i in range(1,n):
            assert q[n][i]*vn[i+1]<=vn[i]*q[n][i+1]
        if n+1<=N:
            rhs=(1-d[m])*vn[m-1] if m>=2 else zero
            rhs-=sum((d[m]**(i+2-m)*vn[i] for i in range(m,n+1)),zero)
            assert rhs==m*nu*(w[n+1]-2*w[n]+w[n-1])
            lhs=(z[n+1]-2*z[n]+z[n-1])*n*(n+1)*(n+2)
            assert lhs==sum(j*(j+1)*(w[j+1]-2*w[j]+w[j-1]) for j in range(1,n+1))
    for arr in (w,z):
        delta=[b-a for a,b in zip(arr,arr[1:])]
        k=delta.index(max(delta))
        assert all(a<=b for a,b in zip(delta[:k],delta[1:k+1]))
        assert all(a>=b for a,b in zip(delta[k:],delta[k+1:]))

if __name__=="__main__":
    verify_image(Path(sys.argv[1]))
    for m in (1,2,3,4,8,12,17):
        for lam,nu in [(1,2),(1,1),(m,1),(3*m,2),(9*m,1)]:
            verify_recurrence(m,lam,nu,22)
    print("35 组有理数例子通过；全参数结论以证明为准。")
