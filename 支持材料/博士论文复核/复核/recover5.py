"""Five-server inverse test for [1] pp.76,78; [2] pp.17-18; [3] pp.5690,5694.

Python 3, standard library only. No table, mean, job total or load total is
input to the inverse test. Set the target precision before enumerating.
All accept/reject tests use outward rational intervals, including H.
"""
from fractions import Fraction as F
from math import isqrt

SCALE = 10**22
N = 32
# 10000 * H as printed, 10 * unnormalised sum of squared deviations as printed.
TARGETS = ((15914,292), (16010,132), (16074,32), (16087,12))


def log_ratio_lower(z):
    """Lower bound for log((1+z)/(1-z)), 0 <= z <= 1/3."""
    assert 0 <= z <= F(1,3)
    return 2 * sum(z**(2*j+1)/(2*j+1) for j in range(N))


L2 = log_ratio_lower(F(1,3))
TAIL = 2*F(1,3)**(2*N+1)/(2*N+1)/(1-F(1,9))


def log_scaled(n):
    """Natural log in [L,L+2]/SCALE. L(0) is used only in 0 * log 0."""
    if not n:
        return 0
    k = n.bit_length()-1
    assert (k+1)*TAIL*SCALE < 1
    z = F(n-2**k,n+2**k)
    low = k*L2 + log_ratio_lower(z)
    return (SCALE*low)//1


def total_limit(h,q):
    # log 5 - H = sum p log(5p) <= sum p(5p-1) = 5 Q / W^2.
    lower_deficit = F(log_scaled(5),SCALE) - F(2*h+1,20000)
    upper_q = F(2*q+1,20)
    return isqrt((5*upper_q/lower_deficit)//1)


def partitions5(w):
    for a in range(w//5+1):
        for b in range(a,(w-a)//4+1):
            for c in range(b,(w-a-b)//3+1):
                r = w-a-b-c
                for d in range(c,r//2+1):
                    yield (a,b,c,d,r-d)


def run():
    caps = [total_limit(*pair) for pair in TARGETS]
    nmax = max(caps)
    print("W upper bounds from (H,Q) alone", caps)
    logs = [i*log_scaled(i) for i in range(nmax+1)]
    joint = [[] for _ in TARGETS]
    counts = {w:[[] for _ in TARGETS] for w in range(1,nmax+1)}
    for w in range(1,nmax+1):
        denom = w*SCALE
        tol = 2*w*20000
        valid = [(2*h*denom,q) for h,q in TARGETS]
        for x in partitions5(w):
            s = logs[w]-sum(logs[i] for i in x)
            q10 = 2*(5*sum(i*i for i in x)-w*w)
            for j,(centre,q) in enumerate(valid):
                discrepancy = abs(20000*s-centre)
                # The lower/upper log bounds give total uncertainty <= 2/SCALE.
                assert abs(discrepancy-denom)>tol
                match = discrepancy < denom
                if match:
                    counts[w][j].append(x)
                # Exact 10 Q is an even integer. Rounding tolerance 0.5
                # thus permits only the printed value.
                if q10==q and w<=caps[j]:
                    joint[j].append((F(discrepancy,20000*denom),w,x,
                                     F(s,denom),match))
    for j,(h,q) in enumerate(TARGETS):
        print("\nH=%.4f Q=%.1f"%(h/10000,q/10))
        sols = sorted(joint[j])
        print("Candidates after Q",len(sols))
        print("Accepted jointly",[(w,x) for _,w,x,_,yes in sols if yes])
        delta,w,x,hh,_ = next(r for r in sols if not r[-1])
        print("Nearest rejection",w,x,"H=%.12f |H-h|=%.12f"%(hh,delta))
        first = next(w for w,z in counts.items() if z[j])
        print("Smallest W from H alone",first,counts[first][j])
        print("H alone at W=50",counts[50][j])
        print("H alone at W=63",counts[63][j])
    print("\nSmallest common W for the first two printed H",
          next(w for w,z in counts.items() if all(z[:2])))
    print("Smallest common W for all four printed H",
          next(w for w,z in counts.items() if all(z)))
    print("Number of integer multisets at W=63",sum(1 for _ in partitions5(63)))
    print("Total over W=1..63",sum(1 for w in range(1,64) for _ in partitions5(w)))


if __name__=="__main__":
    run()
