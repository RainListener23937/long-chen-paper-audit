from build import *
with open('scale.in','w') as file:
    for vals in options:print(vals[0],vals[-1],file=file)
    rules=list(choices())
    print(len(rules),file=file)
    for i,r in enumerate(rules):
        a=list(coeff(r))
        print(group(r),len(a),abs(r[-2])+abs(r[-1]),file=file)
        for v in a:print(*v,file=file)

