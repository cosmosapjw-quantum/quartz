Print[Resolve[ForAll[{w,v,s,p},Implies[w>=v && v>=0 && s>=0 && p>0,0<=Max[0,w+s-p]-Max[0,v+s-p]<=w-v]],Reals]];
Print[Resolve[ForAll[{w,h,d,p},Implies[0<p<=d && w>=0 && h>=0 && w+h<=d-p, w+h+Max[p,d-w-h]==d]],Reals]];
Print[Resolve[ForAll[{w,h,d,p},Implies[0<p<=d && w>=0 && h>=0 && w+h>d-p, w+h+Max[p,d-w-h]>d]],Reals]];
