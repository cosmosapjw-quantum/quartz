Print[Table[And@@(Function[w,Equivalent[And@@Table[Complement[w,{b}]!={}, {b,n}],Length[w]>=2]]/@Subsets[Range[n]]),{n,1,9}]];
Print[Resolve[ForAll[{p,q,x,y},Implies[0<=p<=1 && 0<=q<=1 && x>0 && y>0, Equivalent[x+(1-p)y<=y+(1-q)x,p y>=q x]]],Reals]];
