s={-1,0,0,2};
v[n_,0]:=0;
v[n_,b_]/;n==b:=n Mean[s];
v[n_,b_]:=v[n,b]=Mean[Max[v[n-1,b],#+v[n-1,b-1]]& /@ s];
Print[Table[Table[v[n,b],{b,0,n}],{n,1,5}]];
Print[Table[With[{x=Sort /@ Tuples[s,t]},Mean[x]],{t,1,5}]];
