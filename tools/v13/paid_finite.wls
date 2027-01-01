Clear[k, z];
q = Table[Binomial[94,48-i-j]/Binomial[96,48],{i,0,1},{j,0,1}];
p=Expand[Sum[q[[i+1,j+1]] z^(2i+j),{i,0,1},{j,0,1}]];
mu=D[p,z]/.z->1;
var=(D[p,{z,2}]/.z->1)+mu-mu^2;
Print[{p,mu,var,Simplify[mu-3/2]}];
If[!TrueQ[mu==3/2 && var==5/4-1/95 && (p/.z->1)==1],Exit[1]];
