Clear[h,k,b,loss,x,y];
gain[b_,h_,k_]:=b h+(1-b)k;
identity=Expand[gain[b,h,k]-(h+k)/2-(2 b-1)(h-k)/2];
oracle=FullSimplify[Max[x,y]-(x+y+Abs[x-y])/2,Element[{x,y},Reals]];
law=Flatten[Table[gain[b,h,k]-(h+k)/2,{b,0,1},{h,-2,2},{k,-2,2}]];
Print[{identity,oracle,Length[law],MinMax[law]}];
If[!TrueQ[identity==0 && oracle==0 && Length[law]==50 && MinMax[law]=={-2,2}],Exit[1]]
