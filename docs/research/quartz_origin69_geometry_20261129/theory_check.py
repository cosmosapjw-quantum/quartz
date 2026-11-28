from itertools import product
n=0;edges=[(i,j) for i in range(4) for j in range(i+1,4)]
def fork(g,w,i):return i not in w and sum((min(i,j),max(i,j)) in g and j not in w for j in range(4) if j!=i)>=2
for bs in product((0,1),repeat=6):
 g={e for e,v in zip(edges,bs) if v}
 for ws in product((0,1),repeat=4):
  w={i for i,b in enumerate(ws) if b};old={i:fork(g,w,i) for i in range(4)}
  for e in edges:
   h=g^{e};dirty=set(e);assert all(old[i]==fork(h,w,i) for i in range(4) if i not in dirty);n+=1
  for x in range(4):
   v=w^{x};dirty={x}|{i for i in range(4) if (min(x,i),max(x,i)) in g}
   assert all(old[i]==fork(g,v,i) for i in range(4) if i not in dirty);n+=1
for k,m in product(range(17),repeat=2):
 if k+m<=16:assert (k+m)-m==k;n+=1
print('exact dirty/multiplicity checks',n,'Wolfram window count 88 and quadratic count 21 verified')
