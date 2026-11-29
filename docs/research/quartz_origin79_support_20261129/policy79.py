"""Frozen empirical decision utility. Independent regularizers are explicit hypotheses."""
def reply_index(counts):return min(range(len(counts)),key=lambda i:(int(counts[i]),i))
def cell(r):return 2*int(r['JSD']>=.5)+int(r['SUSC']>=.5)
def contrast(x,b):return min(x[0]-b[0],x[1]-b[1])
def components(rows,a):
 n=len(rows);m=sum(r['arms'][a]['changed'] for r in rows);s=sum(r['arms'][a]['gain'] for r in rows);c=sum(r['arms'][a]['extra'] for r in rows)
 return n,m,s,c
def fit(rows,arms,k=8,beta=2):
 out={key:[{} for _ in range(4)] for key in ('GLOBAL','DIRECT','FACTOR')}
 for a in arms:
  n,m,s,c=components(rows,a);p=m/n;mu=s/m if m else 0.;g=s/n;cost=c/n
  for j in range(4):
   n1,m1,s1,c1=components([r for r in rows if r['bin']==j],a);cost1=(c1+k*cost)/(n1+k)
   direct=(s1+k*g)/(n1+k);pp=(m1+k*p)/(n1+k);mm=(s1+beta*mu)/(m1+beta)
   out['GLOBAL'][j][a]=[g,cost];out['DIRECT'][j][a]=[direct,cost1];out['FACTOR'][j][a]=[pp*mm,cost1]
 return out
def select(table,price):
 if price is None:return 'C0'
 return min(table,key=lambda a:(-round(table[a][0]-price*table[a][1],12),a!='C0',table[a][1],a))
