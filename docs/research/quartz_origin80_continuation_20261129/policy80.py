"""Fixed-policy terminal payoff, signed tails and pre-action contextual selection."""
def payoff_contrast(candidate,base):
 assert len(candidate)==len(base)==2
 assert all(x in (-1,0,1) for x in list(candidate)+list(base))
 d=[x-y for x,y in zip(candidate,base)];return d,sum(d)/2
def cell(pre,r,mode):
 if mode=='INFO':return 2*int(r['JSD']>=.5)+int(r['SUSC']>=.5)
 assert mode=='TACT'
 return 2*int(len(pre['history'])>=8)+int(sum(e[0] in pre['safe'] and e[1]>0 for e in pre['edges'])>=2)
def sums(rows,a):
 d=[r['arms'][a]['gain'] for r in rows];c=sum(r['arms'][a]['extra'] for r in rows)
 return len(d),sum(d),c,sum(x>0 for x in d),sum(x<0 for x in d),sum(max(0,x) for x in d),sum(max(0,-x) for x in d)
def fit(rows,arms,k=8,beta=2,eta=.5):
 out={name:[{} for _ in range(4)] for name in ('GLOBAL','DIRECT','TAIL','TACT')}
 for a in arms:
  n,s,c,np,nm,sp,sm=sums(rows,a);assert n
  g,c0=s/n,c/n;p0,q0=np/n,nm/n;up0=sp/np if np else 0.;um0=sm/nm if nm else 0.
  for j in range(4):
   out['GLOBAL'][j][a]=[g,c0]
   z=sums([r for r in rows if r['bin']==j],a);n1,s1,c1,n1p,n1m,s1p,s1m=z
   cost=(c1+k*c0)/(n1+k);direct=(s1+k*g)/(n1+k)
   pp=(n1p+k*p0)/(n1+k);pm=(n1m+k*q0)/(n1+k)
   up=(s1p+beta*up0)/(n1p+beta);um=(s1m+beta*um0)/(n1m+beta)
   out['DIRECT'][j][a]=[direct,cost]
   out['TAIL'][j][a]=[pp*up-(1+eta)*pm*um,cost]
   n2,s2,c2,*_=sums([r for r in rows if r['tact']==j],a)
   out['TACT'][j][a]=[(s2+k*g)/(n2+k),(c2+k*c0)/(n2+k)]
 return out
def select(table,price):
 if price is None:return 'C0'
 return min(table,key=lambda a:(-round(table[a][0]-price*table[a][1],12),a!='C0',table[a][1],a))
