from theory77 import form
from policy77 import midrank, cap
def main():
 assert midrank([0.,.5,.5,1.],.5)==.5
 assert midrank([0.,.5,.5,1.],-.1)==0
 assert midrank([0.,.5,.5,1.],1.1)==1
 assert cap(0,1)==4 and cap(1,0)==16 and cap(.5,.5)==8
 for i in range(101):
  x=i/100
  for j in range(101):
   y=j/100
   assert 4<=cap(x,y)<=16
   assert cap(x,y)>=cap(x,min(1.,y+.01))
   for m in ('ADD','AND','OR','XOR'):assert -1e-15<=form(m,x,y)<=1+1e-15
 print('policy bounds/ties/monotonicity 10201 grid PASS')
if __name__=='__main__':main()
