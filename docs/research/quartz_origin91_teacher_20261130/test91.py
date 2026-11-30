"""Signed payoff/cost posterior, local backoff, zero-game denominator, one-rescue lifecycle."""
from policy91 import distribution,empty,add,metrics,combine,posterior
import math
def run():
 g=empty();l=empty()
 add(g,2,1,1.);add(g,-2,-3,1.);add(l,2,1,1.)
 z=distribution(g,l)
 assert abs(sum(z['p'])-1)<1e-12 and min(z['p'])>0 and z['mass']==1.
 assert z['net']==sum(p*(i-.01*c) for i,p,c in zip(range(-2,3),z['p'],z['cost']))
 assert z['var']>=0 and z['event_var']>=0
 # Signed cost remains present even for no payoff change.
 a=empty();add(a,0,-10,100.);v=distribution(a,a)
 assert v['net']>0
 add(a,0,20,200.);v=distribution(a,a);assert v['net']<0
 q=combine(z,v);assert abs(q['net']-(z['net']+v['net'])/2)<1e-12
 # Complete episode denominator, including all-proof game, is not eligible-root mean.
 assert metrics([('f',2,10),('f',0,0)])['net']==.95
 assert abs(metrics([('f',2,10),('g',0,0)])['net']-.95)<1e-14
 print('test91 posterior, signed cost, mixture, full-game denominator PASS')
if __name__=='__main__':run()
