"""Two connected networks, A in the field and B outside (two_networks.c): does a return connection strengthen the beat?
    cc -O3 -march=native -ffast-math two_networks.c -o two_networks -lm
    python networks.py results.jsonl                     about 25 minutes on one core; finished settings are skipped
Gain = beat modulation of the spikes of a network / modulation that the field alone gives to the spikes of A."""
import json,os,subprocess,sys
from pathlib import Path
import numpy as np
def run(seed=1,sec=20,sh=0,nu=1.1,wAB=1.,wBA=0.,f=0.,wI=4.,delay=20.,spread=.1,J=.7,kI=200,shI=0.,raster='-'):
    o=subprocess.run([str(Path(__file__).with_name('two_networks'))]+[str(x) for x in (seed,sec,sh,nu,wAB,wBA,f,wI,delay,spread,J,kI,shI,raster)],capture_output=True,text=True).stdout.split()
    x=np.array(o,float).reshape(2,9); return [dict(rE=r[0],rI=r[1],n=r[2],m=r[3]-1j*r[4],h=(r[5]-1j*r[6],r[7]-1j*r[8])) for r in x]   # m = complex beat modulation (1 = fully modulated)
def tune(target=1.,nu=1.1,w=1.05,rounds=9,sec=9,**k):
    """background of A and strength A to B that give both networks the target rate"""
    sn,sw=.12,.12; pn=pw=0
    for i in range(rounds):
        a,b=run(sec=sec,nu=nu,wAB=w,seed=90+i,**k); 
        dn,dw=np.sign(target-a['rE']),np.sign(target-b['rE'])
        if pn and dn!=pn: sn/=2.5
        if pw and dw!=pw: sw/=2.5
        gn=min(1,abs(np.log((a['rE']+.02)/target))/.3); gw=min(1,abs(np.log((b['rE']+.02)/target))/.3)
        nu*=1+dn*sn*gn; w*=1+dw*sw*gw; pn,pw=dn,dw
    return nu,w,a['rE'],b['rE'],a['rI'],b['rI']
SH=.5; m0=2*np.pi*SH/50; OUT=sys.argv[1]
done={json.loads(l)['key'] for l in open(OUT)} if os.path.exists(OUT) else set()
def point(name,nu=1.14,w=1.38,seeds=3,sec=80,shs=(SH,),tuned=None,**k):
    key=name+json.dumps(k,sort_keys=True)
    if key in done: return
    nu,w,*r=tune(nu=nu,w=w,rounds=8,**k) if tuned is None else tuned
    for sh in shs:
        R=[run(seed=s,sec=sec,nu=nu,wAB=w,sh=sh,**k) for s in range(1,seeds+1)]
        rec=dict(key=key,name=name,nu=nu,w=w,sh=sh,rates=[[x[n][q] for n in (0,1) for q in ('rE','rI')] for x in R],m=[[[x[n]['m'].real,x[n]['m'].imag] for n in (0,1)] for x in R],n=[[x[n]['n'] for n in (0,1)] for x in R],**k)
        open(OUT,'a').write(json.dumps(rec)+'\n')
        g=lambda n:abs(np.mean([x[n]['m'] for x in R]))/(2*np.pi*(sh or SH)/50); print(name,k,'sh',sh,'rates',np.round(np.mean(rec['rates'],0),2),'gain A %.2f B %.2f'%(g(0),g(1)),'noise %.2f'%(2/np.sqrt(sum(x[1]['n'] for x in R))/m0),flush=True)

T=json.loads([l for l in open(OUT) if json.loads(l)['key'].startswith('loop') and json.loads(l)['wBA']==.1][0]); T=(T['nu'],T['w'])     # the rate does not depend on the delay
for d in (25,15,5,35,45,10,20,30,40,50): point('delay',f=.1,wBA=.1,delay=d,tuned=T)
point('loop',f=.1,wBA=.125,delay=23)
for f,nu,w in ((0,1.29,1.54),(.2,1.13,1.31),(.3,1.05,1.2)): point('within',f=f,wBA=0,delay=23,nu=nu,w=w)
point('size',f=.1,wBA=.1,delay=23,shs=(0,.125,.25,1.),tuned=T)
for d in (23,27): point('delay',f=.1,wBA=.1,delay=d,tuned=T)
