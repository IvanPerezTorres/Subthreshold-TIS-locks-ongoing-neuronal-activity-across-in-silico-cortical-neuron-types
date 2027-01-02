"""One silent L5 pyramidal neuron (cell 37) outside the field, driven only by the 1,041 neurons of its Blue Brain map, which stand
inside the field and fire at 1 Hz. Every input spike is moved as measured for its neuron type (shifts.py).
Which contacts release is settled once, without field. Then the last 200 ms before every output spike are run again with the moved inputs."""
import sys,os,time,json,collections
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parent.parent)]; import numpy as np
seed,sec,scale,out=int(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]),os.path.abspath(sys.argv[4])        # seed, seconds, strength, result file
from postsynaptic import PostsynapticCell,read_map,COL
from volume.shift_table import read,NP,BEAT
DT=.025; BACK=200.
STAND={'L23_PC':6,'L4_PC':6,'L4_SP':6,'L4_SS':6,'L5_TTPC2':16,'L5_':37,'L6_':21}         # excitatory map types -> simulated neuron
STANDI={'L1_':1,'L23_':32,'L4_':11,'L5_NBC':44,'L5_':43,'L6_':43}                          # inhibitory
def stand(side,name): return next(c for p,c in (STAND if side=='E' else STANDI).items() if name.startswith(p))
table={}
for c in sorted(set(STAND.values())|set(STANDI.values())):
    m,base,sh=read(c); S={E:sh[E,0] for E in (1.,3.,5.,-5.)}; ok=~np.any([np.isnan(S[E]).any(-1) for E in S],0)
    table[c]=(np.argwhere(ok),{E:np.fft.fft(S[E],axis=-1)/S[E].shape[-1] for E in S})
c=PostsynapticCell(37,0,len(read_map(37)['E'])); h=c.h; ms=sec*1000
ev=[]; spk=[]                                       # contact events: (presynaptic spike, contact, time) ; presynaptic spikes: (input, time, cell, row)
con=0; contacts=[]
for k,(side,name,rows) in enumerate(c.inputs):
    r=np.random.default_rng([43,seed,k]); t=np.sort(r.uniform(0,ms,r.poisson(ms/1000))); cell=stand(side,name); row=r.random(len(t)); spread=2.*r.standard_normal()
    ids=range(len(spk),len(spk)+len(t)); spk+=[(k,a,cell,b) for a,b in zip(t,row)]
    for q,(syn,delay,w) in zip(rows,c.sources[k]):
        U,D,F=abs(q[COL['use']]),abs(q[COL['dep']]),abs(q[COL['fac']]); rr=np.random.default_rng([44,seed,con]); u=0.;tf=0.;R=1;ts=0.
        for i,a in zip(ids,t+delay+spread):
            u=(u*np.exp(-(a-tf)/F) if F>0 else U); u=u+U*(1-u) if F>0 else u; tf=a
            if R==0:
                if rr.random()>np.exp(-(a-ts)/D): R=1
                else: ts=a
            if R==1 and rr.random()<u: ts=a; R=0; ev.append((i,con,a))
        contacts.append((syn,side,w*(scale if side=='E' else 1.))); con+=1
spk=np.array(spk); ev=np.array(ev); eI=ev[:,0].astype(int); eC=ev[:,1].astype(int); eT=ev[:,2]
def fac(r,d): p=r*d/(d-r)*np.log(d/r); return 1/(np.exp(-p/d)-np.exp(-p/r))
KICK=[]
for s,side,w in contacts:
    if side=='E': a,b=w*fac(s.tau_r_AMPA,s.tau_d_AMPA),w*s.NMDA_ratio*fac(s.tau_r_NMDA,s.tau_d_NMDA); KICK.append((s,('A_AMPA','B_AMPA','A_NMDA','B_NMDA'),(a,a,b,b)))
    else: a,b=w*fac(s.tau_r_GABAA,s.tau_d_GABAA),w*s.GABAB_ratio*fac(s.tau_r_GABAB,s.tau_d_GABAB); KICK.append((s,('A_GABAA','B_GABAA','A_GABAB','B_GABAB'),(a,a,b,b)))
isE=np.array([c.inputs[int(k)][0]=='E' for k in spk[:,0]])
def moved(E,turn,who='all'):
    """time shift (ms) of every presynaptic spike; turn = the beat starts earlier by this share of its period"""
    d=np.zeros(len(spk))
    for cell,(rows,F) in table.items():
        j=np.flatnonzero(spk[:,2]==cell); rr=rows[(spk[j,3]*len(rows)).astype(int)]; f=F[E][rr[:,0],rr[:,1]]; d[j]=f[:,0].real
        if f.shape[1]>1: d[j]+=2*np.real(f[:,1]*np.exp(2j*np.pi*(spk[j,1]/BEAT+turn)))
    return d if who=='all' else np.where(isE,d,0)
def queue(shift,a=0,b=1e12):
    """{step: [(contact, size)]}; every release is shared between the two steps around its exact time"""
    t=eT+(shift[eI] if shift is not None else 0); q=collections.defaultdict(list); z=np.flatnonzero((t>=a-1)&(t<b+1)); x=t[z]/DT; k=np.floor(x).astype(int); l=x-k
    for i,kk,ll in zip(eC[z].tolist(),k.tolist(),l.tolist()): q[kk].append((i,1-ll)); q[kk+1].append((i,ll))
    return q
V=c.soma(.5)._ref_v; h.dt=DT; h.steps_per_ms=40
def go(k1,q,save=None,stop=False):
    k=round(h.t/DT); res=[]; old=V[0]
    while k<k1:
        if save is not None and k%800==0: s=h.SaveState(); s.save(); save.append((k,s))                 # before this step's releases
        for i,f in q.get(k,()):
            s,names,amp=KICK[i]
            for n,x in zip(names,amp): setattr(s,n,getattr(s,n)+x*f)
        h.fadvance(); k+=1; v=V[0]
        if v>=-20>old:
            res.append((k-1+(-20-old)/(v-old))*DT)
            if stop: return res
        old=v
    return res
t0=time.time(); h.finitialize(-75); qb=queue(None); keep=collections.deque(maxlen=14); base=[]; rows=[]; J=[('none',0,0,'all'),('ctl',-5.,0,'all')]+[(f'{E:g}{w[0]}',E,a/3,w) for E,w in ((5.,'all'),(5.,'exc'),(3.,'all'),(1.,'all')) for a in range(3)]
SH=[None if n=='none' else moved(E,a,w) for n,E,a,w in J]; k=0; todo=[]
print('inputs',len(c.inputs),'contacts',con,'releases/s',len(ev)/sec,flush=True)
while k<ms/DT:
    k+=800; r=go(k,qb,keep)
    for x in r:
        if x>400 and (not base or x-base[-1]>60): todo.append((x,*max((y for y in keep if y[0]*DT<=x-BACK),key=lambda y:y[0])))
        base.append(x)
end=h.SaveState(); print('baseline',len(base),'spikes in',sec,'s; computing',round(time.time()-t0),'s',flush=True)
def save(): np.savez(out,base=np.array(base),rows=np.array(rows),jobs=json.dumps(J),meta=json.dumps(dict(seed=seed,sec=sec,scale=scale)))
save()
for n,(x,k0,s) in enumerate(todo):
    for j,sh in enumerate(SH):
        s.restore(); q=queue(sh,k0*DT,x+12); r=[y for y in go(round((x+10)/DT),q) if abs(y-x)<10]; rows.append((x,j,r[np.argmin(np.abs(np.array(r)-x))]-x if r else np.nan))
    save(); print(n+1,'of',len(todo),[round(y[2]*1e3,1) for y in rows[-len(J):]],round(time.time()-t0),'s',flush=True)
