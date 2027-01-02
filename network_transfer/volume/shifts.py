"""How much does the field of two electrode pairs move the spikes of one neuron at the ends of its axon?
1. the neuron without field, one synapse, strength tuned to about 1 Hz; its state is kept 60 ms before every spike;
2. from that state the same spike again in the field: TIS at 1, 3, 5 V/m with the beat started at 4 moments, and the control
   (both pairs at 2,000 Hz) at 5 V/m; some neurons also at other places of the block;
3. the whole run again at 5 V/m, to count spikes that are added or lost."""
import sys, os, time, json, collections, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("cell", type=int, help="cell id of cell_list.py")
p.add_argument("weight", type=float, help="first guess of the synaptic strength (uS), e.g. 2.56e-3 for cell 16, 1.7e-4 for cell 43")
p.add_argument("out", type=os.path.abspath, help="result file: <folder>/c<cell>.npz")
p.add_argument("--seconds", type=float, default=8.0)
p.add_argument("--places", action="store_true", help="also away from the center")
a = p.parse_args()
cell, w, maxs, out, places = a.cell, a.weight, a.seconds, a.out, a.places
import numpy as np
from presynaptic import PresynapticCell
from volume.volume_field import Block, place
from spikes import input_times
import settings as S
DT=0.01; PRE=60.0; POST=8.0
c=PresynapticCell(cell,dt=DT,field=True,fast_field=True); h=c.h
B=Block(); B.set_center(1.0)
POS=[(0,0,0)]+([(4,0,0),(7,0,0),(12,0,0),(0,7,0),(16,16,0)] if places else [])
KS=[]
for p in POS:
    pts,ve=place(c,B,p); segs_all=[s for sec in h.allsec() for s in sec]; KS.append([(s.fieldcur.k,s.fieldcur.k2) for s in segs_all])
def put(i):
    for s,(a,b) in zip(segs_all,KS[i]): s.fieldcur.k=a; s.fieldcur.k2=b
put(0); h.distance(0,c.soma(0.5))
ends=[s for s in h.allsec() if not s.children() and s.name().split(".")[-1].split("[")[0] in ("Node","Unmyelin","Myelin","axon")]
ends.sort(key=lambda s:-h.distance(s(1)))
segs=[c.soma(0.5)]+[list(s)[-1] for s in ends]; um=[h.distance(s) for s in segs]            # 0 soma, 1 farthest end, then the others
pv=h.PtrVector(len(segs)); [pv.pset(i,s._ref_v) for i,s in enumerate(segs)]; buf=h.Vector(len(segs)); V=buf.as_numpy()
t1,t2=S.SYN_TAU1_MS,S.SYN_TAU2_MS; tp=t1*t2/(t2-t1)*np.log(t2/t1); fac=1/(-np.exp(-tp/t1)+np.exp(-tp/t2))
h.dt=DT; h.steps_per_ms=round(1/DT); w2=2*np.pi*1e-3
def go(ms,E=0,t0=0,f2=2020):
    """Advance to time ms. Returns crossings [(segment, time)]. The envelope peaks at t0."""
    res=[]; pv.gather(buf); old=V.copy(); k=round(h.t/DT); end=round(ms/DT)
    while k<end:
        n=kicks.get(k)
        if n: c.syn.A+=w*fac*n; c.syn.B+=w*fac*n
        if E: u=(k+.5)*DT-t0; h.s_fieldcur=E*np.sin(w2*2000*u); h.s2_fieldcur=E*np.sin(w2*f2*u)
        h.fadvance(); k+=1; pv.gather(buf)
        for i in np.flatnonzero((V>=-20)&(old<-20)): res.append((int(i),(k-1+(-20-old[i])/(V[i]-old[i]))*DT))
        old[:]=V
    h.s_fieldcur=h.s2_fieldcur=0.0
    return res
kicks=collections.Counter(np.round(input_times(S.INPUT_RATE_HZ,maxs*1000,cell,0,0,purpose=3)/DT).astype(int).tolist())
start=time.time(); lo,hi=None,None
for attempt in range(12):
    h.finitialize(S.V_INIT_MV); keep=collections.deque(maxlen=6); rec=[]; states=[]; verdict=0
    for T in range(20,int(maxs*1000)+1,20):
        s=h.SaveState(); s.save(); keep.append((h.t,s)); new=go(T); rec+=new
        for i,t in new:
            if i==1 and t>360: states.append((t,*max((x for x in keep if x[0]<=t-PRE),key=lambda x:x[0])))
        n=len(states)
        if n>3+1.1*T/1000: verdict=1; break                     # too strong
        if T>=3500 and n==0 or T>=6000 and n<3: verdict=-1; break
    print(cell,'w %.4g'%w,'T',T,'spikes',n,'verdict',verdict,round(time.time()-start),'s',flush=True)
    if verdict==0 or hi and lo and hi/lo<1.01: break
    if verdict>0: hi=w
    else: lo=w
    w=(lo*hi)**.5 if lo and hi else w*(1.3 if verdict<0 else 1/1.3)
rec=np.array(rec).reshape(-1,2); trials=[]; check=[]
data=dict(meta=json.dumps(dict(cell=cell,w=w,T=T,um=[float(x) for x in um],names=[str(s) for s in segs],pos=[list(map(float,p)) for p in POS],scale={str(k):float(v) for k,v in B.scale.items()})),rec=rec)
def save(): np.savez(out,**data)
save(); nsp=0
for t,ts,s in states:
    if t+POST>T: continue
    def window(E,t0,f2): s.restore(); return go(t+POST,E,t0,f2)
    r=window(0,0,0); e=[x for i,x in r if i==1 and abs(x-t)<2]; check.append(abs(e[0]-t) if e else np.nan)
    jobs=[(0,E,p/4,2020) for E in (1.,3.,5.) for p in range(4)]+[(0,5.,0.,2000)]+[(q,5.,p/4,2020) for q in range(1,len(POS)) for p in range(4)]
    at=0
    for q,E,p,f2 in jobs:
        if q!=at: put(q); at=q
        trials+=[(nsp,t,E if f2==2020 else -E,p,i,x,q) for i,x in window(E,t-50.0*p,f2)]    # the spike is p of a beat after a peak
    if at: put(0)
    nsp+=1; data.update(trials=np.array(trials),check=np.array(check)); save()
    print(cell,'spike',nsp,'of',len(states),'repeat without field differs by %.2g'%check[-1],round(time.time()-start),'s',flush=True)
h.finitialize(S.V_INIT_MV); data['full5']=np.array(go(T,5.,0.)).reshape(-1,2); save(); print(cell,'done',round(time.time()-start),flush=True)
