"""Measured shifts of the presynaptic spikes (shifts.py), by neuron type, place in the block and field."""
import json,os,numpy as np
OUT=os.path.abspath(os.environ.get('TIS_SHIFTS','shifts'))                 # folder with the c<cell>.npz files
BEAT=50.0; NP=4
def read(cell,out=OUT):
    """meta, baseline times (spike, ending), {(E, place): shifts (spike, ending, phase) in ms}; the control has E = -5, one phase"""
    d=np.load(f'{out}/c{cell}.npz'); m=json.loads(str(d['meta'])); rec,tr=d['rec'],d['trials']; n=len(m['um']); J=np.unique(tr[:,0]).astype(int)
    base=np.full((len(J),n),np.nan); sh={}
    for a,j in enumerate(J):
        q=tr[tr[:,0]==j]; t=q[0,1]
        for i in range(n):
            x=rec[(rec[:,0]==i)&(np.abs(rec[:,1]-t)<8),1]
            if not len(x): continue
            base[a,i]=x[np.argmin(abs(x-t))]; z=q[q[:,4]==i]
            for E,pl in {(r[2],int(r[6])) for r in z}:
                k=NP if E>0 else 1; S=sh.setdefault((E,pl),np.full((len(J),n,k),np.nan)); y=z[(z[:,2]==E)&(z[:,6]==pl)]
                for b in range(k):
                    g=y[np.round(y[:,3]*4)==b,5]-base[a,i]
                    if len(g): g=g[np.argmin(abs(g))]; S[a,i,b]=g if abs(g)<3 else np.nan
    return m,base,sh
def beat(S):
    """complex beat-locked part of the shift (us): its size is the amplitude, its angle the beat phase of the latest spikes"""
    return 2*np.mean(S*np.exp(-2j*np.pi*np.arange(S.shape[-1])/S.shape[-1]),-1)*1e3
