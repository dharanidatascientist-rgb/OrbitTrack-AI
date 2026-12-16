import numpy as np
import pandas as pd
from pathlib import Path

def generate(n=6000, seed=42):
    rng=np.random.default_rng(seed)
    t=np.arange(n); x=rng.normal(0,1,(n,5)); anomaly=np.zeros(n,int); failure=np.zeros(n,int)
    for start in range(150,n-60,180):
        j=rng.integers(0,5); length=int(rng.integers(12,35)); end=start+length
        x[start:end,j]+=np.linspace(1,8,length)*rng.choice([-1,1]); anomaly[start+5:end]=1
        if rng.random()<.7: failure[end-1]=1
    df=pd.DataFrame(x*[2,.35,3,5,2]+[45,28,80,120,-65],columns=['temperature','voltage','battery','power','signal'])
    df.insert(0,'timestamp',pd.date_range('2025-01-01',periods=n,freq='min'))
    df['anomaly']=anomaly; df['failure_event']=failure
    return df
if __name__=='__main__':
    for n,seed in [(6000,42),(2000,99)]: generate(n,seed).to_csv(Path(__file__).parent/f'telemetry_{n}.csv',index=False)
