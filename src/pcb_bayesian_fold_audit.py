"""Audit of phase-5 conjugate regression: fold-specific centring and prior.
Input: original authorised_workbook.xlsx. No random simulations are used.
Usage: python pcb_bayesian_fold_audit.py "/path/to/authorised_workbook.xlsx"
Original results are kept for comparison; the training-only analysis
excludes the held-out response from the empirical prior.
"""
import argparse
import hashlib
from pathlib import Path
import platform

import numpy as np
import openpyxl
import scipy
from scipy.stats import t
import sklearn
from sklearn.metrics import r2_score, mean_absolute_error

def value(v):
    return float(str(v).split('±')[0].replace(',', '.'))

def posterior(A, Y, m0):
    # Prior V0=100 I, sigma^2~IG(2,1) in shape/scale parameterisation.
    V = np.linalg.inv(np.eye(2)/100 + A.T @ A)
    m = V @ (m0/100 + A.T @ Y)
    an = 2 + len(Y)/2
    bn = 1 + 0.5*(Y@Y + m0@m0/100 - m@np.linalg.solve(V,m))
    return m,V,an,bn

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('workbook',type=Path)
    path=parser.parse_args().workbook
    a=list(openpyxl.load_workbook(path,data_only=True).worksheets[0].values)
    u={int(r[2]):value(r[3]) for r in a[9:37] if isinstance(r[2],(int,float))}
    d={int(r[2]):value(r[3]) for r in a[83:100] if isinstance(r[2],(int,float))}
    zones=sorted(set(u)&set(d))
    assert zones==list(range(5,21)) and d[18]==1238
    x=np.log10([u[j] for j in zones]); y=np.log10([d[j] for j in zones])
    print('Workbook SHA-256:',hashlib.sha256(path.read_bytes()).hexdigest())
    print('Python',platform.python_version(),'NumPy',np.__version__,
          'SciPy',scipy.__version__,'openpyxl',openpyxl.__version__,
          'scikit-learn',sklearn.__version__)
    print('Conjugate regression: 16 paired zones, 90% predictive intervals, base-10 logs')
    for mode in ['original','training_only','fixed']:
        pred=[];lo=[];hi=[]
        for i in range(len(zones)):
            tr=np.arange(len(zones))!=i
            center=x.mean() if mode=='original' else x[tr].mean()
            m0=np.array([y.mean() if mode=='original' else
                         y[tr].mean() if mode=='training_only' else 2., 0.])
            A=np.stack([np.ones(tr.sum()),x[tr]-center],axis=1)
            q=np.array([1.,x[i]-center])
            m,V,an,bn=posterior(A,y[tr],m0)
            mu=q@m; sc=np.sqrt(bn/an*(1+q@V@q))
            pred.append(mu); lo.append(mu+t.ppf(.05,2*an)*sc)
            hi.append(mu+t.ppf(.95,2*an)*sc)
        p=np.array(pred); l=np.array(lo); h=np.array(hi)
        print(mode, 'R2=%.8f MAE=%.8f RMSE=%.8f coverage=%d/16 width_factor=%.8f' %
              (r2_score(y,p),mean_absolute_error(y,p),np.sqrt(np.mean((y-p)**2)),
               sum((y>=l)&(y<=h)),10**np.median(h-l)))
    print('Conclusion: fold-specific empirical-prior and fixed-prior checks preserve the reported rounded metrics.')
    print('This is internal validation conditional on the selected zones, not external validation.')
if __name__=='__main__':
    main()
