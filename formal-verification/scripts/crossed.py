import numpy as np
from scipy import stats
from scipy.optimize import minimize
def fit(x):
    u=x.mean()
    b=x.mean(axis=1)-u
    m=x.mean(axis=0)-u
    e=x-u-b[:,None]-m
    df=np.array([len(x)-1,3,3*(len(x)-1)])
    ms=np.array([4*b@b,len(x)*m@m,(e**2).sum()])/df
    # Restricted likelihood in the orthogonal log-variance coordinates.
    opt=minimize(lambda y:df@(y+ms*np.exp(-y)),np.log(np.maximum(ms,1e-8)),
                 jac=lambda y:df*(1-ms*np.exp(-y)),method='SLSQP',
                 constraints={'type':'ineq','fun':lambda y:y[:2]-y[2]},
                 options={'ftol':1e-12})
    assert opt.success,opt.message
    v=np.exp(opt.x)
    interior=v[:2]>v[2]*(1+1e-6)
    total=v[0]+v[1]-v[2]
    if all(interior): dof=total**2/sum(v**2/df)
    elif any(interior): dof=df[:2][interior][0]
    else: dof=df.sum()
    se=np.sqrt(total/x.size)
    h=se*stats.t.ppf(.975,dof)
    return [float(u-h),float(u+h),float(2*stats.t.sf(abs(u)/se,dof))],se,dof
