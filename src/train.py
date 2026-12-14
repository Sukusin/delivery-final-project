import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.dummy import DummyRegressor
from src.features import FEATURES
from sklearn.metrics import mean_absolute_error

def x(frame): return frame[FEATURES].to_numpy(dtype=np.float64)
def y(frame): return frame.delivery_hours.to_numpy()
def fit_ladder(train,valid,cfg):
    models={'median':DummyRegressor(strategy='median'),
        'linear':make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LinearRegression()),
        'hgb':make_pipeline(SimpleImputer(strategy='median'),HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=1,early_stopping=False,random_state=cfg['seed']))}
    result={}
    for name,m in models.items():
        m.fit(x(train),y(train)); result[name]=float(mean_absolute_error(y(valid),m.predict(x(valid))))
    best=min(result.values()); selected=next(k for k in models if result[k]<=best+cfg['selection_tolerance_mae'])
    return models,result,selected

def predict(model,frame): return np.clip(model.predict(x(frame)),1,168)

def radius(model,cal,cfg):
    residual=np.abs(y(cal)-predict(model,cal)); n=len(residual)
    return float(np.sort(residual)[min(n-1,int(np.ceil((n+1)*cfg['interval_level']))-1)])

def fast_params(model):
    imp,sc,reg=model.steps[0][1],model.steps[1][1],model.steps[2][1]
    coef=reg.coef_/sc.scale_
    return {'coef':coef.tolist(),'intercept':float(reg.intercept_-coef@sc.mean_), 'fill':imp.statistics_.tolist()}

def fast_predict(params,a):
    a=np.asarray(a,dtype=float); a=np.where(np.isnan(a),params['fill'],a)
    return np.clip(a@np.asarray(params['coef'])+params['intercept'],1,168)
