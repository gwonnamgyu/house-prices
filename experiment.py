from pathlib import Path
import hashlib
from urllib.request import urlopen
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import (StandardScaler, MinMaxScaler, RobustScaler,
                                   OneHotEncoder, OrdinalEncoder, FunctionTransformer)
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import train_test_split, KFold, cross_validate, GridSearchCV
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
from threadpoolctl import threadpool_limits

OUT = Path('results')
NUM = 'OverallQual GrLivArea TotalBsmtSF GarageCars YearBuilt YrSold YearRemodAdd LotArea FullBath BedroomAbvGr Fireplaces WoodDeckSF'.split()
MISS = ['LotFrontage','MasVnrArea']
CAT = ['Neighborhood','HouseStyle','KitchenQual','Exterior1st','Electrical']
NEW = ['AgeAtSale','TotalArea','YearsSinceRemodel']
SEED = 42
CV = KFold(5, shuffle=True, random_state=SEED)
SCORE = 'neg_root_mean_squared_error'

def data():
    path = Path('train.csv')
    if not path.exists():
        url = 'https://raw.githubusercontent.com/Rswcf/houseprices_kaggle/HEAD/train.csv'
        with urlopen(url, timeout=60) as source:
            path.write_bytes(source.read())
    raw = path.read_bytes().replace(b'\r\n', b'\n').strip()+b'\n'
    assert hashlib.sha256(raw).hexdigest() == '1e18addf81e5e4d347cc17ee6075bbe4a42b7fa26b9e5b063e8f692a5f929d41'
    df = pd.read_csv(path)
    print('Raw shape:', df.shape)
    assert df.shape == (1460,81) and df.Id.is_unique
    assert not df[NUM+['SalePrice']].isna().any().any()
    return train_test_split(df, test_size=.2,random_state=SEED)

def derive(x):
    return x.assign(AgeAtSale=(x.YrSold-x.YearBuilt).clip(lower=0),
                    TotalArea=x.GrLivArea+x.TotalBsmtSF,
                    YearsSinceRemodel=(x.YrSold-x.YearRemodAdd).clip(lower=0))

# imputation, encoding, scaling, selection, derived features
specs = {
    'Base':None, 'Exp-1':('mean','one','std',False,True),
    'Exp-2':('median','ord','min',True,True),
    'Exp-3':('most_frequent','one','rob',True,True)}
for name,i,value in [('Median',0,'median'),('Mode',0,'most_frequent'),
                     ('Label',1,'ord'),('MinMax',2,'min'),('Robust',2,'rob'),
                     ('Unscaled',2,'none'),('Top12',3,True),('Raw19',4,False)]:
    options=list(specs['Exp-1'])
    options[i]=value
    specs[name]=options
for name in ['Exp-2','Exp-3']:
    specs[name+'-All']=(*specs[name][:3],False,True)

def forest(n=100):
    return RandomForestRegressor(n_estimators=n, random_state=SEED,n_jobs=4)

def build(name,model):
    steps=[]
    if name=='Base':
        prep=ColumnTransformer([('num','passthrough',NUM)])
        select=False
    else:
        imp,enc,scale,select,extra=specs[name]
        if extra:
            steps.append(('derive',FunctionTransformer(derive)))
        scaler={'std':StandardScaler(),'min':MinMaxScaler(),'rob':RobustScaler(),
                'none':'passthrough'}[scale]
        encoder=(OneHotEncoder(handle_unknown='ignore',sparse_output=False)
                 if enc=='one' else OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1))
        prep=ColumnTransformer([
            ('num',make_pipeline(SimpleImputer(strategy=imp),scaler),NUM+MISS+(NEW if extra else [])),
            ('cat',make_pipeline(SimpleImputer(strategy='most_frequent'),encoder),CAT)
        ],verbose_feature_names_out=False)
    steps.append(('prep',prep))
    if select:
        steps.append(('select',SelectFromModel(forest(60),threshold=-np.inf,max_features=12)))
    steps.append(('model',LinearRegression() if model=='LR' else forest()))
    return Pipeline(steps)

def run():
    OUT.mkdir(exist_ok=True)
    tr,te=data()
    cols=NUM+MISS+CAT
    x,y=tr[cols],tr.SalePrice
    rows,folds=[],[]
    for name in specs:
        for model in ['LR','RF']:
            r=cross_validate(build(name,model),x,y,cv=CV,scoring=SCORE,return_train_score=True,error_score='raise')
            a,b=-r['train_score'],-r['test_score']
            folds.extend((name,model,i+1,u,v) for i,(u,v) in enumerate(zip(a,b)))
            rows.append(dict(exp=name,model=model,train=a.mean(),cv=b.mean(),sd=b.std(),gap=(b-a).mean()))
            print(name,model,round(b.mean()),flush=True)
    pd.DataFrame(folds,columns=['exp','model','fold','train','valid']).to_csv(OUT/'folds.csv',index=False)
    # Tune best RF preprocessing among the three prescribed experiments only.
    core=rows[:8]
    best=min(core[3::2],key=lambda r:r['cv'])
    gs=GridSearchCV(build(best['exp'],'RF'),{'model__min_samples_leaf':[1,3],
                    'model__max_features':[1.,.7]},cv=CV,scoring=SCORE,return_train_score=True,error_score='raise').fit(x,y)
    grid=pd.DataFrame(gs.cv_results_)
    grid.to_csv(OUT/'grid.csv',index=False)
    g=grid.iloc[gs.best_index_]
    tuned=dict(exp='Grid',model='RF',train=-g.mean_train_score,cv=-g.mean_test_score,
               sd=g.std_test_score,gap=g.mean_train_score-g.mean_test_score)
    winner=min(core+[tuned],key=lambda r:r['cv'])
    print('Locked winner:',winner,'Grid:',best['exp'],gs.best_params_)
    rows.append(tuned)
    predictions=te[['Id','SalePrice']].copy()
    for row in rows:
        name,m=row['exp'],row['model']
        pipe=gs.best_estimator_ if name=='Grid' else build(name,m).fit(x,y)
        p=pipe.predict(te[cols])
        predictions[name+'_'+m]=p
        row.update(n=pipe['model'].n_features_in_,rmse=root_mean_squared_error(te.SalePrice,p),
                   mae=mean_absolute_error(te.SalePrice,p),r2=r2_score(te.SalePrice,p),winner=row is winner)
        if 'select' in pipe.named_steps and m=='RF':
            s=pipe['select']
            pd.DataFrame(dict(feature=pipe['prep'].get_feature_names_out(),
                importance=s.estimator_.feature_importances_,selected=s.get_support())
                ).sort_values('importance',ascending=False).to_csv(OUT/(name+'.csv'),index=False)
    predictions.to_csv(OUT/'predictions.csv',index=False)
    pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(1):
        run()
