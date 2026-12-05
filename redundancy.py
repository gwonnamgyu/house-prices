"""Additional training-only diagnostics for Week 05. Run after experiment.py."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import cross_validate
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits
from experiment import data, build, CV, SCORE, OUT, NUM, MISS, CAT, SEED

class IndependentColumns(TransformerMixin, BaseEstimator):
    """Keep earlier columns. Centering accounts for the model intercept."""
    def fit(self, X, y=None):
        z=X-X.mean(axis=0)
        z=z/np.maximum(np.linalg.norm(z,axis=0),1e-12)
        self.keep_=[]
        self.removed_=[]
        basis=np.empty((len(z),0))
        for i,v in enumerate(z.T):
            if self.keep_:
                r=z[:,self.keep_].T@v
                j=int(np.argmax(abs(r)))
                if abs(r[j])>=0.95:
                    self.removed_.append((i,'correlation',self.keep_[j],r[j]))
                    continue
            residual=v.copy()
            for _ in range(2):  # reorthogonalize for numerical stability
                residual-=basis@(basis.T@residual)
            norm=np.linalg.norm(residual)
            if norm<1e-10:
                self.removed_.append((i,'linear dependence',None,None))
                continue
            self.keep_.append(i)
            basis=np.column_stack([basis,residual/norm])
        assert np.linalg.matrix_rank(z[:,self.keep_])==len(self.keep_)
        return self

    def transform(self,X):
        return X[:,self.keep_]

def run():
    tr,_=data()
    x,y=tr[NUM+MISS+CAT],tr.SalePrice
    rows=[]
    baseline=pd.read_csv(OUT/'folds.csv')
    for model in ['LR','RF']:
        p=build('Exp-1',model)
        p.steps.insert(-1,('filter',IndependentColumns()))
        scores=cross_validate(p,x,y,cv=CV,scoring=SCORE,return_train_score=True,error_score='raise')
        old=baseline.query("exp=='Exp-1' and model==@model").sort_values('fold')
        for k,(a,b) in enumerate(zip(-scores['train_score'],-scores['test_score'])):
            rows.append([model,k+1,a,b,b-old.valid.iloc[k]])
    pd.DataFrame(rows,columns=['model','fold','train','valid','delta']).to_csv(OUT/'filter_cv.csv',index=False)
    p.fit(x,y)
    names=p['prep'].get_feature_names_out()
    removed=[(names[i],reason,names[j] if j is not None else '',r)
             for i,reason,j,r in p['filter'].removed_]
    pd.DataFrame(removed,columns=['removed','reason','retained','r']).to_csv(OUT/'removed.csv',index=False)
    # Shuffle original fields before deriving area/age or encoding dummy columns.
    vals=[]
    for k,(a,b) in enumerate(CV.split(x)):
        p=build('Exp-1','RF').set_params(model__n_jobs=1).fit(x.iloc[a],y.iloc[a])
        imp=permutation_importance(p,x.iloc[b],y.iloc[b],scoring=SCORE,
                                   n_repeats=5,random_state=SEED+k)
        vals.append(imp.importances_mean)
    pi=pd.DataFrame(np.array(vals).T,index=x.columns,columns=[f'fold{i+1}' for i in range(5)])
    pi['sd']=pi.std(axis=1,ddof=0)
    pi['mean']=pi.iloc[:,:5].mean(axis=1)
    pi.sort_values('mean',ascending=False).to_csv(OUT/'permutation.csv',index_label='feature')

if __name__=='__main__':
    with threadpool_limits(1):
        run()
