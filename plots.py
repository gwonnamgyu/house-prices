import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment import OUT, NUM, MISS, CAT, data, pd, np
tr,_=data()
OUT.mkdir(exist_ok=True)
cols=NUM+MISS+CAT
d=tr[NUM+MISS+['SalePrice']]
q,r=d.quantile(.25),d.quantile(.75)
stats=d.describe().T
stats['outliers']=((d<q-1.5*(r-q))|(d>r+1.5*(r-q))).sum()
stats['skew']=d.skew()
stats.to_csv(OUT/'stats.csv')
pd.DataFrame(dict(missing=tr.isna().sum(),pct=tr.isna().mean()*100,
                  used=tr.columns.isin(cols))).to_csv(OUT/'missing.csv')
d.corr().to_csv(OUT/'corr.csv')
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
blue,green='#255684','#088475'
def save(name):
    plt.tight_layout()
    plt.savefig(OUT/(name+'.png'),dpi=175,bbox_inches='tight')
    plt.close()
fig,axs=plt.subplots(2,2,figsize=(8,4.8))
for ax,x,label in zip(axs[0],[tr.SalePrice/1000,tr.GrLivArea],['SalePrice ($1,000)','GrLivArea (sq ft)']):
    ax.hist(x,bins=32,color=blue,edgecolor='white')
    ax.set(xlabel=label,ylabel='Count')
axs[1,0].boxplot(tr.GrLivArea,orientation='horizontal',flierprops=dict(markersize=3))
axs[1,0].set(xlabel='GrLivArea (sq ft)',yticks=[])
v=tr.KitchenQual.value_counts().reindex(['Fa','TA','Gd','Ex'])
axs[1,1].bar_label(axs[1,1].bar(v.index,v,color=green))
axs[1,1].set(xlabel='KitchenQual',ylabel='Count',ylim=(0,v.max()*1.22))
save('eda')
keys=['SalePrice','OverallQual','GrLivArea','GarageCars','TotalBsmtSF','YearBuilt','LotArea']
a=d[keys].corr().values
fig,ax=plt.subplots(figsize=(7.7,4.2))
plt.colorbar(ax.imshow(a,vmin=-1,vmax=1,cmap='RdBu',aspect='auto'))
ax.set_xticks(range(7),keys,rotation=25,ha='right')
ax.set_yticks(range(7),keys)
for (i,j),z in np.ndenumerate(a):
    ax.text(j,i,f'{z:.2f}',ha='center',va='center',color='white' if z>.55 else 'black')
save('heat')
if (OUT/'Exp-3.csv').exists():
    fig,axs=plt.subplots(1,2,figsize=(9,4.5))
    for ax,name in zip(axs,['Exp-2','Exp-3']):
        t=pd.read_csv(OUT/(name+'.csv')).head(12).iloc[::-1]
        bars=ax.barh(t.feature,t.importance*100,color=[green if f in ['TotalArea','AgeAtSale','YearsSinceRemodel'] else blue for f in t.feature])
        ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=9)
        ax.set(title=name,xlim=(0,65),xlabel='Importance (%)')
    save('importance')
if (OUT/'predictions.csv').exists():
    p=pd.read_csv(OUT/'predictions.csv')
    rows=[]
    for high,g in p.groupby(p.SalePrice>tr.SalePrice.quantile(.75)):
        for name in ['Base_RF','Grid_RF']:
            e=g[name]-g.SalePrice
            rows.append([high,len(g),name,(e**2).mean()**.5,e.abs().mean()])
    pd.DataFrame(rows,columns=['high','n','model','rmse','mae']).to_csv(OUT/'segments.csv',index=False)
