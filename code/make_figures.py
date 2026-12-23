import sys
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'code'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd,numpy as np,json
from src.data_io import load_split,FEATURES
from sklearn.metrics import ConfusionMatrixDisplay
rows=pd.read_csv(root/'results/verification/validation_comparison.csv')
fig,ax=plt.subplots(figsize=(10,4))
labels=[]
for _,r in rows.iterrows():
 labels.append(r.model_id.replace('logistic_regression','LR').replace('decision_tree','DT').replace('random_forest','RF').replace('majority','Baseline')+' / '+r.role)
ax.barh(labels[::-1],rows.macro_f1.to_numpy()[::-1],color=['#466980' if r=='main' else '#56a3a6' for r in rows.role][::-1]);ax.set_xlim(0,.7);ax.set_xlabel('Validation Macro-F1');fig.tight_layout();fig.savefig(root/'image/07_九模型与基线验证比较.png',dpi=180);plt.close(fig)
records=json.loads((root/'results/verification/verified_artifacts.json').read_text())
fig,axes=plt.subplots(1,3,figsize=(11,3.5))
for ax,mid in zip(axes,['logistic_regression','decision_tree','random_forest']):
 r=rows[(rows.model_id==mid)&(rows.role=='main')].iloc[0]
 m=json.loads((root/'results/models'/mid/r.run_id/'metrics.json').read_text())
 ConfusionMatrixDisplay(np.array(m['confusion_matrix']),display_labels=[0,1,2]).plot(ax=ax,colorbar=False,values_format='d');ax.set_title(mid+' / val',fontsize=10)
fig.tight_layout();fig.savefig(root/'image/08_主模型验证集混淆矩阵.png',dpi=160);plt.close(fig)
X,y=load_split('train');corr=X.corr();print(corr['density'].sort_values().to_string());print('chlorides density',corr.loc['chlorides','density'])
