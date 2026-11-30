"""Generate 14-property paired supplements using original spectral summary."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import build_paper as B

root=Path(__file__).resolve().parent
s=pd.read_csv(root/'source_tables/LRGB_spectral_summary.csv')
properties=['Nodes retained (%)','Edges retained (%)','Mean degree','Mean cycle rank',
 'Degree-distribution TVD','Mean-scaled degree Wasserstein','Mapped-distance Spearman',
 'Normalized-Laplacian spectrum Wasserstein','RWSE MAE step 20','Common-count REE',
 'Top-100 REE','Hyperbolic error','Relative reconstruction error','Feature-energy epsilon']
spectral={'Common-count REE':'REE_topcommon','Top-100 REE':'REE_top100',
 'Hyperbolic error':'HE','Relative reconstruction error':'RE_relative_squared',
 'Feature-energy epsilon':'epsilon_feature_energy'}
labels={'Normalized-Laplacian spectrum Wasserstein':r'Spectrum $W_1$',
 'Mean-scaled degree Wasserstein':r'Mean-scaled degree $W_1$',
 'Mapped-distance Spearman':r'Distance Spearman $\uparrow$',
 'RWSE MAE step 20':r'RWSE$_{20}$ MAE', 'Feature-energy epsilon':r'Feature-energy $\epsilon$'}
records=[];tables=[]
for dataset in ['LRGB','CAMP']:
 for group in ['Coarsening','Selection']:
  methods=['Original']+(['UGC','SCAL','NOPE','GW-KGC','GB-CGNN'] if (dataset,group)==('LRGB','Coarsening') else list(B.paired[(dataset,group)].columns[1:]))
  body=[]
  for prop in properties:
   cells=[]
   for m in methods:
    mean=sd=n=None
    if (dataset,group)==('LRGB','Coarsening'):
     if prop in spectral:
      r=s[(s.method==m)&(s.metric==spectral[prop])].iloc[0]
      mean=None if pd.isna(r['mean']) else float(r['mean']);sd=None if pd.isna(r['std']) else float(r['std']);n=int(r.valid_graphs)
      source='LRGB_spectral_summary.csv'
     elif prop in ['Nodes retained (%)','Edges retained (%)']:
      mean=100*B.ret.loc[m,'aggregate_node_retention' if prop.startswith('Nodes') else 'aggregate_edge_retention'];source='LRGB_coarsening_retention.csv'
     elif prop in ['Mean degree','Mean cycle rank']:
      col=m+' mean +/- SD';mean,sd,_=B.parse(B.coarse.loc['degree_mean' if prop=='Mean degree' else 'cycle_rank',col]);n=int(B.coarse.loc['degree_mean' if prop=='Mean degree' else 'cycle_rank',m+' valid graphs']);source='LRGB_coarsening_comparison_table.csv'
     elif m!='Original':
      k=next(k for k,p in B.keys.items() if p==prop);r=B.dist[(B.dist.method==m)&(B.dist.metric==B.dk[k])].iloc[0]
      mean,sd,n=float(r['mean']),float(r['std']),int(r.valid_graphs);source='LRGB_coarsening_summary_distortion.csv'
     else:source='not reported for Original'
    else:
     f=B.paired[(dataset,group)];source={('LRGB','Selection'):'comparison_table_1.csv',('CAMP','Selection'):'comparison_table_3.csv',('CAMP','Coarsening'):'comparison_table.csv'}[(dataset,group)]
     if prop=='Common-count REE':key='Common-count REE' if 'Common-count REE' in f.index else 'REE common count'
     elif prop=='Top-100 REE':key='Matched top-100 REE' if 'Matched top-100 REE' in f.index else 'REE matched top 100'
     else:key=prop
     mean,sd,n=B.parse(f.loc[key,m])
    metric_label=prop
    if prop=='Top-100 REE':metric_label+=' (method-specific eligible graphs)' if (dataset,group)==('LRGB','Coarsening') else ' (matched graphs in supplied audit)'
    records.append(dict(dataset=dataset,paradigm=group,method=B.LABEL.get(m,m),metric=metric_label,mean=mean,sd=sd,valid_graphs=n,source=source))
    cells.append('---' if mean is None else f'{mean:.4f}')
   name=labels.get(prop,B.tex(prop));body.append(' & '.join([name]+cells)+r' \\')
  note=r'Means are reported; SD and metric-specific valid counts are in paired\_14\_properties.csv. Node/edge retention uses aggregate totals. '
  if (dataset,group)==('LRGB','Coarsening'):
   note+=r'GB-CGNN has 7.60\% node retention. Common-count REE uses the five-method per-graph eigenvalue count (mean 11.5597). Top-100 REE uses different eligible graph subsets (UGC: 2,883; SCAL-VN: 2,975; NOPE/GW-KGC: 2,931; GB-CGNN: 0); do not rank it as a matched-cohort comparison. NOPE HE is defined for 10,771 graphs. '
  if (dataset,group)==('LRGB','Selection'):note+='Matched top-100 uses 2,931 graphs per method; all other valid counts remain metric specific. '
  note+='The REE comparison set/count must accompany any cross-method claim. Undefined or unreported original comparisons are shown as dashes.'
  tables.append(B.table(dataset+' '+group.lower()+': 14 structural properties.', 'tab:full-'+dataset.lower()+'-'+group.lower(),['Property']+[B.tex(B.LABEL.get(m,m)) for m in methods],body,note))
out=pd.DataFrame(records);out.to_csv(root/'paired_14_properties.csv',index=False)
(root/'supplement_14_properties.tex').write_text('\n'.join(tables))
assert len(out)==322
nope=out[(out.dataset=='LRGB')&(out.paradigm=='Coarsening')&(out.method=='NOPE')]
assert int(nope[nope.metric=='Hyperbolic error'].iloc[0].valid_graphs)==10771
assert np.isclose(nope[nope.metric=='Common-count REE'].iloc[0]['mean'],0.09088135180436383)
print('Full 14-property paired supplement created. Original source means, SD and coverage preserved.')
