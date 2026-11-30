"""Rebuild descriptive paper tables and figures from supplied audit outputs."""
from pathlib import Path
import re, json, io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'source_tables'
OUT=ROOT/'figures';OUT.mkdir(exist_ok=True)
LABEL={'random':'Random','degree':'Degree','pagerank':'PageRank','kcore':'k-core','betweenness':'Betweenness',
       'doscond':'DosCond','kidd':'KiDD','mirage':'MIRAGE','sgdc':'SGDC','SCAL':'SCAL-VN'}
def parse(v):
    s=str(v);m=re.fullmatch(r'\s*([-+\deE.]+)\s*\+/-\s*([-+\deE.]+)(?:\s*\[n=(\d+)\])?\s*',s)
    if m:return float(m[1]),float(m[2]),int(m[3]) if m[3] else None
    try:return float(s),None,None
    except ValueError:return None,None,None
def frame(name):return pd.read_csv(SRC/name).set_index('property')
paired={('LRGB','Selection'):frame('comparison_table_1.csv'),('CAMP','Selection'):frame('comparison_table_3.csv'),('CAMP','Coarsening'):frame('comparison_table.csv')}
union={'LRGB':frame('comparison_table_6.csv'),'CAMP':frame('comparison_table_7.csv')}
corpus={'LRGB':frame('comparison_table_5.csv'),'CAMP':frame('comparison_table_4.csv')}
coarse=pd.read_csv(SRC/'LRGB_coarsening_comparison_table.csv').set_index('property')
dist=pd.read_csv(SRC/'LRGB_coarsening_summary_distortion.csv')
ret=pd.read_csv(SRC/'LRGB_coarsening_retention.csv').set_index('method')
keys={'degree_TVD':'Degree-distribution TVD','degree_scaled_W1':'Mean-scaled degree Wasserstein',
      'spectrum_W1':'Normalized-Laplacian spectrum Wasserstein','RWSE20_MAE':'RWSE MAE step 20',
      'distance_rho':'Mapped-distance Spearman'}
dk={'degree_TVD':'degree_TVD','degree_scaled_W1':'mean_scaled_degree_Wasserstein',
    'spectrum_W1':'normalized_laplacian_spectrum_Wasserstein','RWSE20_MAE':'rwse_lifted_MAE_step20',
    'distance_rho':'mapped_hop_distance_spearman'}
rows=[]
for dataset in ('LRGB','CAMP'):
    for group in ('Coarsening','Selection'):
        methods=['UGC','SCAL','NOPE','GW-KGC','GB-CGNN'] if (dataset,group)==('LRGB','Coarsening') else [c for c in paired[(dataset,group)].columns if c!='Original']
        for m in methods:
            r=dict(dataset=dataset,paradigm=group,method=LABEL.get(m,m))
            if (dataset,group)==('LRGB','Coarsening'):
                r.update(original_graphs=10772,nodes_percent=100*ret.loc[m,'aggregate_node_retention'],edges_percent=100*ret.loc[m,'aggregate_edge_retention'])
                r['mean_degree']=parse(coarse.loc['degree_mean',m+' mean +/- SD'])[0]
                r['mean_cycle_rank']=parse(coarse.loc['cycle_rank',m+' mean +/- SD'])[0]
                for k,v in dk.items():
                    z=dist[(dist.method==m)&(dist.metric==v)]
                    assert len(z)==1
                    z=z.iloc[0];r[k]=float(z['mean']);r[k+'_sd']=float(z['std']);r[k+'_n']=int(z['valid_graphs'])
            else:
                f=paired[(dataset,group)];r.update(original_graphs=10772 if dataset=='LRGB' else 1600)
                for k,p in [('nodes_percent','Nodes retained (%)'),('edges_percent','Edges retained (%)'),('mean_degree','Mean degree'),('mean_cycle_rank','Mean cycle rank')]:r[k]=parse(f.loc[p,m])[0]
                for k,p in keys.items():r[k],r[k+'_sd'],r[k+'_n']=parse(f.loc[p,m])
            r['budget_note']='7.60% achieved nodes; separate-budget case' if dataset=='LRGB' and m=='GB-CGNN' else 'approximately 50% achieved nodes'
            rows.append(r)
pairs=pd.DataFrame(rows);pairs.to_csv(ROOT/'paired_summary.csv',index=False)
ur=[]
uk={'graphs':'Graph count','graphs_percent':'Graphs retained (%)','nodes_percent':'Nodes retained (%)','edges_percent':'Edges retained (%)',
    'degree_TVD':'Degree-distribution TVD (union node-weighted)',
    'degree_scaled_W1':'Mean-scaled degree Wasserstein (union mean scaling)',
    'spectrum_W1':'Normalized-Laplacian spectrum Wasserstein (native unions)',
    'REE_top100':'Matched top-100 REE (global union)',
    'reconstruction':'Relative reconstruction error (zero-padded union lift)',
    'epsilon':'Categorical-signal feature-energy epsilon','hyperbolic':'Categorical-signal hyperbolic error',
    'RWSE20_MAE_all':'RWSE MAE step 20 (zero-padded; all original nodes)',
    'RWSE20_MAE_retained':'RWSE MAE step 20 (retained nodes only)',
    'distance_rho':'Mapped-distance Spearman (mutually finite retained pairs)',
    'pair_coverage_percent':'Finite-distance-pair coverage (%)'}
for dataset,f in union.items():
    for m in ['doscond','kidd','mirage','sgdc']:
        r=dict(dataset=dataset,method=LABEL[m],original_graphs=int(f.loc['Graph count','Original']))
        for key,prop in uk.items():r[key]=float(f.loc[prop,m])
        ur.append(r)
unions=pd.DataFrame(ur);unions.to_csv(ROOT/'condensation_union_summary.csv',index=False)
# Preserve all supplied cells without turning undefined/unknown into zero.
long=[]
for dataset,group,f in [(d,g,f) for (d,g),f in paired.items()]+[(d,'Condensation union',f) for d,f in union.items()]+[(d,'Condensation equal-graph mixture',f) for d,f in corpus.items()]:
    for prop,row in f.iterrows():
        for method,v in row.items():
            mean,sd,n=parse(v)
            long.append(dict(dataset=dataset,protocol=group,method=LABEL.get(method,method),metric=prop,mean=mean,sd=sd,valid_graphs=n,source_cell=str(v)))
for _,r in dist.iterrows():long.append(dict(dataset='LRGB',protocol='Coarsening paired audit',method=LABEL.get(r['method'],r['method']),metric=r['metric'],mean=r['mean'],sd=r['std'],valid_graphs=r['valid_graphs'],source_cell='summary_distortion.csv'))
spectral_file=SRC/'LRGB_spectral_summary.csv'
if spectral_file.exists():
    for _,r in pd.read_csv(spectral_file).iterrows():
        long.append(dict(dataset='LRGB',protocol='Coarsening original spectral audit',method=LABEL.get(r['method'],r['method']),metric=r['metric'],mean=r['mean'],sd=r['std'],valid_graphs=r['valid_graphs'],source_cell='LRGB_spectral_summary.csv'))
pd.DataFrame(long).to_csv(ROOT/'all_supplied_metrics.csv',index=False)
def tex(s):return str(s).replace('&',r'\&').replace('_',r'\_').replace('%',r'\%')
def table(caption,label,header,body,note):
    return '\n'.join([r'\begin{table*}[t]',r'\centering',r'\small',r'\setlength{\tabcolsep}{5pt}',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\begin{tabular}{l'+'r'*(len(header)-1)+'}',r'\toprule',' & '.join(header)+r' \\',r'\midrule',*body,r'\bottomrule',r'\end{tabular}',r'\par\smallskip',r'\begin{minipage}{0.99\textwidth}\footnotesize '+note+r'\end{minipage}',r'\end{table*}',''])
tables=[r'% Required packages: booktabs, graphicx. No new graph reduction or training was performed.']
for dataset in ['LRGB','CAMP']:
    body=[]
    for group in ['Coarsening','Selection']:
        body += [r'\multicolumn{7}{l}{\textit{'+group+r'}} \\']
        for _,r in pairs[(pairs.dataset==dataset)&(pairs.paradigm==group)].iterrows():
            method=tex(r['method'])+(r'$^{\dagger}$' if r['budget_note'].startswith('7.60') else '')
            vals=[method,f'{r.nodes_percent:.2f}',*[f'{r[k]:.4f}' for k in keys]]
            body.append(' & '.join(vals)+r' \\')
    tables.append(table(dataset+': paired per-peptide structural diagnostics (reported means).','tab:structure-paired-'+dataset.lower(),
      ['Method',r'Nodes (\%)',r'TVD $\downarrow$',r'$W_{\bar d}\downarrow$',r'$W_{\mathcal L}\downarrow$',r'RWSE$_{20}$ MAE $\downarrow$',r'$\rho_d\uparrow$'],body,
      'Coarsening and selection are separated by protocol. Means and standard deviations and valid counts are in the supplied supplementary CSV. '
      + ('The cohort contains 10,772 source graphs. NOPE distance correlation is valid for 10,771 graphs. Selection valid counts can also vary. '
         r'$^{\dagger}$GB-CGNN retains only 7.60\% of nodes; it is not a matched-50\% comparison. ' if dataset=='LRGB' else 'The cohort contains 1,600 source graphs. ')
      +'Degree TVD is unscaled; '+r'$W_{\bar d}$ uses mean-scaled degrees. $W_{\mathcal L}$ compares normalized-Laplacian spectra. '
      +'RWSE is measured at step 20. These values are not pooled with disjoint-union condensation diagnostics.'))
for dataset in ['LRGB','CAMP']:
    body=[]
    for _,r in unions[unions.dataset==dataset].iterrows():
        vals=[r['method'],str(int(r.graphs)),f'{r.nodes_percent:.2f}',f'{r.degree_TVD:.5f}',f'{r.spectrum_W1:.5f}',f'{r.REE_top100:.5f}',f'{r.pair_coverage_percent:.2f}']
        body.append(' & '.join(vals)+r' \\')
    tables.append(table(dataset+': whole-graph corpus reduction, evaluated as disjoint unions.','tab:structure-union-'+dataset.lower(),
      ['Method','Graphs',r'Nodes (\%)',r'TVD $\downarrow$',r'$W_{\mathcal L}\downarrow$',r'REE$_{100}\downarrow$',r'Pair coverage (\%)'],body,
      ('Original cohort: 10,873 graphs (different from the 10,772-graph paired audit). ' if dataset=='LRGB' else 'Original cohort: 1,600 graphs. ')
      +'Reported values describe the saved custom implementations, whose retained molecular topologies are whole source blocks. '
      +'TVD is node weighted; spectra are those of native unions; REE uses the global largest 100 combinatorial-Laplacian eigenvalues. '
      +'Retained-pair distance correlation is 1 and retained-node RWSE MAE is 0 by unchanged-block construction; neither establishes full-corpus preservation. '
      +'DosCond and KiDD have identical reported structural summaries; this does not establish identical learned features or predictive behavior.'))
body=[]
for dataset in ['LRGB','CAMP']:
    body += [r'\multicolumn{7}{l}{\textit{'+dataset+r'}} \\']
    for _,r in unions[unions.dataset==dataset].iterrows():
        body.append(' & '.join([r['method'],f'{r.reconstruction:.5f}',f'{r.epsilon:.5f}',f'{r.hyperbolic:.5f}',f'{r.RWSE20_MAE_all:.5f}',f'{r.distance_rho:.1f}',f'{r.pair_coverage_percent:.2f}'])+r' \\')
tables.append(table('Supplementary disjoint-union lift diagnostics.','tab:structure-union-lift',
 ['Method',r'RE$^2\downarrow$',r'$\epsilon_X\downarrow$',r'HE$_X\downarrow$',r'RWSE MAE$\downarrow$',r'$\rho_d\uparrow$',r'Coverage (\%)'],body,
 r'RE$^2=\|L-R^\top L_sR\|_F^2/\|L\|_F^2$. Removed vertices are zero padded. '
 r'$\epsilon_X=|\sqrt{E_s/E}-1|$, where $E=\mathrm{tr}(X^\top LX)$ and $X$ encodes original categorical atom signals. '
 'Hyperbolic error also uses those diagnostic signals, not learned condensed features. RWSE MAE averages over all original vertices with zero values at removed vertices. '
 'These definitions must not be silently substituted for other reconstruction or energy metrics.'))
(ROOT/'paper_tables.tex').write_text('\n'.join(tables))
# Raw-value heatmaps. Color is normalized separately per metric and panel;
# it is never an aggregate score or evidence of significance.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'svg.fonttype':'none'})
fig,axes=plt.subplots(1,2,figsize=(10.4,5.5),layout='constrained')
show=['degree_TVD','spectrum_W1','RWSE20_MAE','distance_rho']
for ax,dataset in zip(axes,['LRGB','CAMP']):
    f=pairs[pairs.dataset==dataset];values=f[show].to_numpy();color=values.copy()
    color[:,-1]=1-color[:,-1]
    for j in range(color.shape[1]):
        lo,hi=np.min(color[:,j]),np.max(color[:,j]);color[:,j]=(color[:,j]-lo)/(hi-lo) if hi>lo else 0
    ax.imshow(color,cmap='YlOrRd',vmin=0,vmax=1,aspect='auto')
    for i in range(len(f)):
        for j in range(len(show)):ax.text(j,i,f'{values[i,j]:.4f}',ha='center',va='center',fontsize=8,color='white' if color[i,j]>.67 else '#111111')
    labels=[r['method']+(' *' if r['budget_note'].startswith('7.60') else '') for _,r in f.iterrows()]
    ax.set_yticks(range(len(f)),labels);ax.set_xticks(range(4),['Degree TVD\n(lower)','Spectrum W1\n(lower)','RWSE20 MAE\n(lower)','Distance rho\n(higher)'])
    ncoarse=sum(f.paradigm=='Coarsening');ax.axhline(ncoarse-.5,color='white',lw=3)
    ax.set_title(dataset+': paired peptide comparisons',fontsize=11)
fig.supxlabel('Darker = larger error within each column/panel; raw values shown. * LRGB GB-CGNN: 7.60% nodes.',fontsize=8)
fig.savefig(OUT/'paired_structural_comparison.png',dpi=240);fig.savefig(OUT/'paired_structural_comparison.svg');plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(10.4,3.4),layout='constrained')
for ax,dataset in zip(axes,['LRGB','CAMP']):
    f=unions[unions.dataset==dataset];v=f[['degree_TVD','spectrum_W1','REE_top100']].to_numpy();c=np.zeros_like(v)
    for j in range(3):
        lo,hi=v[:,j].min(),v[:,j].max();c[:,j]=(v[:,j]-lo)/(hi-lo) if hi>lo else 0
    ax.imshow(c,cmap='YlOrRd',vmin=0,vmax=1,aspect='auto')
    for i in range(len(f)):
        for j in range(3):ax.text(j,i,f'{v[i,j]:.5f}',ha='center',va='center',fontsize=9,color='white' if c[i,j]>.67 else '#111111')
    ax.set_yticks(range(4),f.method);ax.set_xticks(range(3),['Union degree TVD','Native spectrum W1','Global REE100'])
    ax.set_title(dataset+': whole-graph corpus reduction',fontsize=11)
fig.supxlabel('Lower values indicate smaller error. Shading is per metric/panel. No comparison with paired means.',fontsize=8)
fig.savefig(OUT/'condensation_union_comparison.png',dpi=240);fig.savefig(OUT/'condensation_union_comparison.svg');plt.close(fig)
assert len(pairs)==19 and len(unions)==8
assert np.isfinite(pairs[list(keys)].to_numpy()).all()
assert np.allclose(unions.RWSE20_MAE_retained,0) and np.allclose(unions.distance_rho,1)
assert all(unions.pair_coverage_percent.between(49,51))
assert (unions[unions.method=='DosCond'].drop(columns='method').reset_index(drop=True)==unions[unions.method=='KiDD'].drop(columns='method').reset_index(drop=True)).all().all()
print('Built 19 paired method/dataset rows, 8 union rows, 5 LaTeX tables and 2 figures. Numeric checks passed.')
