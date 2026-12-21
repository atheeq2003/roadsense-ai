import nbformat, os, sys
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
ROOT=Path.cwd(); sys.path.insert(0,str(ROOT)); notebook=nbformat.read('RoadSense_AI_Complete.ipynb',4)
g=globals(); exec('\n'.join(x for x in notebook.cells[3].source.splitlines() if 'tensorflow' not in x),g); exec(notebook.cells[4].source,g)
cleaned_df=pd.read_csv(RESULTS/'eda_recreated.csv'); out=ROOT/'Visualizations'/'Packaged_run';out.mkdir(exist_ok=True)
for i in [149,150,153,154,155,156,158,159,160,161,162,168,*range(238,249),299,300,301,302,304,305,306,307,308,309,310,311,188,189,190,191,199,200,201,202,207,209,210,211,212,213,214,215,*range(219,236),251,252,253,254,256,257,258,259,260,261,275]:
 cell_obj=notebook.cells[i];
 if cell_obj.cell_type!='code':continue
 print('CELL',i,flush=True)
 def show(*args,**kwargs):
  for j,num in enumerate(plt.get_fignums()):plt.figure(num).savefig(out/f'cell_{i+1:03d}_{j+1}.png',dpi=120,bbox_inches='tight')
  plt.close('all')
 plt.show=show
 exec(cell_obj.source,g);show()
 if i==260: pd.DataFrame([mlp_result]).to_csv(RESULTS/'dl_test.csv',index=False)
