from pathlib import Path
import os, sys
import nbformat
from IPython.core.interactiveshell import InteractiveShell
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
nb = nbformat.read(ROOT/'RoadSense_AI_Complete.ipynb',4)
shell = InteractiveShell.instance()
output = ROOT/'Visualizations'/'Current_run'
output.mkdir(parents=True,exist_ok=True)
for i, cell in enumerate(nb.cells):
    if cell.cell_type != 'code' or i in (1,323,325): continue
    print(f'Cell {i+1}',flush=True)
    def show(*args, **kwargs):
        for j, num in enumerate(plt.get_fignums()):
            plt.figure(num).savefig(output/f'cell_{i+1:03d}_{j+1}.png',dpi=150,bbox_inches='tight')
        plt.close('all')
    plt.show = show
    result = shell.run_cell(cell.source)
    if result.error_before_exec or result.error_in_exec:
        raise RuntimeError(f'Cell {i+1} failed') from (result.error_before_exec or result.error_in_exec)
    show()
