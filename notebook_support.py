from pathlib import Path
import nbformat
def run_cells(indices, namespace):
    from IPython import get_ipython
    shell = get_ipython()
    nb = nbformat.read(Path(__file__).parent / 'RoadSense_AI_Complete.ipynb', 4)
    for i in indices:
        cell = nb.cells[i]
        if cell.cell_type == 'code' and cell.source.strip():
            result = shell.run_cell(cell.source)
            if result.error_before_exec or result.error_in_exec:
                raise RuntimeError(f'Prerequisite cell {i+1} failed') from (result.error_before_exec or result.error_in_exec)
