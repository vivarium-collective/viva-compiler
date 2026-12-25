"""Execute code cells in fresh IPython processes; no Jupyter sockets needed.

This runner is used in restricted environments. For normal notebook use, open
with Jupyter after installation, or run the standard nbclient runner.
"""
from pathlib import Path
import sys, subprocess
root=Path(__file__).resolve().parent

if len(sys.argv)==1:
    for file in sorted(root.glob("*.ipynb")):
        print("Executing",file.name,flush=True)
        subprocess.run([sys.executable,__file__,str(file)],cwd=root,check=True)
        print("Executed",file.name,flush=True)
else:
    import os
    os.chdir(root)
    import nbformat
    from nbformat.v4 import new_output
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    from matplotlib_inline.backend_inline import set_matplotlib_formats
    import matplotlib
    matplotlib.use("module://matplotlib_inline.backend_inline")
    shell=InteractiveShell.instance()
    shell.enable_gui=lambda gui: None  # headless inline backend
    shell.enable_matplotlib("inline")
    set_matplotlib_formats("png")
    file=Path(sys.argv[1])
    nb=nbformat.read(file,as_version=4)
    count=0
    for index,cell in enumerate(nb.cells):
        if cell.cell_type!="code":continue
        count+=1;cell.execution_count=count
        print("  cell",index,flush=True)
        with capture_output(stdout=True,stderr=True,display=True) as captured:
            result=shell.run_cell(cell.source,store_history=True,silent=False)
        outputs=[]
        if captured.stdout:outputs.append(new_output("stream",name="stdout",text=captured.stdout))
        if captured.stderr:outputs.append(new_output("stream",name="stderr",text=captured.stderr))
        for display in captured.outputs:
            outputs.append(new_output("display_data",data=display.data,metadata=display.metadata))
        cell.outputs=outputs
        if not result.success:
            nbformat.write(nb,file)
            raise RuntimeError(f"cell {index} failed: {result.error_before_exec or result.error_in_exec}")
    nb.metadata["execution_note"]="Code cells executed in order in a fresh IPython process; outputs captured directly (Jupyter TCP/IPC kernel transport unavailable in sandbox)."
    nbformat.validate(nb)
    nbformat.write(nb,file)
