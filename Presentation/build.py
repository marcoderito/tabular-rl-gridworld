"""Reproducible local build. Read source data; write only inside Presentation/."""
from pathlib import Path
import subprocess,sys,os
here=Path(__file__).resolve().parent
env=os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1';env['OPENBLAS_NUM_THREADS']='1';env['OMP_NUM_THREADS']='1'
subprocess.run([sys.executable,str(here/'model_references.py')],cwd=here,env=env,check=True)
subprocess.run(['latexmk','-g','-lualatex','-interaction=nonstopmode','-halt-on-error','-file-line-error','presentation.tex'],cwd=here,env=env,check=True)
