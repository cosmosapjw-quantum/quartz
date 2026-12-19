"""Launch existing probe using the project interpreter instead of a retired venv."""
import sys,runpy
from pathlib import Path
d=Path.cwd()/"docs/research"
sys.path.insert(0,str(next(d.glob("quartz_origin165_*"))))
import external_hetero165 as ext
ext.GPY=Path(sys.executable)
runpy.run_path(str(next(d.glob("quartz_origin168_*/external168.py"))),run_name="__main__")
