"""另算 777600000 张表的选式结果，在临时目录比较两条独立路径。"""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

SRC = Path(__file__).resolve().parent
BASE = SRC.parent
sys.path.insert(0,str(BASE))
from logic import encoded
from build import F,L,Q

def main(destination):
    if not __debug__:
        raise RuntimeError("请开启断言")
    destination = destination.resolve()
    if SRC == destination:
        raise ValueError("需要单独的输出目录")
    destination.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        tmp=Path(work)
        def run(cmd, inputs=(), output=None):
            files=[(tmp/f).read_bytes() for f in inputs]
            out=(tmp/output).open("wb") if output else None
            try:
                subprocess.run(cmd,cwd=tmp,input=b"".join(files),stdout=out,check=True)
            finally:
                if out: out.close()

        def py(file):run([sys.executable,"-B",str(SRC/file)])

        (tmp/'base.in').write_bytes(encoded([F,L,Q]))
        for name in ("build","conditional","scores","unique","normalization"):
            py(name+".py")
        for name in ("sweep","search","conditions","direct","scale","scale_check"):
            folder=BASE if name=="sweep" else SRC
            run([os.environ.get("CXX","c++"),"-std=c++17","-O3",str(folder/(name+".cpp")),"-o",str(tmp/name)])
        run(["./sweep"],["base.in"],"proper.csv")
        run(["./search"],["inequalities.txt"],"own.csv")
        run(["./conditions"],["own.csv"],"counts.csv")
        run(["./direct"],["inequalities.txt","audit.in"],"direct.csv")
        run(["./scale"],["scale.in"],"scale.csv")
        run(["./scale_check"],["scale.in","audit.in"],"scale_direct.csv")
        py("finish.py")
        for name in ("对照核验.csv","按权重归一.csv"):
            if (SRC/name).exists():
                assert (SRC/name).read_bytes()==(tmp/name).read_bytes(), name
            shutil.copyfile(tmp/name,destination/name)

if __name__=="__main__":
    main(Path(sys.argv[1]))
