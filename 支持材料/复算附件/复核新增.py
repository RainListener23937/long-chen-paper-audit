"""仅复核本轮新增项目。python -B 复核新增.py ../../论文与专利 新的输出目录
不联网，不修改刊本或已存结果。证书是拟合图像得到的数学构造，验证不需要求解器。
"""

from pathlib import Path
from hashlib import sha256
import subprocess
import shutil
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE / "复算值"
CODE = HERE / "程序"
DELAY = CODE / "时延同源"


def run(prog, *args):
    print("核对", prog.name, flush=True)
    r = subprocess.run(
        [sys.executable, "-B", str(prog), *map(str, args)],
        encoding="utf-8",
        stdout=subprocess.PIPE,
        check=True,
    )
    return r.stdout


def main(src, out):
    if not __debug__:
        raise SystemExit("请去掉 -O，核对脚本需要执行断言。")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise SystemExit("输出位置须为新目录或空目录。")
    for n in (4, 6):
        if not list(src.glob("文献%d_*.pdf" % n)):
            raise SystemExit(f"找不到文献 {n}，请指定论文目录。")
    new = out / "时延同源"
    fit = new / "图7形状复核.csv"
    for sub in ("时延同源", "流量曲线", "读写增量", "逐点核对", "绘图"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    helper = Path("逐点核对/图6高点配对.csv")
    shutil.copyfile(BASE / helper, out / helper)
    # 只复制输入的三份构造与前次已核对的高点表。其余结果从原图生成。
    certs = [
        ("verify.py", "构造证书_非实测.csv"),
        ("verify_cm.py", "第二对构造_非实测.csv"),
        ("verify_be.py", "第三对构造_非实测.csv"),
    ]
    log = []
    for file, cert in certs:
        shutil.copyfile(BASE / "时延同源" / cert, new / cert)
        log.append(
            cert
            + "　SHA-256 "
            + sha256((new / cert).read_bytes()).hexdigest()
            + "\n"
            + run(DELAY / file, src, new / cert)
        )
    log.append(run(DELAY / "cutcheck.py", src, new))
    run(DELAY / "be_means.py", src, new)
    (new / "核对结果.txt").write_text("\n".join(log), encoding="utf-8")
    for prog in ["controls", "controls_cm", "controls_be"]:
        run(DELAY / (prog + ".py"), src, new)
    run(DELAY / "density.py", src, out, new)
    run(DELAY / "crossfigure.py", src, fit, new)
    run(DELAY / "residuals.py", src, fit, new, out / "绘图/P4残差.tex")
    run(DELAY / "left_edge.py", src, fit, new)
    run(DELAY / "plot_cm.py", new / "第二对104点.csv", out / "绘图/P4第二对.tex")
    for prog in ("risti_ink", "risti_levels", "risti_steps"):
        run(CODE / "流量曲线" / (prog + ".py"), src, out / "流量曲线")
    run(CODE / "ijccc_progression.py", BASE / "paired22.csv", out / "读写增量")
    (out / "分派反例与两图约束.txt").write_text(
        run(CODE / "check_blocked_joint.py", BASE), encoding="utf-8"
    )
    # 比较的是文件的实际字节。不同数值库的小数末位差异也会列出。
    compare = {}
    for sub in ("时延同源", "流量曲线", "读写增量"):
        for p in (BASE / sub).iterdir():
            if p.suffix in (".csv", ".txt") and "非实测" not in p.name:
                compare[p.relative_to(BASE)] = p
    compare[Path("分派反例与两图约束.txt")] = BASE / "分派反例与两图约束.txt"
    for name in ("P4残差.tex", "P4第二对.tex"):
        compare[Path("绘图") / name] = HERE.parents[1] / "latex" / "figs" / name
    diff = []
    for fn, ref in sorted(compare.items()):
        if not (out / fn).is_file() or (out / fn).read_bytes() != ref.read_bytes():
            diff.append(str(fn))
    print(
        f"三组构造已逐格验证。{len(compare)} 份输出中 {len(compare) - len(diff)} 份逐字节相同。"
    )
    if diff:
        print("有差异的文件", *diff, sep="\n")
        raise SystemExit(1)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("用法  python -B 复核新增.py ../../论文与专利 新的输出目录")
    main(*(Path(x).resolve() for x in sys.argv[1:]))
