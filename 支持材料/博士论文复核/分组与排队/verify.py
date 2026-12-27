"""附录 J。逐组从原图、前附录的边界或列出的构造重新计算，输出到新目录。"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
OUTER = HERE.parent / "曲线溯源" / "七档刻度" / "读数" / "outer.csv"
GROUPS = ("分窗复算", "标记与间距", "分组与修正", "排队构造", "总体与样本")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("papers", type=Path, help="项目内论文目录的路径")
    parser.add_argument("output", type=Path, help="新输出目录，不得使用归档原目录")
    parser.add_argument("--group", choices=GROUPS, help="只复核指定一组，默认全做")
    args = parser.parse_args()
    src = args.papers.resolve()
    out = args.output.resolve()
    if out == HERE or HERE in out.parents or out == src or src in out.parents:
        parser.error("请将结果写到复算材料和原件之外的新目录")
    if not src.is_dir() or not any(src.glob("文献1_*.pdf")):
        parser.error("论文目录中应有文献 1 博士论文")
    out.mkdir(exist_ok=True, parents=True)
    selected = [args.group] if args.group else GROUPS
    checked = 0

    def run(group, script, *values):
        path = HERE / group / (script + ".py")
        print("运行", group, script, flush=True)
        subprocess.run([sys.executable, "-B", str(path), *map(str, values)],
                       cwd=path.parent, check=True, env=env)

    def folder(group):
        path = out / group
        path.mkdir(parents=True, exist_ok=False)
        return path

    def check(group, dest):
        nonlocal checked
        archived = HERE / group / "读数"
        expected = {p.name for p in archived.iterdir() if p.is_file() and not p.name.startswith(".")}
        actual = {p.name for p in dest.iterdir() if p.is_file() and not p.name.startswith(".")}
        missing = expected - actual
        extra = actual - expected
        changed = {n for n in expected & actual if (archived / n).read_bytes() != (dest / n).read_bytes()}
        if missing or extra or changed:
            raise RuntimeError(f"{group} 缺少 {sorted(missing)}，多出 {sorted(extra)}，内容不同 {sorted(changed)}。请检查输出及环境版本。")
        checked += len(actual)
        print("逐字节核对通过", group, len(actual), flush=True)

    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[key] = "1"

    if "分窗复算" in selected:
        g = "分组复算/分窗复算"
        d = folder("分窗复算")
        run(g, "run", src, d)
        check(g, d)

    if "标记与间距" in selected:
        g = "标记复核"
        marks = folder(g)
        for script in ("predict", "markers63", "direct64", "heldpairs64", "control64",
                       "idct64", "markers64", "dual64", "tolerance64", "edge64"):
            run(g, script, src, marks)
        check(g, marks)
        g = "累计响应"
        d = folder(g)
        for script in ("timing", "prefix"):
            run(g, script, OUTER, d)
        run(g, "ratio", src, OUTER, d)
        run(g, "ladder", OUTER, marks, d)
        check(g, d)

    if "分组与修正" in selected:
        g = "分组复算"
        d = folder(g)
        run(g, "run", d)
        check(g, d)
        g = "分组复算/请求数修正"
        d = folder("请求数修正")
        run(g, "logic", d)
        for script in ("redraw", "positive"):
            run(g, script, src, d)
        check(g, d)

    if "排队构造" in selected:
        for g in ("联合构造", "八类构造"):
            d = folder(g)
            run(g, "check", src, d)
            if g == "八类构造":
                run(g, "counter", src, d)
                run(g, "review", HERE / g, src)
            check(g, d)
        for script in ("range", "profiles", "cutoffs"):
            run("分数与用时", script)
        run("分数与用时", "reads", src)

    if "总体与样本" in selected:
        g = "总体与样本"
        d = folder(g)
        run(g, "clock_checks", d, OUTER)
        run(g, "score_checks", src, d)
        run(g, "toy_checks")
        run(g, "repeats", OUTER, d / "分数界.csv", d)
        run(g, "profile_check", d)
        # 线性规划的对偶证书是核验输入。逐项验证有理权重，无需安装求解器。
        cert = "多机增量证书.csv"
        run(g, "marginal", HERE / g / "读数" / cert)
        shutil.copyfile(HERE / g / "读数" / cert, d / cert)
        check(g, d)
    print("核对文件合计", checked, "（总体与样本中含一份作为输入逐项验证的证书）" if "总体与样本" in selected else "")


if __name__ == "__main__":
    main()
