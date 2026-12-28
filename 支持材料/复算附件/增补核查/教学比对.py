"""复核 2022 年 CDIO 论文第 196 至 198 页与公开技术笔记的对应，仅解析文本。"""

import argparse
import hashlib
import html
import re
from itertools import combinations
from pathlib import Path
from urllib.request import Request, urlopen

SITES = {
    "blog.html": (
        "https://blog.csdn.net/u013351484/article/details/50789521",
        "https://devpress.csdn.net/v1/article/detail/50789521",
    ),
    "80963609.html": (
        "https://blog.csdn.net/BIT1120172185/article/details/80963609",
        "https://devpress.csdn.net/v1/article/detail/80963609",
    ),
    "cnblogs.html": ("https://www.cnblogs.com/widsom/p/10153159.html",),
    "tencent.html": ("https://cloud.tencent.com/developer/article/1454880",),
    "termin.html": ("https://www.cnblogs.com/coder-tcm/p/11437045.html",),
    "acode.html": ("https://www.matools.com/blog/190281763",),
}


def paper_path():
    for base in (Path.cwd(), *Path(__file__).resolve().parents):
        paths = list((base / "论文与专利").glob("*CDIO*.pdf"))
        if len(paths) == 1:
            return paths[0]
    raise SystemExit("请传入本地 CDIO 论文的 PDF 文件路径。")


def strip_space(s):
    return "".join(s.split())


def digest(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def part(txt, start, end):
    a = txt.index(start)
    return txt[a : txt.index(end, a)]


def blog_para(raw):
    s = strip_space(html.unescape(re.sub(r"<[^>]+>", "", raw)))
    return part(s, "接下来在w3里搜索", "剪枝优化。") + "剪枝优化。"


def web_code(raw):
    blocks = [
        html.unescape(re.sub("<[^>]+>", "", x))
        for x in re.findall("<pre[^>]*>(.*?)</pre>", raw, re.S | re.I)
    ]
    return [
        next(block for block in blocks if "int" + name + "(" in strip_space(block))
        .strip()
        .splitlines()
        for name in ("MaxMin", "AlphaBeta")
    ]


def fetch(key, folder):
    if folder:
        return (folder / key).read_text(encoding="utf-8")
    errors = []
    for site in SITES[key]:
        try:
            req = Request(site, headers={"User-Agent": "Mozilla/5.0"})
            with urlopen(req, timeout=25) as resp:
                raw = resp.read().decode("utf-8")
            if key == "acode.html":
                if "nPlay" not in raw:
                    raise ValueError("未读取到指定的文本。")
            elif key in ("tencent.html", "termin.html"):
                preceding(raw, key == "tencent.html")
            elif key == "blog.html":
                blog_para(raw)
            else:
                web_code(raw)
            print("读取", site)
            return raw
        except (OSError, ValueError, StopIteration, RuntimeError) as err:
            errors.append(str(err))
    raise SystemExit(f"{key} 没有获取到目标正文。可使用 --html 读取本地网页。{errors}")


def extract_paper(pdf, engine):
    if engine == "pypdf":
        from pypdf import PdfReader

        reader = PdfReader(pdf)
        p196, p197, p198 = [reader.pages[i].extract_text() for i in (2, 3, 4)]
    else:
        import pymupdf

        with pymupdf.open(pdf) as doc:
            p196, p197, p198 = [doc[i].get_text() for i in (2, 3, 4)]
    # 这份 PDF 的字库把若干排版空格映射为 “摇”。仅在对照段落中代为空格。
    p197 = strip_space(p197.replace("摇", " "))
    paragraph = part(p197, "剪枝过程如图3所示", "剪枝优化。") + "剪枝优化。"
    p198 = p198.replace("摇", " ")
    lines = []
    for word, end, n in [("MaxMin", "另一种搜索算法", 23), ("AlphaBeta", "(4)", 42)]:
        begin = re.search(r"01:\s*int\s+" + word + r"\s*\(", p198).start()
        s = p198[begin : p198.index(end, begin)]
        numbered = re.split(r"(\d\d):", s)
        if [int(i) for i in numbered[1::2]] != list(range(1, n + 1)):
            raise ValueError("未按原顺序提取全部行号，请查阅版面。")
        lines.append(numbered[2::2])
    p196 = strip_space(p196.replace("摇", " "))
    depth = part(p196, "对于深度为4的博弈树", "最优选择。") + "最优选择。"
    return depth, paragraph, lines


def split_code(lines):
    full, code, tokens = [], [], []
    for i, raw in enumerate(lines, 1):
        # 按行保留大小写、标点、拼写和语序。分离注释后再作词元对照。
        before = re.split(r"/\s*/", raw, 1)[0].strip()
        if not before:
            continue
        full.append((i, strip_space(raw)))
        code.append(strip_space(before))
        tokens.append(re.findall(r"[a-zA-Z_][a-zA-Z_0-9]*|\d+|\S", before))
    return full, code, tokens


def compare_notes(xs, ys):
    # 同一代码段内，按原顺序一一配对注释。每条注释仅许删字，不许换字。
    def notes(source):
        return [
            (i, strip_space(raw).split("//", 1)[1])
            for i, raw in enumerate(source, 1)
            if "//" in strip_space(raw)
        ]

    x, y = notes(xs), notes(ys)
    matches = []
    for js in combinations(range(len(y)), len(x)):
        if all(lengths(s, y[j][1])[0] == len(s) for (_, s), j in zip(x, js)):
            matches.append(js)
    print("注释", len(x), "/", len(y), "整条依序配对且单条只许删字，配法数", len(matches))
    if len(matches) == 1:
        js = matches[0]
        shortened = [i for (i, s), j in zip(x, js) if s != y[j][1]]
        print(
            "完全相同",
            len(x) - len(shortened),
            "缩短所在论文行",
            shortened,
            "未配网页注释序号",
            [j + 1 for j in range(len(y)) if j not in js],
        )


def compare_code(paper, source, caption):
    print(caption)
    for title, xs, ys in zip(("MaxMin", "AlphaBeta"), paper, source):
        x, a, c = split_code(xs)
        y, b, d = split_code(ys)
        if len(a) != len(b):
            raise ValueError("代码行数与网页版本不符，请检查。")
        differing = [u[0] for u, v in zip(x, y) if u[1] != v[1]]
        different_code = [k for (k, _), v, w in zip(x, a, b) if v != w]
        nonbrace = [i for i, z in enumerate(a) if z not in ("{", "}")]
        print(
            title,
            "代码同行",
            sum(u == v for u, v in zip(a, b)),
            "/",
            len(a),
            "论文代码字符",
            sum(map(len, a)),
            "网页代码字符",
            sum(map(len, b)),
            "去纯花括号同行",
            sum(a[i] == b[i] for i in nonbrace),
            "/",
            len(nonbrace),
        )
        print(
            "保留词界仍同行",
            sum(u == v for u, v in zip(c, d)),
            "/",
            len(c),
            "代码差异所在论文行",
            different_code,
            "含行尾注释有别的论文行",
            differing,
        )
        print("网页去注释代码逐行以 LF 相接的摘要", digest("\n".join(b)))
        compare_notes(xs, ys)
        if title == "AlphaBeta":
            # 对照有误的两句注释。列出论文行号，网页物理行可能不同。
            for k, literal in [(34, "nAlpha=score;//取极小值"), (40, "returnnAlpha;//返回最小值")]:
                index = next(i for i, pair in enumerate(x) if pair[0] == k)
                print("论文第", k, "行含误注完全相同", x[index][1] == literal == y[index][1])


def lengths(x, y):
    # 两种不同问题。sub 允许跳字，run 要求连续。
    sub = run = [0] * (len(y) + 1)
    best = (0, 0, 0)
    for i, a in enumerate(x, 1):
        newsub, newrun = [0], [0]
        for j, b in enumerate(y, 1):
            newsub.append(sub[j - 1] + 1 if a == b else max(sub[j], newsub[j - 1]))
            n = run[j - 1] + 1 if a == b else 0
            newrun.append(n)
            if n > best[0]:
                best = (n, i - n + 1, j - n + 1)
        sub, run = newsub, newrun
    return sub[-1], best


def preceding(raw, begin):
    # 2019 年两篇中均取同一个例句。七月版有“继续”二字，八月版无。
    s = strip_space(html.unescape(re.sub(r"<[^>]+>", "", raw)))
    marker = ("继续" if begin else "") + "从后往前看到第3步"
    return part(s, marker, "如图") + "如图"


def fig2_words(x, raw, begin):
    s = strip_space(html.unescape(re.sub(r"<[^>]+>", "", raw)))
    if begin:
        y = part(s, "假设我们有如下图的游戏", "以上就是极小极大算法")
        print("图2 全段与 2019 年 7 月图解的四段配文")
        compare_text(x, y)
    marker = ("继续" if begin else "") + "从后往前看到第3步"
    a = part(x, marker, "如图") + "如图"
    b = preceding(raw, begin)
    print(
        "两版都以“如图”收尾，起句",
        marker,
        "论文",
        len(a),
        "网文",
        len(b),
        "网文“我们”次数",
        b.count("我们"),
        "去这两字并统一逗号完全相同",
        a.replace("，", ",") == b.replace("我们", "").replace("，", ","),
    )


def compare_text(x, y):
    for caption, transform in [
        ("只去空白", strip_space),
        ("仅汉字", lambda s: "".join(re.findall("[一-鿿]", s))),
    ]:
        a, b = transform(x), transform(y)
        common, (run, i, j) = lengths(a, b)
        print(
            caption,
            "论文",
            len(a),
            "网文",
            len(b),
            "最长公共子序列",
            common,
            "最长连续段",
            run,
            "双方起点（从1计）",
            i,
            j,
        )
    print("网页整段去空白摘要", digest(y))


def inspect_reference(path, engine, depth, paragraph):
    if engine == "pypdf":
        from pypdf import PdfReader

        pages = [p.extract_text() for p in PdfReader(path).pages]
    else:
        import pymupdf

        with pymupdf.open(path) as doc:
            pages = [p.get_text() for p in doc]
    raw = "\n".join(pages)
    if len(pages) != 10 or "10.3875/j.issn.1674-3563.2019.03.008" not in strip_space(raw):
        raise ValueError("请提供论文参考文献 [12] 的完整期刊版 PDF。")
    print("文内 [12] SHA-256", hashlib.sha256(path.read_bytes()).hexdigest())
    for token in (
        "MaxMin",
        "nAlpha",
        "nBeta",
        "nPlay",
        "nPly",
        "Eveluation",
        "INFINTY",
        "w1",
        "w3",
        "w7",
        "w8",
        "w9",
    ):
        pattern = r"(?<![a-zA-Z_0-9])" + token + r"(?![a-zA-Z_0-9])"
        print(token, "作为单独词元在文内 [12] 的命中数", len(re.findall(pattern, raw)))

    def letters(txt):
        return "".join(re.findall("[一-鿿A-Za-z0-9]", txt))

    ref = letters(raw)
    for page, p in [(196, depth), (197, paragraph)]:
        a = letters(p)
        k, hits = 1, []
        while k <= len(a):
            found = sorted({a[i : i + k] for i in range(len(a) - k + 1) if a[i : i + k] in ref})
            if not found:
                break
            hits = found
            k += 1
        print("论文第", page, "页讲解与文内 [12] 最长连续共同片段", k - 1, hits)


def trees():
    # 以下输入是图面人工逐项读录，不是从像素自动识别得到。
    # 图2只用无缺字的两组二子结点，末边在论文中全部标 b。
    for leaves in ((7, 5), (-7, -5)):
        print("图2", leaves, "唯一最小值", min(leaves), "同标 b 中的非最小值", max(leaves))
    # 图3从左到右，w2、w3、w4 三个 Min 节点各自的子叶。
    groups = ((6, 8), (4, -1, 3), (10, -7))
    complete = list(map(min, groups))
    alpha = min(groups[0])
    beta = groups[1][0]
    if not alpha > beta:
        raise ValueError("本例对两种返回约定不再构成区别。")
    print("图3 三个完整极小值", complete, "根", max(complete))
    print(
        "w3 看过 w7 时, 说明返回 beta =",
        beta,
        "第18行返回 alpha =",
        alpha,
        "w3 的完整极小值",
        complete[1],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, nargs="?")
    parser.add_argument("--engine", choices=("pypdf", "pymupdf"), default="pypdf")
    parser.add_argument("--ref12", type=Path, help="可选，2019 年温州大学学报原刊 PDF 路径")
    parser.add_argument(
        "--also-reprint", action="store_true", help="另查 2019 年 1 月转载页作为非唯一性对照"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--html", type=Path, help="只读五份本地网页")
    mode.add_argument("--web", action="store_true", help="读取五个公开网页，默认不联网")
    opt = parser.parse_args()
    pdf = opt.pdf or paper_path()
    print("论文 PDF 文件 SHA-256", hashlib.sha256(pdf.read_bytes()).hexdigest())
    depth, txt, codes = extract_paper(pdf, opt.engine)
    print("第197页整段只去空白摘要", digest(txt))
    for title, raw in zip(("MaxMin", "AlphaBeta"), codes):
        _, code, _ = split_code(raw)
        print(
            title,
            "论文代码",
            len(code),
            "行",
            sum(map(len, code)),
            "字符，逐行以 LF 相接的摘要",
            digest("\n".join(code)),
        )
    trees()
    if opt.ref12:
        inspect_reference(opt.ref12, opt.engine, depth, txt)
    if not (opt.web or opt.html):
        print("未读外部网页。加 --web 或 --html 目录可执行图文出处比对。")
        return
    print("图3 全段与 2016 年 3 月笔记")
    compare_text(txt, blog_para(fetch("blog.html", opt.html)))
    for key, title in [("80963609.html", "2018年7月 CSDN"), ("cnblogs.html", "2018年12月 博客园")]:
        blocks = web_code(fetch(key, opt.html))
        compare_code(codes, blocks, title)
        if key == "cnblogs.html" and opt.also_reprint:
            raw = fetch("acode.html", opt.html)
            flat = strip_space(html.unescape(re.sub(r"<[^>]+>", "", raw)))
            for lines in blocks:
                txt = strip_space("".join(lines))
                print(
                    "12 月版含注释去空白的",
                    len(txt),
                    "字符在另一页面连续出现次数",
                    flat.count(txt),
                )
    for key, title in [("tencent.html", "2019年7月 腾讯云"), ("termin.html", "2019年8月 博客园")]:
        print(title)
        fig2_words(depth, fetch(key, opt.html), key == "tencent.html")


if __name__ == "__main__":
    main()
