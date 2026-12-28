# 核查博士论文第 89 页未入库成果（第 3、6、7 项）及陈龙 2017 年后论文与专利

- **创建时间**：2026-12-28 20:15（北京时间）
- **记录 AI**：Gemini Neon
- **对应规范**：`AGENTS.md` §2.1（查找其他论文和专利）+ 第四类（未披露复用/一稿多投核查）

## 已经查到哪里

视觉核对[博士论文原件](../../论文/文献1_陈龙_2017_博士学位论文_面向服务质量的负载均衡问题研究.pdf)印刷第 89 页（PDF 第 103 页）成果清单共 9 项，仓库 `论文/` 目前收录 6 项（第 1、2、4、5、8、9 项），以下 **3 项尚未入库**：

1. **成果第 3 项（高度疑似与文献 `[9]` 重叠）**：
   - `Wu Ke He, Chen Long, Li Yi. A new real-time process monitor method based on MRC[J]. Advanced Materials Research, 2014, 971-973(2014): 1481-1484 (EI: 20142917962054)`。
   - Crossref 实证 DOI：`10.4028/www.scientific.net/amr.971-973.1481`（已核实卷号 `971-973`，页码 `1481-1484`）。
   - **核心疑点**：仓库文献 `[9]`（IEEE CSAE 2011, pp. 516–519）同以 `MRC (Mandatory Running Control)` 为题且主报告附录 `S` 已证实其图 2 逐像素复用 2008 年 IBM developerWorks 原图、图 3 局部置白改绘。成果第 3 项发表于三年后的 *Advanced Materials Research*，高度疑似一稿多投或再次复用同一套图表。
2. **成果第 6 项**：
   - `Kehe Wu, Li Yi, Chen Long, Chen Fei. Research of deep packet inspection technology in industry control systems based on d-left counting bloom filter[J]. Computer Modelling and New Technologies, 2014, 18(9): 358-364 (EI: 20150500473797)`。
3. **成果第 7 项**：
   - `Ye S, Wu K, Chen L. An Information Security Risk Evaluation Scheme Based on OWA Operator and Grey System Theory[J]. International Journal of Applied Mathematics & Statistics, 2013, 43(13): 232-238 (EI: 20134016797521)`（同期同课题组另有 `Wu, Ye, Niu (2013)`，`10.4028/www.scientific.net/amm.411-414.72` 做 OWA 信息安全评估，可并查）。
4. **2017 年博士毕业后（西安交通大学期间）论文与专利**：目前仓库仅追出撤回专利 `CN109783235A`，尚未系统排查 2017–2026 年间全部署名论文与专利。

## 优先接续

1. 获取成果第 3、6、7 项完整刊本 PDF 并计算 SHA-256；
2. 优先将成果第 3 项（AMR 2014）与文献 `[9]`（CSAE 2011）及 IBM 2008 原文做逐段文字与嵌图逐像素比对；
3. 按“陈龙 + 西安交通大学”检索 CNKI、万方、IEEE、Springer 与 Google Patents，筛查是否存在将 `[1]–[9]` 数据改标复用的后续发表。

## 结果到什么程度才写回

须取得正式刊本 PDF（附 DOI/公开入口与 SHA-256），仅在完成逐页视觉核对、文字/像素重合量化或数值复算后，再决定是否将新论文入库或写入主报告。
