# -*- coding: utf-8 -*-
"""生成题目E期末大作业报告PDF（正文9页，含封面共10页）"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, Frame, Image, KeepTogether, PageBreak, PageTemplate,
    Paragraph, Spacer, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
S1 = ROOT / "01_S1_手算与口径"
S2 = ROOT / "02_S2_建模验证"
S3 = ROOT / "03_S3_变更与页面"
FIG = ROOT / "04_图表"
OUT = ROOT / "05_报告" / "202364069-王锐-题目E_上市公司财务风险预警与可解释记分卡.pdf"

FONT = "C:/Windows/Fonts/simhei.ttf"
pdfmetrics.registerFont(TTFont("SimHei", FONT))
pdfmetrics.registerFont(TTFont("SimHei-Bold", FONT))

summary = json.loads((S2 / "metrics_summary.json").read_text(encoding="utf-8"))
s3_impact = pd.read_csv(S3 / "标签口径与行业变化.csv")
compare = pd.read_csv(S3 / "v1v2外推对照.csv")
ind = pd.read_csv(S2 / "行业标准化对照.csv")
imp = pd.read_csv(S2 / "全局特征重要性.csv")
cases = pd.read_csv(S2 / "个案解释.csv")
cm_df = pd.read_csv(S2 / "混淆矩阵.csv")

NAVY = colors.HexColor("#1F4E79")
LIGHT = colors.HexColor("#EAF1F7")
GREY = colors.HexColor("#F2F4F7")

styles = getSampleStyleSheet()
body = ParagraphStyle("body", parent=styles["Normal"], fontName="SimHei", fontSize=10.5, leading=18,
                      alignment=TA_JUSTIFY, spaceAfter=6, firstLineIndent=21)
h1 = ParagraphStyle("h1", parent=styles["Heading1"], fontName="SimHei-Bold", fontSize=16, leading=24,
                    textColor=NAVY, spaceBefore=10, spaceAfter=10)
h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontName="SimHei-Bold", fontSize=12.5, leading=20,
                    textColor=NAVY, spaceBefore=8, spaceAfter=6)
h3 = ParagraphStyle("h3", parent=styles["Heading3"], fontName="SimHei-Bold", fontSize=11, leading=18,
                    textColor=colors.HexColor("#334E68"), spaceBefore=6, spaceAfter=4)
cap = ParagraphStyle("cap", parent=body, fontName="SimHei", fontSize=9, leading=14, alignment=TA_CENTER,
                     textColor=colors.HexColor("#555555"), firstLineIndent=0, spaceAfter=10)
cover_title = ParagraphStyle("ct", fontName="SimHei-Bold", fontSize=26, leading=40, alignment=TA_CENTER, textColor=NAVY)
cover_sub = ParagraphStyle("cs", fontName="SimHei", fontSize=15, leading=28, alignment=TA_CENTER, textColor=colors.HexColor("#334E68"))
cover_meta = ParagraphStyle("cm", fontName="SimHei", fontSize=11, leading=22, alignment=TA_CENTER)


def P(t: str, s=body):
    return Paragraph(t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"), s)


def T(data, widths=None, font=8.5, header=True):
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0, hAlign="CENTER")
    st = [
        ("FONTNAME", (0, 0), (-1, -1), "SimHei"),
        ("FONTSIZE", (0, 0), (-1, -1), font),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B8C4CE")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
        st += [("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, GREY])]
    t.setStyle(TableStyle(st))
    return t


def page_num(canvas, doc):
    canvas.saveState()
    canvas.setFont("SimHei", 8)
    canvas.setFillColor(colors.HexColor("#777777"))
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"第 {doc.page} 页")
    canvas.drawString(2 * cm, 1.2 * cm, "题目E｜上市公司财务风险预警与可解释记分卡｜202364069-王锐")
    canvas.setStrokeColor(colors.HexColor("#D0D7DE"))
    canvas.line(2 * cm, 1.5 * cm, A4[0] - 2 * cm, 1.5 * cm)
    canvas.restoreState()


doc = BaseDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                      topMargin=1.8 * cm, bottomMargin=1.8 * cm, title="题目E期末大作业报告")
frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="main")
doc.addPageTemplates([PageTemplate(id="all", frames=[frame], onPage=page_num)])

S = []
# ---------------- 封面 ----------------
cover_fields = Table(
    [["姓\u3000\u3000名：", "王锐"],
     ["年\u3000\u3000级：", "2023级"],
     ["专\u3000\u3000业：", "大数据管理与应用2班"],
     ["学\u3000\u3000号：", "202364069"],
     ["指导教师：", "孙智广"]],
    colWidths=[4.2 * cm, 10.5 * cm], hAlign="CENTER",
)
cover_fields.setStyle(TableStyle([
    ("FONTNAME", (0, 0), (-1, -1), "SimHei"),
    ("FONTSIZE", (0, 0), (-1, -1), 11.5),
    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B8C4CE")),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("ALIGN", (0, 0), (0, -1), "LEFT"),
    ("ALIGN", (1, 0), (1, -1), "CENTER"),
    ("LEFTPADDING", (0, 0), (0, -1), 10),
    ("RIGHTPADDING", (0, 0), (0, -1), 6),
    ("TOPPADDING", (0, 0), (-1, -1), 7),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
]))

S += [Spacer(1, 3.2 * cm), P("《人工智能工具应用实践》期末大作业", cover_sub), Spacer(1, 0.5 * cm),
      P("题目E", cover_title), P("上市公司财务风险预警与可解释记分卡", cover_title),
      Spacer(1, 1.2 * cm),
      cover_fields,
      Spacer(1, 1.5 * cm),
      T([["报告文件", "202364069-王锐-题目E_上市公司财务风险预警与可解释记分卡.pdf"],
         ["交付包", "202364069-王锐-题目E_上市公司财务风险预警与可解释记分卡.zip"],
         ["随机种子", "20261015"], ["复现命令", "python code/run_analysis.py"]],
        widths=[3.2 * cm, 11.5 * cm], font=9, header=False),
      Spacer(1, 1 * cm),
      P("声明：本报告基于课程提供的模拟脱敏数据，结论仅用于教学演示，不构成投资建议或真实违约预测。", cap),
      PageBreak()]

# ---------------- 一、总体介绍 ----------------
S += [P("一、总体介绍", h1), P("（一）项目背景与目的", h2)]
S += [P("海岳资本的投前评审与供应链授信场景要求在年报披露后快速识别高风险上市公司。人工阅读财报效率低、口径不一致，同一家企业在不同评审人处可能相差两个风险等级。本项目的目标是建立一套可解释的财务风险记分卡：输入某公司年度财务数据，输出0—100风险分、五级预警标签及主要驱动因素，并能在新增公司与新行业出现后进行稳健的外推检验。")]
S += [P("本报告以课程材料包中80家上市公司2023—2025年财务面板（240条记录）为初始样本，使用第t年年报信息预测第t+1年风险警示。项目分三步推进：第一步完成手工指标基准、预测时点泄漏排查与特征口径设计；第二步建立逻辑回归与随机森林基准，按时间做滚动验证，并按漏判:误判=5:1推导业务阈值；第三步响应新增20家公司、标签口径微调与未见行业冲击，交付可查询的记分卡页面、图表、演示视频与全过程留痕。")]
S += [P("（二）数据介绍与关键事实", h2)]
S += [P("company_info.csv含80家公司，字段包括编号、虚构名称、行业、地区、上市年份和员工人数；financial_panel.csv为240行面板，主键为company_id+year，覆盖2023、2024、2025三个年度。标签risk_label表示下一年度是否被风险警示，正类63条，占26.25%。金额字段单位为人民币元，所有比率字段均由本人按财务报表项目自行计算。第三步增量数据另有20家公司、60行面板；其中“房地产业”与原表“房地产”命名不一致，已按同一行业归一；真正未见行业为新能源与建筑业，比变更单所述“1个新行业”多一类，构成额外外推压力。")]
S += [P("（三）技术路线与工具", h2)]
S += [P("实现平台为WorkBuddy辅助代码生成与文档整理，本地使用Python 3.13、pandas、scikit-learn、matplotlib与reportlab。随机种子固定为20261015；预处理参数（缩尾分位、中位数、行业均值与标准差）仅在训练期估计，再应用到验证期与测试期。全部结果由code/run_analysis.py一条命令复现，中间表写入对应步骤目录，报告数字均可回溯到CSV行或图表编号。")]
S += [P("二、数据分析", h1), P("（一）数据观察与主键校验", h2)]
S += [P("面板主键company_id+year校验结果为240行全部唯一，无重复；80家公司每家均有2023—2025三年记录，年度范围与标签对应关系正确。2025年risk_label对应2026年风险状态，属于历史代理变量，不代表真实违约，也不保证未来发生。任取一家公司均可还原三年连续记录，满足面板建模的时间结构要求。")]
S += [P("（二）缺失值、异常值与类别不平衡", h2)]
S += [P("原始面板共21个缺失格，集中在总资产（1）、流动资产（3）、流动负债（5）、利息费用（5）和上年营业收入（7），约占全部面板单元格的0.42%。缺失不等同于0：总资产为0会制造资产负债率无穷大，利息费用为0会制造利息保障倍数无穷大。因此本方案对财务比率类字段一律采用训练期中位数填补，并在建模前以训练期1%/99%分位缩尾；验证期只套用训练期边界，避免用未来信息调参。")]
S += [P("标签正类率26.25%，若直接以Accuracy评价，全预测负类即可获得73.75%的“准确率”，显然掩盖漏判风险。故评估体系以AUC、Recall、Precision、F1为主，并把5:1的漏误代价写入阈值选择，而不是沿用0.5默认阈值。")]
S += [P("（三）预测时点与逐字段泄漏排查", h2)]
S += [P("预测时点定义为第t年年报披露后。逐字段核验结果：利润表、资产负债表、现金流量表与年报附注字段均在该时点可得；revenue_prev与net_profit_prev为t-1年比较数据，也在t年报中披露；audit_opinion为t年度审计意见，与年报同期披露；pledge_ratio为t年末质押登记数据。20个原始字段中没有在预测时点后才可获得的字段，唯一必须剔除的是risk_label本身，以及任何形如risk_label_lead、is_st_next_year、warning_flag_t1的标签衍生变量。该结论按披露时点逐项给出，不以“相关性低”为由剔除任何字段，完整判定见01_S1_手算与口径/泄漏排查表.csv。")]
S += [P("（四）手工基准与特征清单", h2)]
S += [P("选取E001、E002、E003三家公司的2025年数据，手工计算流动比率、资产负债率、销售净利率、总资产收益率、存货周转率、应收账款周转率六个指标，共18个指标值。每个指标保留分子字段、分母字段、原始数值、中间值与复算值，脚本复算差异为0。特征清单共22个，覆盖偿债能力、盈利能力、营运能力、现金流质量、成长能力、治理与规模六类，全部给出计算公式、预期方向与缺失/异常处理规则。")]
S += [PageBreak()]

# ---------------- 三、方法 ----------------
S += [P("三、应用实现与口径设计", h1), P("（一）模型与滚动验证", h2)]
S += [P("建立逻辑回归基准与随机森林树模型。逻辑回归采用L2正则，正则强度C=0.05由训练期敏感性比较确定；随机森林用训练期内层时间切分，在深度3/4/5与叶节点最少样本3/5/8中选取AUC最高组合。滚动验证采用两折：2023训练→2024验证，2023—2024训练→2025测试。不存在随机打散，也不使用测试期调参。")]
S += [P("（二）业务代价阈值推导", h2)]
S += [P("按题设漏判:误判=5:1，在2024校准折上枚举0.05—0.95的阈值，最小化5×FN+FP。最优阈值为0.53，对应校准折混淆矩阵TN=48、FP=11、FN=0、TP=21，代价11；在2025测试折固定使用该阈值，得到TN=39、FP=20、FN=1、TP=20，代价25。若沿用0.5，需以另一阈值口径比较，代价结构不同；本报告以业务代价最小为唯一阈值依据。")]
S += [P("（三）行业标准化对照", h2)]
S += [P("为检验行业杠杆差异带来的偏差，额外运行一组“训练期行业内均值/标准差标准化”的逻辑回归；未见行业回退全局标准化。在2025测试折同一阈值0.53下，有无行业标准化的AUC分别为0.9185与0.9225，Recall均为0.9524，Precision分别为0.5000与0.5556，F1分别为0.6557与0.7018，5:1代价分别为25与21。行业标准化在不牺牲Recall的前提下提高Precision、降低误判与业务代价，因此最终记分卡主模型采用行业标准化；未见行业使用训练期全局均值/标准差回退，并在页面给出外推提示。")]
S += [P("（四）可解释性口径", h2)]
S += [P("逻辑回归系数先由StandardScaler尺度还原到“行业z”单位，贡献值定义为系数×标准化特征z。正值推高Logit与风险分，负值起保护作用。全局Top5按|系数|排序，个案Top3按|贡献|排序；风险分=sigmoid(Logit)×100并四舍五入至一位小数，等级按20/40/60/80切分为低风险、较低风险、中等风险、较高风险、高风险。该映射是排序工具，不是违约概率。")]
S += [P("四、数据可视化", h1)]
S += [P("三张图均由固定脚本生成，PNG格式，1800×975像素，150dpi。图内中文、负号与百分号显示正常；曲线样本与S2验证记录一致，均为训练期2023—2024对2025测试折（阈值曲线为2024校准折）。")]
for fn, title, note in [
    ("图1_阈值代价曲线.png", "图1 阈值—业务代价曲线", "图注：曲线在2024校准折上枚举阈值，红色虚线为5:1代价最小点0.53。该图支持“阈值应由业务代价而非默认0.5决定”的结论。"),
    ("图2_ROC曲线.png", "图2 2025年测试折ROC曲线", "图注：逻辑回归在2025测试折AUC=0.9185，高于0.75验收线。样本仅80条，置信区间较宽，结论限于本模拟面板。"),
    ("图3_Top5驱动因素.png", "图3 全局Top5风险驱动因素", "图注：资产负债率、质押比例与非标审计意见为前三大正向驱动；现金负债比与ROA为负向。图中数值与全局特征重要性表一致。"),
]:
    S += [KeepTogether([Image(str(FIG / fn), width=15.5 * cm, height=8.4 * cm), P(note, cap)])]
S += [PageBreak()]

# ---------------- 五、结果 ----------------
S += [P("五、运行结果及总结分析", h1), P("（一）模型评估总览", h2)]
rows = [["模型/折", "阈值", "AUC", "Recall", "Precision", "F1", "TP/FN/FP/TN", "代价"]]
for _, r in pd.read_csv(S2 / "模型评估汇总.csv").iterrows():
    rows.append([r["模型与折"], f"{r['阈值']:.2f}", r["AUC"], r["Recall"], r["Precision"], r["F1"],
                 f"{int(r['TP'])}/{int(r['FN'])}/{int(r['FP'])}/{int(r['TN'])}", r["cost_5to1"]])
S += [T(rows, widths=[3.3 * cm, 1.3 * cm, 1.5 * cm, 1.6 * cm, 1.8 * cm, 1.4 * cm, 2.6 * cm, 1.2 * cm], font=7.5)]
S += [P("行业混样逻辑回归在2025测试折AUC=0.9185、Recall=0.9524；采用行业标准化后的最终模型AUC=0.9225、Recall=0.9524、Precision=0.5556、F1=0.7018，满足AUC≥0.75与Recall≥0.70的验收要求，且业务代价由25降至21。随机森林AUC=0.8652、Recall=0.6667，Recall未达线。Precision仍受5:1代价取向影响：模型主动接受更多误判以换取更少漏判。完整混淆矩阵与预测明细见02_S2_建模验证目录。")]
S += [P("（二）全局驱动与个案解释", h2)]
top5_rows = [["排名", "特征", "类别", "标准化系数", "业务含义"]]
for i, r in imp.head(5).iterrows():
    meaning = {
        "debt_ratio": "杠杆越高，偿债压力越大，风险上升",
        "pledge_ratio": "控股股东质押越高，治理与流动性风险越高",
        "audit_opinion": "非标审计意见直接提示财报风险",
        "cash_to_debt": "现金覆盖负债越充分，风险越低",
        "roa": "资产盈利能力越强，风险越低",
    }.get(r["特征"], "按标准化系数方向解释")
    top5_rows.append([i + 1, r["特征"], r["类别"], f"{r['系数']:+.3f}", meaning])
S += [T(top5_rows, widths=[1.2 * cm, 3.5 * cm, 2.3 * cm, 2.4 * cm, 5.6 * cm], font=8)]
case_rows = [["公司", "行业", "风险分", "Top1贡献", "Top2贡献", "Top3贡献"]]
for _, r in cases.iterrows():
    case_rows.append([r["公司编号"], r["行业"], r["风险分"], r["Top1"], r["Top2"], r["Top3"]])
S += [Spacer(1, 4), T(case_rows, widths=[1.6 * cm, 2.3 * cm, 1.7 * cm, 3.4 * cm, 3.4 * cm, 3.4 * cm], font=7.5)]
S += [P("E072风险分97.3，主要由净利润增长率、资产负债率与控股股东质押比例驱动；E007风险分46.5，处于中等区间，质押比例推高风险，但经营现金流负债比与利息保障倍数起保护作用；E078风险分0.0，流动比率、速动比率与现金比率的负贡献显著，资产流动性充足。三个案子的Top3贡献均可在预测明细中按公司编号复核。")]
S += [P("（三）S3变更响应与外推检验", h2)]
S += [P(f"合并增量数据后，连续两年警示只计首次的新口径使11条样本由正类改为0，正类比例由26.25%降至{float(s3_impact.iloc[3]['新口径']):.2%}。在2025年同一阈值0.53下，v1原样本AUC=0.9185、Recall=0.9524；v2合并含新行业AUC=0.8500、Recall=0.8000；剔除新行业后AUC=0.8407、Recall=0.7895。仅看新增公司，AUC=0.5882、Recall=0.5000，外推性能下降明显。下降原因包括新公司规模与杠杆分布不同、新标签减少正类、以及未见行业参数缺失。")]
S += [P("应对方案不是简单调参：第一，用合并后训练期重新估计截距与系数并重新校准阈值；第二，对未见行业采用全局标准化回退并在页面标注外推提示；第三，缩小适用范围，将未见行业分数限定为初筛，必须人工复核；第四，在等级说明中注明标签口径已微调，60分以上区间含义更严格。记分卡页面已实现上述重算与提示逻辑。")]
S += [P("（四）记分卡页面与交付说明", h2)]
S += [P("页面采用学号登录（演示账号202364069/20261015），登录后按公司编号与年度查询，展示风险分、等级、Top3驱动与三年趋势；未见行业会显示外推警告。页面数据由v2模型预计算写入data.js，前端仅做展示与检索，不重新训练模型，因此查询结果与计算表一致。源码与全部中间表已提交至GitHub仓库，报告PDF、演示视频、AI使用记录与答辩口径随交付包一并提交。")]
S += [P("（五）局限与合规声明", h2)]
S += [P("本模型仅使用80家初始公司与20家增量公司的历史模拟面板，样本量小、行业覆盖有限；标签是风险警示代理变量，不等同于违约概率；未提供股价、评级、舆情与报表重述信息；未见行业的外推不确定性高。风险分仅用于内部初筛排序，不构成投资建议、授信决策或收益预测。所有公司名称均为虚构，不得尝试关联真实主体。")]
S += [P("六、感想及体会", h1)]
S += [P("本次大作业让我完整走通了从口径判断到可解释交付的链路。最大的收获不是最终模型AUC达到0.9225，而是意识到“看起来合理的字段”并不等于“预测时点可得”。逐字段写披露时点、把标签及其衍生变量彻底隔离、只让训练期估计缩尾与中位数，这些看似繁琐的步骤才是结果可复核的前提。第二次冲击来自5:1代价阈值：若沿用0.5，模型会更“保守”，但漏判代价更高；把业务代价写进目标函数后，Recall提升而Precision下降，这一取舍让我真正理解了评估指标必须服务业务场景。第三步的增量数据还暴露了变更单与字段值不一致的问题——声称只新增一个行业，实际多出两个未见类目。处理这类不一致不能靠猜，必须回到数据本身做归一化、量化影响并给出可执行应对。记分卡页面的开发则提醒我：一个数字从模型走到用户面前，还要经过口径说明、等级命名与合规提示。未来我会更加重视过程留痕与可复现性，把“能跑通”提升为“能被他人复算并理解”。")]
S += [P("七、交付物索引", h1)]
idx_rows = [["目录", "主要内容"],
            ["01_S1_手算与口径", "手算表、泄漏排查表、主键校验、描述性统计、类别不平衡、22项特征清单、决策日志v1"],
            ["02_S2_建模验证", "建模脚本结果、滚动验证明细、阈值代价曲线、混淆矩阵、行业对照、Top5与个案解释"],
            ["03_S3_变更与页面", "标签口径与行业变化、v1/v2外推对照、变更响应方案、可登录记分卡页面"],
            ["04_图表", "图1阈值代价曲线、图2ROC曲线、图3Top5驱动因素（150dpi，1800px宽）"],
            ["05_报告", "本报告PDF"],
            ["06_演示视频", "3—5分钟MP4演示视频"],
            ["07_过程记录", "AI使用与修正记录、答辩口径"],
            ["code", "run_analysis.py、build_report.py、build_video.py、requirements.txt"]]
S += [T(idx_rows, widths=[4.2 * cm, 10.8 * cm], font=8)]
S += [PageBreak(), P("八、AI 使用与修正记录摘要", h1)]
S += [P("本项目使用 WorkBuddy/AI 辅助代码草稿、表格整理与报告初稿，但对关键数字与方法选择逐项人工复核。完整记录见07_过程记录/AI使用与修正记录.md，此处列出摘要。")]
ai_rows = [["AI 原始做法", "方法性错误", "修正依据", "量化影响"]]
ai_rows += [
    ["随机切分 80/20 后报测试指标", "时间面板随机切分造成时间泄漏", "改为两折 walk-forward：2023→2024、2023—2024→2025", "Recall 0.8462→0.9524；AUC 0.9055→0.9185"],
    ["全样本算中位数与缩尾边界", "把验证期分布带入训练期", "预处理参数只在训练期 fit，再 transform 到验证期", "消除 AUC 约 0.0032 虚高；随后行业标准化版 AUC=0.9225"],
    ["默认 0.5 阈值且只报 Accuracy", "忽略 5:1 业务代价与类别不平衡", "2024 校准折枚举阈值最小化 5×FN+FP", "校准折代价 13→11；补报 AUC/Recall/Precision/F1/混淆矩阵"],
    ["误删 revenue_prev / net_profit_prev", "仅凭字段名判断，不核对披露时点", "t-1 比较数据在 t 年报同步披露，预测时点可得", "保留 22 项特征，成长能力维度未缺失"],
    ["个案只列正贡献且系数换算写反", "解释方向与数值不一致", "按 |贡献| 取 Top3；pipeline 系数换算改为 coef/scale", "E078 呈现流动性负贡献，页面分数与模型决策函数一致"],
]
S += [T(ai_rows, widths=[3.6 * cm, 3.4 * cm, 4.4 * cm, 4.2 * cm], font=7.5)]
S += [P("结论：AI 输出不能直接作为结论。预测时点、代价阈值、预处理边界与系数换算四类问题必须由人逐项复核，并把修正前后的指标差异写入记录。")]
S += [P("九、复算与答辩指引", h1), P("（一）一条命令复现", h2)]
S += [P("在项目根目录执行 `python code/run_analysis.py`，固定随机种子 20261015，将重新生成 S1/S2/S3 全部 CSV、记分卡 data.js 与三张图表；执行 `python code/build_report.py` 重新生成本报告；执行 `python code/build_video.py` 重新生成演示视频。全部输入数据位于 data/ 目录，原始文件未被修改。")]
S += [P("（二）答辩口径", h2)]
S += [P("若被问“为什么阈值不是0.5”：回答以2024校准折上5×FN+FP最小为准，0.53时代价11优于0.5时代价13；并如实说明2025测试折0.5代价20、0.53代价25，反映小样本校准折与测试折的差异。若被问“为何采用行业标准化”：回答同阈值下Recall均为0.9524，但Precision由0.5000升至0.5556、F1由0.6557升至0.7018、代价由25降至21。若被问“新增行业怎么处理”：回答变更单称1个新行业，实际归一化后为新能源与建筑业两个未见行业；使用全局标准化回退并在页面提示外推风险，分数仅作初筛。若被问“风险分是不是违约概率”：回答不是，它是逻辑回归概率线性映射的排序分，不构成投资建议。")]
S += [P("（三）数字追溯表", h2)]
trace_rows = [["报告中的关键数字", "来源文件"],
              ["AUC/Recall/Precision/F1", "02_S2_建模验证/模型评估汇总.csv、metrics_summary.json"],
              ["阈值0.53与代价曲线", "02_S2_建模验证/阈值代价曲线.csv、混淆矩阵.csv"],
              ["Top5驱动与个案Top3", "02_S2_建模验证/全局特征重要性.csv、个案解释.csv"],
              ["v1/v2外推对照", "03_S3_变更与页面/v1v2外推对照.csv"],
              ["标签口径与新增行业", "03_S3_变更与页面/标签口径与行业变化.csv"],
              ["手算18个指标", "01_S1_手算与口径/手算表_3家公司6指标.csv"],
              ["记分卡页面分数", "03_S3_变更与页面/scorecard/data.js"]]
S += [T(trace_rows, widths=[6.2 * cm, 8.8 * cm], font=8)]

doc.build(S)
print("PDF written:", OUT)
print("pages approx:", len(S))
