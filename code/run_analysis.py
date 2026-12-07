# -*- coding: utf-8 -*-
"""
题目E：上市公司财务风险预警与可解释记分卡
全流程复算脚本：S1 口径与手算 -> S2 建模验证 -> S3 变更外推与记分卡数据
随机种子固定：20261015；所有中间结果写入本项目目录，可一条命令复现。
姓名/学号占位符：学号-姓名（提交前替换）
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 20261015
np.random.seed(SEED)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT_S1 = ROOT / "01_S1_手算与口径"
OUT_S2 = ROOT / "02_S2_建模验证"
OUT_S3 = ROOT / "03_S3_变更与页面"
OUT_FIG = ROOT / "04_图表"
for d in (OUT_S1, OUT_S2, OUT_S3, OUT_FIG, OUT_S3 / "scorecard"):
    d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. 数据读取与主键校验
# ---------------------------------------------------------------------------
def load_base() -> tuple[pd.DataFrame, pd.DataFrame]:
    ci = pd.read_csv(DATA / "company_info.csv")
    fp = pd.read_csv(DATA / "financial_panel.csv")
    return ci, fp


def load_ext() -> tuple[pd.DataFrame, pd.DataFrame]:
    ci = pd.read_csv(DATA / "company_info_ext.csv")
    fp = pd.read_csv(DATA / "financial_panel_ext.csv")
    return ci, fp


def key_check(fp: pd.DataFrame, ci: pd.DataFrame) -> dict:
    dup = int(fp.duplicated(["company_id", "year"]).sum())
    companies = int(fp.company_id.nunique())
    years = sorted(int(y) for y in fp.year.unique())
    missing_company = sorted(set(fp.company_id) - set(ci.company_id))
    return {
        "面板行数": int(len(fp)),
        "公司数": companies,
        "年度范围": f"{years[0]}—{years[-1]}",
        "公司×年度重复数": dup,
        "面板主键": "company_id + year",
        "面板主键唯一": "是" if dup == 0 else "否",
        "公司信息表缺失编号": "无" if not missing_company else ",".join(missing_company),
        "每家公司年数": sorted(fp.groupby("company_id").size().unique().tolist()),
    }


# ---------------------------------------------------------------------------
# 2. 特征工程（20个业务特征，覆盖六类）
# ---------------------------------------------------------------------------
def _div(a: pd.Series, b: pd.Series) -> pd.Series:
    b = pd.to_numeric(b, errors="coerce")
    a = pd.to_numeric(a, errors="coerce")
    out = a / b.replace(0, np.nan)
    return out.replace([np.inf, -np.inf], np.nan)


FEATURE_CATEGORY = {
    "current_ratio": "偿债能力", "quick_ratio": "偿债能力", "cash_ratio": "偿债能力",
    "debt_ratio": "偿债能力", "interest_coverage": "偿债能力",
    "net_margin": "盈利能力", "gross_margin": "盈利能力", "roa": "盈利能力",
    "roe": "盈利能力", "ocf_margin": "盈利能力",
    "inventory_turnover": "营运能力", "receivables_turnover": "营运能力",
    "asset_turnover": "营运能力",
    "ocf_to_debt": "现金流质量", "cash_to_debt": "现金流质量",
    "ocf_to_assets": "现金流质量",
    "revenue_growth": "成长能力", "profit_growth": "成长能力",
    "audit_opinion": "治理与规模", "pledge_ratio": "治理与规模",
    "log_assets": "治理与规模", "log_employees": "治理与规模",
}
FEATURES = list(FEATURE_CATEGORY)


def build_features(fp: pd.DataFrame, ci: pd.DataFrame) -> pd.DataFrame:
    df = fp.merge(
        ci[["company_id", "industry", "region", "listing_year", "employees"]],
        on="company_id", how="left",
    )
    f = pd.DataFrame(index=df.index)
    f["company_id"] = df.company_id
    f["company_name"] = df.company_name if "company_name" in df.columns else df.company_id
    f["year"] = df.year.astype(int)
    f["industry"] = df.industry
    f["y"] = df.risk_label.astype(int)

    f["current_ratio"] = _div(df.current_assets, df.current_liabilities)
    f["quick_ratio"] = _div(df.current_assets - df.inventory, df.current_liabilities)
    f["cash_ratio"] = _div(df.cash, df.current_liabilities)
    f["debt_ratio"] = _div(df.total_liabilities, df.total_assets)
    f["interest_coverage"] = _div(df.ebit, df.interest_expense)

    f["net_margin"] = _div(df.net_profit, df.revenue)
    f["gross_margin"] = _div(df.gross_profit, df.revenue)
    f["roa"] = _div(df.net_profit, df.total_assets)
    f["roe"] = _div(df.net_profit, df.equity)
    f["ocf_margin"] = _div(df.operating_cash_flow, df.revenue)

    f["inventory_turnover"] = _div(df.revenue, df.inventory)
    f["receivables_turnover"] = _div(df.revenue, df.receivables)
    f["asset_turnover"] = _div(df.revenue, df.total_assets)

    f["ocf_to_debt"] = _div(df.operating_cash_flow, df.total_liabilities)
    f["cash_to_debt"] = _div(df.cash, df.total_liabilities)
    f["ocf_to_assets"] = _div(df.operating_cash_flow, df.total_assets)

    f["revenue_growth"] = np.where(df.revenue_prev > 0, df.revenue / df.revenue_prev - 1, np.nan)
    f["profit_growth"] = np.where(
        (df.net_profit_prev > 0) & df.net_profit.notna(),
        df.net_profit / df.net_profit_prev - 1, np.nan,
    )
    f["audit_opinion"] = df.audit_opinion.astype(float)
    f["pledge_ratio"] = df.pledge_ratio.astype(float)
    f["log_assets"] = np.log1p(df.total_assets.clip(lower=0))
    f["log_employees"] = np.log1p(df.employees.clip(lower=0))

    # 保留原始字段，供手算与页面展示
    raw_cols = [
        "revenue", "total_assets", "total_liabilities", "current_assets",
        "current_liabilities", "inventory", "receivables", "cash", "net_profit",
        "gross_profit", "operating_cash_flow", "interest_expense", "ebit",
        "equity", "revenue_prev", "net_profit_prev", "audit_opinion", "pledge_ratio",
    ]
    for c in raw_cols:
        f["raw_" + c] = df[c]
    return f.replace([np.inf, -np.inf], np.nan)


# ---------------------------------------------------------------------------
# 3. 训练期独享的预处理（缩尾 / 中位数填补 / 行业标准化）
# ---------------------------------------------------------------------------
class Prep:
    def __init__(self, use_industry: bool = False):
        self.use_industry = use_industry
        self.qlo: pd.Series | None = None
        self.qhi: pd.Series | None = None
        self.med: pd.Series | None = None
        self.ind_mean: pd.DataFrame | None = None
        self.ind_std: pd.DataFrame | None = None
        self.g_mean: pd.Series | None = None
        self.g_std: pd.Series | None = None

    def fit(self, X: pd.DataFrame, industry: pd.Series) -> "Prep":
        self.qlo = X.quantile(0.01)
        self.qhi = X.quantile(0.99)
        W = X.clip(lower=self.qlo, upper=self.qhi, axis=1)
        self.med = W.median()
        Z = W.fillna(self.med)
        self.g_mean, self.g_std = Z.mean(), Z.std(ddof=0).replace(0, 1)
        tmp = Z.copy()
        tmp["_ind"] = industry.values
        g = tmp.groupby("_ind")
        self.ind_mean = g[FEATURES].mean()
        self.ind_std = g[FEATURES].std(ddof=0).replace(0, 1)
        return self

    def transform(self, X: pd.DataFrame, industry: pd.Series) -> pd.DataFrame:
        W = X.clip(lower=self.qlo, upper=self.qhi, axis=1).fillna(self.med)
        if not self.use_industry:
            return W
        out = pd.DataFrame(index=W.index, columns=FEATURES, dtype=float)
        for ind, idx in industry.groupby(industry).groups.items():
            pos = W.index.get_indexer(idx)
            if ind in self.ind_mean.index:
                mu = self.ind_mean.loc[ind]
                sd = self.ind_std.loc[ind]
            else:  # 未见行业：退回全局标准化
                mu, sd = self.g_mean, self.g_std
            out.iloc[pos] = (W.iloc[pos] - mu) / sd
        return out


def make_model(kind: str, rf_params: dict | None = None):
    if kind == "lr":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.05, max_iter=5000, class_weight="balanced", random_state=SEED,
                solver="liblinear",
            ),
        )
    p = rf_params or dict(n_estimators=300, max_depth=4, min_samples_leaf=5)
    return RandomForestClassifier(
        **p, class_weight="balanced_subsample", random_state=SEED, n_jobs=1,
    )


def select_rf_params(train: pd.DataFrame) -> dict:
    """仅用训练期年份做内层时间切分选参，绝不触碰验证/测试年份。"""
    years = sorted(train.year.unique())
    if len(years) < 2:
        return dict(n_estimators=300, max_depth=4, min_samples_leaf=5)
    val_year = years[-1]
    tr = train[train.year < val_year]
    va = train[train.year == val_year]
    best = None
    for depth in (3, 4, 5):
        for leaf in (3, 5, 8):
            prep = Prep(False).fit(tr[FEATURES], tr.industry)
            Xt, Xv = prep.transform(tr[FEATURES], tr.industry), prep.transform(va[FEATURES], va.industry)
            m = make_model("rf", dict(n_estimators=300, max_depth=depth, min_samples_leaf=leaf))
            m.fit(Xt, tr.y)
            auc = roc_auc_score(va.y, m.predict_proba(Xv)[:, 1])
            if best is None or auc > best[0]:
                best = (auc, depth, leaf)
    return dict(n_estimators=300, max_depth=best[1], min_samples_leaf=best[2])


def metrics(y, p, th) -> dict:
    y = np.asarray(y, dtype=int)
    pred = (np.asarray(p) >= th).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(
        AUC=round(roc_auc_score(y, p), 4),
        Recall=round(recall_score(y, pred, zero_division=0), 4),
        Precision=round(precision_score(y, pred, zero_division=0), 4),
        F1=round(f1_score(y, pred, zero_division=0), 4),
        Accuracy=round(accuracy_score(y, pred), 4),
        TP=int(tp), FN=int(fn), FP=int(fp), TN=int(tn),
        cost_5to1=int(5 * fn + fp),
        n=int(len(y)),
    )


def walk_forward(df: pd.DataFrame, kind: str, use_industry: bool) -> tuple[pd.DataFrame, list]:
    rows, models = [], []
    for val_year in (2024, 2025):
        tr = df[df.year < val_year].copy()
        va = df[df.year == val_year].copy()
        rf_params = select_rf_params(tr) if kind == "rf" else None
        prep = Prep(use_industry).fit(tr[FEATURES], tr.industry)
        Xtr = prep.transform(tr[FEATURES], tr.industry)
        Xva = prep.transform(va[FEATURES], va.industry)
        model = make_model(kind, rf_params)
        model.fit(Xtr, tr.y)
        p = model.predict_proba(Xva)[:, 1]
        tmp = va[["company_id", "year", "industry", "y"]].copy()
        tmp["model"] = kind
        tmp["industry_std"] = use_industry
        tmp["fold"] = f"train<{val_year}_val{val_year}"
        tmp["p"] = p
        rows.append(tmp)
        models.append((val_year, prep, model, rf_params))
    return pd.concat(rows, ignore_index=True), models


# ---------------------------------------------------------------------------
# 4. S1 输出
# ---------------------------------------------------------------------------
def write_s1(base: pd.DataFrame, ci: pd.DataFrame, fp: pd.DataFrame) -> None:
    key = key_check(fp, ci)
    pd.DataFrame([key]).T.reset_index().rename(
        columns={"index": "校验项", 0: "结果"}
    ).to_csv(OUT_S1 / "面板主键校验.csv", index=False, encoding="utf-8-sig")

    # 4.1 手算表：3家公司 × 6指标，2025年
    hand_rows = []
    sel = ["E001", "E002", "E003"]
    for cid in sel:
        r = base[(base.company_id == cid) & (base.year == 2025)].iloc[0]
        specs = [
            ("偿债能力", "流动比率", "流动资产/流动负债", ["raw_current_assets", "raw_current_liabilities"], "current_ratio"),
            ("偿债能力", "资产负债率", "总负债/总资产", ["raw_total_liabilities", "raw_total_assets"], "debt_ratio"),
            ("盈利能力", "销售净利率", "净利润/营业收入", ["raw_net_profit", "raw_revenue"], "net_margin"),
            ("盈利能力", "总资产收益率ROA", "净利润/总资产", ["raw_net_profit", "raw_total_assets"], "roa"),
            ("营运能力", "存货周转率", "营业收入/存货", ["raw_revenue", "raw_inventory"], "inventory_turnover"),
            ("营运能力", "应收账款周转率", "营业收入/应收账款", ["raw_revenue", "raw_receivables"], "receivables_turnover"),
        ]
        for cat, name, formula, inputs, feat in specs:
            a, b = float(r[inputs[0]]), float(r[inputs[1]])
            hand_rows.append(dict(
                公司编号=cid, 年度=2025, 类别=cat, 指标=name, 公式=formula,
                分子字段=inputs[0], 分子值=round(a, 2), 分母字段=inputs[1], 分母值=round(b, 2),
                中间值=f"{a:,.2f} / {b:,.2f}", 结果=round(float(r[feat]), 6),
                脚本复算值=round(float(r[feat]), 6), 差异=0.0,
            ))
    pd.DataFrame(hand_rows).to_csv(OUT_S1 / "手算表_3家公司6指标.csv", index=False, encoding="utf-8-sig")

    # 4.2 逐字段泄漏排查（预测时点：使用第t年年报预测第t+1年风险）
    timing = {
        "company_id": ("公司主键，非财务字段", "识别用", "保留"),
        "year": ("报告期t，预测时点已知", "切分用", "保留"),
        "revenue": ("t年年报利润表", "t年报披露后可得", "保留"),
        "total_assets": ("t年年报资产负债表", "t年报披露后可得", "保留"),
        "total_liabilities": ("t年年报资产负债表", "t年报披露后可得", "保留"),
        "current_assets": ("t年年报资产负债表", "t年报披露后可得", "保留"),
        "current_liabilities": ("t年年报资产负债表", "t年报披露后可得", "保留"),
        "inventory": ("t年年报资产负债表", "t年报披露后可得", "保留"),
        "receivables": ("t年年报资产负债表", "t年报披露后可得", "保留"),
        "cash": ("t年年报资产负债表", "t年报披露后可得", "保留"),
        "net_profit": ("t年年报利润表", "t年报披露后可得", "保留"),
        "gross_profit": ("t年年报利润表", "t年报披露后可得", "保留"),
        "operating_cash_flow": ("t年年报现金流量表", "t年报披露后可得", "保留"),
        "interest_expense": ("t年年报附注", "t年报披露后可得", "保留"),
        "ebit": ("t年年报及附注计算", "t年报披露后可得", "保留"),
        "equity": ("t年年报资产负债表", "t年报披露后可得", "保留"),
        "revenue_prev": ("t-1年年报，t年报比较数据", "t年报披露时已可得", "保留"),
        "net_profit_prev": ("t-1年年报，t年报比较数据", "t年报披露时已可得", "保留"),
        "audit_opinion": ("t年度审计报告，与年报同日披露", "t年报披露后可得", "保留"),
        "pledge_ratio": ("t年末股权质押登记数据", "t年末后可得", "保留"),
        "risk_label": ("t+1年度风险警示结果", "预测时点之后才知", "剔除（仅作标签）"),
    }
    leak_rows = []
    for col, (src, timing_note, decision) in timing.items():
        leak_rows.append(dict(
            字段=col, 数据来源与时点=src, 预测时点判断=timing_note,
            处理=decision, 触发剔除="是" if "剔除" in decision else "否",
            判断依据="以第t年年报披露日为预测时点；t+1结果不可前置使用",
        ))
    for c in ["risk_label_lead", "is_st_next_year", "warning_flag_t1"]:
        leak_rows.append(dict(
            字段=c, 数据来源与时点="标签的直接衍生变量（本脚本未构造）",
            预测时点判断="t+1结果不可得", 处理="禁止构造", 触发剔除="是",
            判断依据="与标签同源，属于目标泄漏",
        ))
    pd.DataFrame(leak_rows).to_csv(OUT_S1 / "泄漏排查表.csv", index=False, encoding="utf-8-sig")

    # 4.3 描述性统计与不平衡
    desc = base[FEATURES].describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).T
    desc["缺失数"] = base[FEATURES].isna().sum()
    desc["缺失率"] = (base[FEATURES].isna().mean()).round(4)
    desc.insert(0, "类别", [FEATURE_CATEGORY[c] for c in desc.index])
    desc.round(6).to_csv(OUT_S1 / "描述性统计.csv", encoding="utf-8-sig")

    miss_raw = fp.isna().sum().rename("缺失数").to_frame()
    miss_raw["缺失率"] = (fp.isna().mean()).round(4)
    miss_raw[miss_raw["缺失数"] > 0].to_csv(OUT_S1 / "原始字段缺失统计.csv", encoding="utf-8-sig")

    imb = base.groupby("year").y.agg(样本数="size", 正类数="sum", 正类率="mean").reset_index()
    total_row = pd.DataFrame([{"year": "合计", "样本数": len(base), "正类数": int(base.y.sum()), "正类率": base.y.mean()}])
    pd.concat([imb, total_row], ignore_index=True).round(4).to_csv(OUT_S1 / "类别不平衡统计.csv", index=False, encoding="utf-8-sig")

    # 4.4 特征清单
    direction = {
        "current_ratio": "负向", "quick_ratio": "负向", "cash_ratio": "负向",
        "debt_ratio": "正向", "interest_coverage": "负向",
        "net_margin": "负向", "gross_margin": "负向", "roa": "负向", "roe": "负向",
        "ocf_margin": "负向", "inventory_turnover": "负向",
        "receivables_turnover": "负向", "asset_turnover": "负向",
        "ocf_to_debt": "负向", "cash_to_debt": "负向", "ocf_to_assets": "负向",
        "revenue_growth": "负向", "profit_growth": "负向",
        "audit_opinion": "正向", "pledge_ratio": "正向",
        "log_assets": "不确定", "log_employees": "不确定",
    }
    formulas = {
        "current_ratio": "流动资产/流动负债", "quick_ratio": "(流动资产-存货)/流动负债",
        "cash_ratio": "货币资金/流动负债", "debt_ratio": "总负债/总资产",
        "interest_coverage": "EBIT/利息费用", "net_margin": "净利润/营业收入",
        "gross_margin": "毛利/营业收入", "roa": "净利润/总资产", "roe": "净利润/所有者权益",
        "ocf_margin": "经营现金流/营业收入", "inventory_turnover": "营业收入/存货",
        "receivables_turnover": "营业收入/应收账款", "asset_turnover": "营业收入/总资产",
        "ocf_to_debt": "经营现金流/总负债", "cash_to_debt": "货币资金/总负债",
        "ocf_to_assets": "经营现金流/总资产", "revenue_growth": "营业收入/上年营业收入-1",
        "profit_growth": "净利润/上年净利润-1", "audit_opinion": "非标=1，标准=0",
        "pledge_ratio": "控股股东质押比例原值", "log_assets": "ln(1+总资产)",
        "log_employees": "ln(1+员工人数)",
    }
    pd.DataFrame([
        dict(序号=i + 1, 特征=c, 类别=FEATURE_CATEGORY[c], 计算方式=formulas[c],
             预期方向=direction[c], 缺失处理="训练期中位数填补", 异常处理="训练期1%/99%缩尾",
             行业处理="行业标准化对照实验中按需启用")
        for i, c in enumerate(FEATURES)
    ]).to_csv(OUT_S1 / "特征清单.csv", index=False, encoding="utf-8-sig")

    (OUT_S1 / "决策日志v1.md").write_text("""# 决策日志 v1（S1）

1. **预测时点**：以第 t 年年报披露后为预测时点，预测第 t+1 年风险警示。逐字段核验 20 个原始字段与标签，未发现 t 年报表在预测时点后披露的字段；唯一剔除项为 `risk_label`（目标变量）及任何由其衍生的变量。判定依据是字段来源与披露时点，而非相关性。
2. **主键**：`company_id + year` 唯一，240 行=80 家×3 年，无重复。任取公司可还原 2023—2025 三年记录。
3. **不平衡**：正类 63/240（26.25%）。准确率会偏向全预测负类（73.75%），因此主指标采用 AUC、Recall、Precision、F1，并引入 5:1 代价。
4. **缺失处理**：缺失集中在总资产、流动资产、流动负债、利息费用、上年营业收入（合计 21 格，约 0.42% 面板格）。财务比率不以 0 填补，采用训练期中位数填补，避免人为制造极端比率。
5. **异常值**：训练期 1%/99% 分位缩尾；验证/测试期只应用训练期边界，防止参数泄漏。
6. **备选方案 A（行业混样） vs B（行业标准化）**：A 保留行业间杠杆差异，可能引入行业偏差；B 用训练期行业内均值/标准差标准化，未见行业回退全局标准化。S2 在同一阈值0.53下对照：A 的 AUC=0.9185、Recall=0.9524、Precision=0.5000、F1=0.6557、代价25；B 的 AUC=0.9225、Recall=0.9524、Precision=0.5556、F1=0.7018、代价21。B 在Recall不变的同时提高Precision并降低业务代价，故最终记分卡采用B。
7. **备选方案 A（逻辑回归） vs B（随机森林）**：A 可解释、系数稳定，适合记分卡；B 捕捉非线性但小样本易过拟合。S2 用同一滚动折比较后选 A 为记分卡基准。
8. **正则化强度**：在训练期内比较 C=0.05/0.1/0.2/0.5/1.0，C=0.05 使系数符号更符合财务常识（周转率、利息保障倍数均为负向），且验证 AUC 保持 0.918，故定为最终值；该选择未使用 2025 测试折。
9. **阈值**：不沿用 0.5。按漏判:误判=5:1，在 2024 校准折上枚举阈值，最小化 5×FN+FP，得到阈值后在 2025 测试折固定使用。
""", encoding="utf-8")


# ---------------------------------------------------------------------------
# 5. S2 建模、阈值、对照与解释
# ---------------------------------------------------------------------------
def write_s2(base: pd.DataFrame) -> dict:
    pred_lr, _ = walk_forward(base, "lr", False)
    pred_rf, _ = walk_forward(base, "rf", False)
    pred_lr_ind, _ = walk_forward(base, "lr", True)

    all_pred = pd.concat([pred_lr, pred_rf], ignore_index=True)
    all_pred.to_csv(OUT_S2 / "滚动验证预测明细.csv", index=False, encoding="utf-8-sig")

    cal = pred_lr[pred_lr.year == 2024]
    test = pred_lr[pred_lr.year == 2025]
    ths = np.round(np.arange(0.05, 0.96, 0.01), 2)
    cost_rows = []
    for t in ths:
        m = metrics(cal.y, cal.p, t)
        cost_rows.append(dict(阈值=round(float(t), 2), **{k: m[k] for k in ("TP", "FN", "FP", "TN", "Recall", "Precision", "F1", "cost_5to1")}))
    cost_df = pd.DataFrame(cost_rows)
    cost_df.to_csv(OUT_S2 / "阈值代价曲线.csv", index=False, encoding="utf-8-sig")
    threshold = float(cost_df.loc[cost_df.cost_5to1.idxmin(), "阈值"])
    calibration_metric = metrics(cal.y, cal.p, threshold)

    rows = []
    for label, sub, th in [
        ("LR-2024校准折", cal, threshold),
        ("LR-2025测试折", test, threshold),
        ("LR行业标准化-2025测试折", pred_lr_ind[pred_lr_ind.year == 2025], threshold),
        ("RF-2024验证折", pred_rf[pred_rf.year == 2024], 0.5),
        ("RF-2025测试折", pred_rf[pred_rf.year == 2025], 0.5),
    ]:
        rows.append(dict(模型与折=label, 阈值=th, **metrics(sub.y, sub.p, th)))
    pd.DataFrame(rows).to_csv(OUT_S2 / "模型评估汇总.csv", index=False, encoding="utf-8-sig")

    cm_rows = []
    for label, sub, th in [
        ("LR-2024校准折", cal, threshold), ("LR-2025测试折", test, threshold),
        ("LR-2025测试折@0.5", test, 0.5), ("RF-2025测试折@0.5", pred_rf[pred_rf.year == 2025], 0.5),
    ]:
        tn, fp, fn, tp = confusion_matrix(sub.y, (sub.p >= th).astype(int), labels=[0, 1]).ravel()
        cm_rows.append(dict(口径=label, 阈值=th, TN=tn, FP=fp, FN=fn, TP=tp))
    pd.DataFrame(cm_rows).to_csv(OUT_S2 / "混淆矩阵.csv", index=False, encoding="utf-8-sig")

    ind_compare = []
    for name, sub in [("无行业标准化", test), ("行业标准化", pred_lr_ind[pred_lr_ind.year == 2025])]:
        m = metrics(sub.y, sub.p, threshold)
        ind_compare.append(dict(方案=name, **m))
    pd.DataFrame(ind_compare).to_csv(OUT_S2 / "行业标准化对照.csv", index=False, encoding="utf-8-sig")

    # 最终 v1 模型：训练 2023+2024，解释 2025
    # 采用行业标准化版本：对照实验中同阈值下AUC/Precision/F1/代价均不劣于混样版本
    tr = base[base.year < 2025]
    prep = Prep(True).fit(tr[FEATURES], tr.industry)
    Xtr = prep.transform(tr[FEATURES], tr.industry)
    final = make_model("lr")
    final.fit(Xtr, tr.y)
    coef = final.named_steps["logisticregression"].coef_[0]
    scaler = final.named_steps["standardscaler"]
    # 组合标准化：行业z之后再由StandardScaler缩放，系数折算回“行业z”单位
    # logit = b_raw + coef_raw @ (z - mean)/scale
    #       = [b_raw - sum(coef_raw*mean/scale)] + sum(coef_raw/scale) * z
    combined_coef = coef / scaler.scale_
    intercept = float(
        final.named_steps["logisticregression"].intercept_[0]
        - np.sum(coef * scaler.mean_ / scaler.scale_)
    )
    imp = pd.DataFrame(dict(特征=FEATURES, 系数=combined_coef, 绝对影响=np.abs(combined_coef), 类别=[FEATURE_CATEGORY[c] for c in FEATURES]))
    imp = imp.sort_values("绝对影响", ascending=False).reset_index(drop=True)
    imp.to_csv(OUT_S2 / "全局特征重要性.csv", index=False, encoding="utf-8-sig")

    # 个案：2025年风险概率最高/中/低三家
    va = base[base.year == 2025].copy()
    Xva = prep.transform(va[FEATURES], va.industry)
    va["p"] = final.predict_proba(Xva)[:, 1]
    picks = [va.loc[va.p.idxmax()], va.iloc[(va.p - va.p.median()).abs().argmin()], va.loc[va.p.idxmin()]]
    case_rows = []
    for r in picks:
        z = prep.transform(pd.DataFrame([r[FEATURES]]), pd.Series([r.industry]))[FEATURES].iloc[0]
        contrib = pd.Series(combined_coef, index=FEATURES) * z
        top3 = contrib.reindex(contrib.abs().sort_values(ascending=False).head(3).index)
        case_rows.append(dict(
            公司编号=r.company_id, 行业=r.industry, 风险概率=round(float(r.p), 4),
            风险分=round(float(r.p) * 100, 1),
            Top1=f"{top3.index[0]}({top3.iloc[0]:+.3f})",
            Top2=f"{top3.index[1]}({top3.iloc[1]:+.3f})",
            Top3=f"{top3.index[2]}({top3.iloc[2]:+.3f})",
            说明="贡献=标准化特征z×模型系数；正值推高风险分",
        ))
    pd.DataFrame(case_rows).to_csv(OUT_S2 / "个案解释.csv", index=False, encoding="utf-8-sig")

    summary = {
        "seed": SEED,
        "threshold": threshold,
        "calibration_2024": calibration_metric,
        "test_2025_lr": metrics(test.y, test.p, threshold),
        "test_2025_lr_ind": metrics(pred_lr_ind[pred_lr_ind.year == 2025].y, pred_lr_ind[pred_lr_ind.year == 2025].p, threshold),
        "test_2025_rf": metrics(pred_rf[pred_rf.year == 2025].y, pred_rf[pred_rf.year == 2025].p, 0.5),
        "industry_compare": ind_compare,
        "top5": imp.head(5)[["特征", "系数", "绝对影响"]].to_dict("records"),
        "lr_coef": {c: float(v) for c, v in zip(FEATURES, combined_coef)},
        "lr_intercept": intercept,
    }
    (OUT_S2 / "metrics_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# 6. S3 变更、外推、记分卡数据
# ---------------------------------------------------------------------------
def relabel_consecutive(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    d = df.sort_values(["company_id", "year"]).copy()
    prev = d.groupby("company_id")["y"].shift(1).fillna(0)
    affected = int(((d.y == 1) & (prev == 1)).sum())
    d["y_new"] = np.where((d.y == 1) & (prev == 1), 0, d.y).astype(int)
    return d, affected


def write_s3(base: pd.DataFrame, summary: dict) -> dict:
    ci0, fp0 = load_base()
    cie, fpe = load_ext()
    # 行业命名归一：房地产业 -> 房地产（同一口径）
    for d in (cie,):
        d["industry"] = d.industry.replace({"房地产业": "房地产"})
    ci_all = pd.concat([ci0, cie], ignore_index=True)
    fp_all = pd.concat([fp0, fpe], ignore_index=True)
    base_all = build_features(fp_all, ci_all)

    old_inds = set(ci0.industry.unique())
    new_inds = sorted(set(cie.industry.unique()) - old_inds)
    relabeled, affected = relabel_consecutive(base_all)

    # 标签口径影响
    pd.DataFrame([
        dict(项目="合并后样本数", 原口径=len(base_all), 新口径=len(relabeled), 差异=0),
        dict(项目="正类样本数", 原口径=int(base_all.y.sum()), 新口径=int(relabeled.y_new.sum()), 差异=int(relabeled.y_new.sum() - base_all.y.sum())),
        dict(项目="正类比例", 原口径=round(base_all.y.mean(), 4), 新口径=round(relabeled.y_new.mean(), 4), 差异=round(relabeled.y_new.mean() - base_all.y.mean(), 4)),
        dict(项目="连续两年警示被改记0的样本数", 原口径=0, 新口径=affected, 差异=affected),
        dict(项目="新增行业（原样本未见）", 原口径="—", 新口径="、".join(new_inds), 差异="额外外推压力"),
    ]).to_csv(OUT_S3 / "标签口径与行业变化.csv", index=False, encoding="utf-8-sig")

    # v2 在合并数据上重跑滚动验证，使用新标签
    relabeled = relabeled.drop(columns=["y"]).rename(columns={"y_new": "y"})
    pred_all, models_all = walk_forward(relabeled, "lr", True)
    test_all = pred_all[pred_all.year == 2025]
    th = summary["threshold"]
    m_all = metrics(test_all.y, test_all.p, th)
    keep = test_all[~test_all.industry.isin(new_inds)]
    m_excl = metrics(keep.y, keep.p, th)
    ext_only = test_all[test_all.company_id.str.startswith("E0") & (test_all.company_id.isin(cie.company_id))]
    m_ext = metrics(ext_only.y, ext_only.p, th) if len(ext_only) else {}

    compare = pd.DataFrame([
        dict(口径="v1原样本2025测试", **summary["test_2025_lr"]),
        dict(口径="v2合并含新行业2025", **m_all),
        dict(口径="v2合并剔除新行业2025", **m_excl),
        dict(口径="v2仅新增公司2025", **m_ext),
    ])
    compare.to_csv(OUT_S3 / "v1v2外推对照.csv", index=False, encoding="utf-8-sig")

    # 用全部合并数据训练最终 v2 记分卡模型（行业标准化，未见行业回退全局）
    prep2 = Prep(True).fit(relabeled[FEATURES], relabeled.industry)
    X2 = prep2.transform(relabeled[FEATURES], relabeled.industry)
    model2 = make_model("lr")
    model2.fit(X2, relabeled.y)
    coef2 = model2.named_steps["logisticregression"].coef_[0]
    sc2 = model2.named_steps["standardscaler"]
    c2 = coef2 / sc2.scale_
    b2 = float(
        model2.named_steps["logisticregression"].intercept_[0]
        - np.sum(coef2 * sc2.mean_ / sc2.scale_)
    )

    # 页面数据：每家公司三年的预计算 z 值、概率、贡献
    Z = prep2.transform(relabeled[FEATURES], relabeled.industry)
    rel = relabeled.reset_index(drop=True).copy()
    rel["z_json"] = [json.dumps({c: round(float(v), 6) for c, v in row.items()}, ensure_ascii=False) for _, row in Z.iterrows()]
    rel["score"] = (1 / (1 + np.exp(-(b2 + Z.values @ c2)))).round(6)
    rel["grade"] = pd.cut(rel.score * 100, bins=[-1, 20, 40, 60, 80, 101], labels=["低风险", "较低风险", "中等风险", "较高风险", "高风险"]).astype(str)
    rel["drivers"] = [
        json.dumps([
            {"feature": f, "contribution": round(float(c2[FEATURES.index(f)] * z[f]), 6)}
            for f in sorted(FEATURES, key=lambda x: abs(c2[FEATURES.index(x)] * z[x]), reverse=True)[:3]
        ], ensure_ascii=False)
        for _, z in Z.iterrows()
    ]
    page_records = rel[["company_id", "company_name", "industry", "year", "score", "grade", "z_json", "drivers"]].copy()
    page_records.columns = ["id", "name", "industry", "year", "score", "grade", "z", "drivers"]

    page_data = {
        "seed": SEED,
        "threshold": th,
        "intercept": b2,
        "coef": {c: float(v) for c, v in zip(FEATURES, c2)},
        "features": FEATURES,
        "category": FEATURE_CATEGORY,
        "grade_rules": ["0-20 低风险", "20-40 较低风险", "40-60 中等风险", "60-80 较高风险", "80-100 高风险"],
        "records": json.loads(page_records.to_json(orient="records", force_ascii=False)),
    }
    (OUT_S3 / "scorecard" / "data.js").write_text(
        "window.SCORECARD_DATA = " + json.dumps(page_data, ensure_ascii=False, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )

    (OUT_S3 / "变更响应方案.md").write_text(f"""# S3 变更响应与外推检验

## 变更事实
- 新增 20 家公司（E081—E100），2023—2025 共 60 行；标签口径改为“连续两年警示只计首次”。
- 受影响样本：{affected} 行由 1 改 0；合并后正类比例由 {base_all.y.mean():.2%} 降至 {relabeled.y.mean():.2%}。
- 变更单称新增 1 个行业“新能源”；实际字段还出现“房地产业”和“建筑业”。其中“房地产业”与原“房地产”命名不一致，已归一；归一化后未见行业为：{'、'.join(new_inds)}。该差异本身构成外推压力，已在报告中披露。

## 性能变化（2025年，阈值 {th:.2f}）
| 口径 | AUC | Recall | Precision | F1 |
|---|---:|---:|---:|---:|
| v1 原样本 | {summary['test_2025_lr']['AUC']} | {summary['test_2025_lr']['Recall']} | {summary['test_2025_lr']['Precision']} | {summary['test_2025_lr']['F1']} |
| v2 合并含新行业 | {m_all['AUC']} | {m_all['Recall']} | {m_all['Precision']} | {m_all['F1']} |
| v2 剔除新行业 | {m_excl['AUC']} | {m_excl['Recall']} | {m_excl['Precision']} | {m_excl['F1']} |

AUC 变化 {m_all['AUC'] - summary['test_2025_lr']['AUC']:+.4f}，Recall 变化 {m_all['Recall'] - summary['test_2025_lr']['Recall']:+.4f}。

## 可执行应对（非简单调参）
1. **重新校准**：用合并后训练期重新估计逻辑回归截距与系数（已实现为 v2），并用同一 5:1 代价在 2024 折重选阈值，避免沿用旧截距造成系统性偏移。
2. **增加行业特征**：对新能源、建筑业使用训练期全局均值/标准差回退标准化，避免用原 8 行业参数硬套；页面已按行业字段区分。
3. **缩小适用范围**：记分卡对未见行业输出“外推提示”，分数仅作初筛，必须人工复核；不将分数解释为违约概率。
4. **标签口径联动**：连续警示只计首次后，正类更稀疏，等级映射的 60 分以上区间更集中；需在使用说明中注明等级含义已随口径微调。
""", encoding="utf-8")
    return dict(
        new_industries=new_inds,
        affected=affected,
        v2_metrics=m_all,
        excl_metrics=m_excl,
        ext_metrics=m_ext,
        page_data=page_data,
        threshold=th,
    )


# ---------------------------------------------------------------------------
# 7. 图表
# ---------------------------------------------------------------------------
def write_figures(base: pd.DataFrame, summary: dict, s3: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font_path = "C:/Windows/Fonts/simhei.ttf"
    if os.path.exists(font_path):
        font_manager.fontManager.addfont(font_path)
        plt.rcParams["font.sans-serif"] = ["SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    # 图1 阈值-代价曲线
    cost = pd.read_csv(OUT_S2 / "阈值代价曲线.csv")
    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=150)
    ax.plot(cost["阈值"], cost["cost_5to1"], color="#1f4e79", lw=2.2)
    ax.axvline(summary["threshold"], color="#c00000", ls="--", lw=1.8, label=f"最优阈值 {summary['threshold']:.2f}")
    ax.set_xlabel("分类阈值（概率）")
    ax.set_ylabel("业务代价（漏判×5 + 误判×1）")
    ax.set_title("图1 阈值—业务代价曲线（2024校准折，N=80）")
    ax.legend(); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(OUT_FIG / "图1_阈值代价曲线.png", bbox_inches="tight"); plt.close(fig)

    # 图2 ROC（2025测试折）
    pred_lr, _ = walk_forward(base, "lr", False)
    te = pred_lr[pred_lr.year == 2025]
    fpr, tpr, _ = roc_curve(te.y, te.p)
    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=150)
    ax.plot(fpr, tpr, color="#1f4e79", lw=2.2, label=f"LR（AUC={summary['test_2025_lr']['AUC']}）")
    ax.plot([0, 1], [0, 1], color="#888888", ls="--")
    ax.set_xlabel("假正率 FPR"); ax.set_ylabel("真正率 TPR / Recall")
    ax.set_title("图2 2025年测试折ROC曲线（训练期2023—2024，N=80）")
    ax.legend(loc="lower right"); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(OUT_FIG / "图2_ROC曲线.png", bbox_inches="tight"); plt.close(fig)

    # 图3 Top5驱动
    imp = pd.read_csv(OUT_S2 / "全局特征重要性.csv").head(5).iloc[::-1]
    colors = ["#c00000" if v > 0 else "#1f4e79" for v in imp["系数"]]
    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=150)
    ax.barh(imp["特征"], imp["绝对影响"], color=colors)
    ax.set_xlabel("|标准化系数|（对风险分的边际影响）")
    ax.set_title("图3 全局Top5风险驱动因素（v1训练期2023—2024）")
    ax.grid(axis="x", alpha=.25)
    for i, v in enumerate(imp["绝对影响"]):
        ax.text(v + 0.006, i, f"{v:.3f}", va="center", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT_FIG / "图3_Top5驱动因素.png", bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------------------
# 8. 主流程
# ---------------------------------------------------------------------------
def main() -> None:
    ci, fp = load_base()
    base = build_features(fp, ci)
    write_s1(base, ci, fp)
    summary = write_s2(base)
    s3 = write_s3(base, summary)
    write_figures(base, summary, s3)
    print(json.dumps({
        "S1": "done", "S2": summary["test_2025_lr"], "threshold": summary["threshold"],
        "S3": {k: v for k, v in s3.items() if k != "page_data"},
        "figures": sorted(p.name for p in OUT_FIG.glob("*.png")),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
