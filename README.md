# cal eval-health · 健康分对 90 天流失的区分度与校准度评估

本仓库是订单 2161（【S6-CAL-006】会员空间平台 · 健康分区分度评估：AUC、KS 与分箱流失率）的交付工程。
它读取一份虚构（或脱敏）评分快照——每行是「企业 + 健康分 + 90 天是否流失」，输出区分度与校准度评估：
机器可读 JSON 报告、PNG 图，以及一条状态为「待复核」的校准运行记录。

本单是纯离线评估：不连接数据库或缓存，不访问任何外部服务，不修改线上配置，不对外发送数据，不涉及任何金额计算。

## 样例结果（`fixtures/health_eval_sample.csv`，数据全部虚构）

样本 1449 行、42 家企业，其中流失 478 行（32.99%）。默认种子 20240101、1000 次企业分组重抽样。

| 指标 | 点估计 | bootstrap 95% 区间 |
| --- | --- | --- |
| ROC AUC（risk = −健康分） | 0.773857 | [0.737837, 0.807472] |
| PR AUC（average precision） | 0.644710 | [0.579375, 0.712582] |
| KS 统计量 | 0.426375 | [0.373922, 0.485276] |

KS 切点：risk = −50.69 即健康分 50.69，该点 TPR = 0.6674、FPR = 0.2410。

十分位流失率单调下降：D1 79.31%（累计捕获 24.06%）、D2 58.33%、D3 44.52%、D10 4.14%（累计捕获 100%）。
分数段实际流失率：0–20 段 1.0000（n=14）、20–40 段 0.6897（n=232）、40–60 段 0.3664（n=614）、60–80 段 0.1606（n=436）、80–100 段 0.0588（n=153）。

分群 AUC：Venue-Alpha 0.7758（n=371）、Venue-Beta 0.7255（n=360）、Venue-Gamma 0.7823（n=348）、Venue-Delta 0.7862（n=333）；
Venue-Epsilon 只有 37 行，低于最小样本阈值 50，输出里只有样本数。

## 指标定义

**风险方向**。健康分越高越健康，所以流失风险分取 `risk = −health_score`；AUC、PR AUC、KS 全部在 risk 上计算，分数越高越可能流失。

**ROC AUC**。用秩和（Mann-Whitney U）实现：正类样本的平均秩之和减去 `n_pos × (n_pos + 1) / 2`，再除以 `n_pos × n_neg`。
并列分数取平均秩，与 `sklearn.metrics.roc_auc_score` 同一口径，单元测试断言差值小于 `1e-9`（实测 1.11e-16）。

**PR AUC**。即 average precision，按 scikit-learn 的逐步（非插值）定义：
在每个不同的风险切点上取 precision/recall，按 recall 增量对 precision 加权求和。与 `average_precision_score` 结果一致。

**KS 统计量**。在所有不同风险切点上计算 `TPR − FPR`，取绝对值最大的点作为 KS，同时给出该点的 TPR、FPR 与切点（risk 与 health 两种写法）。

**十分位分箱**。按健康分的 10 个分位点冻结切分（在评估样本上算一次，bootstrap 重抽样沿用同一组切点，保证可比），
D1 是健康分最低的一档（流失风险最高）。每箱输出：样本数、流失数、流失率、累计捕获率。
累计捕获率 = 从 D1 起累计的流失数 ÷ 全部流失数，D10 恒为 1。

**分数段曲线**。固定五段 0–20、20–40、40–60、60–80、80–100（左闭右开，最后一段含 100），输出每段样本数与实际流失率，作为校准度（calibration）观察。

**bootstrap 置信区间**。1000 次重抽样，按 `enterprise_id` 整群有放回抽样（同一企业的全部行同进同出），
固定随机种子（默认 20240101），用百分位法取 2.5% / 97.5% 分位作为 95% 区间。
某一轮重抽样只剩单一类别时该轮记为无效，计入 `valid_resamples`，其余指标正常统计。

**分群报告**。按会所（`site`）、会员等级（`tier`）、企业阶段（`stage`）三个维度分别计算 AUC；
样本数少于 50 的分群在输出中**只有样本数** `{"n": N}`，不带 AUC、不带区间。

**校准运行记录**。`calibration-run-record.json` 固定写 `status = pending_review`、`applied = false`、`requires_human_review = true`，
`side_effects` 三项全为 false（未改线上配置、未对外发送、未做金额计算）。评估结论只是建议，是否采纳由人工复核决定。

## 数据契约

输入支持 CSV 与 JSON（JSON 为记录数组，或形如 `{"records": [...]}` 的对象）。CSV 必须包含下列列名：

| 列 | 类型 | 约束 |
| --- | --- | --- |
| `enterprise_id` | 字符串 | 非空；bootstrap 的整群单位 |
| `site` | 字符串 | 非空；会所维度 |
| `tier` | 字符串 | 非空；会员等级维度 |
| `stage` | 字符串 | 非空；企业阶段维度 |
| `health_score` | 浮点 | 0–100 |
| `churn_90d` | 整数 | 0 或 1，1 表示 90 天内流失 |

校验失败时打印具体行号并返回退出码 2；样本只有单一类别同样返回 2。

## 运行

```
python -m pip install -r requirements.txt
python -m cal_eval_health --input fixtures/health_eval_sample.csv --out out
python -m pytest -q
```

不需要 `pip install -e .`：根目录 `conftest.py` 已把 `src/` 放进 `sys.path`，测试与脚本都能直接跑。
需要覆盖默认参数时：

```
python -m cal_eval_health --input fixtures/health_eval_sample.csv --out out \
  --seed 20240101 --bootstrap 1000 --alpha 0.05 --min-segment-sample 50
```

`--bootstrap` 控制重抽样次数，`--min-segment-sample` 控制分群最小样本，`--no-figures` 跳过绘图（CI 复现比对时更快）。

## 输出

`--out` 目录下产生：

- `report.json`：`schema`、`input`（行数、企业数、流失率、分数分布、输入指纹）、`config`（种子、重抽样次数、区间水平、最小分群样本、分箱与分段定义）、
  `metrics`（auc / pr_auc / ks 的点估计、区间与有效重抽样次数）、`decile_table`（10 行）、`band_curve`（5 行）、`segments`（三个维度）、`recommendation`。
- `calibration-run-record.json`：待复核的校准运行记录。
- `figures/roc_curve.png`、`figures/pr_curve.png`、`figures/decile_churn.png`、`figures/band_churn.png`。

报告里不写时间戳，同样输入与种子重复运行得到逐字节相同的 `report.json`（AC3 的证据就是两次运行的字节比对）。

## 目录

```
src/cal_eval_health/   metrics.py binning.py bootstrap.py segments.py report.py plots.py cli.py data.py
tests/                 AUC 对齐、分群抑制、种子复现、分箱与命令行端到端
fixtures/              虚构评分快照（生成脚本 scripts/generate_fixture.py）
samples/               报告样例、运行记录样例、四张图样例
scripts/               check_ac.py 数值证据、reverse_control.py 反向对照、verify_ac_log.py 证据格式检查
docs/checks/           验收证据日志
```

## 验收对照

| 验收标准 | 实现 | 测试 | 证据 |
| --- | --- | --- | --- |
| AC1 虚构数据 AUC 与 `roc_auc_score` 差值 < 1e-9 | `metrics.roc_auc` 秩和实现，含并列分数平均秩 | `tests/test_auc_parity.py` | `docs/checks/ac1-auc-parity.log` |
| AC2 样本少于 50 的分群只输出样本数 | `segments.segment_report` 低于阈值的分支只返回 `{"n": N}` | `tests/test_segments.py` | `docs/checks/ac2-segment-suppression.log` |
| AC3 同输入同种子置信区间完全一致 | `bootstrap.resample_positions` 使用固定种子生成器，报告不含时间戳 | `tests/test_bootstrap.py` | `docs/checks/ac3-bootstrap-determinism.log` |

复跑全部证据：

```
python scripts/check_ac.py all
python scripts/reverse_control.py
python scripts/verify_ac_log.py
```

`reverse_control.py` 会故意改坏四处实现（AUC 方向、分群最小样本、固定种子、分箱方向），
确认对应测试变红后从内存副本还原，并复核还原后的全量测试重新变绿，全过程写入 `docs/checks/reverse-control.log`。

## 与线上系统的对接点

本单依赖为「无」，仓库不实现任何数据库或 HTTP 客户端。评估结果以 `calibration-run-record.json` 交给外部调度，
由接入方写入「校准运行记录」表，记录状态固定为待复核；本仓库不执行写入动作，也不修改线上配置。
接入方只需读取报告里的 `metrics`、`decile_table`、`band_curve`、`segments` 与 `recommendation` 字段。

## 已知缺口

- 只在同一批样本上做 bootstrap，未做样本外或时间外验证（同一份快照内没有时间切分）。
- 分群 AUC 多处比较未做多重比较校正，分群之间的高低只作观察线索。
- 百分位法区间在极小的有效重抽样集合上会偏窄；报告用 `valid_resamples` 暴露这一点。
- 图表标注为英文，客户侧若要中文图需自备中文字体并在 `plots.py` 指定。
- 未做阈值调优与历史版本对比，属后续校准工单范围。
