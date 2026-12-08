# 击剑馆剑道精排与剑种打散及裁判器校检重排引擎 设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐（在线精排重排与多样性-时效约束）
- 工程定位：纯 Python 3.11 标准库后端服务与 CLI 引擎，围绕击剑俱乐部赛事调度与电子裁判器校检台账，将剑道电气指标标准化、数值稳定精排、剑种滑动打散与校检时间窗排除串联为可追溯的持久化重排链路。
- 目标场景：击剑俱乐部领队或赛事编排长在多剑道并行开赛前，将花剑（foil）、重剑（epee）、佩剑（sabre）混合候补队伍分配至安全合规、剑种均衡分布且避开裁判器检修校检时段的金属剑道上。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `fencer_ctx_prep` | 参赛队伍上下文解析、剑种别名归一、异常阻值隔离 | `FencerCtxPrepService.prepare_context` | `src/fencing_piste_rank/fencer_ctx_prep/` | `tests/test_fencer_ctx_prep.py` |
| `piste_welford_norm` | 剑道导电度、湿度、候场时长与接地阻值单趟 Welford 标准化 | `PisteWelfordNormService.fit_moments` | `src/fencing_piste_rank/piste_welford_norm/` | `tests/test_piste_welford_norm.py` |
| `bout_safety_ranker` | 平移 LogSumExp/Softmax 精排打分、批不变性推理与策略哈希缓存 | `POST /api/pistes/rank` / `BoutSafetyRankerService.score_slate` | `src/fencing_piste_rank/bout_safety_ranker/` | `tests/test_bout_safety_ranker.py` |
| `weapon_div_mix` | 最大余额法剑种配额整数分配与滑动窗口防连排打散 | `WeaponDivMixService.diversify_slate` | `src/fencing_piste_rank/weapon_div_mix/` | `tests/test_weapon_div_mix.py` |
| `boxcalib_age_rerank` | 半开 UTC 校检维护窗剔除、校检新鲜度衰减重排与缓存 | `BoxCalibAgeRerankService.apply_calibration_gate` | `src/fencing_piste_rank/boxcalib_age_rerank/` | `tests/test_boxcalib_age_rerank.py` |
| `salle_policy_vault` | SQLite WAL 乐观锁策略发布/回滚与 `config_hash` 失效广播 | `POST /api/policy/publish` / `POST /api/policy/rollback` | `src/fencing_piste_rank/salle_policy_vault/` | `tests/test_salle_policy_vault.py` |
| `piste_rank_log` | SHA-256 哈希链式排道日志追加、链完整性核验与原子 JSON 导出 | `GET /api/logs/verify` / `POST /api/logs/export` | `src/fencing_piste_rank/piste_rank_log/` | `tests/test_piste_rank_log.py` |
| `fencing_ndcg_eval` | 离线 NDCG@k、MRR、Recall@k 与剑种 ILD 多样性评测 | `POST /api/eval/benchmark` / `CLI eval` | `src/fencing_piste_rank/fencing_ndcg_eval/` | `tests/test_fencing_ndcg_eval.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 裁判器校检半开区间端点重合 | 相邻校检时段在端点被重复剔除或漏检 | 严格按半开 UTC 区间 `[calib_start_utc, calib_end_utc)` 判定，`eval_utc == calib_end_utc` 视为放行 | `src/fencing_piste_rank/boxcalib_age_rerank/service.py` | `tests/test_boxcalib_age_rerank.py` |
| 剑种名额非整除分配 | 各自四舍五入后总数偏离目标槽位数 `K` | 采用最大余额法（Largest Remainder）确定性分配整数槽位并校验总数守恒 | `src/fencing_piste_rank/weapon_div_mix/service.py` | `tests/test_weapon_div_mix.py` |
| 极端打分 logits（`±500`） | 直接指数运算触发 `OverflowError` 或 `NaN` | 计算前减去最大值执行平移 LogSumExp 与平移 Softmax，并与 50 位 `Decimal` 基线对账 | `src/fencing_piste_rank/bout_safety_ranker/service.py` | `tests/test_bout_safety_ranker.py` |
| 特征大常数偏移与零方差 | 二次方减均值方产生负方差 `NaN` 或零方差除零崩溃 | 采用 Welford 单趟中心递推，`eps` 置于开方根内 `sqrt(var + eps)` | `src/fencing_piste_rank/piste_welford_norm/service.py` | `tests/test_piste_welford_norm.py` |
| 单条与拼批推理一致性 | 拼批样本共享统计量或补齐填充污染个体分数 | 推理期锁定参考矩并对每条请求独立打分，确保 `batch=1` 与 `batch=8` 输出一致 | `src/fencing_piste_rank/bout_safety_ranker/service.py` | `tests/test_bout_safety_ranker.py` |
| 策略版本并发提交与缓存陈旧 | 过期版本覆盖新配置，或下游继续复用旧策略缓存 | WAL `BEGIN IMMEDIATE` + `expected_version` 乐观锁拒绝冲突，发布/回滚广播 `config_hash` 失效 | `src/fencing_piste_rank/salle_policy_vault/service.py` | `tests/test_salle_policy_vault.py` |
| 离线评测空相关集与全负桶 | 理想 DCG 为 0 导致除零崩溃或全负桶虚高指标 | 显式分流空池、空相关集与全负桶，分别统计有效均值与全量安全值 | `src/fencing_piste_rank/fencing_ndcg_eval/service.py` | `tests/test_fencing_ndcg_eval.py` |

## 4. 核心一致性与工程不变式
- **版本单调与失效传播一致性**：`salle_policy_vault` 每次成功发布或回滚后版本号严格单调递增，生成规范化 SHA-256 `config_hash` 并同步推送给 `bout_safety_ranker`、`boxcalib_age_rerank` 与 `piste_rank_log`；下游查询命中缓存前再次核验当前 `config_hash`，彻底杜绝陈旧配置复用。
- **配额守恒与批不变性**：`weapon_div_mix` 输出的剑道总槽位数严格等于 `min(requested_count, available_count)`；`bout_safety_ranker` 对相同请求无论单条提交还是混入多长短拼批列表，得分误差严格小于 `1e-6`。
- **日志不可篡改与原子落盘**：`piste_rank_log` 每条排道决策通过前驱摘要串联，支持任意位置字节篡改检测；JSON 导出经同目录临时文件、`fsync` 刷盘与 `os.replace` 原子替换完成；不可写数据库路径自动降级为内存模式并记录降级状态。

## 5. 当前范围与运行边界
- 纯 Python 3.11 标准库离线自足运行，不依赖第三方包、外部模型权重或网络裁判硬件接口。
- 已知非目标范围：不直接通过串口或 UDP 轮询实体 Favero/SG 裁判器硬件脉冲，校检窗口由赛事调度 JSON 契约或种子配置输入。
