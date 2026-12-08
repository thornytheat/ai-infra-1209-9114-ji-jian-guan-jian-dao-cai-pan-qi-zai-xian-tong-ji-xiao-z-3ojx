# 击剑馆剑道精排引擎 规格与契约文档 (`SPEC`)

## 1. 数据结构与字段契约

### 1.1 候选剑道 (`PisteCandidate`)
| 字段 | 类型 | 单位 / 枚举 | 约束与边界 |
|---|---|---|---|
| `piste_id` | `str` | 非空标识 | 去重主键，同批重复出现时保留首个合法记录并登记冲突码 |
| `weapon` | `str` | `foil` / `epee` / `sabre` | 支持中英文别名归一；不可识别值进隔离诊断 |
| `strip_conductivity_ms` | `float` | 毫西门子 (`mS`) | 必须为有限数值，正常范围 `> 0` |
| `ground_resistance_ohm` | `float` | 欧姆 (`Ω`) | 非负有限值，超出请求 `max_ground_ohm` 则被安全拦截 |
| `ambient_humidity_pct` | `float` | 相对湿度 (`%RH`) | 有限数值，`0.0 <= h <= 100.0` |
| `bout_wait_minutes` | `float` | 分钟 (`min`) | 非负有限值，表征上次清场后候场等待时间 |
| `calib_start_utc` | `str \| None` | ISO-8601 UTC | 支持 `Z` 与 `+08:00` 等偏移，统一归一到 UTC 秒级时间戳 |
| `calib_end_utc` | `str \| None` | ISO-8601 UTC | 必须严格满足 `calib_end_utc >= calib_start_utc` |

### 1.2 策略版本 (`SallePolicyVersion`)
- `version`: 严格单调正整数（`1, 2, ...`）
- `config_hash`: 对规范化策略 JSON（`sort_keys=True, separators=(",", ":")`）计算的 SHA-256 十六进制摘要
- 核心参数：`weights`、`weapon_quotas`、`max_consecutive_weapon`、`calib_grace_seconds`、`freshness_half_life_hours`、`max_ground_ohm`、`temperature`

## 2. 核心数学公式与数值容限

### 2.1 Welford 单趟标准化
给定样本流 $x_1, \dots, x_n$：
- $\delta_k = x_k - \mu_{k-1}$
- $\mu_k = \mu_{k-1} + \delta_k / k$
- $M_{2,k} = M_{2,k-1} + \delta_k (x_k - \mu_k)$
- 总体方差 $\sigma^2 = \max(0.0, M_{2,n} / n)$，标准化值 $z = (x - \mu) / \sqrt{\sigma^2 + \varepsilon}$，其中 $\varepsilon = 10^{-12}$。

### 2.2 平移 LogSumExp 与平移 Softmax
给定一组 logits $L = [l_1, \dots, l_m]$ 与温度 $\tau > 0$：
- 令 $s_i = l_i / \tau$，$s_{\max} = \max_j s_j$
- $\text{LogSumExp}(s) = s_{\max} + \ln \sum_{j=1}^m \exp(s_j - s_{\max})$
- $p_i = \exp(s_i - s_{\max}) / \sum_{j=1}^m \exp(s_j - s_{\max})$
- 容限要求：在 `±500` 极端 logits 输入下，相对 50 位 `decimal.Decimal` 参考基线的最大绝对误差 `< 1e-6`。

### 2.3 批不变性容限
- 对同一 `SquadPrepRequest`，单条调用与混入 `batch=8` 变长候选批推理的逐项 `calibrated_score` 最大绝对差 `< 1e-6`。

### 2.4 最大余额法剑种配额分配
- 理想份额 $q_w = K \cdot \text{ratio}_w$，先取整数下界 $a_w = \lfloor q_w \rfloor$，剩余名额 $R = K - \sum_w a_w$ 按余数 $r_w = q_w - a_w$ 降序、剑种名称升序依次加 1，确保 $\sum_w a_w = K$。

### 2.5 校检半开窗与时效衰减
- 校检封禁判定：若 `calib_start_utc <= eval_utc < calib_end_utc`（或落入政策宽限窗），则排除该剑道。
- 校检新鲜度因子：$\text{fresh\_bonus} = \exp(-\Delta t_{\text{calib}} \cdot \ln 2 / H_{1/2})$。

### 2.6 离线评测与退化原因码
- 指标：`NDCG@k`、`MRR`、`Recall@k`、剑种列表内多样性 `ILD = 1 - same_weapon_pairs / total_pairs`。
- 原因码表：`EMPTY_POOL`、`NO_RELEVANT_ITEMS`、`ALL_NEGATIVE_BUCKET`、`INVALID_WEAPON`、`NONFINITE_METRIC`、`GROUND_RESISTANCE_BREACH`、`DUPLICATE_PISTE_CONFLICT`、`SCORING_BOX_CALIBRATING`、`INVERTED_CALIB_WINDOW`、`STALE_POLICY_VERSION`、`HASH_CHAIN_TAMPERED`。
