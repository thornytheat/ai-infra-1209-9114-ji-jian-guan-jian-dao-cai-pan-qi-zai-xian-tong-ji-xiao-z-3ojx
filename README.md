> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# fencing_piste_rank — 击剑馆剑道精排与剑种打散及裁判器校检重排引擎

面向击剑俱乐部领队与赛事裁判长的纯 Python 3.11 标准库后端引擎，用于在多剑道并行开赛场景下，综合金属剑道导电度、接地电阻、场馆温湿度与候场时长进行数值稳定精排，执行花剑/重剑/佩剑（foil/epee/sabre）滑动窗口打散与配额整数守恒分配，并严格剔除处于电子裁判器校检与接地网检修半开时间窗 `[calib_start_utc, calib_end_utc)` 的不可用剑道。

## 核心架构

项目采用 8 个物理独立的领域子包与顶层 SQLite WAL 持久化/编排层：

- `fencer_ctx_prep`：解析俱乐部参赛编组上下文（剑种、接地电阻上限、教练等级）与候选剑道列表，执行剑种别名归一与异常输入隔离。
- `piste_welford_norm`：基于单趟 Welford 在线算法对剑道导电率、环境湿度、候场时间与接地电阻执行标准化，避免大常数偏移抵消与零方差除零异常。
- `bout_safety_ranker`：支持平移 LogSumExp 与平移 Softmax 校准打分（极端 logits 下无溢出并可对账高精度参考），严格保证单条与拼批推理一致（Batch Invariance），并按 `config_hash` 缓存。
- `weapon_div_mix`：基于最大余额法（Largest Remainder Method）守恒分配花/重/佩剑种名额，并结合滑动窗口抑制同剑种连续排布。
- `boxcalib_age_rerank`：基于半开 UTC 区间 `[calib_start_utc, calib_end_utc)` 剔除电子裁判器校检与接地维修剑道，并按上次校检时效重排与按 `config_hash` 缓存。
- `salle_policy_vault`：基于 SQLite WAL `BEGIN IMMEDIATE` 与 `expected_version` 乐观锁实现策略版本发布与回滚，并发出 `config_hash` 缓存失效广播。
- `piste_rank_log`：维护 SHA-256 哈希链式排道日志，支持全链篡改核验与基于 `temp + fsync + os.replace` 的原子化 JSON 导出。
- `fencing_ndcg_eval`：离线评估 `NDCG@k`、`MRR`、`Recall@k` 与剑种列表内多样性（ILD），对空相关集、空候选池与全负样本桶执行显式安全隔离。

## 快速启动

### 本地运行单元测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 运行 CLI 演示与退化场景自检

```bash
PYTHONPATH=src python3 -m fencing_piste_rank.cli demo
PYTHONPATH=src python3 -m fencing_piste_rank.cli degraded
```

### 启动 HTTP JSON 服务（默认端口 8000，Compose 映射 22114）

```bash
PYTHONPATH=src python3 -m fencing_piste_rank.server --host 0.0.0.0 --port 8000
```

### Docker Compose 启动与健康检查

```bash
docker compose up --build -d
curl -s http://127.0.0.1:22114/healthz
```

## 目录结构

- `src/fencing_piste_rank/`：8 个独立领域子包及 `salle_wal_repo.py`、`pipeline.py`、`cli.py`、`server.py`
- `configs/`：默认剑馆重排策略与种子剑道清单
- `sample_data/`：赛前排道请求、校检污染脏样本与离线评测基准集
- `docs/`：`DESIGN.md` 与 `SPEC.md`
- `tests/`：8 个独立模块单元测试套件与端到端集成测试
