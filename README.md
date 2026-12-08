> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 特长公路隧道通风防灾规程对话检索与管段失效引擎 (`tunnel_vent_rag`)

面向特长公路隧道监控值班员的多轮射流风机防灾追问检索与应急处置核对单生成系统。系统基于 Python 3.11 纯标准库构建，在检索引擎打分之前强制执行管段/横通道/值班角色权限（ACL）前置裁剪与防灾预案修订链有效窗过滤，确保未授权预案与已作废/被替代预案绝对不会进入候选排序或核对单引用。

## 核心能力

- **多轮防灾追问词法清洗与偏移映射 (`jetfan_dialog_lexer`)**：清洗 UTF-8 BOM、零宽字符与表情符号，执行全半角 NFKC 规整，精确保留每个归一化词元回指原始字符串的字符区间 `[char_start, char_end)` 与 UTF-8 字节区间 `[byte_start, byte_end)`，并完成多轮追问的管段与射流风机指代消解。
- **管段权限前置裁剪 (`section_acl_pruner`)**：在 BM25 与稠密特征打分前，依据值班角色、密级、授权孔洞（左洞/右洞/横通道/排烟竖井）与管段范围过滤候选预案，按 `config_hash` 维护裁剪缓存。
- **防灾预案修订链消环与半开窗解析 (`smoke_rev_resolver`)**：通过迭代式图遍历检测并打破修订链环路，统一 `Z` 与 `+08:00` 时区至 UTC 秒级半开区间 `[effective_start, effective_end)`，屏蔽 `superseded` / `revoked` 预案并检测重叠生效窗口。
- **稀疏-稠密混合 RRF 秩融合 (`vent_clause_fuser`)**：对通过权限与有效窗校验的防灾条款同时计算 BM25 稀疏分与哈希语义余弦分，采用倒数排名融合（RRF）与 IPS 曝光纠偏，对单路原始分数正倍缩放完全不变。
- **逐句溯源核验、联锁签发与自由能 OOD 拒识 (`tunnel_ground_check`)**：逐句比对风机编号、风速、风向与风阀状态并剔除无依据句子；对依赖关系做联锁闭包，独立可执行时局部签发（`PARTIAL_CHECKLIST_ISSUED`），前提缺失时停发整单（`STOPPED_INCONSISTENT_ACTIONS`），草稿写反风阀状态的动作一律不签发；基于平移稳定 LogSumExp / Helmholtz 自由能与领域特征距阈值触发分布式外（OOD）拒答。
- **预案版本仓储与缓存联动失效 (`vent_edition_vault` + `vent_wal_store`)**：采用 SQLite WAL + `BEGIN IMMEDIATE` 乐观版本锁管理防灾预案发布、替代与撤销；遇到只读或被普通文件阻塞的数据库父路径时自动降级到临时库；每次版本变更重算 `config_hash` 并向权限裁剪器、修订解析器与引用台账广播失效。
- **哈希链引用台账与原子导出 (`jetfan_cite_ledger`)**：以 SHA-256 哈希链持久化每次处置核对单与拒答记录，逐条记录实际签发的动作及风阀/风速/风机生效值；以 `request_id` 幂等去重，签发回执丢失后重试同一请求不会重复记入签发。校验零作废引用不变量，并通过同目录临时文件 `flush + os.fsync + os.replace` 原子导出 JSON。
- **离线检索与溯源评测 (`tunnel_rag_eval`)**：计算 `Recall@k`、`NDCG@k`、`MRR` 与逐句溯源覆盖率，对空相关集、空预测集与全负样本分桶给出显式状态码与零除保护。

## 快速运行

```bash
# 运行全部单元测试（Python 3.11 纯标准库）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行 CLI 演示与退化场景
PYTHONPATH=src python3 -m tunnel_vent_rag.cli demo
PYTHONPATH=src python3 -m tunnel_vent_rag.cli degraded
PYTHONPATH=src python3 -m tunnel_vent_rag.cli ask --query "左线K12+500货车起火怎么控烟？" --role duty_monitor
PYTHONPATH=src python3 -m tunnel_vent_rag.cli eval

# 启动标准库 HTTP API 服务（默认端口 8000，Compose 映射 20024:8000）
PYTHONPATH=src python3 -m tunnel_vent_rag.server --host 0.0.0.0 --port 8000
```

## 容器启动

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:20024/healthz
curl -fsS http://127.0.0.1:20024/routes
docker compose down --remove-orphans
```
