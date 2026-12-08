# 特长公路隧道通风防灾规程对话检索与管段失效 设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐
- 工程定位：面向特长公路隧道防灾指挥的纯标准库对话检索内核，通过 SQLite WAL 乐观锁管理预案修订生命周期，在候选打分前执行管段 ACL 裁剪与修订链有效窗过滤，并由逐句溯源与自由能拒识输出可审计的处置核对单。
- 目标场景：隧道监控值班员在突发火灾、CO 超限或能见度骤降时，发起包含全角桩号、多轮省略追问或跨管段请求的连续检索；系统输出权限合规、零作废引用的防灾风机处置核对单，并在分布外异常提问或全权限受限时安全拒答。

## 2. 系统模块划分与调用入口

| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `jetfan_dialog_lexer` | 多轮防灾追问清洗、字符/UTF-8 字节偏移映射与管段风机指代消解 | `pipeline.ask` / `POST /api/v1/vent/ask` | `src/tunnel_vent_rag/jetfan_dialog_lexer/service.py` | `tests/test_jetfan_dialog_lexer.py` |
| `section_acl_pruner` | 检索打分前执行孔洞/横通道/值班角色/密级 ACL 前置裁剪与缓存 | `POST /api/v1/acl/prune` | `src/tunnel_vent_rag/section_acl_pruner/service.py` | `tests/test_section_acl_pruner.py` |
| `smoke_rev_resolver` | 修订链有向图消环、UTC 半开窗校验、重叠检测与作废预案屏蔽 | `POST /api/v1/revisions/resolve` | `src/tunnel_vent_rag/smoke_rev_resolver/service.py` | `tests/test_smoke_rev_resolver.py` |
| `vent_clause_fuser` | 稀疏 BM25 与哈希稠密特征的 RRF 秩融合及 IPS 纠偏 | `POST /api/v1/clauses/fuse` | `src/tunnel_vent_rag/vent_clause_fuser/service.py` | `tests/test_vent_clause_fuser.py` |
| `tunnel_ground_check` | 逐句参数溯源核验、平移稳定 LogSumExp 与 Helmholtz 自由能 OOD 拒识 | `POST /api/v1/grounding/verify` | `src/tunnel_vent_rag/tunnel_ground_check/service.py` | `tests/test_tunnel_ground_check.py` |
| `vent_edition_vault` | WAL 乐观锁预案发布/替代/撤销、路径阻塞降级与下游缓存失效广播 | `CLI edition` / `POST /api/v1/editions/transition` | `src/tunnel_vent_rag/vent_edition_vault/service.py` | `tests/test_vent_edition_vault.py` |
| `jetfan_cite_ledger` | SHA-256 哈希链引用与拒答台账、配置摘要缓存及原子 JSON 导出 | `GET /api/v1/ledger/entries` / `POST /api/v1/ledger/export` | `src/tunnel_vent_rag/jetfan_cite_ledger/service.py` | `tests/test_jetfan_cite_ledger.py` |
| `tunnel_rag_eval` | 离线 Recall@k / NDCG@k / MRR / 溯源覆盖率评测与空桶安全处理 | `CLI eval` / `POST /api/v1/eval/run` | `src/tunnel_vent_rag/tunnel_rag_eval/service.py` | `tests/test_tunnel_rag_eval.py` |

## 3. 关键边界条件与防错设计

| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 含 BOM、零宽字符、Emoji 与全角桩号的多轮输入 | NFKC 替换导致词元切片回原文本时字符/字节偏移错位 | 构建逐字符源索引与累计 UTF-8 字节偏移表，严格映射至原始 `[char_start, char_end)` 与 `[byte_start, byte_end)` | `src/tunnel_vent_rag/jetfan_dialog_lexer/service.py` | `tests/test_jetfan_dialog_lexer.py` |
| 预案修订链出现自环或互指环路 | 递归解析修订祖先发生栈溢出或死循环 | 迭代式图遍历追踪访问路径，按确定性边权断环并标记 `CYCLE_BROKEN` | `src/tunnel_vent_rag/smoke_rev_resolver/service.py` | `tests/test_smoke_rev_resolver.py` |
| `Z` 与 `+08:00` 混用及紧邻失效端点请求 | 闭区间双计或未归一时区导致作废旧版被继续引用 | 全部时间解析为 UTC 整数微秒/秒，强制半开 `[start, end)` 与重叠检测 | `src/tunnel_vent_rag/smoke_rev_resolver/contracts.py` | `tests/test_smoke_rev_resolver.py` |
| 稀疏 BM25 与稠密相似度量纲悬殊 | 某路打分倍增后直接相加造成单路垄断排序 | 采用仅依赖排名的 RRF 融合 `w / (k + rank)` 并固定平局序 | `src/tunnel_vent_rag/vent_clause_fuser/service.py` | `tests/test_vent_clause_fuser.py` |
| 分布外无关提问或高不确定候选logits | 未校准分数强行输出无关风机操作指令引发误操作 | 平移稳定 LogSumExp 计算 Helmholtz 自由能并联合领域距离门限拒答 | `src/tunnel_vent_rag/tunnel_ground_check/service.py` | `tests/test_tunnel_ground_check.py` |
| 并发修订提交携旧版本号或库路径被普通文件阻塞 | 后提交覆盖最新预案或建库直接报错崩溃 | SQLite `BEGIN IMMEDIATE` 校验 `expected_version`；父路径被阻塞时降级临时库 | `src/tunnel_vent_rag/vent_wal_store.py` | `tests/test_vent_edition_vault.py` |
| 预案发布/撤销后缓存仍保留旧版规则 | 下游继续使用旧 ACL、旧修订视图或旧台账摘要 | 变更生成新 `config_hash` 并主动失效权限裁剪、修订解析与引用台账三处缓存 | `src/tunnel_vent_rag/vent_edition_vault/service.py` | `tests/test_vent_edition_vault.py` |
| 核对单草稿写反风阀开/关，或动作间存在联锁前提 | 单独删掉一条风阀动作使横通道联锁失去前提，或把反向风阀状态当作可执行动作签发 | 逐句检测风阀状态矛盾并禁止签发该动作；对联锁依赖做闭包，独立动作可局部签发、无可执行前提时停发整单 | `src/tunnel_vent_rag/tunnel_ground_check/service.py` | `tests/test_interlock_issuance.py` |
| 签发与预案撤回并发，或签发回执丢失后重试 | 核对单引用签发时已失效条款，或台账重复记入同一签发 | 签发前以同一仓储快照重校验有效窗，失效条款不得被引用；`request_id` 幂等重放不重复入账 | `src/tunnel_vent_rag/pipeline.py` + `src/tunnel_vent_rag/jetfan_cite_ledger/service.py` | `tests/test_interlock_issuance.py` |
| 离线评测遇到空相关集或全负例分桶 | 计算 Recall/NDCG 时触发除零异常或指标虚高 | 显式划分 `EMPTY_RELEVANT_SET`、`EMPTY_PREDICTIONS` 与 `ALL_NEGATIVE_BUCKET` 安全分桶 | `src/tunnel_vent_rag/tunnel_rag_eval/service.py` | `tests/test_tunnel_rag_eval.py` |

## 4. 核心一致性与工程不变式
- **权限与失效前置不变式**：`section_acl_pruner` 与 `smoke_rev_resolver` 必须在 `vent_clause_fuser` 之前执行；任何 `status in {"superseded", "revoked"}` 或未获授权的预案不得进入评分器与引用列表。
- **版本单调与配置指纹一致性**：每次预案版本变更通过 `BEGIN IMMEDIATE` 单调递增全局版本号并更新 `config_hash`，下游缓存键与该指纹严格绑定。
- **台账可校验与原子导出**：台账链满足 `prev_hash[k] == entry_hash[k-1]`，导出使用同目录临时文件 `flush + os.fsync + os.replace` 确保断电不产生半截文件。
- **签发动作可核对与幂等**：台账逐条记录 `issued_action_ids` 与 `issued_action_effects`（风机编号、风速、风向、风阀状态），可据此核对实际签发动作；同一 `request_id` 重试返回既有台账条目而不追加入账。

## 5. 当前范围与运行边界
- 纯 Python 3.11 标准库离线自足运行，不依赖外网向量模型服务或第三方数据库驱动。
- 已知非目标范围：不包含隧道 PLC 硬件下发协议与现场视频流解码，仅生成结构化处置核对单与可审计决策记录。
