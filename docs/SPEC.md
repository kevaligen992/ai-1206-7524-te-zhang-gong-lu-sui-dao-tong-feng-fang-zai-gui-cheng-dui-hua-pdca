# `tunnel_vent_rag` 算法与数据契约规格书

## 1. 模块依赖有向无环图（DAG）

顶层编排 `tunnel_vent_rag.pipeline` 串联以下 8 个独立子包，各子包间仅允许通过公开 `contracts.py` / `service.py` / `__init__.py` 通信：
- 叶节点模块：`jetfan_dialog_lexer`、`section_acl_pruner`、`smoke_rev_resolver`、`jetfan_cite_ledger`
- 检索融合与核验：`vent_clause_fuser`（可引用 `jetfan_dialog_lexer.contracts`） -> `tunnel_ground_check`（可引用 `vent_clause_fuser.contracts`）
- 仓储失效中枢：`vent_edition_vault` 依赖 `vent_wal_store` 持久化，并向 `section_acl_pruner.service`、`smoke_rev_resolver.service`、`jetfan_cite_ledger.service` 广播 `config_hash` 缓存失效
- 离线评测：`tunnel_rag_eval` 独立读取评测样本字典或契约对象，不反向依赖在线仓储

## 2. 核心数学与规则定义

### 2.1 偏移保真词法映射
设原始输入序列 $S = [c_0, c_1, \dots, c_{N-1}]$，构建 UTF-8 累计字节偏移表 $B[i] = \text{len}(\text{encode}(S[:i]))$。经 BOM/零宽/表情剥离与逐字符 NFKC 规整得到归一化串 $T$ 及每个位置回指源下标区间 $[s_k, e_k)$。任意词元跨越 $T[a:b]$ 时：
- 原始字符区间：`[char_start, char_end) = [min s_k, max e_k)`
- 原始 UTF-8 字节区间：`[byte_start, byte_end) = [B[char_start], B[char_end])`
保证 `raw_text[char_start:char_end]` 与 `raw_text.encode("utf-8")[byte_start:byte_end].decode("utf-8")` 逐字节吻合。

### 2.2 修订链半开有效窗与消环
- 所有时间戳必须带时区（`Z` 或 `±HH:MM`），统一换算为 UTC 整数秒 $t$。
- 预案生效判据为半开区间：$t_{\text{start}} \le t_{\text{query}} < t_{\text{end}}$。
- 同一 `(section_id, hazard_mode)` 下存在多个 `active` 预案且 $\max(s_1, s_2) < \min(e_1, e_2)$ 时标记 `WINDOW_OVERLAP`。
- 若 `supersedes_plan_id` 构成环路，采用迭代 DFS 定位最小字典序回边并标记 `CYCLE_BROKEN`，输出完整环路径。

### 2.3 RRF 混合检索融合
对通过前置过滤的条款 $d$，设稀疏 BM25 排名为 $r_{\text{bm25}}(d) \in \{1, 2, \dots\}$，哈希稠密余弦排名为 $r_{\text{dense}}(d)$：
$$\text{RRF}(d) = \frac{w_s}{k_{\text{rrf}} + r_{\text{bm25}}(d)} + \frac{w_d}{k_{\text{rrf}} + r_{\text{dense}}(d)}, \quad k_{\text{rrf}} = 60$$
结合 IPS 曝光权重校准得分仅用于诊断展示，主排序键固定为 `(-rrf_score, clause_id)`，因此对任意正实数 $\alpha > 0$ 将稀疏原始分数缩放为 $\alpha \cdot \text{BM25}$ 时，融合排序完全不变。

### 2.4 平移稳定 Helmholtz 自由能与 OOD 拒识
给定温度 $T > 0$ 与候选校准能量 logit 向量 $z \in \mathbb{R}^m$，记 $u_i = z_i / T$、$u_{\max} = \max_i u_i$：
$$\text{LogSumExp}(z / T) = u_{\max} + \ln \sum_{i=1}^{m} \exp(u_i - u_{\max})$$
$$F(z; T) = -T \cdot \text{LogSumExp}(z / T)$$
与 50 位高精度 `Decimal` 参考实现绝对误差容限 `atol <= 1e-6`；极值 `±500` 输入不产生 `NaN` 或 `OverflowError`。当 $F(z; T) > \tau_{\text{energy}}$ 或查询领域特征覆盖率低于阈值时触发 `ABSTAIN_OOD`。

### 2.5 离线评测安全分桶状态码
- `OK`：正常计算 `Recall@k`、`NDCG@k`、`MRR` 与 `grounding_coverage`
- `EMPTY_RELEVANT_SET`：标准相关条款集合为空，分母敏感项安全置 `0.0` 并独立计数
- `EMPTY_PREDICTIONS`：系统未返回任何条款（如触发 OOD 拒答或全权限拦截）
- `ALL_NEGATIVE_BUCKET`：评测队列全部由负样本/拒答样本组成，输出 `false_positive_rate` 并禁止 `0/0` 异常
