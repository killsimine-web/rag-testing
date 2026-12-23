# RAGAS 打分机制与基线实践（对照 ragas 0.4.4 源码整理）

> 结论先说：RAGAS 不是"让模型给个分"，而是**让模型做 0/1 二元判定，再由代码做算术**。
> 理解这一点，你就理解了为什么分数会抖动、为什么成本差异巨大、为什么同一条数据跑两次结果可能不同。

---

## 一、总体流水线

```
测试样本(SingleTurnSample)
      │
      ├─ user_input        用户问题
      ├─ response          被测系统给的答案
      ├─ retrieved_contexts 检索到的文档片段（列表）
      └─ reference         标准答案（部分指标才需要）
      │
      ▼
裁判模型（JUDGE_MODEL）──► 结构化 JSON：{"verdict": 0/1, "reason": "..."}
      │
      ▼
代码做算术（比例 / 平均精度 / 余弦均值）
      │
      ▼
0.0 ~ 1.0 的分数 ──► assert score >= 阈值
```

关键点：**模型输出的是判定，不是分数**。分数完全由 ragas 的 `_compute_score` / `_calculate_average_precision` 之类的方法算出来。

---

## 二、四个指标的完整定义

### 1. context precision

| 项目 | 内容 |
|---|---|
| 输入字段 | 有 reference 版：`user_input`、`retrieved_contexts`、`reference`<br>无 reference 版：`user_input`、`response`、`retrieved_contexts` |
| 问模型 | 对**每一篇**召回文档单独问一次 |
| 需要向量模型 | 不需要 |

**Prompt 原文**（`metrics/_context_precision.py:41`）：

> Given question, answer and context verify if the context was useful in arriving at the given answer. Give verdict as “1” if useful and “0” if not with json output.

**公式**（`_context_precision.py:113-132`，标准 Average Precision）：

```
cumsum = 0, numerator = 0
for i, verdict in enumerate(verdicts):      # i 从 0 开始，按召回顺序
    cumsum += verdict
    if verdict == 1:
        numerator += cumsum / (i + 1)        # 该位置上的 Precision@k
score = numerator / cumsum
```

**这是最容易误解的指标——它对顺序敏感，不是简单比例。**

手算例子，召回 4 篇，判定结果：

```
verdicts = [1, 0, 1, 1]
i=0: cumsum=1 → numerator += 1/1 = 1.000
i=1: cumsum=1 → 不加
i=2: cumsum=2 → numerator += 2/3 = 0.667  (累计 1.667)
i=3: cumsum=3 → numerator += 3/4 = 0.750  (累计 2.417)
score = 2.417 / 3 = 0.806
```

同样 3 篇相关，只是**排到前面**：

```
verdicts = [1, 1, 1, 0]
score = 3.000 / 3 = 1.000
```

> 一点没变，只是相关文档排在前面，分数从 0.806 涨到 1.000。
> **推论：尾部噪声不敏感。** `[相关, 无关, 无关]` 仍是 1.0，只有相关文档被挤到后面才掉分：
> `[无关, 相关, 无关]` = 0.5，`[无关, 无关, 相关]` = 0.333。

### 2. context recall

| 项目 | 内容 |
|---|---|
| 输入字段 | `user_input`、`retrieved_contexts`、`reference` |
| 拆谁 | **标准答案 reference** |
| 需要向量模型 | 不需要 |

**Prompt 原文**（`metrics/_context_recall.py:49`）：

> Given a context, and an answer, analyze each sentence in the answer and classify if the sentence can be attributed to the given context or not. Use only “Yes” (1) or “No” (0) as a binary classification. Output json with reason.

源码 `_context_recall.py:141` 里传进去的是 `answer=row["reference"]` —— 被拆的是**标准答案**。

**公式**（`_context_recall.py:114-123`）：

```
score = 能归因到 context 的句子数 / 标准答案总句子数
```

### 3. faithfulness

| 项目 | 内容 |
|---|---|
| 输入字段 | `user_input`、`response`、`retrieved_contexts` |
| 拆谁 | **模型答案 response** |
| 需要向量模型 | 不需要 |
| LLM 调用次数 | **2 次**（两步链路） |

**第一步：拆陈述**（`metrics/_faithfulness.py:37`）

> Given a question and an answer, analyze the complexity of each sentence in the answer. Break down each sentence into one or more fully understandable statements. Ensure that no pronouns are used in any statement.

**第二步：逐条判定**（`_faithfulness.py:74`）

> For each statement you must return verdict as 1 if the statement can be directly inferred based on the context or 0 if the statement can not be directly inferred based on the context.

**公式**（`_faithfulness.py:182-194`）：

```
score = verdict 为 1 的陈述数 / 陈述总数
```

### 4. answer relevancy（ResponseRelevancy）

| 项目 | 内容 |
|---|---|
| 输入字段 | `user_input`、`response`（**不需要上下文**） |
| 需要向量模型 | **需要** |
| 特殊参数 | `strictness`，默认 3（生成几个反推问题 = OpenAI 的 `n` 参数） |

**Prompt 原文**（`metrics/_answer_relevance.py:38`）：

> Generate a question for the given answer and Identify if answer is noncommittal. Give noncommittal as 1 if the answer is noncommittal and 0 if the answer is committal.

**公式**（`_answer_relevance.py:96-129`）：

```
q_i' = 由答案反推出的第 i 个问题（共 strictness 个）
score = mean( cosine( embed(q_i'), embed(q_user) ) ) × (0 if 全部 noncommittal else 1)
```

> 末尾那个乘数：**敷衍型回答（"我不确定""无法回答"）会被直接归零**。

---

## 三、两个最好的记忆点

### 记忆点 1：recall 和 faithfulness 是镜像结构

| 指标 | 拆谁 | 判定什么 | 故障含义 |
|---|---|---|---|
| context recall | **reference** | 能否被 context 归因 | 检索漏了（知识库/召回问题） |
| faithfulness | **response** | 能否被 context 推断 | 模型编了（生成问题） |

结构一模一样，只是拆的对象不同。**一个测"该拿到的没拿到"，一个测"没拿到的却说了"。**

### 记忆点 2：只有 answer relevancy 用向量

其余三个指标全是纯 LLM 判定。所以换 embedding 模型只影响 answer relevancy，其余三个不动 —— 可以用来隔离故障。

---

## 四、成本结构（做大规模评测集前必看）

| 指标 | LLM 调用次数 | 说明 |
|---|---|---|
| context precision | **= 召回文档数 N** | 每篇文档单独问一次，**最贵**，成本与 top-k 成正比 |
| context recall | 1 次 | 一次把标准答案所有句子拆完并判定 |
| faithfulness | 2 次 | 拆陈述 + 逐条判定 |
| answer relevancy | 1 次 LLM + 2 次 embedding | embedding 比 LLM 便宜几个数量级 |

`generate_multiple()` 默认 `n=1`（`prompt/pydantic_prompt.py:192`），并留了 `ensembler` 做多次采样投票，**默认不开**。

实测：20 条数据 × 4 个指标 = 80 个评测任务，4~5 分钟跑完（6 并发，Qwen2.5-72B）。

---

## 五、对测试工作的三个直接含义

### 1. 分数天然不稳定，报告必须可复现

每个指标底层都是若干 0/1 判定。一条 4 句的答案，翻转 1 个 verdict，分数就从 1.00 变 0.75。温度设 0 只能降低波动，**不能消除**。

报告必须写清：裁判模型是哪个、跑了几次、阈值怎么定的。否则分数别人复现不出来。

### 2. 阈值不能卡在临界值附近

`answer_relevancy = 0.85` 对阈值 `0.8`，只差 0.05，偶发失败是必然的。

### 3. 指标只定位现象，不定位根因

| 现象 | 可能根因（要靠人推） |
|---|---|
| precision 低 | 排序质量差、切片太粗、top-k 给太多、向量模型不匹配 |
| recall 低 | top-k 太小、知识库缺文档、切片把关键信息切断 |
| faithfulness 低 | prompt 没约束"只根据文档回答"、温度过高、上下文被截断 |
| answer relevancy 低 | 答案啰嗦、答非所问、拒答兜底被误触发 |

**从指标到根因的推理，才是测试工程师的价值。**

---

## 六、源码位置索引

```
.venv/Lib/site-packages/ragas/
├── metrics/
│   ├── _context_precision.py   # L41 prompt, L113-132 AP 公式
│   ├── _context_recall.py      # L49 prompt, L114-123 公式, L141 reference
│   ├── _faithfulness.py        # L37 拆陈述, L74 NLI 判定, L182-194 公式
│   └── _answer_relevance.py    # L38 prompt, L96-129 余弦公式, L94 strictness
├── prompt/
│   └── pydantic_prompt.py      # L188-197 generate_multiple(n=1)
└── metrics/base.py             # ensembler 投票逻辑
```

读源码的方法：先看 `instruction` 那行字符串（真正发给裁判模型的话），再看 `_compute_score` / `_calculate_average_precision`（算术部分）。中间的 Pydantic 模型和示例只是约束输出格式用的。

---

## 七、实测踩到的四个陷阱（2026-12-16 基线实验）

全部来自真实跑数，不是理论。

### 陷阱 1：precision 有两个版本，选错会自我验证

| 版本 | 锚点 | 实际测的东西 |
|---|---|---|
| `LLMContextPrecisionWithoutReference` | **模型答案** response | 检索到的内容有没有被答案用上 |
| `LLMContextPrecisionWithReference` | **标准答案** reference | 检索到的内容对不对题 |

证据：mock 的答案从 top1 文档抄，用 without_reference 跑，即使相关文档被挤到第 3 位，precision 依然 1.000 —— "答案抄自 top1"让 top1 自动变成"有用"。

**规则**：检验**检索排序质量**，必须用 with_reference；检验**答案有没有用上上下文**，才用 without_reference。

### 陷阱 2：忠实 ≠ 正确

c01 问"课程有多少篇文章"（正确答案 23 篇），系统回答"8 篇文章属于进阶模块"：

```
precision 0.333   recall 1.000   faithfulness 1.000   relevancy 0.908
```

**答案完全错，faithfulness 却满分。** 因为 faithfulness 只检查"有没有超出检索内容编造"，不检查"有没有回答问题"。

**规则**：任何单一指标都不能代表质量。faithfulness 高 + precision 低 = "抄得忠实但抄错段落"。

### 陷阱 3：指标饱和 = 这个指标失效

判断标准：**均值接近天花板且标准差 ≈ 0**。

v2 里 context recall 16 条全是 1.000、std = 0.000。这不是系统完美，是题目太简单，它对任何改动都没有反应。

解法是提高评测集难度，而不是继续优化系统：

- 加**同主题干扰文档**（同一件事、不同细节/不同版本），让相关文档不再稳居第一
- 提高 `top_k`（3 → 5），让更多候选参与排序
- 造需要跨多篇文档才能回答的问题
- 检索侧加长度归一化（BM25 风格），短文档也参与竞争

**单加 top_k 没用**（见第二节 AP 对尾部噪声不敏感），必须让相关文档被挤到后面。

### 陷阱 4：mean − 2σ 在非正态分布下完全失效

v1 的 precision 是双峰分布（14 条 1.0、2 条 0.0），`mean − 2σ = 0.875 − 0.662 = 0.21`，P5 = 0.0，算出来的"建议阈值"是 **0.0**，毫无意义。

**规则**：阈值优先用**分位数**（P5 / P10），`mean − 2σ` 只作参考；并且**必须按问题类型分桶**，全局单阈值一定出错。

### 一次完整实验记录（可复现）

| 版本 | 改动 | precision | recall | faithfulness | relevancy |
|---|---|---|---|---|---|
| v1 | 20 条数据，简单语料，top-3 | 0.875（min 0） | 1.000 | 0.958 | 0.774 |
| v2 | 修 mock 答案只取第一句的缺陷 | 1.000（std 0） | 1.000 | 0.979 | 0.782 |
| v3 | 加 5 篇干扰文档 + top-5，仍用错指标 | 0.938 | 1.000 | 1.000 | 0.775 |
| v4 | 同上，改 with_reference | **0.865（min 0.333）** | 1.000 | 1.000 | 0.765 |

v4 的 precision 与检索排序位置精确对应：相关文档排第 2 位得 0.500，排第 3 位得 0.333。

**教训：指标没波动时，先怀疑指标和评测集，别急着改被测系统。**

> 后续进展：recall / faithfulness 的饱和已在 v5~v7 实验中解决，做法与结果见第八节。

### 三条可复用的判断经验

1. **改动幅度必须大于分数自身波动**才算改进。v2 的 relevancy 涨了 0.008，但 std 是 0.07~0.10，这是噪声，不能写进汇报。
2. **总分上涨可能掩盖局部退化**。v2 的 faithfulness 均值从 0.958 涨到 0.979，但 c13 从 1.000 掉到 0.667。必须逐条 diff。
3. **报告必须锁定三件事**：同一份数据、同一个裁判模型、同一套参数。任一项变了，分数不可比。

---

## 八、当前可用的基线阈值

数据来源：`baseline/baseline_v7_20261218_101710.json`，评测集 `testdata/eval_set_v2.json`
（24 条：normal 12 / edge 4 / out_of_scope 4 / partial_kb 4）。

**每个指标看的桶不一样**：precision 只在知识库完整的桶上才有意义，partial_kb 的 precision 天然为 0
（标准答案要的信息知识库里就没有，没有任何一篇检索结果能支撑它）。

| 指标 | 桶范围 | 均值阈值 | 依据 | 状态 |
|---|---|---|---|---|
| context precision（with_ref） | normal + edge | **0.45** | mean 0.865，P5 0.458，mean−2σ 0.39 | 可用 |
| context recall | 全部 in-scope | **0.70** | mean 0.900，std 0.200，范围 0.5~1.0 | 可用 |
| faithfulness | 全部 in-scope | **0.50** | mean 0.663，P5 0.492 | 可用 |
| answer relevancy | 全部 in-scope | **0.55** | mean 0.743，P5 0.574 | 可用 |
| recall（partial_kb 桶） | partial_kb | **0.40** | baseline 0.500 | 可用 |

单条地板（任何一条低于此值 → 某类问题彻底失效）：

| 指标 | 地板 | 说明 |
|---|---|---|
| context precision | 0.30 | 历史最低 0.333（c01 排序问题） |
| faithfulness | **0.30** | 历史最低 0.333（c13），地板必须低于它，否则每次误红 |
| answer relevancy | 0.40 | 历史最低 0.515 |

### 饱和是怎么被解决的（v5 → v7）

| 版本 | 改动 | precision | recall | faithfulness | relevancy |
|---|---|---|---|---|---|
| v4 | 简单语料 + top5（基线） | 0.865 | **1.000（std 0）** | **1.000（std 0）** | 0.765 |
| v5 | 加 4 条 partial_kb；答案末尾加无出处总结 | 0.865 | 0.850 | **0.696（std 0.157）** | 0.739 |
| v6 | partial_kb 的复合句拆成一句一个事实 | 0.865 | 0.875 | 0.658 | 0.740 |
| v7 | 修正 c23 与知识库不一致的 reference | 0.865 | **0.900（std 0.200）** | 0.663 | 0.743 |

两个激活手段，对应真实系统的两类故障：

1. **faithfulness 饱和** → 让 mock 在答案末尾加一句文档里没有的总结陈词
   （`Overall, this course is a complete and well structured package for beginners.`）。
   这是真实系统极常见的"过度概括"毛病：话本身不错，但检索内容里没依据。
   共 4 条陈述，1 条无出处 → 0.75；不同题目拆出的陈述数不同 → 分数落在 0.5~1.0。
2. **recall 饱和** → 加 `partial_kb` 桶：每道题的标准答案里，有一半事实是知识库里**没有**的，
   模拟"知识库缺文档 / 更新滞后"，这是 RAG 最真实的退化来源。

### recall 掉分的三类原因（最容易误判的地方）

看到 recall 低，**先分这三类，不要直接报 bug**：

| 原因 | 实例 | 是缺陷吗 | 处理 |
|---|---|---|---|
| 复合句 | c21 最初的 reference："A 和 B，以及 C" | 否 | 拆成一句一个事实 |
| reference 与知识库不一致 | c23：知识库说"Firefox 需 120+"，reference 写"支持 Firefox" | 否 | 改评测集 |
| 知识库真的没覆盖 | c21 的"助教批改作业" | **是** | 提缺陷，补文档 |

裁判模型会把整句当作一个 claim：一句里混了可覆盖和不可覆盖的内容，**只要有半边找不到出处就整句判 0**。
所以复合句会让 recall 退化成 0/1 二值判断，失去"部分覆盖"的表达能力。

**评测集规范：reference 必须一句一个事实。**

---

## 九、真实系统实践：港口作业知识问答系统（2026-12-18）

把同一套框架套到毕设系统（Flask + RAG + SQLite 知识库 8 条）上，得到一个完整的"发现缺陷 → 修复 → 验证"闭环。

### 9.1 评测集设计

`testdata/eval_set_port_v2.json`，20 条，五个桶：

| 桶 | 条数 | 用途 |
|---|---|---|
| normal | 8 | 每条知识各出一题，reference 严格按知识库原文写 |
| edge | 3 | 跨文档、模糊问法、同义转述 |
| cross_doc | 3 | 需要 2 篇文档才能答全 |
| partial_kb | 3 | 标准答案里有一半事实知识库里没有 |
| out_of_scope | 3 | 知识库确实没有的（超期堆存费、岸电补贴、压载水公约） |

### 9.2 分数演进（注意：14 条集与 20 条集不可比）

**14 条评测集**

| 指标 | v1 检索失效 | v2 修检索 | v3 修 prompt |
|---|---|---|---|
| context precision | 0.258 | 0.939 | 0.939 |
| context recall | 0.409 | 1.000 | 1.000 |
| faithfulness | 0.219 | 0.419 | **0.955** |

**20 条评测集（v7，当前基线）**

| 指标 | mean | std | min | P5 |
|---|---|---|---|---|
| context precision | 0.893 | 0.279 | 0.000 | 0.325 |
| context recall | 0.853 | 0.228 | 0.500 | 0.500 |
| faithfulness | 0.867 | 0.200 | 0.500 | 0.500 |
| answer relevancy | 0.581 | 0.386 | 0.000 | 0.000 |

### 9.3 检索方案的四次演进（三个失败尝试）

| 版本 | 方法 | 结果 |
|---|---|---|
| v1（原代码） | `for w in message if len(w) > 1` | 遍历单字符，`len(w) > 1` 恒为假，检索完全失效 |
| v2 | 2-gram 重合数排序 | 能命中，但"提到集装箱"和"问集装箱作业"分不清 |
| v3 | 2-gram + 覆盖率阈值 0.25 | 长问题分母大，覆盖率系统性偏低，所有 cross_doc 被判未命中 |
| v4 | 2-gram 绝对重合数 ≥2 | 跨文档恢复，但 out_of_scope 因含"集装箱"误判为命中 |
| **v5（现在）** | **语义向量 + 双阈值** | 用词不同也能命中，阈值靠评测集校准 |

**核心结论：关键词匹配无法区分"提到某个词"和"问某件事"。** 两个方向相反的错例：

- p12 问"超期堆存费"，字面含"集装箱"→ 误命中集装箱文档（字面重合、语义无关）
- p10 问"码头能停多大的船"，知识库写"泊位等级划分"→ 漏命中（字面不重合、语义高度相关）

### 9.4 相似度阈值必须量出来

用 20 条评测集实测 top1 相似度（bge-m3）：

| 桶 | top1 相似度范围 |
|---|---|
| in-scope | 0.591 ~ 0.769 |
| out_of_scope | 0.487 ~ 0.545 |

两段之间只有 0.046 空隙，取中点：

```python
STRONG_SIM = 0.57   # 强命中：直接作为回答依据
WEAK_SIM   = 0.45   # 弱命中：只作参考线索
```

**风险提示：窄间隙 = 脆弱阈值。** 知识库扩容或问题分布变化后必须重新校准，否则会系统性误判。

### 9.5 降级策略：三种方案对比

| 方案 | 体验 | 风险 |
|---|---|---|
| 纯拒答 | 差 | 安全 |
| 纯自由发挥 | 好 | **危险**，用户把推测当官方口径 |
| **降级 + 免责（采用）** | 好 | 可控 |

回答结构：委婉说明未收录 → 结合相关文档给参考 → 独立成行的免责声明。

### 9.6 五个新踩的坑

1. **`return knowledges[:3]` 兜底逻辑让降级变成死代码**
   检索无命中时硬塞前 3 条，导致"没收录"和"检索到内容"在代码层面无法区分，降级分支从未执行。正确做法是无命中返回空，由上层决定策略。

2. **降级样本会污染 relevancy**
   ResponseRelevancy 有 noncommittal 判定，答案含"未收录/以上为推测"时直接乘 0。它惩罚的是诚实，不是质量。统计时必须排除这类样本。

3. **relevancy 还会把"部分回答"判 0**
   p15/p18 答了一部分并说明另一部分没收录，relevancy = 0，而 precision/faithfulness 都正常。**该指标目前不能用于门禁。**

4. **评测中途重启被测服务会污染整批结果**
   v4 那次服务被杀，20 条请求全部失败，四组指标全 0，看着像系统崩溃，实为环境问题。跑基线期间不要动被测服务。

5. **改判定口径会牵连别处阈值**
   检索从"有重合就算命中"改成"覆盖率达标"后，所有跨文档样本掉进降级分支，连带 precision 从 0.833 掉到 0。**任何影响分档的改动，都要重跑全量并重定阈值。**

### 9.7 v7 基线阈值（已写成门禁）

| 指标 | 桶范围 | 均值阈值 | 依据 |
|---|---|---|---|
| context precision | normal + edge + cross_doc | 0.75 | mean 0.893 |
| context recall | + partial_kb | 0.80 | mean 0.853 |
| faithfulness | + partial_kb | 0.80 | mean 0.867 |
| answer relevancy | **不设** | — | P5 = 0，被 noncommittal 误伤 |

单条地板只设 faithfulness = 0.40。precision 不设地板，因为 baseline 里 p16 被判 0（同时 recall=1.0、faithfulness=1.0），属裁判自相矛盾，设了会每次误红。

门禁文件：`test_port_quality_gate.py`，支持 `EVAL_SCOPE=smoke` 冒烟 4 条。

### 9.8 已知缺陷（记录而非待修）

| 缺陷 | 现象 | 为什么不现在修 |
|---|---|---|
| 跨文档召回不全 | p15/p17 recall = 0.500 | 正解是"问题拆分 + 多路检索"，属架构升级；降阈值提召回会让 out_of_scope 误命中 |
| 同义转述仍会发挥 | p11 faithfulness = 0.500 | prompt 已收紧到极限，进一步约束会损害正常回答的可读性 |
| relevancy 不可用于门禁 | P5 = 0 | 指标设计假设"拒答=坏答案"，与本系统"降级+免责"的设计冲突 |

**面试价值**：能主动说清"哪些是指标局限、哪些是架构天花板、哪些是真缺陷"，比报一堆分数可信得多。


