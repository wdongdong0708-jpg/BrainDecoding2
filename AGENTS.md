<!-- aoci:begin -->
## AOCI 仓库认知

AOCI 为本仓库维护一个稳定、可版本化、可增量更新的仓库级认知层，供模型跨任务复用对系统的理解。

`aoci.txt` 是面向模型的结构化认知索引。它以每个受管理文件、数据库表或其他受管理对象一条独立 Entry 的方式，用符号标签与 F/R/A/S 语义表达对象的核心职责、重要关系、对外契约，以及理解或修改系统时必须知道的非显然约束和设计决策。

Header、目录段和全部 Entry 共同组成完整仓库索引，可以覆盖前端、后端、配置、数据库结构及其他受管理内容。受管理内容发生变化时，通常只需维护受影响的认知条目，不需要重新生成整个索引。

AOCI 提供系统架构、对象职责、重要关系、对外契约和关键约束的高密度视图。

### 工作原理

AOCI 采用“模型生成、模型读取”的认知闭环。

Header、Entry 和 Curation 语义的创作只按当前机器签发的 Plan 与实时 Guide 执行；由 Host 模型基于当前绑定证据独立完成。

Entry 的语义必须来自模型对真实证据的理解。不得仅依据路径、文件名、扩展名、AST、符号列表、依赖扫描、正则、固定模板或规则引擎推导、预填、拼接或改写索引语义。

对 Fresh Bootstrap，只按当前机器签发的 Plan 和实时 Guide 执行。当它们要求创作时，Host 模型创作 Root、Meta、Tag 和 F/R/A/S，提供 authoring-run 声明，并把它绑定到 Plan、Evidence 与完整 Candidate。不得要求 AOCI 填写 `origin=host_model`、制造 Receipt 或把程序生成的 Framework 当作语义。本文件不自行重建 Onboarding 流程。内部批次不是用户决策；只有遇到既有批准边界或真实的安全、漂移、CAS、Recovery 条件才停止。

### 最小使用入口

- `aoci_rules`：取得当前AOCI版本的会话运行合同。
- `aoci_overview`：建立或恢复本仓库的完整认知。
- `aoci_maintain`：受管理对象达到最终稳定状态后检查认知是否需要维护。
- `aoci_update_entry`：提交与当前证据和源码摘要绑定的完整语义更新批次。
- `aoci_report`：仅当当前布局和工具状态支持时，在证据不足、无法可靠生成语义时登记待办，不猜写。

其他MCP工具、CLI命令、参数和专项流程，以当前工具说明、Guide和 `--help` 返回内容为准，不在本文件中重复完整手册。

本区块只规定仓库接入、认知使用和收尾原则。`aoci_rules` 承载当前会话合同，Guide实时输出承载当前Plan的执行顺序与停点，工具Schema、Spec和Validator承载机器结构与判据；Prompt、Description、README和静态文档不能覆盖这些机器事实。

### 建立、生成和恢复认知

1. 每个新的 Agent Run 开始时，应先判断：

   - 本仓库是否已经存在可用的完整AOCI索引；
   - 当前上下文中是否已有与本仓库根、当前索引版本和当前AOCI服务相匹配，并且模型仍可可靠使用的完整仓库认知。

2. 仓库已经存在可用的完整索引，但当前Run没有可靠完整认知时，先调用 `aoci_rules`，再调用 `aoci_overview`。

   完整认知仍可靠时直接复用。局部不确定本身不要求机械重读系统全貌。

   本Run从已知Host上下文压缩恢复时（包括宿主注入的压缩摘要），必须把此前模型认知视为不可靠。压缩handoff不得保留或摘要正式Whole-Index，也不得保留或摘要任何Overview Header、Entry、Chunk、Challenge或Attestation正文；只能保留安全续接所需的receipt身份、未完成write或Recovery状态，以及立即重载指令。复制进handoff的Whole-Index语义或receipt不能证明恢复后模型的当前认知可靠。若当前上下文已无法可靠保留运行合同，先调用 `aoci_rules`。继续业务任务前，使用 `refresh_reasons=["context_compaction"]` 和新的 `refresh_event_id` 调用普通完整Whole-Index `aoci_overview`（不设置 `check_only` 或设为false）；不得使用 `check_only` 或认知probe。原样跟随每个 `next_cursor` 直到 `completed=true`，确认交付，并且只基于新交付正文提交一次Attestation。完成这次新的完整传输后，即使Attestation为partial或fail也消费该generation，并按既有合同继续source-bound任务，不再自动调用第二次Overview。

   AOCI可以针对 `context_compaction`、项目 `cognition_refresh_threshold` 下的机器 `semantic_threshold` 或主要 `phase_transition` 提供checkpoint与认知状态事实。只需要这些紧凑事实时使用 `check_only=true`；这些事实只向Agent提供建议，不替模型决定是否需要系统全貌。

   Agent显式调用普通 `aoci_overview`（未设置 `check_only` 或为false）时，只要能形成一致的CognitionSet，AOCI必须完整交付请求scope。不得因为已有receipt、阈值未达到或没有待处理刷新原因而抑制正文。正式认知Dirty或Stale时仍交付正文，但必须标记不可靠。存在未决恢复或无法形成一致snapshot时失败关闭，不返回混合正文。

   普通Overview返回 `continuation_required=true` 时，必须原样提交 `next_cursor` 并自动继续到 `completed=true`。不得询问用户、开始业务任务或给出阶段性系统结论。Host截断、缺块、重复、乱序、cursor失败、Index变化或`chunk_tokens`变化时停止本次认知链。Attestation完成前不得用Memory、源码、Spec、`aoci.txt`、历史会话、scope、search或Entry读取修补或补充Whole-Index认知。Challenge ordinal是正式Entry序列中的1-based位置；Header内容、注释、空行、Section/Overview/Chunk Marker、Receipt与Metadata均不计数，Chunk Receipt ordinal使用同一序列。Attestation必须原样回绑本次Challenge发布的当前`index_sha256`、`entry_sequence_sha256`与`entry_count`；旧Index、旧Entry序列、旧数量或旧Attestation均无效。完整链结束后只正式提交一次既有模型认知Attestation；同一响应只允许一次不改变语义答案的JSON Schema或字段格式修正。对象、Tag或F不匹配即失败且认知吸收不确定，不得语义重试或旁路补答。首次认知失败时还不得执行Root/Meta、Migration、全局布局或其他未重新绑定的系统级决策。上下文压缩刷新若传输完整、认知身份不变、治理对齐且没有Recovery或第三方冲突，即使Attestation为partial或fail也消耗该refresh generation，并继续原任务，不再自动重读Overview。`system_mastery_percent`只自评系统框架——架构、职责、强关系、稳定外部契约以及高熵安全和维护约束——不表示完整实现或运行实况知识；机器索引覆盖率必须分开。默认只向用户输出由本次真实覆盖率、Challenge、块数、Token和掌握度生成的规定成功或失败一句话。Host截断时提示用户把 `overview_delivery.chunk_tokens` 设置为更小的合法值后重新开始，不得自动修改。

   加法认知等级必须与严格证明字段分开解释。`delivery_verified`表示已加载Index且Host交付已确认，但完整认知验证仍未完成；应表达为“已加载且交付已验证”，不得描述为“没有认知”或“没有理解系统”。`cognition_verified`要求Attestation通过（Challenge至少80%的ordinal完全正确且对象身份至多失手一处），`cognition_governed`还要求治理对齐。通用完整读取失败句只用于真实交付故障。

   当Overview响应包含可选`cognition-state/v2`投影时，必须分别解释各维度。其Level止于`model_cognition_usable`；`strict_attestation_verified`、`governance_aligned`与`current_system_cognition_reliable`都是独立状态，绝不参与该Level。ordinal、对象身份、Tag或核心F不匹配可以导致严格Attestation失败，而模型认知仍然可用；不得仅凭这种不匹配就宣称模型没有理解系统。只有`current_system_cognition_reliable=true`允许无保留地声称当前完整系统认知可靠。投影缺失时继续使用上述Legacy解释。

   普通的只读审计、分析、检查、不修改代码或不提交、不push，不自动等于严格零写入，也不改变上述认知有效性判断。Codex Memory和历史Skill只能辅助恢复经验、用户偏好与调查方向，不能替代与当前仓库根、索引摘要、AOCI服务身份和认知范围匹配的当前认知收据；项目AGENTS和当前AOCI身份在AOCI状态上优先于历史Memory。

   只有用户明确禁止Ledger、元数据、`.aoci`运行资产及任何文件写入时，才按严格零写入处理。若必要的认知建立与该边界冲突，必须报告冲突并请求用户裁决或建议使用隔离副本，不得静默以Memory替代当前仓库认知。

3. 仓库没有可用的完整索引，或当前只有最小骨架、Header不完整、Entries未完成、必要Curation尚未裁决时，如果需要建立正式完整AOCI索引，先取得 `aoci_rules`，然后进入当前AOCI Guide。由Guide依据仓库真实状态决定下一阶段并完成必要安全步骤。

   `aoci_maintain` 不替代索引建立流程。

   不在本文件中自行重建或硬编码完整索引生成状态机。

4. 在长程任务中，模型负责保留当前认知收据并正确使用刷新门禁：

   - Host报告上下文压缩或模型已知系统全貌丢失时，执行上述强制 `context_compaction` 重载规则；AOCI不能自行推断Host事件；
   - 进入真正的主要阶段时声明 `phase_transition`，不得把函数、测试运行或小步骤当作阶段；
   - 在有用的稳定检查点通过 `check_only=true` 取得机器语义计数；
   - 除已知压缩的强制重载外，由Agent判断当前任务是否需要再次显式获取指定scope或完整Overview；
   - 在维护和对齐完成前，保留AOCI报告的Dirty或Stale可靠性状态。

### 任务收尾与认知维护

5. 纯只读问答、分析、版本核验，或没有产生受AOCI管理对象变化的任务，不需要调用维护工具。当前AOCI版本是任意`aoci_overview` check_only或`aoci_maintain`响应里的`cognition_receipt.mcp_service_version`；二进制路径是项目`.mcp.json`里的`command`，CLI不必在PATH上。

6. 发生受AOCI管理对象变化时，待其达到本次任务的最终稳定状态后，只调用一次 `aoci_maintain`。不要在每次中间修改后逐文件维护。

7. 若维护结果返回真实语义候选，Host 模型必须基于每个候选绑定的对象和必要证据，独立创作完整标签与F/R/A/S更新。通过 `aoci_update_entry` 一次提交当前机器签发批次的完整候选集合，同时原样保留每项 `source_sha256`、`candidate_id` 与对应domain批次身份。`max_entries`只限制单次请求和原子事务，不限制logical plan、Whole-Index或Managed Scope。`remaining`非零时，在当前批次成功Apply后重新调用Maintain并从新preimage继续；绝不能为满足transport上限缩减Index覆盖或自行截取返回批次。

   没有足够证据且当前布局支持 `aoci_report` 时，使用它而不猜测、套用模板或为消除待办而生成缺乏证据的认知。

8. 必须遵守工具返回的结构化状态和安全边界：

   - `repair_required`：只修复明确命中的候选，再重新提交当前机器签发的完整批次；
   - `stopped`：结束当前写入尝试并检查 `failed_step`、错误、正式写入证据与Recovery。auto模式下，已证明零写入则记录closure并重新Plan；完整Intent和可证明postimage则Resume；策略要求Rollback且preimage可证明则精确恢复后重新Plan。只有证据不足、第三方正式字节冲突、需要审批或外部动作，或命中其他真实安全边界时，才停止整个用户任务；
   - 冲突、审批、人工裁决、权限和安全信号不得忽略；
   - 已经对齐后不得重复维护或重复写入；`refresh_ready_for_overview` 是checkpoint事实，由Agent决定是否为下一阶段请求普通完整Overview。

   维护完成后如果又修改了任何受管理对象，之前的维护结果失效，应在新的最终稳定状态重新完成收尾。

9. 用户只限制业务文件范围，但没有明确禁止仓库托管资产时，AOCI托管资产可以在收尾阶段为保持认知一致而更新，并应在审计和提交中与业务文件区分。

   用户明确禁止修改 `aoci.txt`、`.aoci`、元数据或任何额外文件时，以用户限制为准，不得写入，并如实报告剩余不一致。

### 专项流程

初始化、完整索引生成、Header生成、Entries生成、数据库结构索引、Curation、人工评审和故障恢复，只按当前AOCI Guide或工具在对应阶段返回的指令、命令和安全停点执行。

不预加载、不猜测，也不自行重建这些专项流程。平台调用方式、请求格式、批次上限、审批规则、索引格式细节和恢复步骤由对应Guide、工具说明、模型Prompt和CLI帮助按需提供。
<!-- aoci:end -->

## 项目工程规范与日常协作约定

本节规范由 Agent 自动执行，用户在日常对话中只需直接提出业务需求，无需额外附加 AOCI 或目录规范提示词。

### 1. 日常对话速度与 AOCI 自动分流（零用户心智负担）

- **按任务体量分级获取认知（优先于上方“新 Run 先 overview”的默认顺序，仅限本仓库）**：
  - **小任务**（问答、解释代码、单文件或单函数修改、跑单个测试、查报错）：不调用全量 `aoci_overview`；仅在需要时用 `aoci_search` / `aoci_get_entries` 取相关的 1~5 个条目，或直接读目标文件。
  - **大任务**（跨 2 个以上子包的重构、新增训练/解码/评估协议、改动冻结清单或统计口径、涉及 `S` 防泄漏约束的修改）：先完整 `aoci_rules` + `aoci_overview`，再动手。
  - 拿不准属于哪一档时按小任务处理，改动范围扩大到跨子包时再升级为大任务；用户无需在提问中声明。
- **同会话直接复用**：同一会话内已完成认知建立后，后续轮次直接复用当前认知，不得机械重跑 `aoci_overview`。
- **只读与问答零维护**：代码解读、Bug 排查、架构讨论等未修改受管对象的交互，结束时严禁调用 `aoci_maintain`。
- **调试中途暂缓维护**：处于多轮报错修复、参数调整、单测迭代等中间探索过程时，视为未达到“最终稳定状态”，中途不调用 `aoci_maintain`；仅当本次功能完整跑通、测试通过准备交付收尾时，才在最后静默调用一次 `aoci_maintain` 与 `aoci_update_entry`。
- **静默执行不刷屏**：日常维护在后台静默完成，不要向用户展示 `batch_id`、`candidate_id`、`source_sha256` 等内部机器字段，仅在遇到真实安全边界或冲突时请求用户裁决。

### 2. 目录边界与文件落盘规范（严防 JSON / Markdown 散落与文件夹膨胀）

- **顶层目录严格锁定**：仓库仅保留 5 个核心业务顶层目录：`braindecoding/`、`configs/`、`data/`、`scripts/`、`tests/`。**严禁创建任何新的顶层文件夹**。
- **严禁散落生成 `.json` 与 `.md` 文件**：
  - 仓库根目录仅允许保留 `README.md` 与 `AGENTS.md`，严禁在根目录或 `braindecoding/`、`scripts/`、`tests/` 中新建零散的 `.md` 说明文档或 `.json` 结果文件。
  - **数据与产物唯一合法归属**：
    - 冻结协议与实验清单 $\rightarrow$ `data/manifests/`
    - 本地派生信号缓存与对齐产物 $\rightarrow$ `data/cache/`（由 `.gitignore` 忽略，不入 Git）
    - 实验结果导出、临时调试输出、运行日志与模型权重 $\rightarrow$ `data/results/studies/`、`data/results/exports/`、`outputs/`、`tmp/` 或 `.cache/`（均由 `.gitignore` 忽略，不入 Git）
- **职责分层**：核心算法与业务逻辑必须写在 `braindecoding/{data,models,training,decoding,evaluation}/` 对应子包中；`scripts/` 仅保留薄层 CLI 入口与环境辅助脚本。

### 3. 文件与符号命名规范（见名知意，禁止含糊缩写）

- **文件名必须自解释**：所有新增模块、脚本、配置与测试文件统一采用完整英文单词的 `snake_case` 命名，让人仅看文件名即可明确其职责与作用（例如使用 `word_window_dataset.py`、`pnpl_dataset_adapter.py`，而非缩写代号）。
- **禁止自造缩写与含糊命名**：严禁使用 `exp`、`res`、`util`、`cfg`、`tmp`、`helper`、`new`、`v1_fix` 或实验代号缩写命名代码文件（仅允许 `eeg`、`meg`、`llm`、`cli`、`io`、`pnpl` 等领域通用标准词）。
- **核心权重与防泄漏安全网**：任何模型、数据或训练改动完成后，必须确保 `pytest tests/core/test_checkpoint_state_dict_compat.py tests/data` 全部通过，严禁改动活跃 `nn.Module` 的 `state_dict` 参数键名。

### 4. 论文科学主线与废弃支线红线（防上下文污染）

- **`[ACTIVE]` 科学主线不变量**：
  - **正式实验主协议（Protocol B）**：固定词窗 `3.0 s`（`0.5 s` 基线校正、`clamp = 5.0`）+ d'Ascoli 确定性句级哈希 `80/10/10` 零泄漏划分，覆盖五数据集 · 双模态 × 三设备 × 三语种 173 名独立受试者——`pallier2025_full`（法语 Listen 306 导 MEG, 58 被试）、`pallier2025_read`（法语 Read RSVP 306 导 MEG, 50 被试，`STI101` 硬件触发精确对齐）、`broderick2018`（英语 Listen 128 导 BioSemi EEG, 19 被试）、`lpphk`（粤语中文 Listen 60 导 Neuroscan EEG, 45 被试，`STIM2` 硬件句触发对齐）与 `libribrain100`（英语 Listen 超长时 306 导 MEG, 1 被试 16 sessions / 114 runs，`|V|=18,108` 开放词表压力测试）；主指标为 `V=250` 词均衡 Macro Top-10，联合 `V=50`、`Full-Vocab`、Pre-Roll 错位对照、`SpSW >= 10 s` 零重叠同词拼接与配对 Wilcoxon 检验（多被试按被试配对，单被试 `libribrain100` 按 16 独立采集 session 配对）。Protocol A（`1.0 s` + 章节划分）定位为辅助验证协议。
  - **正式实验主方法（`V1_NoShift`）与唯一有效单窗基线（`B1_BrainModule`）**：第一阶段独立训练并全程冻结单窗卷积基座 **`B1_BrainModule`**（原论文端到端 16 层 Transformer 已被证实含时间捷径，仅作负对照）；第二阶段主方法为 **`V1_NoShift`**（1 层纯词内一元门控加性编码器 `SalienceGatedAdditiveEncoder`, `16×32, residual_max_norm = 0.65`，严格跨词线性与文本锥轴锁，纯 Clean SigLIP `siamese_debiased.enabled = false`，测试期单次前向 `η_eval = 0.0`）；下游 Stage-3 序列解码接入冻结 `Qwen3-8B-Base` 单遍左到右束搜索。
- **`[DEPRECATED]` 严禁复活支线**：除非用户显式要求维护历史兼容测试，严禁在新实验设计、评估导出或论文协作中重提“边蹦字边改写 / 屏幕闪烁”“置信度门控 `C-Gated` / 阈值 `tau_gate`”“初判/回修/有害覆写”以及已废弃的 `BGE-M3 + Qwen2.5-1.5B + A/B/C 句子修正` 草案；代码中保留的 `prefix_revision`、`sweep_confidence_gate_pareto`、`common_mode_subtraction` 等历史命名仅用于旧检查点与 CLI 兼容。
- **单一事实源与跨仓隔离**：当前唯一生效的实验协议、配置路径与权威主表锚点以 `data/manifests/local_context_decoding_protocol.md` 为准（原地覆写更新，不追加流水账）；论文写作与制图位于独立仓库 `C:\Users\Administrator\Desktop\论文`，两仓通过导出数据单向只读衔接。

