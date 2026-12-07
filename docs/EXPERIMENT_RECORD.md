# CARC 实验记录

## 2026-11-10 同步快照（覆盖下方历史状态）

本次依据桌面主项目HEAD `70a406c`、截至11月9日的实验记录及当前评测代码核对；未直连CARC查询，未重新计算远程原始rollout。以下数字为已有实验记录，不是本次新跑出的结果。后续只维护本主项目，旧日期段落保留作历史。

| 项目 | 最新已记录结果 | 当前决定/边界 |
| --- | --- | --- |
| 组合策略：首次搜索原问题＋超时追加作答 | 1839题，Answer F1差+0.0234，t=2.811；Evidence差+0.0074，t=1.213 | 已合并生产推理（bd83756），训练token rollout未同步；旧包裹式消融入口已不能形成有效control |
| P1：3B、1000题/1000步 | 同评测代码ref-newcode对照：Answer F1 0.167→0.275，差+0.1082，t=4.668；Evidence 0.150→0.137；回答934→1484/1510 | 当前优先采用的训练配方。是同时扩数据及步数的结果，不能独立归因于数据量，也不是未训练3B→训练后3B的直接对比 |
| R1：去format奖励 | Answer差+0.0051不显著；Evidence差-0.0317，t=-2.274 | 暂保留格式奖励；这次证据不等于所有模型/任务都必须有格式奖励 |
| R2/R3、P2/P3/P4/P5、R5训练侧 | 已记录比较未发现显著Answer收益 | 不替换默认配置；不显著不等于效果为零或已经证明有害 |
| R10混合检索 | 训练侧对ref-newcode：t=0.610；GPU推理68.7秒/题 vs BM25 5.7秒/题，CPU版396.1秒/题 | 当前实现不采纳；不能推导所有dense/hybrid/reranker方案都无效。paperlens方向不能再当成完全未测的候选 |
| 旧7B训练checkpoint | Answer F1 0.316 vs 未训练7B 0.331；Evidence 0.177 vs 0.178 | 尚无这次训练的收益证据；原训练配方待核对，不能据此判定7B训练无用 |
| 7B按P1配方重训 | job13938706；1000题/1000步 | 已提交；本次未查实时状态，结果未知。需同协议评测，对比3B P1及未训练7B |
| 分阶段奖励 | 49460b4已实现，stage1-steps=200候选；记录称136 tests passed | 尚无提交job ID/真实结果；应与P1同预算对照。测试通过为历史记录，本次未重跑 |
| R6 mask、R8 Base/Instruct、R9 PPO/GRPO | 决定暂缓，未做 | 不能写成“十项全测完”或“这些方向已证伪” |

### 本次核对发现的解释边界

- 302题/G=5的zero-variance计数来自**评测**轨迹。不能直接写成“训练时301/302组零方差”或证明训练没有梯度；要查训练期间每组奖励/advantage与参数更新。相同seed如何作用于组内采样也需结合生成实现核对。
- 配对检验脚本先对每题G条结果取均值，这点正确；但目前统一使用|t|>=1.96近似门槛，未给精确p值、区间或多重比较校正。文中“显著”均按现有未校正口径，不能把一次检验升级成普遍结论。
- 1839题样本来源/各split组成、与调参样本重叠情况应在最终报告中明确，不能仅凭题数声称独立最终测试。历史扩样与反复查看结果也需披露。
- P1的0.275与旧7B/40题结果不能跨代码/协议直接排名；7B P1需验证数据ID、预算、奖励、推理代码、模型revision一致后比较。
- 现有学习率/KL等记录有历史参数别名差异（如P4 beta），正式报告以对应运行manifest/日志为准，不据标题猜值。

### 接下来按顺序

1. 查询13938706状态及训练验证/日志；未拿到结果前不补写完成。
2. 完成7B P1同协议评估，既比较3B P1，也比较未训练7B以分离规模收益和训练收益。
3. 确认分阶段reward是否已有其他会话提交；未提交才安排独立任务，避免重复。
4. 固化最终评估协议、运行manifest和原始rollout，补精确统计区间及比较范围；保留默认BM25，不重启已经测过的R10配置。

---


## 2026-10-22 收到的真实结果

来源：用户提供的 CARC 作业日志与 summary，代码 1c5b36d，原版 Qwen2.5-3B-Instruct。

### 训练 smoke 13291602

FAILED，8分9秒。依赖安装、A40 CUDA 运算成功，HTTP 服务通过就绪检查。check_vllm_rollout 在发送请求前发生 `TypeError: Object of type BatchEncoding is not JSON serializable`。安装的 transformers 为 5.19.0。未进入 GRPO 参数更新，不能声称训练成功。

修复：probe 显式使用 return_dict=False，同时兼容 Mapping/input_ids，校验单条非负整数 token 列表；训练初始提示及工具后缀同样校验。原训练循环使用 encode，不是 tokenize=True 的 apply_chat_template，没有证据证明其发生了同一异常。修复仍需真实 GPU 复验。

### 实验1：禁止重复搜索提示，job 13292586

COMPLETED，12分11秒；对照和实验各40题，均0接口异常。bf16/eager，同一服务器，temperature=0、workers=1。对照仅移除完整的禁止重复搜索指导句；实验保留。

|指标|对照|实验|
|---|---:|---:|
|Answer F1|0.192|0.118|
|Evidence F1|0.158|0.150|
|成功回答|27/40|23/40|
|max_rounds|9/40|16/40|
|格式错误终止|4/40|1/40|
|至少 read 一次|4/40|6/40|
|平均轮数|3.05|3.60|
|平均秒/题|4.6|4.9|

结论仅限本次40题：总体答案质量下降，未支持采用该提示。不能从汇总判断重复搜索率变化，也未做统计显著性检验。

原始结果：~/nova-papers-exp1/eval/no-repeat/13292586/{control,treatment}/。

### 实验2：截断段落提示 read（待 GPU 执行）

独立 runner，仅实际截断的 search 段落后追加英文提示与对应 read 动作。read 全文及未截断段落不改变。两组系统提示完全相同，均移除禁止重复搜索指导句；不改排序、长度、轮数、强制作答。对照重跑，不直接用不同执行环境下的实验1数字代替对照。

scripts/carc_eval_read_hint.sh 使用独立作业内 venv、端口及 eval/read-hint/<jobid> 输出，两组顺序执行；每组必须40题且没有接口异常才成功退出。不修改生产 QasperCorpus 或训练路径。尚未提交/获得真实结果。

## 2026-10-23 更新：实验2、7B及真实两步训练

### GRPO job 13310264：训练及保存完成，后处理失败

真实 token probe 通过；training_verification.json: global_steps=2，changed_trainable_tensors=504。保存 adapter_model.safetensors（约58MB）、adapter_config.json、tokenizer与chat template、training_args.bin及phase_metrics.jsonl。尚未做checkpoint重新加载验证，也没有证明训练后效果提升。

作业 FAILED 的最终 Python 异常来自显存汇总：device-memory.csv 内容仅为 `No devices were found`，无法解包成timestamp和memory两列。不得把缺失的整卡显存补成0，也无需因此重跑已完成的训练。

|阶段|总时间/秒|PyTorch allocated峰值/GiB|PyTorch reserved峰值/GiB|
|---|---:|---:|---:|
|rollout_and_scoring|27.2451|20.9034|21.9355|
|parameter_update|3.3154|21.3371|22.1230|

同一step的parameter_update有前后两个片段，表中累加全部片段；峰值取各片段最大值，不累加。这里只是训练进程PyTorch allocator统计，不是整卡总显存，不能据此承诺7B显存足够。

待解决警告：TRL 1.16.0报告支持vLLM 0.22–0.31，而安装0.32.0；日志还出现cumem_allocator.cpp:249 CUDA invalid argument。现有证据不能证明该CUDA错误的具体来源或权重重载无问题。此轮只修复显存监控/汇总，不盲目更换已跑通两步的依赖；兼容版本需单独验证。

监控修复：将torch逻辑GPU0的UUID规范化，与nvidia-smi实际UUID清单比对，不使用主机index0兜底；预采样确认CSV格式后才启动监控。异常输出独立保存。汇总统计坏行并标注unavailable/partial，保留有效阶段指标和null整卡峰值。实机UUID原始值尚未拿到，因此不能断言原错误就是特定字符串格式造成；新采集实现仍待GPU复验。

### 实验2 job 13310260（COMPLETED，13分17秒）

|指标|3B对照|3B截断提示read|
|---|---:|---:|
|Answer F1|0.192|0.163|
|Evidence F1|0.158|0.233|
|Evidence F1 seen|0.158|0.207|
|回答数|27/40|30/40|
|max_rounds|9/40|9/40|
|格式错误终止|4/40|1/40|
|至少read一次|4/40|6/40|
|平均轮数|3.05|3.05|
|平均秒/题|4.5|4.3|

不是全面超过：证据质量、回答率改善，但答案F1下降0.029。分题型：extractive 0.126→0.150，free_form 0.073→0.121，yes_no 0.308→0.106，unanswerable 0.400→0.400。主要退步集中在yes/no；需逐题轨迹才能解释原因。

### 7B基线 job 13318062（COMPLETED，16分20秒）

|模式|Answer F1|Evidence F1|平均秒/题|
|---|---:|---:|---:|
|direct|0.175|0.125|1.7|
|rag|0.349|0.196|2.3|
|agent|0.241|0.143|3.1|

7B Agent: 回答38/40，max_rounds=2，平均轮数2.77，至少read 12/40，Evidence F1 seen=0.227。

与上述3B对照Agent相比：答案F1 0.192→0.241、回答率27→38、read次数4→12改善；Evidence F1 0.158→0.143下降；unanswerable F1 0.400→0.036下降。因此7B也不是全面超越。不同作业的延迟不能简单当作纯模型速度对比。不能用这组Agent结果推断所有模式全面胜出，7B Agent仍低于7B RAG的Answer F1。都是40题有限样本，未做显著性检验。

### 保存路径

CARC checkpoint: ~/nova-papers-grpo-fixed/checkpoints/grpo-smoke-13310264/。
原始训练日志: ~/nova-papers-grpo-fixed/grpo_13310264.log。
其他训练产物: ~/nova-papers-grpo-fixed/eval/training/13310264/。
本地尚未下载权重；需要用户在CARC打包，然后在Mac通过scp下载并核对SHA256。不得把“服务器已保存”写成“本机已备份”。

## 实验3和4实现（尚待提交CARC）

共用独立runner scripts/run_agent_ablation.py 与 scripts/carc_eval_agent_ablation.sh。
每个实验作业各自重新跑40题control/treatment，同一3B模型、系统提示词和参数，两组都删除禁止重复搜索句，不加入read提示。

实验3 first-search：仅首次实际search调用使用原问题；保留模型输出，另记model_query与executed_query。后续search正常，不额外免费搜索，不基于标准答案判断“有用信息”。未发出search则不干预。

实验4 final-answer：仅max_rounds终止后重建完整已有对话，包含第5轮工具结果，追加一次要求answer的生成；新增回合不执行任何工具，模型仍输出search/read或格式错误则记forced_answer_invalid。不干预已回答或连续格式错误提前终止。最多6次生成，不保证模型服从提示。

两组都记录服务器实际prompt/completion token用量（不是字符估计）；额外记录第6轮耗时和token、额外作答次数。comparison.json汇总成本与得分；第4项因增加计算预算，效果须结合成本解释。生产agent_loop及GRPO保持不变。


## 2026-10-23 提交与备份状态同步

- 实验3 first-search 已提交 **13349421**，~/nova-papers-exp3，433935c。结果未知，不能再写“未提交”。
- 实验4 final-answer 已提交 **13349424**，~/nova-papers-exp4，433935c。结果未知。
- LoRA备份已下载Mac：~/Desktop/nova-papers-results/nova-grpo-backup-13310264-hLHFaH/，用户确认SHA256 OK。旧phase-summary重新生成，包内原始phase_metrics保留；汇总是在打包后生成，需独立下载。
- 新重载/监控验证脚本已准备；使用旧训练venv只读、离线基础模型缓存，不更新checkpoint、不训练。检查适配器张量和有限logits、两条固定提示下开启/关闭adapter的生成与logit差异，严格要求采样窗口内有效显存数据。
- adapter配置revision未固定，这限制严格复现；实际缓存snapshot写入新报告。验证不运行vLLM，不能声称解决cumem_allocator错误。待GPU运行，不是已完成质量评估。

## 2026-10-25 实验3、4真实结果（sacct确认COMPLETED，0:0）

来源：用户CARC终端`cat`出的`comparison.json`，40题，同一对照组（两实验共用同一组control数字，answer_f1=0.19244、evidence_f1=0.15833——确认两次独立作业的control一致，不是复制粘贴错误）。

### 实验3 first-search（job 13349421，~/nova-papers-exp3）

|指标|对照|实验|
|---|---:|---:|
|Answer F1|0.1924|0.2094|
|Evidence F1|0.1583|0.1750|
|prompt tokens（均值）|2878.3|3471.5|
|completion tokens（均值）|232.7|241.3|
|latency_s（均值）|4.57|4.72|

两项指标都小幅正向，没有额外作答回合（extra_answer_attempts=0，符合设计：这项实验不触发第6轮）。prompt token涨了约20%，推测是原始问题检索出的段落跟模型自己改写后的查询检索结果不同导致上下文变长。样本量仍是40题，没做显著性检验，不能认定是稳定的提升，但方向一致、没有观察到副作用。

### 实验4 final-answer（job 13349424，~/nova-papers-exp4）——目前观察到的最大正收益

|指标|对照|实验|
|---|---:|---:|
|Answer F1|0.1924|0.2319|
|Evidence F1|0.1583|0.2167|
|额外作答次数|0|9/40|
|额外token（总计）|0|424|
|额外耗时（总计，秒）|0|8.49|

只对用满5轮没答出来的9道题生效（跟对照组的9道max_rounds题对应），强制追加一轮禁用工具的生成后至少部分题目拿到了可计分的答案。Answer F1相对提升约21%，Evidence F1约37%，额外成本很小（9题总共8.5秒、424个token）。这是四项单变量实验（禁止重复搜索、read提示、first-search、final-answer）里目前唯一一个两个指标都明显改善、且没有观察到任何子类别回归的结果——但仍然只是40题单样本，需要更大样本/多seed才能确认是稳定效应，不能据此直接改生产`agent_loop.py`。

### GPU监控修复（2c5fdb0）在LoRA重载作业（13349479）上确认生效

`eval/lora-reload/13349479/device-memory.csv`这次是真实的显存采样曲线（3 MiB线性涨到6605 MiB，约200ms间隔），不再是13310264那次的`No devices were found`——UUID精确匹配的修复在真实GPU上验证通过了。adapter本身的重载验证报告（张量对比、开关adapter的生成/logit差异）内容尚待补充，不能视为已完成。

## 2026-10-25 7B GRPO两步训练确认成功（job 13349738，~/nova-papers-grpo-7b）

`training_verification.json`：`global_steps=2，changed_trainable_tensors=392`——跟3B（504个张量，job 13310264）一样，参数真的更新了，不是服务起来就算数。`live-token-probe.json`也是真实vLLM响应（`<answer>Yes</answer>`对应真实token id/logprob）。

资源对比（同样是G=2、limit=8的smoke规模，不是完整训练规模）：

|指标|3B（13310264）|7B（13349738）|
|---|---:|---:|
|PyTorch allocated峰值|~21.3 GiB|~36.4 GiB|
|PyTorch reserved峰值|~22.1 GiB|~36.7 GiB|
|rollout_and_scoring总耗时|27.2秒|25.7秒|
|parameter_update总耗时|3.3秒|3.8秒|

a40是48GiB显存，7B这次峰值36.7GiB，有约11GiB余量，没有OOM；两步耗时跟3B同量级，不是明显更慢。**这解除了此前"3B还是7B"讨论里唯一真正不确定的变量（7B训练资源是否可行）**——G=2/limit=8规模下7B训练是可行的。但这只是最小规模smoke test，不代表G=4/8等更大group size、更长训练步数下显存和耗时会如何扩展，也不能据此直接决定把7B定为正式训练基座，需要R7消融（见TRAINING_NOTES.md）按计划单独验证。

## 2026-10-26 两个新任务已提交，均PENDING，无结果

- **组合实验（first-search+final-answer一起开）**：job `13455678`，目录`~/nova-papers-exp-combined`，对照3B什么都不加的基线。实验3、实验4各自独立都是正向结果，这次测两者叠加会不会加成、相互抵消还是出现意外交互——没有同时测7B，保持单变量。
- **吞吐探测（为冻结R1-R4的正式训练预算做准备）**：job `13456097`，100题、10步（`--limit 100 --max-steps 10`），不是正式训练，是为了拿到真实的`phase_metrics.jsonl`耗时数据，用来决定R1-R4该用多大的训练步数/样本量预算。

同时：R1（format奖励消融）、R2（evidence奖励消融）的代码blocker已解决，`train_grpo.py`加了`--zero-format-reward`/`--zero-evidence-reward`（commit `76acb0b`），顺手修了一个真bug——`_reward_func`里的`weights`变量之前从没真正传进`composite_reward(...)`，主体打分一直用默认权重，这两个消融flag不修的话会悄悄什么都不做。R3（group size）、R4（数据量，训练集实际2593题）本来就有现成CLI参数，没有代码blocker。R1-R4现在唯一剩的blocker是"吞吐探测"这一步（见上面job 13456097），结果出来才能真正开始跑消融。

## 2026-10-26 三个job的sacct结果：吞吐探测成功，另外两个失败（原因待查）

| Job | 内容 | 结果 |
|---|---|---|
| `13456097` | 吞吐探测（`--limit 100 --max-steps 10`） | ✅ COMPLETED，真实耗时数据已拿到 |
| `13455678` | 组合实验（first-search+final-answer） | ❌ FAILED，00:03:47，真实报错原因未知（日志被截断，只看到pip安装输出） |
| `13456226` | R10混合检索推理对比 | ❌ FAILED，仅00:00:01，ExitCode 0:53（像是SLURM层面问题，不像脚本逻辑中途出错），日志内容从未被完整贴出过 |

**吞吐探测的真实数字**：`rollout_and_scoring`平均每步~11.6秒，`parameter_update`平均每步~1.5秒，单步合计~13秒，显存峰值allocated~21.8GiB/reserved~22.6GiB（跟3B之前的smoke test一致）。据此建议R1-R4共用参考训练预算`--limit 100 --max-steps 100`（≈22分钟一次实验），**这是具体建议，还没跟用户最终确认拍板**。

**两个失败的job都还没查到真实原因**——不是已经确认是代码bug，只是两次贴日志都被消息长度上限截断在看到真正报错之前。下一步明确是：
```bash
tail -100 ~/nova-papers-exp-combined/ablation_13455678.log
cat ~/nova-papers-hybrid-retrieval/hybrid-retrieval_13456226.log
```
拿到这两个的真实内容后才能判断是CARC环境问题还是`run_agent_ablation.py`/`hybrid_retrieval.py`代码本身的问题。

**后续更新**：两个失败最终确认是CARC个人账号磁盘配额超限导致的（根因排查过程见`TRAINING_NOTES.md`），不是代码bug。配额问题解决后，组合实验重新提交为`13467754`，R10混合检索重新提交为`13467421`，R1-R4五个训练消融job（`13467662`~`13467666`）也已提交，全部结果待查。

## 2026-10-25 A的真实rollout reward验证（已用委托数据独立核实）

队友A提交了`scripts/score_real_rollouts.py`+`eval/rollout_scoring/`（commit `9c8e003`）：用**未训练的**Qwen2.5-3B-Instruct，20道train-split问题×G=5条轨迹（100条），采样设置跟训练一致（temperature=1.0），直接调`train_grpo._reward_func`打分——这是在花CARC时间训练之前，先确认reward函数在真实模型输出上表现正常。

**已提交的`summary.md`核心数字**（本会话重新跑`rollouts.jsonl`独立核实过，数字一致）：
- 100条轨迹，mean reward 0.545，mean Answer F1 0.147，mean Evidence F1 0.093
- 结束原因：answered 60条（mean reward 0.734）、**repeated_format_error 33条（mean reward 0.267）**、max_rounds 7条（mean reward 0.229）
- Sanity check：答对的（Answer F1≥0.5）mean reward 1.751，答错的0.506，没答出来的0.260——分层清晰，印证了之前修的`_extract_answer`那个bug（格式错误的轨迹不会再被误判成答对）在真实数据上确实生效
- 20组题里只有1组5条轨迹reward零方差（GRPO对19/20的题都有可用训练信号）

**A在微信里额外分享的细分数字**（独立重新计算`rollouts.jsonl`核实，数字基本吻合，小的出入是判断方法不同导致的，不代表数字有误）：
- 共106次`format_error`动作；其中105次（A说100次）是**完全没有任何标签**，不是标签写错，是模型直接裸写一段话
- 其中69次（A说"大多"）紧跟在`<search>`动作之后——模型搜完信息，下一轮该正式作答时却裸写
- 用严格子串匹配，39次（A说"约一半"，口径更宽松）裸写的内容里其实包含标准答案——说明不是答不出来，是不守格式
- 71次有后续轮次的机会里，38次（跟A的数字完全一致）模型在收到格式错误提示后能自己改正

**结论**：reward.py设计本身没问题，但未训练的基座模型有约三分之一的轨迹因为不遵守`<search>/<read>/<answer>`标签协议而被直接终止，其中很大一部分其实已经知道正确答案。这正是R1实验（format奖励消融，job `13467663`）要验证的——格式奖励信号能不能、以及需要多久才能把这个问题训练掉。在R1出结果之前，**不要**去改格式错误的提示词措辞（A提出过这个想法），否则会把"奖励信号的效果"和"提示词改动的效果"这两个变量混在一起，分不清谁的功劳。

## 2026-10-26 新增：训练后checkpoint的格式错误率检查工具

`scripts/carc_check_format_rate.sh`（commit `ef5d5bc`）：用vLLM的`--enable-lora --lora-modules`方式把训练产出的LoRA adapter serve起来（不需要先合并权重），然后把A上面那个`score_real_rollouts.py`原样指过去（只改`--model`参数为adapter注册名），复用同一套统计口径，直接对比训练前后的格式错误率，不用等A另外跑Answer F1评估。**还没在真实GPU上验证过跑得通**，job `13468133`（对`checkpoints/ref`，即参考配置训练job `13467662`的产出）是第一次验证，依赖`13467662`先跑完，两者之间没设置SLURM依赖，有一次性的竞态风险（先跑到会因为checkpoint还不存在而失败，重新提交一次即可）。

## 2026-10-27 R1-R4 + ref五个训练job全部完成；R10混合检索、组合实验、ref格式检查三个评估job也全部完成（已核实日志，非只看sacct状态）

**先修的一个假阳性**：`sacct`把`13467662`~`13467666`（ref+R1-R4）全部标成`FAILED`，但读实际训练日志发现5个都**完整跑完了既定步数**，崩溃发生在训练结束*之后*的`summarize_training_metrics.py`收尾步骤——根因是`scripts/carc_train_smoke.sh`收尾那一行硬编码了`checkpoints/grpo-smoke-${SLURM_JOB_ID}`路径，没有跟着这5个job实际用的`--output-dir`覆盖值（`checkpoints/ref`/`r1-format`/`r2-evidence`/`r3-g4`/`r4-limit1000`）走，找错路径导致`FileNotFoundError`。**训练和checkpoint保存都没问题**，已修好这个脚本（改成跟`TRAIN_ARGS`里最后一次出现的`--output-dir`走），还没在CARC上重新跑验证这个修复本身。详细诊断过程、修复后的耗时/显存结果表见`TRAINING_NOTES.md`"2026-10-27"一节。

**ref checkpoint真实rollout检查结果**（`13468133`，对比A的未训练基线`eval/rollout_scoring/summary.md`）：

| 指标 | 未训练基线 | 训练后(ref) | 变化 |
|---|---|---|---|
| mean reward | 0.545 | 0.601 | +0.056 |
| mean Answer F1 | 0.147 | 0.177 | +0.030 |
| mean Evidence F1 | 0.093 | 0.110 | +0.017 |
| repeated_format_error | 33/100 | 25/100 | -8 |
| unanswerable类型Answer F1 | 0.200 | 0.540 | 大幅提升 |

训练确实有效（全面正向，不只是格式错误率），但只有20题×G=5单seed，按消融计划自己的规矩，这还只是积极的初步信号，不是能当真的结论。**R1-R4四组消融还没做这一步真实rollout检查**——训练日志里的reward均值因为权重不同不可比，不能拿来回答"去掉format/evidence奖励分别会让哪个指标掉下去"这个消融本来要问的问题，下一步要把同一个检查脚本分别指向`checkpoints/r1-format`/`r2-evidence`/`r3-g4`/`r4-limit1000`。

**R10混合检索**（`13467421`，BM25 vs BM25+向量+RRF，各40题）：Evidence F1从0.160提升到0.214，但平均耗时从6.6秒/题暴涨到351.1秒/题（53倍），现阶段不适合直接接入demo。

**组合实验**（`13467754`，first-search强制+轮数耗尽强制作答叠加，各40题）：Answer F1从0.192提升到0.222，Evidence F1从0.158提升到0.175，平均耗时只多0.7秒/题——目前性价比最好的一项改动，**已验证有效，列为生产`agent_loop.py`的候选设计**，但暂不改代码：一是仍只有单次40题结果，不满足消融计划自己定的"≥3个seed复验"门槛；二是`score_real_rollouts.py`（R1-R4接下来要用来做真实rollout检查的脚本）直接调用`backend.agent_loop.run_group`，现在改`agent_loop.py`默认行为会让R1-R4接下来测出的结果跟已经记录的ref基线（25/100格式错误率等）不再是同一套评测条件，混入"agent_loop行为变了"这个新变量。**决定（2026-10-27，用户确认）**：先只记录为候选设计，等R1-R4真实效果检查做完、且组合实验本身多测≥2个seed确认稳定之后，再考虑合并进`agent_loop.py`。

**完整答题质量评估（Answer F1/Evidence F1）尚未打通**：按最新理清的分工，这部分更适合A用她现成的`run_baseline.py`指向训练后的checkpoint来测，不是B重新发明一套评估脚本；B的职责到"让checkpoint能被serve起来给A用"为止。

## 2026-10-27（续）两处方法论问题修好并提交新job；组合实验的统计显著性缺口量化出来了

**R1-R4的真实rollout检查补了一组held-out版本**：`score_real_rollouts.py`本来就有`--split`参数（默认`train`，跟GRPO训练同一个池子），`carc_check_format_rate.sh`加了`[split]`可选参数后，新提交了5个job在validation split（1005题，训练/选checkpoint全程没碰过）上复测ref+R1-R4：`13500255`(ref)/`13500256`(r1-format)/`13500257`(r2-evidence)/`13500258`(r3-g4)/`13500259`(r4-limit1000)，结果未知。跟原本train-split的`13468133`+`13499835`~`13499838`合起来，后续能同时看train-split和held-out两套数字是否一致。

**组合实验换成真随机采样复验**：`carc_eval_agent_ablation.sh`里`--temperature 0`是硬编码的贪婪解码，对固定40题换seed重跑结果不会变——这次加了`[temperature] [seed]`可选参数，提交了两个`temperature=1.0`（匹配GRPOConfig训练时的采样条件）的复验job：`13500267`(seed=601)、`13500268`(seed=602)，结果未知。

**组合实验的统计显著性缺口，用真实数据算出来了，不是估的**：拿`13467754`那组40题真实配对数据（按`question_id`对齐算Answer F1差值）算出`mean_diff=0.0297`、`std_diff=0.2209`，代入标准配对检验的样本量公式（95%置信度、80%把握），结果**需要约436题**才能把这个+0.03的提升跟噪声分开——40题这个样本量下，效应量比统计噪声还小，不能当结论用。

**为此新增的基建（已在本地测过，还没上CARC跑）**：
- `scripts/make_held_out_sample.py`：从QASPER test split（1451题，训练和checkpoint选择全程没碰过）按`score_real_rollouts.usable()`同一套筛选规则抽样，本地跑出480题（`free_form`43+`unanswerable`79+`yes_no`108全部可用数量，`extractive`从487个里抽250个凑够480），高于436的门槛。
- `carc_eval_agent_ablation.sh`加了`[samples-file]`和`[workers]`两个可选参数（默认值不变，向后兼容），去掉了硬编码的"必须是40题"断言。
- 下一步：把这两处脚本改动同步到CARC worktree，跑`python -m scripts.make_held_out_sample`生成480题文件，再提交`sbatch scripts/carc_eval_agent_ablation.sh combined 0 42 eval/sample_questions_test500.jsonl 8`（跟`13467754`保持`temperature=0`/`seed=42`一致，只变样本量这一个变量）。

## 2026-10-28 R1-R4真实rollout检查结果到手（train split）；validation split那一批第一次提交就踩了坑

**R1-R4 + ref的train-split真实rollout检查结果**（20题×G=5，temperature=1.0，seed=599，100 rollouts，job `13499835`~`13499838`+`13500255`）：

| | mean reward | Answer F1 | Evidence F1 | mean rounds | answered | repeated_format_error | max_rounds |
|---|---|---|---|---|---|---|---|
| ref | 0.604 | 0.197 | 0.088 | 3.06 | 59 | 31 | 10 |
| r1-format（format权重=0） | 0.593 | 0.169 | 0.142 | 3.00 | 57 | 34 | 9 |
| r2-evidence（evidence权重=0） | 0.628 | 0.202 | 0.095 | 3.14 | 69 | 25 | 6 |
| r3-g4（group size 2→4） | **0.715** | **0.237** | 0.133 | 2.91 | 66 | 29 | 5 |
| r4-limit1000（训练题100→1000，步数不变） | 0.571 | 0.170 | 0.116 | 3.11 | 53 | 32 | **15** |

（这组数字跟上面`13468133`测的ref基线`0.601`/`0.177`/`0.110`不完全一样，是因为`13468133`测的是train split前20题的旧抽样口径，这次`13500255`是同一套`score_real_rollouts.py --split train`重新跑的，数字上下浮动在这个样本量下是正常噪声，不代表ref本身变了。）

**初步解读（仅train split，模型训练时见过这些题，不是最终结论）**：
- **r3-g4全面领先**：reward/Answer F1/Evidence F1三项都明显高于ref，max_rounds超时最少——group size从2加到4给出更稳定的组内相对优势估计，目前唯一一个"全指标一致变好"的改动，优先级最高。
- **r4-limit1000全面落后**，尤其max_rounds从10暴涨到15——支持"训练题变多但步数不变会稀释每题学习量"的解释，不支持"单纯扩数据池"。
- **r2-evidence反直觉没有变差，部分指标反而更好**（format_error全场最低，answered最多）——不支持"去掉证据奖励会让模型靠瞎蒙答对但引错证据"这个假设，但可能是train-split上的过拟合假象，必须等validation split确认。
- **r1-format是混合信号**：Answer F1降但format_error反而也升、Evidence F1却涨——不是干净的"去掉约束就变差"的故事，暂不下结论。

**validation split那一批的提交出了问题**：`13500255`(ref)和`13500256`(r1-format)虽然在`sacct`里显示`COMPLETED exit 0:0`，但实际生成的文件是`eval/rollout_scoring-ref/summary.md`和`eval/rollout_scoring-r1-format/summary.md`（没有`-validation`后缀），说明提交时第3个参数（split）没有真正传上，等于又跑了一遍train split，重复了`13500255`本应验证的东西，**没有产生任何validation split的数据**。已撤销尚未开始跑的`13500257`/`13500258`/`13500259`，需要重新提交全部5个，且要先确认`cd`到了正确的工作目录（`~/nova-papers-rl-ablation`）再`sbatch`——之前在`~`下直接`sbatch`会报`Unable to open file`。**教训**：`sacct`的`COMPLETED exit 0:0`只能说明脚本没有崩溃，不能说明测的是预期的那个split/参数组合；提交后必须用`grep "^Done. Compare" format-check_<jobid>.log`读脚本自己打印的真实输出路径来确认。

**结论（暂定，等validation split确认后定案）**：r3-g4和r4-limit1000的效应量足够大且方向一致，大概率是真信号；r1-format和r2-evidence的效应较小或混合，必须等validation split结果排除train-split过拟合的可能才能用来决定reward权重。

## 2026-10-28（续）四条实验线同时在CARC排队；新增R5推理侧top-k消融代码

截至此时四个job都已正确提交、排队中、结果未知：

- `13534449`~`13534453`：ref+R1-R4真实rollout检查，validation split（这次参数真的带上了，不是上面那次误跑train split的重复）。
- `13500267`、`13500268`：组合实验temperature=1.0真随机采样复验（seed 601/602）。
- `13534856`：组合实验480题统计显著性确认（test split）。第一次提交（`13534505`）是在CARC worktree还处于detached HEAD、`git pull`失败、新脚本和480题样本文件都不存在的情况下交的，已`scancel`；用`git checkout origin/main`正确同步后重新生成样本文件、重新提交，这次有效。
- `13535156`：新增的R5推理侧top-k消融，第一次提交。

**R5（检索top-k消融）新增代码（commit `8bbf323`）**：`backend/qasper_corpus.py`的`QasperCorpus`、`backend/hybrid_retrieval.py`的`HybridQasperCorpus`都新增了`search_limit`构造参数（默认3，向后兼容），`search()`不传`limit`时改为跟随实例的`search_limit`，这样`agent_loop.py`里`corpus.search(paper_id, action.content)`这种不显式传`limit`的调用会自动跟着corpus配置走，不用改`agent_loop.py`本身。`scripts/run_baseline.py`加了`--search-limit`CLI参数并记录进`summary.md`。新脚本`scripts/carc_eval_search_limit.sh`复用`carc_check_format_rate.sh`的vLLM+LoRA adapter起服务方式，对同一个checkpoint分别跑`search-limit=1/3/5`三次`run_baseline.py --modes agent`，汇总成`comparison.json`。

**这是R5原计划的"推理侧简化版"，不是训练侧版本**：原计划是"训练侧改变rollout检索数量，固定推理top-k=3隔离变量"，需要对每个k值重新跑一次完整GRPO训练，成本高；现在这版只是在已经训练好的`ref` checkpoint上切换推理时的top-k，成本低很多，但只能回答"已训练模型对检索宽度敏不敏感"，回答不了"训练时该用多大top-k"这个更贵的问题。如果这版结果有明显信号，再决定要不要做训练侧版本。

## 2026-10-29 新发现一类坑：CARC worktree本地脚本过期不会被`git status`查出来，导致两批"已完成"的job其实都无效

**现象**：`13534449`~`13534453`（R1-R4 validation split第二次提交）和`13500267`/`13500268`（组合实验temperature=1.0复验）都在`sacct`里显示`COMPLETED exit 0:0`，但结果都不对：

- `13534449`（ref的validation split检查）的log打印`Done. Compare eval/rollout_scoring-ref/summary.md`——没有`-validation`后缀，说明实际跑的还是train split。
- `13500267`/`13500268`（本该是temperature=1.0的复验）的`comparison.json`里`control`/`treatment`的`answer_f1`/`evidence_f1`跟最早的`13467754`（temperature=0，seed=42）精确到小数点后14位完全相同——不可能是真的temperature=1.0跑出来的（那样会有随机性）。

**根因**：这两批job分别是从`~/nova-papers-rl-ablation`和`~/nova-papers-exp-combined`提交的，提交当时这两个worktree本地的`scripts/carc_check_format_rate.sh`/`scripts/carc_eval_agent_ablation.sh`都是本地旧版本（前者相对这个worktree当时的HEAD`f0bafc4`——比最早写这个脚本的commit`ef5d5bc`还早——是"新增"状态，说明从来没同步过任何更新；后者是没有`[temperature][seed]`参数支持的旧版本）。旧脚本不认新加的命令行参数，传了也被忽略，所以等于又重跑了一次旧配置。脚本自己的`git status --porcelain --untracked-files=no`检查只能查出"相对这个worktree自己的本地HEAD有没有未commit的改动"，查不出"这个worktree的HEAD本身是不是落后于origin/main"——这就是为什么两批job的sacct都显示干净的`COMPLETED exit 0:0`，检查形同虚设。

**修复**：用`git checkout origin/main`把两个worktree都同步到最新commit（`nova-papers-rl-ablation`→`8bbf323`，`nova-papers-exp-combined`→`eceb406`），重新提交全部7个job（5个validation split + 2个temperature=1.0复验）。

**新教训，写进流程**：以后在任何CARC worktree里提交job之前，不管看起来要不要，都先`git checkout origin/main`一次，不能假设"之前同步过就一直是最新的"。这是本项目第三次因为"脚本/参数没真正生效"而白跑job（第一次是忘传`validation`参数本身，第二次是`~`目录下sbatch找不到文件，这次是worktree过期），说明`sacct`的`COMPLETED exit 0:0`永远不能单独作为"这次测的是我以为的配置"的证据，必须配合读脚本自己打印的实际路径/配置来确认。

## 2026-10-29 团队沟通：A独立做的提示词对照测试——初步记为"跟R1互相印证"，重新核对后发现这个连接站不住，已更正

**来源**：队友A（梁熙悦）在团队沟通中口头汇报，不是走本项目追踪的CARC job（没有job ID，没有原始数字），记录的是她转述的结论，严谨度低于本文档其他有job ID支撑的条目，仅作为参考，不能单独当结论用。

**A的测试**：跑了一次"改提示词前后对比"的冒烟测试流程（改的是提示词措辞/格式相关的部分，不是本项目的reward权重）。她汇报的结果：
- RAG基本符合预期，没有意外。
- 之前猜测"改提示词格式"可能会提分，但实测下来：**因格式错误被终止的次数确实减少了，但最终答案质量（answer）跟改之前差不多，没有明显提升**。
- A的结论：换提示词不一定能直接提分，可能得找别的方向；如果真要换提示词，工作量会比较大，决定先搁置，以后再看。

**最初的错误连接（已更正）**：第一版这里写的是"A的结果跟R1(format reward=0)互相印证，格式和答案质量没有强耦合，不支持投入精力"。用户追问后重新核对发现这个连接是错的：R1的实际数据是reward、Answer F1都比ref差（Answer F1降14%），format_error也确实略微往未训练基线方向回弹（31→34）——按`TRAINING_NOTES.md`"R1-R4结果解读表"自己定的标准，这组数据其实更接近"**格式奖励必要，应保留**"这一边，不是"格式奖励多余"。之前说"互相印证格式没用"是把两个不是同一个问题的实验混成了一个结论。

**更准确的对照关系**：A测的是"提示词层面让格式更合规，会不会顺带让内容也变好"——她的答案是不会，即**格式达标本身不保证内容质量**。R1测的是"去掉训练时的格式reward这个信号，整体训练会不会变差"——结果是会（Answer F1、reward都降了），即使format_error这个表面症状没有大幅改善。这两件事不矛盾，但也不是同一个结论：合起来看更像是提示"格式reward在训练过程里起作用的机制，可能不是单纯体现在'降低格式错误率'这个表面指标上，而是通过别的路径（比如提供更容易学到、能稳定训练的信号）间接帮助了整体学习"——这是一个需要更多证据才能确认的假说，不是现在就能下的结论，仍然要等R1的validation split结果。

## 2026-11-02 四条实验线全部跑完；R1-R4的结论被证明不可信（三次重测r3-g4波动一倍）

13个job全部`COMPLETED`：R1-R4 train split干净重跑（`13634549`~`13634552`）、R1-R4 validation split（`13618776`/`13633787`~`13633790`）、R5检索top-k消融（`13633791`）、组合实验temperature=1.0复验（`13633792`/`13633793`）、组合实验480题确认（`13633796`）。

### R1-R4 train split"干净重跑"结果（seed599路径，2026-11-01跑完）

| | mean reward | Answer F1 | Evidence F1 | answered | format_error |
|---|---|---|---|---|---|
| ref | 0.620 | 0.198 | 0.097 | 66 | 25 |
| r1-format | 0.647 | 0.226 | 0.083 | 58 | 34 |
| r2-evidence | 0.626 | 0.196 | 0.103 | 60 | 32 |
| r3-g4 | 0.713 | 0.258 | 0.107 | 68 | 25 |

### R1-R4 validation split结果（2026-11-01跑完）

| | mean reward | Answer F1 | Evidence F1 | answered |
|---|---|---|---|---|
| ref | 0.676 | 0.193 | 0.195 | 54 |
| r1-format | 0.601 | 0.180 | 0.162 | 46 |
| r2-evidence | 0.698 | **0.216** | 0.193 | 52 |
| r3-g4 | 0.657 | 0.204 | 0.176 | 49 |
| r4-limit1000 | 0.651 | 0.190 | 0.168 | 57 |

### 关键发现：r3-g4的"明显领先"是噪声，不是真实效果

把同一个r3-g4 checkpoint三次在train split上测出的Answer F1放一起：第1次（已丢失的原始数据）**0.237**，第2次（被`13534452`意外覆盖后测到的）**0.1252**，第3次（这次`13634552`干净重跑）**0.258**——波动幅度接近翻倍。同期ref自己三次测（0.197/0.2078/0.198）相对稳定得多。更关键的是：提交`13634549`~`13634552`这批job时，`--seed`没真正传给vLLM生成这个bug（`backend/vllm_client.py`，commit `3d7c43b`）还没修好，所以这次"干净重跑"本质上还是未加真随机种子约束的又一次独立随机抽样，不比前两次更可信。

**validation split结果进一步推翻了"r3-g4最好"的判断**：Answer F1最高的是r2-evidence（0.216），r3-g4只有0.204，排在中间，五个配置的validation split结果全部挤在0.180~0.216这个窄区间内。

**结论**：n=20这个样本量下的测量噪声，大到足以盖过R1-R4之间的真实效应差异。之前"r3-g4应作为新默认训练配置"这个判断不能再用。下一步需要在`3d7c43b`这个seed修复实际生效的情况下重新测（CARC worktree需要先`git checkout origin/main`同步到这次commit之后），而且大概率还需要加大样本量（更大的G或更大的n）才能把真实效应从噪声里分离出来——这正是TRAINING_NOTES.md"下一轮调参计划"优先级0已经在推进的方向。

### R5（检索top-k消融，推理侧）结果——单调趋势，比单点对比更可信，但仍是单次n=40，未算显著性

| search-limit | Answer F1 | Evidence F1 | answered/40 |
|---|---|---|---|
| k=1 | **0.184** | 0.133 | 30 |
| k=3 | 0.164 | 0.168 | 23 |
| k=5 | 0.145 | **0.233** | 33 |

Answer F1随k增大单调下降，Evidence F1随k增大单调上升——检索段落越多，"抓到对的证据"概率越高（符合直觉），但答案准确率反而变差，可能是段落变多后干扰了模型判断。三个点方向一致是个积极信号，但未排除噪声，未算统计显著性。

### 组合实验temperature=1.0复验——seed601数据可信，seed602数据因job ID笔误待重查

`13633792`（seed=601）：control Answer F1=0.2236，treatment=0.2285，差异仅**+0.0048**，远小于原始temperature=0那次（13467754）的+0.03。`13633793`（seed=602，2026-11-02用正确job ID重新查证）：control Answer F1=0.19294/Evidence F1=0.225，treatment Answer F1=0.18954/Evidence F1=0.13333，差异为**-0.0034（treatment反而更差）**，extra_answer_attempts=8。两次temperature=1.0真随机复验一正一负、都接近0，跟原始temperature=0那次的+0.03完全对不上——这个改动在真随机采样下的效应量很不稳定。

### 组合实验480题统计显著性确认（`13633796`）——配对t检验已算出：不显著

control Answer F1=0.1916，treatment=0.2123，差异**+0.0207**——比原始40题那次（+0.0297）更小。用`control`/`treatment`各自的`agent.jsonl`按`question_id`配对、算Answer F1差值的配对t检验（2026-11-02实算，非估算）：

```
n=480, mean_diff=+0.0206, sample_std=0.3152, t_stat=1.435
```

`|t_stat|=1.435`低于95%置信度双尾检验的1.96门槛，**未达到统计显著**。原先按40题效应量（+0.0297）算出的436题门槛，是针对那个效应量算的；实际480题测出来的效应量更小（+0.0206）、标准差更大（0.3152，高于原估的0.2209），导致即使样本量达标也还是不显著。treatment臂的`extra_answer_attempts`达到128/480（约27%），说明"轮数耗尽强制作答"这个机制在更大、更多样的480题样本上触发频率明显高于原始40题样本，可能是效应量被稀释的一个原因。

**结论（2026-11-02）**：组合实验方向上仍然偏正，但目前拿到的最强证据（480题配对t检验）没有达到统计显著，且两次temperature=1.0复验一正一负——维持"暂不并入`agent_loop.py`生产默认行为"的决定，不是否定这个改动，是还没有达到能下结论的证据强度。

## 2026-11-03 R5确认（480题）结果：方向与40题版本一致，但是取舍而非"没有增益"

把R5（检索top-k消融）从40题放大到480题重测（`13672705`，`checkpoints/ref`在k=1/3/5分别跑一遍）：

| search-limit | Answer F1 | Evidence F1 | answered/480 |
|---|---|---|---|
| k=1 | **0.2007** | 0.2089 | 364 |
| k=3（当前默认） | 0.1967 | 0.2410 | 330 |
| k=5 | 0.1786 | **0.2498** | 338 |

跟40题那次（`13633791`）方向完全一致：Answer F1随k增大单调下降，Evidence F1随k增大单调上升，480题样本量下再次确认不是噪声。三个k的`latency_s`几乎相等（12.7~12.9秒），跟R10不同，这里**改k值没有延迟代价**。

**结论**：这不是"改了没有增益"（跟R10不是同一种情况——R10是质量确实提升但延迟代价过大，明确不该改）。R5是一个真实的指标间取舍：没有哪个k在Answer F1和Evidence F1上同时占优，k=1偏向答案准确率，k=5偏向证据召回。要不要把默认值从k=3换掉，取决于产品更看重哪个指标，不是纯统计能回答的问题。**当前决定（2026-11-03，用户确认）**：k=3作为两个指标之间比较均衡的折中，暂时保留为默认值——不是因为它在某个指标上最优，而是没有明确理由往某一个极端切换。此判断尚未对k=1 vs k=3的逐题差异做配对显著性检验（目前只有聚合后的`comparison.json`，没有按`question_id`对齐的原始数据）；如果后续产品方向明确要优先哪个指标，应先补这一步再改默认值。

## 当前排队/进行中的实验（2026-11-03）

训练数据/步数放大、learning-rate/beta/group size/evidence权重调参（优先级1-5）、R1-R3决定性复测、R5训练侧、R10训练侧、组合实验1839题确认，全部还在CARC排队或运行中，尚无结果：

| 实验 | Job ID | 状态 |
|---|---|---|
| R1决定性复测（zero-format-reward，320题） | `13708657` | 排队中 |
| R2决定性复测·ref基线（320题） | `13708659` | 排队中 |
| R2决定性复测·r2-evidence（320题） | `13708660` | 排队中 |
| R3决定性复测（g4变体，320题） | `13708661` | 排队中 |
| P1训练（数据+步数各放大到1000） | `13708663` | 排队中 |
| P2训练（group size=6） | `13708662` | 排队中 |
| P2b训练（group size=8，优先级2收尾） | `13708736` | 排队中 |
| P3效果评估（learning-rate=1e-5） | `13708682` | 排队中 |
| P4效果评估（beta=0.01） | `13708683` | 排队中 |
| P5训练（evidence权重=0.2，优先级5） | `13708740` | 排队中 |
| P5训练（evidence权重=1.0，优先级5） | `13708741` | 排队中 |
| R5训练侧（search-limit=1，推理侧固定3评估） | 待提交 | 代码已推送（`1fc829c`） |
| R5训练侧（search-limit=5，推理侧固定3评估） | 待提交 | 代码已推送（`1fc829c`） |
| R10训练侧（hybrid retriever接入GRPO rollout） | `13708664` | 排队中 |
| 组合实验1839题确认 | `13679161` | 排队中 |

R6（检索token loss mask消融）已正式关闭，不做（详见`TRAINING_NOTES.md`）。

**全量训练（QASPER train split全部2593题跑满一个epoch）还没有安排**：先等P1（数据/步数放大到1000，10倍于原始配置）的效果评估结果出来，确认"放大数据+步数"这个方向确实有收益之后，再决定是否值得投入全量规模——按P3/P4同配置（`--num-generations`默认值2）实测的每步耗时换算，全量大约需要8-9小时GPU时间，需要用`sbatch --time=X`显式覆盖脚本默认的2小时上限（P1当时用`--time=14:00:00`已验证分区接受显式覆盖，实际允许的最大时长要在CARC上用`scontrol show partition gpu | grep -i MaxTime`确认）。

**新发现的工程优化点（2026-11-03，还没验证）**：R10混合检索53倍延迟（6.6秒→351.1秒/题）的可疑主因找到了——`SentenceTransformerEmbedder`一直硬编码`device="cpu"`，即使评估本身已经分配了GPU节点，`bge-m3`向量模型也完全跑在CPU上。已改成可配置（`scripts/run_hybrid_retrieval.py`读`EMBEDDER_DEVICE`环境变量，默认仍是`cpu`保持向后兼容，不默认改行为），但**还没在CARC上实际测过`EMBEDDER_DEVICE=cuda`会不会跟vLLM的`--gpu-memory-utilization 0.80`抢显存导致OOM**——这是下一步可以验证的具体优化方向，不是"已经没有工程可优化的点了"。

## 2026-11-05 组合实验1839题决定性配对检验：Answer F1显著，已合并进生产`agent_loop.py`

用`scripts/paired_ttest_agent.py`（新写的配对检验脚本，按`question_id`对齐`control`/`treatment`各自的`agent.jsonl`）对`13679161`（1839题，温度=0，跟原始40题/480题同一套贪婪解码方法论）算出：

```
metric=answer_f1 n=1839 mean_diff=+0.0234 sample_std=0.3570 t_stat=2.811   -> SIGNIFICANT
metric=evidence_f1 n=1839 mean_diff=+0.0074 sample_std=0.2604 t_stat=1.213 -> NOT significant
```

`|t_stat|=2.811`超过95%置信度双尾检验的1.96门槛，**Answer F1这个主指标首次达到统计显著**。此前两次temperature=1.0真随机复验（seed601: +0.0048，seed602: **-0.0034**）看起来自相矛盾，但复核后那只是n=40样本量本来就测不出这个量级效应的正常表现（功效不足，不是真矛盾）——1839题是专门按480题实测的效应量/标准差反算出来、为了测准这个效应而设计的决定性样本，证据强度明显更高。

**决定（2026-11-05，用户确认）：合并进生产`agent_loop.py`**，不再只是"候选设计"。实现（`backend/agent_loop.py`的`run_episode`）：
- 每条轨迹的**第一次**`<search>`，不管模型自己想搜什么，都强制改成原始问题文本（之后的搜索不受影响）。
- 轮数耗尽时不再直接判定`max_rounds`失败，改成追加一轮强制作答（`FORCE_ANSWER_INSTRUCTION`），模型给出有效`<answer>`则记`answered`，否则记新的`forced_answer_invalid`。

**范围说明：这次只改了推理侧**，`backend/token_rollout.py`里GRPO训练用的`run_token_episode`是完全独立的一套token级实现，没有改动——组合实验当初验证的是"未训练基础模型在推理时"的行为，没有测过"训练rollout也这样做"会怎样，之后如果想让训练也用上这两个机制，需要单独做消融验证，不能直接搬。

**副作用**：`scripts/run_agent_ablation.py`（及`carc_eval_agent_ablation.sh`）的`first-search`/`final-answer`/`combined`三种实验类型现在全部**结构性失效**——它们本来靠在`run_episode`外面包一层`SearchProxy`+事后强制作答来实现"control vs treatment"对照，现在这两个效应已经被`run_episode`无条件应用，不再区分experiment/arm，这层对照逻辑已经测不出任何差异了（`tests/test_agent_ablation.py`已更新，保留测试文件但注释说明这一点，不代表这个脚本还能用来测出新东西）。这个脚本已经完成了它的历史任务（撑起了从40题到1839题的整条验证链路），但目前的三个实验类型不建议再用它重测。

**顺带修的一个asyncio陷阱（`backend/main.py`）**：改完`run_episode`后，`tests/test_main.py`的max_rounds测试一度**真的卡死**（不是变慢，是hang）——根因是`StopIteration`从worker线程传到`asyncio.to_thread`包的`Task`边界时，`asyncio.Future.set_exception()`拒绝接收裸的`StopIteration`（CPython故意设计，防止跟generator协议混淆），导致`await task`永远等不到结果，`except Exception`完全走不到。修法：在跨线程边界之前把`StopIteration`转成`RuntimeError`再抛出去。这不是这次改动引入的新问题，是一直存在的潜在脆弱点，这次因为新增了一次模型调用才被测试意外暴露出来。

## 2026-11-05（续）R1-R4+P3/P4决定性配对检验：只有R1显著，其余四项均不采纳

用`paired_ttest.py`对`eval/rollout_scoring-*-validation-seed599/rollouts.jsonl`（302题，vs `ref`基线）逐项算配对t检验，Answer F1和Evidence F1都测：

| 实验 | Answer F1 (mean_diff, t_stat) | Evidence F1 (mean_diff, t_stat) | 结论 |
|---|---|---|---|
| R1(format=0) | +0.0051, t=0.257（不显著） | **-0.0317, t=-2.274（显著更差）** | **不采纳，格式奖励必须保留**——去掉后Evidence F1显著下降，跟R1本来想验证的方向（"格式奖励是否多余"）相反 |
| R2(evidence=0) | +0.0021, t=0.109（不显著） | -0.0137, t=-0.966（不显著） | 不采纳，无显著效果 |
| R3(G=4) | +0.0131, t=0.594（不显著） | -0.0128, t=-0.840（不显著） | 不采纳，无显著效果 |
| P3(lr=1e-5) | -0.0172, t=-0.846（不显著） | -0.0216, t=-1.447（不显著） | 不采纳，无显著效果 |
| P4(beta=0.01) | +0.0182, t=0.930（不显著） | -0.0264, t=-1.886（接近但未过1.96门槛） | 不采纳，无显著效果 |

**重要澄清**：R2/R3/P3/P4的"不采纳"决定是确定的（按预先定好的`|t|≥1.96`门槛，不显著就不采纳），但"不显著"不等于"验证变差了"——只是没有证据证明它们比`ref`默认配置更好（也没有证据证明更差），测量噪声下真实效应可能确实很小或为零。只有R1是唯一测出统计显著效应的一项，而且是负向的。

**最终结论**：这一整轮（R1-R4原始开关式消融 + 优先级1-5连续取值调参）只验证出一条可以写进报告的确定性发现——**格式奖励对Evidence F1有必要性，不能去掉**。其余调参方向（evidence权重、group size、learning rate、beta/KL）在当前样本量下均未发现显著收益，默认配置（`format=0.2, action=0.3, faithfulness=1.0, correctness=1.5, evidence=0.5, lr=5e-6, beta=0.0, G=2`）维持不变。

## 2026-11-05（续）R7（7B）结果到了，但还不能下"RL训练对7B有效"的结论

队友训练的`r7-7b`checkpoint（302题，validation split，G=5，seed=599，跟其余所有checkpoint同一套评测协议）：

| 指标 | ref(3B) | r7-7b(7B) | 差异 |
|---|---|---|---|
| mean reward | 0.606 | 0.830 | +0.224 |
| Answer F1 | 0.163 | 0.316 | 几乎翻倍 |
| Evidence F1 | 0.174 | 0.177 | 基本没变 |
| answered比例 | 898/1510(59%) | 1480/1510(98%) | 大幅提升 |
| 平均轮数 | 3.26 | 2.74 | 更少 |
| 平均耗时/题 | 15.5秒 | 3.3秒 | 快4.7倍（存疑，见下） |
| zero-variance组 | 295/302 | **301/302** | **更差** |

**两个关键保留意见，数字好看不代表结论已经成立**：

1. **zero-variance组几乎100%(301/302)**：几乎每组5条轨迹的reward完全一样，GRPO训练时基本没有学习信号。更可能的解释是"7B底子太强，在当前reward设计/数据规模下奖励容易饱和，GRPO学不到什么"，而不是"RL训练让7B变强"——这是两个不同的结论。
2. **没有"7B训练前"的基线对照**：现在只能证明"训练后的7B远超训练后的3B"，无法拆分出这个提升里有多少来自RL训练本身、多少纯粹是参数量更大。平均耗时4.7倍的差异（更大的模型反而快很多，平均轮数只少16%，不足以解释这个倍数）也提示评测环境/配置可能跟3B那边不完全一致，需要队友确认。

**决定（2026-11-05，用户确认）**：请队友补一次**未训练7B基础模型**的同协议评测（新脚本`scripts/carc_check_format_rate_base.sh`，见下方交接说明），拿到真正的训练前/后对比后再判断"要不要转向7B"。

## 2026-11-09 未训练7B基线到手：训练前后基本是同一个模型，RL训练对7B没有可验证的提升

队友在commit `919baa4`（跟训练后`r7-7b`评测用的同一版代码）上跑完了`Qwen/Qwen2.5-7B-Instruct`（未训练）的同协议评测（302题，validation split，G=5，seed=599）：

| 指标 | r7-7b（训练后） | 7B未训练基线 | 差异 |
|---|---|---|---|
| mean reward | 0.830 | 0.855 | 未训练更高 |
| Answer F1 | 0.316 | 0.331 | 未训练更高 |
| Evidence F1 | 0.177 | 0.178 | 几乎打平 |
| answered比例 | 1480/1510 | 1480/1510 | 完全一样 |
| 平均轮数 | 2.74 | 2.73 | 几乎一样 |
| 平均耗时/题 | 3.3秒 | 2.2秒 | 未训练更快 |
| zero-variance组 | 301/302 | 295/302 | 训练后更差 |

未训练基线在每一项指标上都**持平或反超**训练后的checkpoint，不是"没有差异"而是方向错了。结合此前已经记录的保留意见1（训练时301/302组reward零方差，GRPO基本没有学习信号），现在有直接证据支持"7B底子太强、当前reward设计下奖励容易饱和、RL训练学不到东西"这个解释，而不是"RL训练让7B变强"。此前保留意见2（缺少训练前基线）已解决。

**结论**：7B这次RL训练没有带来可验证的提升。两个指标的点差值（Answer F1差0.015、reward差0.025）在302题规模下，参照R1-R4测出的噪声带（±0.02~0.03），大概率都不显著——但方向本身已经不支持"转向7B训练"这个决策，不需要等配对检验的显著性结果来确认方向。严谨的配对检验（按question_id配对两份`rollouts.jsonl`）仍建议补一次，彻底钉死这个结论，但不再是"转向7B"决策的阻塞项。

**决定**：不转向7B作为正式训练基座。3B+目前已验证的改动（first-search强制+forced-answer-on-timeout，已合并进production）仍是当前最佳配置。

## 2026-11-05（续）R10延迟优化测试（`13708919`）FAILED：OOM，不是代码逻辑问题

日志（686行，`tail -100`已覆盖到文件真正结尾）没有任何报错信息，直接断在pip卸载旧`setuptools`之后——这是OOM killer的典型特征（内核直接SIGKILL，进程没机会打印traceback）。根因：`carc_eval_hybrid_retrieval.sh`的`#SBATCH --mem=32G`不够用，因为这次要在同一次`pip install`里现场解析安装`sentence-transformers`（连带scikit-learn/scipy等重依赖）叠加在vllm/torch之上，内存峰值超过32G。R10训练侧那次没撞到这个问题，是因为当时是手动把`sentence-transformers`提前装进复用的`.venv-grpo`，没有挤在同一次sbatch的pip安装步骤里。

**已修复**：`--mem`提到64G（commit `4f808d6`），跟`carc_train_smoke.sh`混合检索路径里已验证够用的配置对齐。`EMBEDDER_DEVICE=cuda`这个改动本身还没被真正测过——这次失败发生在pip安装阶段，根本没跑到vLLM启动/embedder加载那一步。

## 2026-11-07 8个评测job全部COMPLETED，但分成两版代码；P2/P5/R5训练侧三组新对比全部不显著；R10延迟测试第二次FAILED（新bug，非OOM）

### 代码版本confound：8个新完成的job里有一半跑在merge后的新`agent_loop.py`上

排队提交时代码还是旧版，真正执行时（现在）读到的是`agent_loop.py`那次merge（commit `bd83756`，first-search强制 + forced-answer-on-timeout）之后的代码——用`terminated_reason`字段能直接分辨：

- 旧代码（`max_rounds`）：`r1-format`、`r2-evidence`、`r3-g4`、`p3-lr1e5`、`p4-beta01`、`ref`——这批是之前已经做完配对检验的R1-R4/P3/P4，结论不变。
- 新代码（`forced_answer_invalid`）：`p1-data1000-step1000`、`p2-g6`、`p2b-g8`、`p5-ev02`、`p5-ev10`、`r5-train-k1`、`r5-train-k5`、`r10-hybrid`——这8个互相之间可比（同代码版本），但**任何一个都不能跟旧`ref`比**。

`p1-data1000-step1000`的mean Answer F1=0.275（远高于旧ref的0.163）就是这个confound的典型表现：数字里混了"全量数据训练"和"first-search/forced-answer合并"两个效应，拆不开。在同代码版本的`ref`重测结果出来之前，`p1-data1000-step1000`和`r10-hybrid`都只能算初步数字，不下结论。

### P2/P5/R5训练侧三组新对比（新代码内部互相可比）：全部不显著

```
p2-g6 vs p2b-g8（G=6 vs G=8）:      mean_diff=+0.0336  t=1.614  不显著
p5-ev02 vs p5-ev10（evidence权重0.2 vs 1.0）: mean_diff=+0.0100  t=0.473  不显著
r5-train-k1 vs r5-train-k5（训练侧search_limit=1 vs 5）: mean_diff=+0.0051  t=0.231  不显著
```

跟R1-R4/P3/P4一样的结论模式：点估计上G=8、evidence权重1.0、search_limit=5都略占优，但都没跨过`|t|>=1.96`门槛，不采纳为"验证有效"。

### R10延迟测试（`13757193`/`13757194`）第二次FAILED——这次是真正的代码bug，不是OOM

`run_baseline.py`新增的`--search-limit`改动（R5那次加的）让`main()`无条件调用`QasperCorpus(Path(args.corpus), search_limit=search_limit)`；而`run_hybrid_retrieval.py`用来把这个构造调用劫持成`HybridQasperCorpus`的`_hybrid_corpus(directory)`函数签名没同步更新，只接受一个位置参数，导致treatment臂一跑就`TypeError: _hybrid_corpus() got an unexpected keyword argument 'search_limit'`。control臂（纯`run_baseline.py`，未被劫持）跑完了40题（Answer F1=0.247，Evidence F1=0.150，6秒/题），treatment臂没跑。

**已修复**（`scripts/run_hybrid_retrieval.py`）：`_hybrid_corpus`加上`search_limit=None`形参，透传给`HybridQasperCorpus`（其构造函数本来就支持这个参数，只是转发函数没跟上）。需要重新提交这两个R10延迟job才能拿到真正的latency对比数据。

## 2026-11-09 `ref-newcode`（同代码版本基线，job `13819544`）到手：P1全量数据训练显著有效；其余新代码改动全部不显著；R10延迟CUDA修复有效但仍不够快

### P1（`p1-data1000-step1000`）vs `ref-newcode`：全项目第二个真正显著的正向结果

```
metric=answer_f1 n=302 mean_diff=+0.1082 sample_std=0.4027 t_stat=4.668
SIGNIFICANT at |t|>=1.96
```

跟同代码版本的`ref-newcode`配对检验，没有confound，干净。Answer F1从0.167提升到0.275，是除了已经合并进production的"组合效应"（first-search强制+forced-answer-on-timeout）之外，本项目唯一跨过`|t|>=1.96`门槛的正向结果。**这是此前讨论"全量数据训练是否更好"的直接答案：是，而且显著**。

训练命令（job `13708663`，`--time=14:00:00`，实际3h25m跑完；前两次`13678236`/`13678237`没加`--time`覆盖、撞到脚本默认walltime TIMEOUT）：
```bash
sbatch --time=14:00:00 scripts/carc_train_smoke.sh train -- --output-dir checkpoints/p1-data1000-step1000 --limit 1000 --max-steps 1000
```

完整对比表（`ref-newcode` vs `p1-data1000-step1000`，302题validation split，G=5，seed=599）：

| 指标 | ref-newcode | p1-data1000-step1000 | 差异 |
|---|---|---|---|
| mean reward | 0.597 | **0.967** | +0.370 |
| Answer F1 | 0.167 | **0.275** | **+0.108（显著,t=4.668）** |
| Evidence F1 | 0.150 | 0.137 | -0.013 |
| answered比例 | 934/1510(62%) | **1484/1510(98%)** | 大幅提升 |
| 平均轮数 | 3.50 | 2.68 | 更少、更果断 |
| 平均耗时/题 | 13.9秒 | 12.2秒 | 略快 |
| zero-variance组 | 294/302 | 270/302 | 略好，但仍是大多数 |

按题型（p1-data1000-step1000）：

| 题型 | 题数 | mean reward | Answer F1 | zero-variance组 |
|---|---|---|---|---|
| extractive | 150 | 0.877 | 0.193 | 130/150 |
| free_form | 40 | 0.831 | 0.147 | 37/40 |
| yes_no | 52 | 1.008 | 0.316 | 47/52 |
| unanswerable | 60 | 1.248 | 0.528 | 56/60 |

结束原因（p1-data1000-step1000）：answered 1484次（98%，mean reward 0.980）、repeated_format_error 13次（mean reward 0.362）、forced_answer_invalid 13次（mean reward 0.137）——跟ref-newcode的934/490/86相比，格式错误和被强制收尾的比例大幅下降，说明提升主要来自"几乎每次都能答出来"这个行为层面的质变，而不是单纯"答案准一点"；Evidence F1反而略降，提示这次提升跟检索质量无关。

### P2/P5/R5训练侧/R10训练侧 vs `ref-newcode`：全部不显著

```
p2-g6        t=-0.041   不显著
p2b-g8       t=+1.418   不显著
p5-ev02      t=+0.067   不显著
p5-ev10      t=+0.576   不显著
r5-train-k1  t=+0.283   不显著
r5-train-k5  t=+0.491   不显著
r10-hybrid   t=+0.610   不显著
```

跟这些改动彼此互相比时的结论一致（见上方2026-11-07记录），换一个基线也没有改变方向。全部维持"不采纳"。

### R10延迟测试重跑（`13819828`CPU、`13819829`CUDA）：CUDA修复确实大幅降低延迟，但仍比纯BM25慢一个数量级

| | control（纯BM25） | treatment（混合检索） | 倍数 |
|---|---|---|---|
| CPU embedder（`13819828`） | 5.9秒/题 | 396.1秒/题 | ~67x |
| CUDA embedder（`13819829`） | 5.7秒/题 | 68.7秒/题 | ~12x |

`EMBEDDER_DEVICE=cuda`把延迟从396秒砍到69秒（降了约83%），证实了此前"CPU硬编码embedder是R10延迟元凶"的猜测，但即使用GPU，混合检索仍比纯BM25慢12倍。结合`r10-hybrid`本身在Answer F1上也不显著（见上），R10这条方向**最终结论：不采纳**——GPU优化修复了速度问题的大部分，但换不来F1收益，代价仍然划不来。

### 最终决定（2026-11-09）

- **采纳**：P1的全量数据训练配置（data1000/step1000）——唯一验证有效的训练侧改动，建议作为后续正式训练的基座配置。
- **不采纳**：P2（num-generations）、P5（evidence权重连续调节）、R5训练侧（search_limit）、R10（混合检索，训练侧和推理侧、CPU和GPU两版延迟都测过）——全部不显著或代价过高。
- 工程优化方向基本穷尽：R1-R10 + P1-P5全部测完，只有"组合效应"（已合并进production）和"P1全量数据训练"两项验证有效。

### 用P1配方重新训练7B（job `13938706`，PENDING/RUNNING）——补齐R7的公平对比

此前`r7-7b`（训练后）vs 未训练7B基线几乎打平（见2026-11-05节），但`r7-7b`当时的训练配置未知、疑似仍是`--limit 100 --max-steps 100`这种小规模消融量级，跟P1验证有效的全量配方不是同一个起点，不能据此下"7B训练没用"的最终结论。用P1同款配方重新训练7B，补一个公平对照：

```bash
sbatch --time=14:00:00 scripts/carc_train_smoke.sh train -- --model Qwen/Qwen2.5-7B-Instruct --output-dir checkpoints/p1-7b-data1000-step1000 --limit 1000 --max-steps 1000
```

跑完后用同协议（302题validation split，G=5，seed=599）评测，跟`checkpoints/p1-data1000-step1000`做配对检验，才能真正回答"同一个有效训练配方下，3B还是7B更好"。这是目前唯一还在进行的实验；两轮消融计划里列出的其他方向都已经有结论，没有新的计划内待办。

## 2026-11-14 7B（同配方）vs 3B（P1）：显著为正，推翻此前"不转向7B"的结论；分阶段reward：不显著，关闭该方向

两个job都已完成：`13938706`（7B，同P1配方：`--model Qwen/Qwen2.5-7B-Instruct --limit 1000 --max-steps 1000`，耗时3h04m）、`13940592`（3B+`--stage1-steps 200`，耗时3h31m）。评测job `14058155`/`14058156`跑完后，跟`checkpoints/p1-data1000-step1000`做配对检验：

```
# baseline=p1-data1000-step1000(3B), treatment=p1-7b-data1000-step1000(7B)
metric=answer_f1 n=302 mean_diff=+0.0596 sample_std=0.4004 t_stat=2.588
SIGNIFICANT at |t|>=1.96

# baseline=p1-data1000-step1000(3B), treatment=p1-staged-reward(3B+stage1-steps=200)
metric=answer_f1 n=302 mean_diff=-0.0358 sample_std=0.3551 t_stat=-1.751
NOT significant at |t|>=1.96
```

### 7B（同配方）vs 3B（P1）：显著

| 指标 | p1-data1000-step1000（3B） | p1-7b-data1000-step1000（7B） | 差异 |
|---|---|---|---|
| mean reward | 0.967 | 0.887 | -0.080 |
| Answer F1 | 0.275 | **0.334** | **+0.0596（显著，t=2.588）** |
| Evidence F1 | 0.137 | 0.141 | +0.004 |
| answered比例 | 1484/1510（98%） | **1510/1510（100%）** | 格式错误/被强制收尾降到0 |
| 平均轮数 | 2.68 | 2.07 | 更少 |
| 平均耗时/题 | 12.2秒 | 3.7秒 | 明显更快（反直觉，未深究原因，可能与本次job GPU负载/批处理差异有关，不作为决策依据） |
| zero-variance组 | 270/302 | 298/302 | 更高（评测时刻的组内多样性更低，不直接等于训练期间无梯度） |

按题型（3B → 7B）：

| 题型 | 题数 | Answer F1：3B | Answer F1：7B | 差异 |
|---|---|---|---|---|
| extractive | 150 | 0.193 | 0.277 | +0.084 |
| free_form | 40 | 0.147 | 0.202 | +0.055 |
| yes_no | 52 | 0.316 | 0.450 | +0.134 |
| unanswerable | 60 | 0.528 | 0.467 | **-0.061（唯一变差的题型）** |

**结论：显著为正（t=2.588），推翻2026-11-09"不转向7B"的结论。** 当时的判断依据是未经核实训练配置的`r7-7b`（疑似仍是小规模消融量级）跟未训练7B基线几乎打平，不是公平对照。这次用P1验证过的全量配方（data=1000/steps=1000/BM25/search_limit=3，唯一变量是模型规模）严格同协议对照，7B在extractive/free_form/yes_no三类题上全面超过3B，且100%都能走到"answered"（无一次格式错误或被强制收尾），代价是unanswerable题型的识别能力反而下降，以及7B本身更高的显存/算力成本。**采纳**：以后训练优先用7B+P1配方作为新的默认基座配置，3B P1配方降级为次选（历史对比基线仍保留）。

### 分阶段（curriculum）reward vs P1：不显著，关闭该方向

| 指标 | p1-data1000-step1000（P1，无staging） | p1-staged-reward（stage1-steps=200） | 差异 |
|---|---|---|---|
| mean reward | 0.967 | 0.897 | -0.070 |
| Answer F1 | 0.275 | 0.239 | **-0.0358（不显著，t=-1.751）** |
| Evidence F1 | 0.137 | 0.148 | +0.011 |
| answered比例 | 1484/1510（98%） | 1482/1510（98%） | 基本相同 |
| 平均轮数 | 2.68 | 2.80 | 略多 |
| 平均耗时/题 | 12.2秒 | 14.2秒 | 更慢 |
| search动作总数 | — | 2483 | 明显更爱搜索（stage1阶段的retrieval_bonus驱动的行为），但没换来F1提升 |

按题型（P1 → staged-reward）：

| 题型 | 题数 | Answer F1：P1 | Answer F1：staged | 差异 |
|---|---|---|---|---|
| extractive | 150 | 0.193 | 0.194 | +0.001（基本不变） |
| free_form | 40 | 0.147 | 0.109 | -0.038 |
| yes_no | 52 | 0.316 | 0.237 | -0.079 |
| unanswerable | 60 | 0.528 | 0.439 | -0.089 |

**结论：不显著（t=-1.751），且方向是负的——不是"略好但没过门槛"，是全面持平或变差。** 按计划里预先定好的决策规则（只跑一次，显著且为正才采用，否则记录关闭，不做二次尝试），**不采纳**，此方向到此关闭。stage1阶段鼓励搜索的bootstrap机制确实让模型更爱用`<search>`（2483次），但没有转化成答案质量的提升，反而因为更多轮数拖慢了推理（14.2秒/题 vs 12.2秒/题）。

### 最终决定更新（2026-11-14）

- **采纳并替换默认配方**：7B + P1配方（data1000/step1000/BM25/search_limit=3）。此前"全量数据训练(3B)"的P1结论仍然有效（相对ref-newcode显著），但在同配方下7B显著优于3B，应作为新的首选训练目标，3B版本保留做历史对比/资源受限时的备选。
- **不采纳并关闭**：分阶段（curriculum）reward schedule——唯一一次预先定好功耗的实验显著性未达标且方向为负，不再追加变体或重跑。
- 两轮消融计划（R1-R10、P1-P5）+ 本次7B重训 + 分阶段reward实验，目前已全部有决定性结论，暂无新的计划内待办。

## 2026-11-18 真实Colab网站测试发现引用(citation)UI从未可点击，已定位根因并修复

来源：在Colab上用真实浏览器跑起网站后手动测试（截图记录见本地Codex输出目录，未入库），三次提问都正确选中了目标论文，但其中两次回答下方显示"N passages attached · click a [S1] citation to inspect"，答案文本里却找不到任何可点击的引用标记——点不开原文段落，引用准确性因此无法验证。

**根因（代码确认，不是网络/环境问题）**：

1. `backend/agent_loop.py` 的 `SYSTEM_PROMPT` 从未告诉模型"回答时要怎么引用"——答案规则只说了yes/no、unanswerable、尽量简短，完全没提过引用格式。
2. `backend/main.py` 的 `_sources_for()` 给每个 search/read 工具调用分配一个全新的、跟模型从没见过的编号（`f"S{len(sources)+1}"`，即 S1/S2/...）。
3. 前端 `frontend/src/App.tsx` 的 `Inline()` 只认 `\[S\d+\]` 这个格式的文本才会渲染成可点击按钮。

三者叠在一起：模型只在 `<information>` 块里见过段落标成 `[p_12]` 这种格式（来自 `QasperCorpus._format_passage`），从没见过"S1"这个概念，自然不会在答案里写出 `[S1]`；即便它想引用，顶多会提到 `[p_12]`，但后端分配的编号是S系列、前端认的也是S系列——两边对不上，所以"点击引用"这个功能从一开始就是个不可能触发的死链，跟截图里观察到的现象完全吻合，不是偶发问题。

**修复**（已跑通全部测试，141 passed）：

- `SYSTEM_PROMPT` 新增一句：引用时必须用该段落在信息块里出现过的原始方括号id（如 `[p_12]`），不能编造没见过的id。
- `_sources_for()` 改为按段落实际的 `para_id` 建 citation（用正则 `^\[(p_\d+)\] (.*)$` 从每个工具调用的返回文本里拆出每一段，一次 `<search>` 返回3段就生成3条citation，而不是整次调用只算1条），`citation_id` 直接就是 `p_12` 这种真实id，不再是跟模型脱节的 `S1`/`S2`。同一段落被多次search/read命中时取最后一次出现的版本（优先保留 `<read>` 的完整原文，而不是 `<search>` 截断到150词的版本）。
- 前端 `Inline()` 的正则同步改成匹配 `\[p_\d+\]`，`citation-sample` 提示文案也从 `[S1]` 改成 `[p_12]`。
- 新增回归测试 `tests/test_main.py::test_chat_sources_are_keyed_by_paragraph_id_so_citations_are_clickable`：单次search返回3段时断言生成3条citation、citation_id全部是`p_`开头、且能跟答案里真实出现的`[p_36]`对上。

**一个暂未验证、值得记下的副作用**：`build_initial_context`/`SYSTEM_PROMPT` 是 `backend/agent_loop.py` 和 `backend/token_rollout.py` 共用的同一份提示词（训练侧 `run_token_episode` 直接复用），所以这次改动不是纯推理层的——下次训练如果模型学会频繁在答案里插入`[p_12]`这类标记，`reward.py` 的 `correctness_reward`（Answer F1）和 `faithfulness_reward`（ROUGE-L）都是拿答案文本跟不含任何方括号的gold文本比对，多出来的引用标记理论上会轻微拉低这两项分数。**这次只是改了demo侧的引用可用性，没有改reward函数去兼容/剔除引用标记，也没有重新跑过训练验证这个副作用的实际大小**，下次训练后如果看到correctness/faithfulness分数无故下滑，这是第一个要排查的嫌疑点。

### 同日复测：模型根本不写 `[p_N]`，就算明确要求也不写——上面那个修复是必要条件不是充分条件

同一天用修复后的代码在Colab上重新测了两轮（截图记录同样在本地Codex输出目录，未入库）：两题都选对论文、正常走了search/read、成功返回答案（不再是`forced_answer_invalid`），但**答案文本里仍然没有任何`[p_N]`引用标记**——第二轮的提问甚至**在问题原文里明确要求"read p_27 and include inline [p_27]"**，模型读了`p_27`（状态条显示`Reading paragraph p_27`），最终答案依然只字未提`[p_27]`。

**结论**：上一轮的修复（SYSTEM_PROMPT加引用指令 + 后端按真实para_id建citation + 前端认`[p_N]`格式）解决的是"就算模型想引用也点不开"这个**管道问题**，管道本身用脚本模拟的假模型验证过是通的（回归测试`test_chat_sources_are_keyed_by_paragraph_id_so_citations_are_clickable`）。但**真实的未训练3B基座模型根本不执行这条格式指令**，哪怕用户在问题里直接点名要求——这是未训练模型本来就有的指令遵循短板（和"不知道何时停""连续格式错误"是同一类问题），不是这次改动引入的新bug，但说明光改提示词不足以让引用功能在真实模型上可用。

**顺带追加的一个独立UI修复**：之前前端只给了"点正文里的`[p_12]`"这一条路径去查看引用来源——如果模型从不在正文里写方括号（刚验证过这是常态），那么即使后端已经正确返回了N条真实来源，用户也完全没有入口去看它们，等于白做。改成：`answer-source-hint`那行现在直接把每条来源渲染成可点击的`[p_id]`小按钮（复用正文内引用同款样式），不再依赖模型是否真的在文字里写了方括号——`frontend/src/App.tsx`、`frontend/src/styles.css`已改（把现在用不到的`.citation-sample`样式换成了这排按钮需要的flex布局）。这个改动不涉及模型/训练，纯前端UI层，pytest（141条，后端不受影响）全过。

**仍然没解决、留给训练侧的真问题**：要让模型自己稳定在答案里写出正确的`[p_N]`引用，光靠提示词这次验证下来对未训练基座不够用，大概率需要训练阶段专门强化（比如给"引用的id确实出现在gold evidence_para_ids里"加一个独立reward项），这次没有做，只是记录在这里留个方向。

## 2026-11-22 7B（P1配方）训练前后对比，消除judge-prompt confound后：训练反而显著更差

来源：本会话用户CARC终端贴出的`summary.md`与`paired_ttest`真实输出。代码已含JUDGE分支修复（commit `a6b8ce5`，见2026-11-21前后的crash诊断）及judge-aware系统提示。

**跟2026-11-14"7B（同配方）vs 3B（P1）"是两个不同维度，互不矛盾**：那一节比较的是"两个都训练过的checkpoint，换模型规模"（7B显著更好，t=2.588，已采纳为新默认配方）。本节比较的是**同一个`p1-7b-data1000-step1000` checkpoint，训练前(未训练7B) vs 训练后**，第一次把代码版本（是否含JUDGE分支/judge-aware系统提示）两边对齐。

**此前一次尝试是confounded的，已废弃**：直接拿`eval/rollout_scoring-7b-untrained-newcode-validation-seed599`（job `14267044`，新代码评测，系统提示提到judge）跟`eval/rollout_scoring-p1-7b-data1000-step1000-validation-seed599`（旧代码评测，系统提示没有judge，2026-11-14节用的那份）直接比，得到`mean_diff=-0.0294, t=-1.576`，不显著——这是跨代码版本比较，结果不可信。

**修复**：提交job `14417515`，用现在的代码（含judge分支）重新评测同一个`p1-7b-data1000-step1000` checkpoint，产出`eval/rollout_scoring-p1-7b-data1000-step1000-newcode-validation-seed599`，这才是跟`7b-untrained-newcode`代码版本对齐的干净对比。

| 指标 | 未训练7B（newcode，job`14267044`） | 训练后p1-7b-data1000-step1000（newcode重测，job`14417515`） | 差异 |
|---|---|---|---|
| rollouts | 1510 | 1510 | - |
| mean reward | 0.889 | 0.868 | -0.021 |
| mean Answer F1 | 0.364 | 0.316 | -0.048 |
| mean Evidence F1 | 0.136 | 0.136 | 0.000 |
| mean rounds | 3.20 | 2.22 | -0.98 |
| zero-variance groups | 296/302 | 291/302 | -5 |
| answered | 1490/1510 | 1510/1510 | +20 |
| forced_answer_invalid | 20 | 0 | -20 |
| read次数 | 1524 | 238 | **-1286** |
| search次数 | 1620 | 1535 | -85 |
| judge次数 | 133 | 60 | -73 |
| format_error次数 | 70 | 5 | -65 |

按题型（未训练 → 训练后），Answer F1：

| 题型 | 未训练 | 训练后 | 差异 |
|---|---|---|---|
| extractive | 0.296 | 0.292 | -0.004 |
| free_form | 0.160 | 0.194 | +0.034 |
| yes_no | 0.481 | 0.423 | -0.058 |
| unanswerable | 0.567 | 0.367 | **-0.200（最大退步）** |

配对检验（`scripts.paired_ttest`，按`question_id`对齐，n=302）：

```
metric=answer_f1 mean_diff=-0.0475 sample_std=0.3207 t_stat=-2.571
SIGNIFICANT at |t|>=1.96
```

**显著，且方向为负**：训练后的7B（P1配方）比未训练7B基线，Answer F1显著更低。

**不能直接解读为"训练本身有害"或"judge技能有害"——这两个假设目前的数据分不开**：`p1-7b-data1000-step1000`是用**不含judge的老系统提示**训练出来的，这次却用**含judge的新系统提示**评测它，等于把它放进了训练时从未见过的分布里——用了60次训练时从未被奖励过的judge动作，read次数（238）比未训练基线（1524）骤降超过6倍，像是训练让它更依赖search摘要、不再习惯性逐个read，这个行为在老系统提示下可能是训练出来的"高效"策略，放到新系统提示（多了judge选项）下反而表现为提前下结论、证据不足。未训练模型是纯zero-shot，两种系统提示下都没有这层"训练分布漂移"的额外代价，所以显得更稳。不能排除"训练/测试系统提示不匹配"才是本节退步的主因，而非训练或judge本身有害。

**最显眼的分项退步是unanswerable题型（-0.200）**——跟2026-11-14节记录的3B/7B对比中"unanswerable是唯一变差的题型（-0.061）"方向一致，这次在"训练前后"这个维度上幅度更大，是同一个"训练倾向于让模型更愿意强行给出答案、不愿承认无法回答"现象的第二次独立观察。

**下一步，能分开"训练/测试prompt不匹配"与"judge技能本身是否有害"这两个假设的证据**：job `14352718`（JUDGE评测，排队中）——`checkpoints/p1-7b-judge`是用P1配方**+训练时就纳入judge动作并给予奖励**（`--judge-weight 0.3`）训练出来的，它训练时见过的系统提示跟现在评测用的系统提示一致。等它跑完，跟本节`p1-7b-data1000-step1000-newcode`结果做`paired_ttest`：若`p1-7b-judge`显著更好，支持"训练/测试prompt不匹配"是本节退步的主因；若仍然不好，judge动作设计本身需要重新考虑是否保留。

## 2026-11-22 `/api/chat` 并发压测：单张T4并发4开始失败、并发8完全瘫痪，已加并发限流修复

来源：本会话内在Colab notebook（`nova_papers_colab_demo.ipynb`）里新开cell跑的压测脚本，直接打`http://localhost:8127`（同一个Colab VM内部回环，不经外网/隧道），固定种子抽样QASPER 28题（extractive/free_form/yes_no/unanswerable各7题），扫并发1/2/4/8/16，每档间隔3秒，同时后台1秒一次采样`nvidia-smi`。

**动机**：想知道现在的demo后端（FastAPI单进程 + 单个vLLM实例）实际能扛多少并发用户，此前`run_group`/训练侧的并发（最多G=5~8）测的是GRPO训练场景，不是面向真实多用户访问的压测，这块此前完全是空白。

**完整结果**：

| 并发 | 完成数 | 失败数 | 总耗时 | 吞吐(req/s) | 平均延迟 | p95延迟 | GPU均值 | GPU峰值 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 0 | 6.35s | 0.157 | 6.35s | 6.35s | 85.7% | 100% |
| 2 | 2 | 0 | 13.35s | 0.150 | 12.34s | 11.34s | 76.9% | 100% |
| 4 | 3 | **1** | 24.43s | 0.123 | 18.72s | 15.86s | **100%** | 100% |
| 8 | 0 | **8（全部）** | 121.83s | 0.000 | — | — | 21.9% | 100% |
| 16 | 0 | **16（全部）** | 120.22s | 0.000 | — | — | **0%** | **0%** |

**关键发现，分三段读**：

1. **并发1→4：渐进式退化**。吞吐随并发上升不升反降（0.157→0.150→0.123），GPU利用率在并发4就被打满到100%，并发4出现第一例失败（`forced_answer_invalid`：agent轮数耗尽也没憋出答案——单轮vLLM调用排队变慢，导致agent在固定轮数预算内来不及走完"搜索→阅读→回答"全流程）。
2. **并发4→8：断崖式失控，不是渐进的**。8个请求全部失败，而且全部卡到压测脚本自己设的120秒客户端超时（`httpx`的`timeout=120`）才被判定失败——换句话说，这8个请求里没有一个在2分钟内拿到任何响应，不是"变慢"，是"卡死"。GPU均值反而从并发4的100%掉到21.9%，说明GPU大部分时间没在干活，矛头指向**请求排队/调度环节堵死**，而不是GPU在满负荷计算——具体是`backend/main.py`里`asyncio.to_thread(run)`开的线程堆积，还是vLLM自己的请求队列/KV cache爆了拒绝服务，这次没有细分日志，留作悬而未决的问题。
3. **并发16：GPU峰值也是0%**，整个120秒窗口GPU完全没被观测到有任何利用率——比并发8更反常，意味着这16个请求可能压根没有一个真正到达vLLM（比如都卡在FastAPI/vLLM自己的某层入口队列里，或者vLLM在并发8那一轮后已经处于某种卡死/拒绝新连接的状态，16那一档只是在重复验证同一个已死的状态，不是独立的新证据）。**这一条解释没有日志验证，是合理推测，不是确认结论**。

**局限，如实记录**：①每个并发档位只跑了一次（n=并发数本身，没有重复试验/多seed），数字有运气成分，不能当成精确值，只能当方向性证据；②现在后端SSE是一次性发送完整答案而非逐token流式，所以`ttfb_mean_s`和`latency_mean_s`几乎相等，测不出真正的首token延迟；③压测是在Colab VM内部回环测的，没有包含真实公网延迟/前端浏览器开销；④没有区分"卡在FastAPI线程池"还是"卡在vLLM队列"这两种可能，根因还停留在推测层面。

**结论与已采纳的修复**：单张免费T4大概只能稳定撑**2个并发会话**（并发2仍是0失败），到4就开始出错，到8完全瘫痪——这是资源约束，不是代码逻辑bug。已给`/api/chat`加并发限流（本次会话里实现并通过现有测试套件，`tests/test_main.py` 7项全过）：

- `backend/config.py`：新增`max_concurrent_chats`（默认2，按本次实测"2仍0失败、4开始出错"定的保守值，可用环境变量覆盖）
- `backend/main.py`：`chat()`里用`asyncio.Semaphore(settings.max_concurrent_chats)`包住实际跑agent的部分；超过上限的新请求会先收到一条`status`事件（`"Server is busy with other questions — queued…"`），再排队等前面的会话让出GPU，而不是让新旧请求一起挤爆同一张卡、互相拖慢甚至拖到失败。

**还没做、留着的后续方向**：①加服务端日志/埋点，分清并发8/16的失败具体卡在线程池还是vLLM队列；②验证`max_concurrent_chats=2`这个默认值在重复试验下是否稳定（目前只有单次n=2的0失败样本，样本量很小）；③如果以后要真正支持更多并发用户，本质出路是加GPU（多副本vLLM+负载均衡），不是继续调后端参数能解决的。

## 2026-11-22 公平RAG vs Agent对比（同一训练后7B checkpoint）：agent循环本身显著更差，且几乎不用工具

来源：job `14469575`，`scripts/carc_eval_rag_vs_agent.sh checkpoints/p1-7b-data1000-step1000 p1-7b`，用户CARC终端贴出的真实log。

**跟本文档上一节（训练前后对比）是不同的轴**：上一节比较"同一checkpoint，训练前vs训练后"，本节比较"同一个已训练checkpoint（`p1-7b-data1000-step1000`），单次BM25检索+单次回答（rag模式）vs 训练出来的多轮search/read/answer循环（agent模式）"——权重完全相同，唯一变量是推理策略。历史上唯一的direct/rag/agent三模式对比（job `13318062`）从未加载任何GRPO checkpoint，只测了未训练基座，不能回答"训练出来的agent循环到底有没有用"这个问题，这是本项目第一次在训练后的权重上做这个对比。

样本：QASPER test split，480题（`eval/sample_questions_test500.jsonl`，固定seed=2026，确定性生成，无泄漏风险），`extractive=250, free_form=43, yes_no=108, unanswerable=79`。

| 指标 | rag | agent | 差异 |
|---|---|---|---|
| Answer F1（全部） | 0.375 | 0.274 | **-0.101** |
| Evidence F1（全部） | 0.224 | 0.163 | -0.061 |
| 平均耗时/题 | 4.3秒 | 5.6秒 | +1.3秒 |
| 平均轮数 | — | 2.49 | — |
| 至少read过一次 | — | **4/480** | — |

按题型，Answer F1（rag → agent）：

| 题型 | 题数 | rag | agent | 差异 |
|---|---|---|---|---|
| extractive | 250 | 0.196 | 0.227 | +0.031 |
| free_form | 43 | 0.184 | 0.247 | +0.063 |
| yes_no | 108 | 0.509 | 0.239 | **-0.270** |
| unanswerable | 79 | 0.861 | 0.484 | **-0.377（最大退步）** |

配对检验（`scripts.paired_ttest_agent`，按`question_id`对齐，n=480）：

```
metric=answer_f1   n=480 mean_diff=-0.1007 sample_std=0.4509 t_stat=-4.892
SIGNIFICANT at |t|>=1.96
metric=evidence_f1 n=480 mean_diff=-0.0609 sample_std=0.5181 t_stat=-2.576
SIGNIFICANT at |t|>=1.96
```

**显著，且方向为负，幅度是本项目迄今记录过的最大**：在完全相同的权重上，agent的多轮循环比单次RAG检索显著更差，Answer F1差了0.101（t=-4.892，远超阈值）。

**关键细节，决定了这个结果该怎么读**：480题里agent只有`4题`真正调用过`read`——也就是说这个训练后的策略几乎放弃了"检索-阅读-整合"这个多轮设计的核心动作，大多数情况下一次search（或者更少）就直接answer，平均只有2.49轮。即便是这么轻量、几乎退化成"search一次就答"的策略，依然显著输给固定的单次BM25+单次回答。退步集中在yes_no（-0.270）和unanswerable（-0.377），而extractive/free_form反而是agent略好（+0.031/+0.063）——跟本文档上一节（训练前后对比）、以及2026-11-14节（3B vs 7B）里反复出现的"训练让模型更倾向于强行给答案、在unanswerable上吃亏"的模式方向一致，这是第三次独立观察到同一类退步，但这次退步的载体换成了"agent循环本身"，而不是"训练vs未训练"。

**结论**：这不是"训练本身没用"的证据（训练对extractive/free_form仍有正向贡献），而是**当前这个checkpoint学到的多轮循环策略，在yes_no/unanswerable上系统性地比不检索/少检索更差，且循环本身几乎没有被真正使用（4/480用过read）**——问题出在agent loop这个推理策略／训练出来的工具使用习惯上，不是checkpoint整体不可用。后续方向：排查训练奖励里是否对"多轮使用read"缺乏足够激励（导致模型学会绕过它)，以及yes_no/unanswerable这两类题型是否需要专门的策略（比如强制至少一次read，或针对这两类题型单独调整reward），而不是继续笼统地调整整体奖励权重。

**reward结构诊断（同一会话追加，解释为何4/480这么低）**：读`backend/reward.py`确认——`correctness`权重1.5（五项最高），只看最终答案对不对，跟有没有经过search/read无关；`evidence`权重仅0.5，且只检查最终收集到的段落是否跟gold重合，不检查"是否用过read"这个动作本身；`action_reward`（权重0.3）只在"确实又发起一次search"时检查关键词是否够新，**完全不search（直接answer）时给中性分0.5**——即"跳过多轮探索直接答"不扣分，比"search但关键词可能重复"的风险还低；专门设计给"鼓励用工具"的`retrieval_bonus`字段默认`0.0`，这次训练未启用。结论：当前reward结构对"用read"没有任何正向激励，而权重最高的correctness跟过程完全无关，GRPO在这种结构下很容易收敛到"少折腾、直接蒙答案"这个局部最优——这正是4/480 read使用率的直接原因，不是训练数据或模型规模的问题。

## 2026-11-22 JUDGE训练checkpoint评测 + 决定性消歧：推翻"train/test prompt不匹配"假设，确认是训练本身（而非judge）系统性拉低Answer F1

来源：job `14352718`，`checkpoints/p1-7b-judge`（P1配方+训练时纳入judge动作并给予奖励，`--judge-weight 0.3`，训练时系统提示就是judge-aware的，跟评测prompt一致）。目的：消歧上一节留下的两个假设——"训练/测试prompt不匹配"还是"judge动作设计本身有害"。

| 指标 | 未训练7B(newcode) | p1-7b-data1000-step1000(newcode，prompt不匹配) | p1-7b-judge(prompt匹配) |
|---|---|---|---|
| mean Answer F1 | 0.364 | 0.316 | **0.277** |
| mean reward | 0.889 | 0.868 | 0.788 |
| read次数 | 1524 | 238 | 131 |
| search次数 | 1620 | 1535 | 1797 |
| judge次数 | 133 | 60 | 574 |
| answered | 1490/1510 | 1510/1510 | 1455/1510 |
| forced_answer_invalid | 20 | 0 | 45 |
| repeated_format_error | — | 5 | 10 |

决定性配对检验（`scripts.paired_ttest`，按`question_id`对齐，n=302，约定`mean_diff = file2均值 - file1均值`）：

```
# p1-7b-judge vs p1-7b-data1000-step1000-newcode(prompt不匹配)
metric=answer_f1 n=302 mean_diff=+0.0391 sample_std=0.4178 t_stat=1.626
NOT significant at |t|>=1.96

# p1-7b-judge vs 未训练7B(newcode)
metric=answer_f1 n=302 mean_diff=+0.0865 sample_std=0.3944 t_stat=3.813
SIGNIFICANT at |t|>=1.96
```

**"train/test prompt不匹配"假设被推翻**：如果prompt不匹配才是上一节退步的主因，让prompt对齐（训练时就见过judge-aware提示）之后应该显著变好——但`p1-7b-judge`跟prompt不匹配的`p1-7b-data1000-step1000-newcode`相比**不显著**（t=1.626），没有改善。而且`p1-7b-judge`跟未训练基线相比**显著更差**（t=3.813），比上一节`p1-7b-data1000-step1000-newcode` vs 未训练那次的t=-2.571还更强。这是第二次独立、显著地观测到"同代码/同prompt条件下训练后比未训练差"，两次方向一致——指向当前这套reward recipe本身系统性地拉低Answer F1，不是某一次训练的偶然结果，也不是prompt不匹配能解释的。

**judge动作本身不是独立祸因，但也没有带来任何正收益**：跟不带judge训练的`p1-7b-data1000-step1000-newcode`比较不显著（t=1.626），说明judge没有让情况显著更差，但也没有显著更好——574次judge调用挤占了本可以用来`read`的轮数预算（read次数从238降到131），`forced_answer_invalid`从0涨到45，是judge这个设计选择留下的一个可见副作用，但不是本节退步的主因。

**决定**：judge方向按"不显著，关闭"处理，跟R1-R10/P2-P5同样的纪律，不继续追加实验。**真正的瓶颈是reward结构本身**——上面"reward结构诊断"已经指出`correctness`权重最高且跟过程无关、"用read"没有任何正向激励——下一个该做的决定性实验是启用`backend/reward.py`里已经设计好但default=`0.0`的`retrieval_bonus`（或给`read`单独加小bonus），而不是继续在judge/prompt这条线上打转。

## 2026-11-29 demo部署压测（job 15097334，`checkpoints/p1-data1000-step1000`，单GPU + LoRA adapter serve `/api/chat`）

跟reward/训练实验是两条独立的线，目的是验证demo能不能扛得住并发，不是研究结论。`scripts/carc_run_demo_loadtest.sh`，`concurrency=[2,3]`，每档140个请求，`stop_error_rate=0.25`（超过25%错误率会熔断提前停止）。

| concurrency | 请求数 | 成功 | 错误率 | 平均延迟 | p50 | p95 | successful_rps |
|---|---|---|---|---|---|---|---|
| 2 | 140 | 125 | 10.7% | 21.4s | 20.2s | 39.4s | 0.081 |
| 3 | 140 | 123 | 12.1% | 30.9s | 30.3s | 48.9s | 0.083 |

两档都没触发25%熔断，服务在低并发下保持可用。但并发从2到3，平均延迟涨了44%（21.4s→30.9s），说明单GPU部署对并发非常敏感，扩容性差——这是agent多轮调用+单GPU serving的硬限制，不是待优化的bug。另外warmup阶段本身有一次SSE/missing-done失败，服务仍响应，没有阻断测试，值得后续做demo展示前留意。

**结论**：单并发/低并发demo可用，错误率10-12%量级，延迟几十秒量级；不代表系统性能好，只是给"demo能跑"兜底的工程可行性数据，跟agent-vs-RAG的研究结论无关，不纳入显著性检验体系。


## 2026-12-07 强制先 read 再回答：决定性配对检验不显著，关闭实验线

来源：用户提供的 CARC `sacct` 与 `scripts.paired_ttest` 原始终端输出。
训练 job `15097335` 已完成，checkpoint `checkpoints/p1-7b-require-read`；
交接记录确认 `training_verification.json` 中 `require_read_before_answer: true`。
评测 job `15224192`：`COMPLETED`、`0:0`、`00:06:43`。
这是训练时 rollout 的结构性约束，不是 reward bonus，也不等于已验证评测时的 read 频率提高。

| 项目 | 对照组 | 强制 read 组 / 配对结果 |
|---|---|---|
| 基础模型 | Qwen2.5-7B-Instruct | 相同 |
| checkpoint | `p1-7b-data1000-step1000` | `p1-7b-require-read` |
| 训练配置 | limit=1000，max_steps=1000 | 相同，另启用 `--require-read-before-answer` |
| 评测 | newcode，validation，seed=599 | validation，seed=599 |
| 配对单位 | 先按题平均各 rollout | 302 道共享 question_id |
| mean Answer F1 | 当前未取得完整原始 rollout，绝对均值不填 | 当前未取得，不由历史四舍五入数字反推 |
| mean_diff（强制 read − 对照） | — | **−0.0279（−2.79 个百分点）** |
| sample_std（配对差值） | — | 0.3618 |
| t_stat | — | **−1.341** |
| 项目显著性阈值 | — | abs(t_stat) >= 1.96 |
| 显著性 | — | **不显著** |

原始命令与完整输出（转录用户终端输出，本地没有重新跑评测或检验）：

```bash
python -m scripts.paired_ttest \
  eval/rollout_scoring-p1-7b-data1000-step1000-newcode-validation-seed599/rollouts.jsonl \
  eval/rollout_scoring-p1-7b-require-read-validation-seed599/rollouts.jsonl \
  answer_f1
```

```text
metric=answer_f1 n=302 mean_diff=-0.0279 sample_std=0.3618 t_stat=-1.341
NOT significant at |t|>=1.96
```

**结论与决定**：没有观察到显著改善；点估计下降，但下降本身同样不显著。
不能据此说两者等效、强制 read 已证实有害、所有多轮阅读无效，或 reward 已被证明是唯一根因。
依项目既定纪律记录并**关闭这条实验线，不重跑、不追加调参**。
此前同一个训练后 7B checkpoint 上 RAG 优于 agent（test 480 题，t=−4.892）的证据
没有被本次结果推翻；但本次直接比较的是两个 agent checkpoint，validation 302 题，
不是新的 RAG 对照，也不能跨数据集拼接成强制 read vs RAG 的显著性结论。
当前没有取得此次 rollout 的动作分布，因此不声称模型在评测中实际更常用 read。
本条结论更新了上文的未来实验建议，不修改历史记录或生产行为。

## 2026-12-07 CARC user simulation 收尾：140 条 trace 齐全，报告建议逐项审查

原 job `15224190` 因 compound 题没有顶层 `expected["answers"]` 崩溃；
保留历史 30 条，只应用既有 `e0b3bfe` 评分修复，续跑 job `15622872`
新增 110 条，`COMPLETED`、`0:0`、`00:32:33`。这是 **3B demo 诊断**，
与上面的 7B 训练实验分开。140 条均无 `run_config`，前 30 条的配置身份不完整。

| 指标 | 结果 |
|---|---:|
| 唯一 probe / 完整原始 step | 140 / 523 |
| answered / forced_answer_invalid / no_match | 129 / 7 / 4 |
| search / read 尝试（成功 / 错误） | 274 / 4（3 / 1） |
| 全部有 gold 的题目数 | 80 |
| Answer F1（失败计零） | 0.1766 |
| 仅对 75 个已有 F1 字段求均值（会漏失败，不作主指标） | 0.1884 |

完整类别表、原始文本、逐项 PROPOSALS 审查与版本限制见
`docs/USER_SIMULATION_FINDINGS.md`；浏览器完整版单独保留在
`docs/USER_SIMULATION_BROWSER_2026-11-29.md`。原始 trace、执行源码和哈希入库于
`eval/user_simulation_results/carc-15622872/`。
修正报告推断：零字面 F1 不等于编造；无目标输入的 no_match 不等于检索故障；
`multi_turn` 实为独立请求；`evidence_f1_seen` 存在原始 read 参数与规范 ID 不匹配的计量问题。
旧 corpus 的 padded-input 错路由不能当成 main 已修复代码的新回归。
本次只整理证据与报告，模型/prompt/reward 及生产代码均未改动，也未新提交 CARC job。


### 同日后续：修复诊断工具，不改变模型策略

直接修复四项已复现的工具错误：续跑配置忽略临时端口但校验稳定配置/本地adapter内容；
按实际成功read返回的规范段落ID计证据分；零字面F1只作中性分类并要求人工语义审查；
自动报告独立生成、重复执行不拼接历史文档。历史无配置记录只允许显式确认后续跑，
不反向填造身份。CARC wrapper记录checkpoint与base-model信息；本轮没有提交新job。

现有140条trace离线重算：5道失败gold题显式补Answer F1=0，yes_no-06证据F1由0纠正为1；
失败包含的平均Answer F1仍为0.1766。原始trace/源码/浏览器报告未改。
自动报告`docs/USER_SIMULATION_AUTOMATED.md`与人工报告分开；原表已逐类标注
代码修复、需要对照实验、当前未实现/未测的能力，未增加多轮上下文。
模型推理循环、系统提示和reward均未修改，也不重启已关闭的强制read实验。
