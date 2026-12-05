# 晶渡 Quartz Ferry

晶渡是给 CPU 推理平台使用的训练后静态量化验收台。它拟合对称激活尺度，编译真实的 INT8 算子，用独立留出样本对照浮点和整数输出。浏览器可以查看误差和翻转的逐样本证据，并把通过的计划挂到可恢复的试跑通道。

## 启动

需要 Python 3.11 或以上、SQLite（随标准库提供）和现代浏览器，无需下载依赖或模型。

```bash
python3 -m quartzferry
```

访问 `http://127.0.0.1:8676`。服务默认监听本机，数据保存在 `.quartzferry/crystal.sqlite3`。可用 `--port` 和 `--db` 切到其他本机端口或独立状态库。工作台面向可信本机操作者。

首次使用可点「运行合成演练」。它登记琥珀残差图和两份互不重叠的语料，拟合 P100 尺度、编译计划、跑留出对照并签发资格。展开一条样本检查逐张量数值，再到「通道发布」中查看资格、读取版本、激活和试跑。恢复操作填写当前版本并从通道历史中选择目标版本；每次恢复会新增一条记录。重新打开页面后可以从各下拉字段读取已保存的图、尺度、试验或资格。

## JSON 接口

所有 JSON 操作从 `/qf/v1/` 进入；POST 使用 `Content-Type: application/json`。`GET demo` 给出可直接使用的 `graph`、`fit`、`holdout`、`policy` 和 `features`。也可用 `examples.payloads.demo()` 取得同一组原始输入。图节点按拓扑排列，`in` 是保留输入名，`output` 指最后节点。语料行需给出 `id`、`cohort`、`features`；fit 与 holdout 在完整向量值上保持独立。

| 方法与相对路径 | 请求或结果 |
| --- | --- |
| `POST graph`, `POST corpus` | 登记模型图、语料，获得各自的内容 ID |
| `POST fit` | `graph`, `corpus`, `percentile`，返回拟合尺度及观测摘要 |
| `POST plan` | `graph`, `fit`，返回逐张量尺度和执行指令 |
| `POST study` | `plan`, `holdout`，返回总体、群体和每行配对证据 |
| `GET study/{id}/probe/{row}` | 从冻结试验重开样本对应的浮点和整数张量 |
| `POST qualify` | `study`, `overall` 和可选的 `cohorts`，各门槛有 `max_abs`, `flip_fraction`, `min_rows` |
| `GET graph`, `corpus`, `fit`, `plan`, `study`, `qualification` | 读取各类最近登记对象，路径附加 `/{id}` 可读完整对象 |
| `GET berths`, `GET berths/{name}` | 通道目录、指定通道历史 |
| `POST activate`, `POST restore` | `name`, `expected_revision`，以及 `qualification` 或 `restore_revision` |
| `POST score` | `name`, `features`，返回固定版本、计划、类别、logits、输出裁剪数 |
| `POST select` | 标定样本挑选：`candidates`、`max_rows`、`requirements`，可选 `graph`、`holdout`、`cohort_min_rows`、`exclude_ids`、`register_corpus` |
| `GET select-demo` | 返回可直接喂给 `POST select` 的构造竞争样例（两群体 + 深层算子深尾行） |

新通道从预期版本 0 开始。计算或资格请求失败后，先根据错误体更正输入。通道写入若收到 409，读取通道最新版本再选择是否重试。

## 标定样本挑选（尾部覆盖 + 行数预算）

现场只能送一小批标定行时，`POST /qf/v1/select`（Python 入口 `quartzferry.selection.select_calibration`，CLI `python3 -m quartzferry.selection select --request pick.json`）从候选标定池中选出**字典序稳定的最少行集合**，让稀有群体在指定中间张量上的实测正尾/负尾峰值进入拟合。浏览器工作台新增「标定挑选」标签页，可载入构造样例、执行挑选并把选中语料直接登记拟合。

每项覆盖要求 `requirements[]` 的契约：

- `cohort` 群体、`tensor` 中间张量（如 `vein`、`core`、`in`）、`sign` 为 `positive`（正尾）或 `negative`（负尾，接受 `pos/neg/正尾/负尾` 等别名）。
- 排名在**同群体**浮点观测内进行：正尾取该行该张量中最大的严格正向值，负尾取最负的值；没有指定符号观测的行不参加该项排名。
- `depth` 为截取的尾部排名深度；**排名边界同值全部纳入**（窗口可能宽于深度）。
- `min_hits` 要求最终集合至少命中窗口内几行；`min_cohort_rows` 要求该群体至少选几行（也可用顶层 `cohort_min_rows: {群体: 行数}`）。
- 一行可同时命中多个要求，但在同一项内只计一行。
- `max_rows` 是送出行数的硬预算；`holdout`（语料对象或行列表）按**完整特征向量**排除留出数据，`exclude_ids` 按 ID 排除；被排除行不参与排名与选择。

求解是标准库精确算法：约束按群体完全分解（每行只属于一个群体），各群体用迭代加深 + 位置序包含优先分支限界求最少行数与字典序最小的等基数集合，再按行 ID 归并为全局答案；`tests/test_selection.py` 用独立的子集枚举对数百个随机实例做了对拍。成功结果包含 `selected_ids`（按 ID 字典序）、`selected_rows`、每项的 `window_ids/ranking/hit_ids/satisfied`、各群体下限命中、排除清单，以及可直接 `POST /corpus` → `POST /fit` 的 `corpus`（`role='fit'`，已过同一规范化）。无法满足时返回 `feasible:false` 与结构化 `conflicts`：`tail_window_short`/`cohort_too_small` 是可直接数出的覆盖冲突（含缺口与窗口），`budget` 给出各群体最低行数分解、总需求、预算缺口和满足全部覆盖的 `witness_ids`，可用 `quartzferry.selection.evaluate_selection` 独立复核。

构造演示（含断言与端到端 P100 拟合交接）：

```bash
python3 -m examples.selection_demo
python3 -m quartzferry.selection demo
python3 -m unittest discover -s tests -v
```

演示中的 `ember-01` 输入幅度平常（最大绝对输入 0.5，且不在 `in` 张量深度 2 正尾窗口内），却在深层算子 `vein`（ReLU 门控后的带符号 4→1 积累）上以对齐的小信号取得 +8.0 的群体第一正尾；`ember` 与 `tide` 两个群体各需 3 行，6 行预算下恰好取 `ember-01..03` 与 `tide-01..03`（边界同值行一并入窗），预算收紧到 5 行时返回缺口 1 的预算冲突及 6 行见证集；选中语料拟合后 `vein` 的 P100 范围正是 8.0，稀有群体峰值进入尺度。

## 本地验证

```bash
python3 -m compileall -q quartzferry examples tests
python3 -m examples.walk all
python3 -m unittest discover -s tests -v
python3 -m examples.selection_demo
```

走查使用独立临时 SQLite 实例和真实 HTTP 操作，可以按 `.project-runtime.json` 单独执行每条流程；`examples.walk select` 专门走新的 `POST /qf/v1/select` 入口并交接现有拟合。正式自动化测试套件以 `tests/` 下的标准库 unittest 为准（含与子集枚举的随机对拍）。算子数值、门槛和输入边界见 `PROJECT_SPEC.md`。
