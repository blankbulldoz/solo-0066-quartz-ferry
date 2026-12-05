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
| `POST mixplan` | 混合精度计划入口，见下节 |
| `POST mixrun` | `mixed_plan`, `features`，执行冻结计划并复核布局账单 |
| `GET graph`, `corpus`, `fit`, `plan`, `study`, `qualification`, `mixed_plan` | 读取各类最近登记对象，路径附加 `/{id}` 可读完整对象 |
| `GET berths`, `GET berths/{name}` | 通道目录、指定通道历史 |
| `POST activate`, `POST restore` | `name`, `expected_revision`，以及 `qualification` 或 `restore_revision` |
| `POST score` | `name`, `features`，返回固定版本、计划、类别、logits、输出裁剪数 |

新通道从预期版本 0 开始。计算或资格请求失败后，先根据错误体更正输入。通道写入若收到 409，读取通道最新版本再选择是否重试。

## 混合精度计划

内存紧张时，`POST mixplan` 在固定留出集和固定分群门槛下，为可选择 FP32 或 INT8 的算子穷尽搜索字节最少的达标计划。请求给出 `graph`、`fit`、`holdout`、`optional`（可选择算子名列表，非可选算子保持 FP32）、`byte_budget`、可选 `cap`（搜索候选上限，默认 4096）以及与资格相同结构的 `overall`/`cohorts` 门槛。

每个算子产出一种原生表示。同一张量被多个下游以另一种表示消费时，转换产物只生成、复用并计费一次。原生张量按 FP32 每元素 4 字节、INT8 每元素 1 字节计入，额外转换产物按目标表示的字节单价另计，账单逐项列出原生张量、转换、消费者和复用次数。

排序在达标候选中依次比较：总字节、最大 logit 误差、拓扑顺序下的精度序列；序列同一位置 INT8 排在 FP32 之前。返回 `status` 区分四种结论：

- `selected`：已穷尽搜索空间并选出全局最优计划，冻结为 `mixed_plan`。
- `truncated`：达到 `cap` 仍找到达标计划，已冻结但 `optimal=false`，不声称全局最优。
- `infeasible`：搜索穷尽，证实预算与门槛内无可达标计划。
- `unfinished`：搜索被 `cap` 截断且未找到计划，无法证实无解。

`POST mixrun` 执行冻结的混合计划，返回 logits、类别、逐张量表示、转换缓存以及重新计算并核对过的账单总字节和预算结论；账单与冻结记录不符会被拒绝。浏览器「混合精度」页签提供同一流程，`GET demo/mixed` 返回含扇出与 Add 汇合的演练数据。

## 本地验证

```bash
python3 -m compileall -q quartzferry examples
python3 -m examples.walk all
```

走查使用独立临时 SQLite 实例和真实 HTTP 操作，可以按 `.project-runtime.json` 单独执行每条流程。正式自动化测试套件延后。算子数值、门槛和输入边界见 `PROJECT_SPEC.md`。
