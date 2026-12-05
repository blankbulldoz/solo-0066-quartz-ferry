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

新通道从预期版本 0 开始。计算或资格请求失败后，先根据错误体更正输入。通道写入若收到 409，读取通道最新版本再选择是否重试。

## 本地验证

```bash
python3 -m compileall -q quartzferry examples tests
python3 -m examples.walk all
python3 -m examples.add_verify          # 跨尺度 Add 数值核验（退出码 0 表示全部通过）
python3 -m unittest discover -s tests -v
```

走查使用独立临时 SQLite 实例和真实 HTTP 操作，可以按 `.project-runtime.json` 单独执行每条流程。算子数值、门槛和输入边界见 `PROJECT_SPEC.md`。

### 跨尺度 Add 数值核验

`python3 -m examples.add_verify` 是一套可直接运行的汇合点数值核验，沿现有 `precision.plan.compile_plan` 编译入口与 `study.probe.probe` 探针入口取真实内部张量，不另起解释器副本。它包含三层证据：

- **独立可复算预期**：用 `fractions.Fraction` 精确复算汇合点 `q=(A·sa+B·sb)/sj` 的一次半步远离零舍入与裁剪，13 个用例覆盖正/负半步（含 `q=±1.5`、`±4.5` 与裁剪阈值 `±127.5`）、精确相消、正负输出边界（舍入到 ±128 后裁剪为 ±127 并计数）；另有一份独立浮点规格重放对整条图逐张量、逐通道对拍，定位器按拓扑顺序报告**第一处失配**（`张量[通道].字段：期望/实际`）。
- **舍入次序区分**：`discrim-order` 用例让 `(A,B)=(1,2)`、尺度 `sa=3/8, sb=3/16, sj=1/4` 到达 `join`，此时 `q=3`；正确的先求和再一次舍入得 `J=3`，而「两侧分别换到汇合网格各自舍入再相加」得 `2+2=4`。两种结果下游 logits 为 `[3,-3]` 与 `[4,-4]`，有序 argmax 都是第 0 类「甲类」——最终类别完全一致，核验仍在 `join[0]` 给出 `期望=3 实际=4` 的失败信号。脚本默认还做一次变异自检：把执行模块的 Add 分支临时替换为错误次序，断言核验器必须在 `join[0]` 捕获该失配；若内核真的退回分别舍入，主电池会以 `ADD_JUNCTION_VERIFY: FAIL` 和退出码 1 失败。
- **真实探针入口审计**：脚本另起临时 HTTP 服务，对内置琥珀残差图走完 `graph/corpus/fit/plan/study` 并用 `GET /qf/v1/study/{id}/probe/{row}` 重开 12 条留出样本，在真实拟合尺度上复算每个 Add 通道；基线数据中 `wire-08`、`wire-09` 的汇合通道本身就区分两种次序（一次舍入 25/66，分别舍入 26/65，类别不变）。

**指定尺度与整数如何到达汇合点**：核验图 `cross-add-junction-verify` 宽 2，两条稀疏 Dense 臂分别只接一个输入通道，尺度以与 `/qf/v1/fit` 的 `ranges` 相同的清单形状交给同一个 `compile_plan`（`s_in=1/4, s_arm_a=3/8, s_arm_b=3/16, s_join=1/4`）。臂权重取补偿增益 `wa=sa/s_in=1.5`、`wb=sb/s_in=0.75`；每个用例指定目标整数对 `(A,B)` 后，输入特征取 `[A·s_in, B·s_in]`（二进制分数，除以 `s_in` 恰为整数，输入零舍入零裁剪），编译后的整数累加链还原出 `A·sa`、`B·sb`，探针中 `in/arm_a/arm_b` 的整数逐案断言等于声明值——若尺度或整数在到达 `join` 之前就漂移，定位器会先停在上游张量。完整推导见 `examples/add_verify.py` 模块文档字符串；`tests/test_add_junction.py` 把同一套断言接进标准库 `unittest`。`--no-http` 可跳过 HTTP 审计只跑库内入口。
