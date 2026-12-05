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
| `POST shard` | `graph`, `shard`, `rows`，可选 `replace`；增量登记分片，返回走图与复用计数 |
| `POST withdraw` | `graph`, `shard`；撤回分片，仍被其他有效分片引用的行继续计入 |
| `POST snapshot` | `graph`, `percentile`；对当前有效分片生成拟合快照，返回尺度及观测摘要 |
| `POST plan` | `graph`, `fit`，返回逐张量尺度和执行指令 |
| `POST study` | `plan`, `holdout`，返回总体、群体和每行配对证据 |
| `GET study/{id}/probe/{row}` | 从冻结试验重开样本对应的浮点和整数张量 |
| `POST qualify` | `study`, `overall` 和可选的 `cohorts`，各门槛有 `max_abs`, `flip_fraction`, `min_rows` |
| `GET graph`, `corpus`, `fit`, `plan`, `study`, `qualification` | 读取各类最近登记对象，路径附加 `/{id}` 可读完整对象 |
| `GET shards/{graph}` | 该图当前有效分片目录（ID、行数、内容摘要） |
| `GET berths`, `GET berths/{name}` | 通道目录、指定通道历史 |
| `POST activate`, `POST restore` | `name`, `expected_revision`，以及 `qualification` 或 `restore_revision` |
| `POST score` | `name`, `features`，返回固定版本、计划、类别、logits、输出裁剪数 |

新通道从预期版本 0 开始。计算或资格请求失败后，先根据错误体更正输入。通道写入若收到 409，读取通道最新版本再选择是否重试。

## 增量标定

除整份语料的 `POST fit` 外，同一快照也可由一组带稳定行 ID 的分片增量构建。分片行与语料行一样给出 `id`、`cohort`、`features`。相同分片 ID 与内容只登记一次；行 ID 内容冲突或同名分片内容变化都会被拒绝，只有调用者带 `replace: true` 显式替换才更新。新增与替换只重新走受影响行的浮点图，撤回只调整引用计数，观测与分片状态全部落在 SQLite，不常驻内存。`POST snapshot` 对当前有效分片产出与批拟合逐张量一致的分位尺度，`ranges` 中每项附 `observations` 与所取秩 `rank` 供核对；快照同时物化当前有效行为标准语料对象，所得 fit 可直接进入 `plan`、`study`、`qualify` 既有流程，旧有计划对象不受影响。

## 本地验证

```bash
python3 -m compileall -q quartzferry examples
python3 -m examples.walk all
```

走查使用独立临时 SQLite 实例和真实 HTTP 操作，可以按 `.project-runtime.json` 单独执行每条流程。正式自动化测试套件延后。算子数值、门槛和输入边界见 `PROJECT_SPEC.md`。
