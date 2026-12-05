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
| `POST qualify` | 经典模式：`study`、`overall` 和可选 `cohorts`，各门槛有 `max_abs`, `flip_fraction`, `min_rows`；可选成对非劣模式见下文 |
| `GET graph`, `corpus`, `fit`, `plan`, `study`, `qualification` | 读取各类最近登记对象，路径附加 `/{id}` 可读完整对象 |
| `GET berths`, `GET berths/{name}` | 通道目录、指定通道历史 |
| `POST activate`, `POST restore` | `name`, `expected_revision`，以及 `qualification` 或 `restore_revision` |
| `POST score` | `name`, `features`，返回固定版本、计划、类别、logits、输出裁剪数 |

新通道从预期版本 0 开始。计算或资格请求失败后，先根据错误体更正输入。通道写入若收到 409，读取通道最新版本再选择是否重试。

## 成对非劣模式（可选）

同一批留出行分别跑**在用计划**（`baseline_study`）和**候选计划**（`study`）两份冻结对照，调用者用 `devices` 为每一行指定设备 ID（行 ID → 设备 ID）。请求在经典门槛之外携带 `noninferiority` 政策即进入该模式；不带该字段时行为与以前完全一致。

```json
{
  "study": "qualification-… 之前的候选 study ID",
  "baseline_study": "在用计划的 study ID",
  "devices": {"holdout-01": "device-01", "holdout-02": "device-01"},
  "noninferiority": {
    "margin": 0.10,
    "confidence": 0.95,
    "min_devices": 6,
    "cohorts": [{"cohort": "edge", "margin": 0.20, "min_devices": 3}]
  }
}
```

口径与判定：

- 每行翻转以两计划**共同的浮点类别**为准：`F_p(r) = [计划 p 的整数类别 ≠ 浮点类别]`，逐行配对差 `d(r)=F_候选−F_在用 ∈ {-1,0,+1}`，正值表示候选多翻转。
- 先在每台设备自己的全部上报行内取均值得到设备增量 `δ_j`，再对 `D` 个独立设备**等权**平均：`Δ=(1/D)Σδ_j`。一台设备重复上报数十行也只产生一个 `δ_j`。
- 区间是设备增量上的单侧 Student-t 界：`SE=s/√D`（`s` 为设备增量样本标准差，自由度 `D-1`），`U=Δ+t_{confidence,D-1}·SE`、`L=Δ−t_{confidence,D-1}·SE`。
- 每个范围（总体 + 政策列出的群体）独立判定：`D≥min_devices` 且 `U≤margin` 才 `pass`；覆盖不足一律 `insufficient`（低覆盖群体保持待补）；覆盖足够且 `L>margin` 判 `rejected`（充分证据的退回在封存记录中保留，重读不降级）；`L≤margin<U` 为区间跨界，判 `insufficient`。汇总时任一范围退回即 `rejected`，否则任一待补即 `insufficient`，全部通过才 `pass`。
- 资格对象含 `mode:"paired_noninferior"`、两计划 ID、逐行 `pairs` 同行对照、每范围的 `device_count/row_count/L/U/...`、每台设备的 `device_detail` 以及 `methodology`（估计量、独立单位、区间假设、判定规则与复制权重说明）。浏览器「通道发布」选中该资格后会渲染范围界表、设备分母表、两计划同行对照表和口径说明。
- 发布通道的 `POST activate` 仍只接受顶层 `status=="pass"` 的资格，退回与待补均返回 422。

区间假设：独立证据单位是设备而非行，同设备重复行相关，不能按行数当独立样本；行级配对差是 `-1/0/+1` 离散结果，设备增量是其离散平均且有界，t 界以设备增量独立、近似连续（正态）为前提，小 D 下覆盖率为近似，`min_devices` 与 t 临界值（比正态临界保守）控制小样本风险；各设备行数不同带来异方差，方差取自设备间离散而非行级二项方差。

**高频设备复制不变性**：把某台设备的全部行按相同比例复制，该设备的行均值 `δ_j` 不变、独立设备数 `D` 与设备间方差不变，因此 `Δ/SE/L/U/结论` 逐位不变；复制只增加行计数。设备等权下一台设备永远一票，复制其全部行不会提高证据重量（按行 pooled 的口径则会向高频设备偏移）。

## 本地验证

```bash
python3 -m compileall -q quartzferry examples
python3 -m examples.walk all
python3 -m examples.noninferior
```

走查使用独立临时 SQLite 实例和真实 HTTP 操作，可以按 `.project-runtime.json` 单独执行每条流程（含 `python3 -m examples.walk ni`）。`examples.noninferior` 用真实 HTTP + SQLite 做两组任务验证：相反方向的成对翻转（有害方向退回且通道 422、有利方向通过且激活 v1、低覆盖群体待补、退回重读保留），以及一台 36 行高频设备在整设备复制一次/五份后所有设备等权统计量不变、而行加权 pooled 增量移动。正式自动化测试套件延后。算子数值、门槛和输入边界见 `PROJECT_SPEC.md`。
