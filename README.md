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
| `GET targets` | 晶渡 A/B 两个无浮点回退边端运行器的数值契约 |
| `POST target-adapt` | `plan`, `target`（`jingdu-a`/`jingdu-b`）, 可选 `options`；成功返回带内容身份的 `target_release` 发布件与磁盘文件，约束不通过返回 `outcome:"blocked"` 与结构化 `blockers` |
| `POST target-suggest` | `plan`；为 B 计算能容纳有符号 16 位偏置的建议整层权重尺度 |
| `POST target-study` | `release`, `holdout`；由**目标执行器**在固定留出集上产出总体、群体和逐行证据（`target_study`） |
| `GET target-study/{id}/probe/{row}` | 重开目标试验样本的逐张量整数、解量化、尺度与裁剪 |
| `POST target-qualify` | `study`（目标试验）+ 总体/分群门槛，签发 `target_qualification` |
| `POST target-activate` | `name`, `expected_revision`, `qualification`（目标资格）；把目标发布件绑到通道版本 |
| `POST target-score` | `name`, `features`；经目标执行器推理，回显 `target` 与 `release` 身份 |
| `GET target-verification/{name}` | 重读通道当前版本，重算发布件 SHA-256 身份并核对目标、资格与契约 |

新通道从预期版本 0 开始。计算或资格请求失败后，先根据错误体更正输入。通道写入若收到 409，读取通道最新版本再选择是否重试。`target_release`、`target_study`、`target_qualification` 同样按规范化内容寻址，可经 `GET target_release/{id}` 等重读；适配成功的发布件还会以规范 JSON 字节写入状态库旁的 `releases/<target>/<id>.json`，可由 `python3 -m quartzferry.targets run --release <file> --features '<向量>'` 独立执行、用 `verify` 重算身份。

## 双目标边端适配验收（r005）

同一份 INT8 计划可适配两个没有浮点回退的晶渡边端运行器，数值契约不同：

- **晶渡 A（`jingdu-a`）**：Dense 逐输出通道权重尺度、INT32 累加；Add 两路按各自尺度对齐求和后**统一舍入一次**，半步**远离零**；支持现有 ReLU、Concat。
- **晶渡 B（`jingdu-b`）**：每个 Dense 整层只接受**一个权重尺度**；偏置量化为**有符号 16 位**整数（越界即硬约束阻挡）；INT32 累加并给出上界证明；每次重量化（含权重、偏置、各张量重量化与输入编码）的半步**取偶数**；Add **两侧先各自舍入到输出尺度，再相加和裁剪**；支持 ReLU、Concat。允许通过 `options.weight_scales` 重选 B 的层尺度，或通过 `options.input_scale_overrides` 插入输入重量化边界改写算子边界；任何改写后的发布资格仍须来自目标执行器在固定留出集上的实际输出。

完整验收（真实 HTTP、独立临时 SQLite、重启双实例、发布件 CLI 子进程）：

```bash
python3 -m examples.target_acceptance
python3 -m examples.walk targets   # 同一验收的走查入口（随 examples.walk all 一起运行）
```

验收固定三组证据：① 分歧图上同一探针 A 判「散射」、B 判「透射」，Add 整数分别为 `[33,32,-70]` 与 `[33,31,-70]`，两目标均生成确定身份发布件并通过资格、激活通道、重启与 CLI 复核；② 偏置陷阱图上 B 默认适配报告 `bias_int16_range`（偏置码约 8.9e7/-7.1e7，超出 INT16），A 同输入可执行，尺度改写后的 B 发布件也可执行；③ 8 行 `stress` 分群上 B 全部翻转而 A 全对，B 的分群门槛结论为 `rejected` 且激活返回 422，A 同门槛通过并可推理。浏览器「双目标适配」页签提供同样的适配、对照、资格、激活与核验入口。

## 本地验证

```bash
python3 -m compileall -q quartzferry examples
python3 -m examples.walk all
python3 -m examples.target_acceptance
```

走查使用独立临时 SQLite 实例和真实 HTTP 操作，可以按 `.project-runtime.json` 单独执行每条流程（含 `python3 -m examples.walk targets`）。正式自动化测试套件延后。双目标验收脚本额外用子进程运行磁盘发布件 CLI 并在第二个服务实例上复核重启一致性。算子数值、门槛和输入边界见 `PROJECT_SPEC.md`。
