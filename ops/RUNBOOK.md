# 晶渡双实例组滚动切换运行手册

本目录是**部署操作台**，不改动晶渡产品代码（`quartzferry/` 与 `examples/` 保持原样）。
全部工具仅依赖 Python 3.11 标准库，在本机用真实进程演示：

- 两组实例 **blue（8701/8702）** 与 **green（8711/8712）**，四个进程打开**同一个 SQLite 持久库**（WAL）；
- 一个本机入口网关 **8690**，按原子状态文件把新请求转发给当前活动组，组内轮询；
- 通道 `amber-cpu` 的发布、409 乐观锁、请求内版本固定均由产品代码 `quartzferry/berth/` 提供，操作台只编排。

## 1. 布局与安全机理

| 事实 | 实现位置 | 说明 |
| --- | --- | --- |
| 多进程共享持久库 | `storage/database.py`（WAL，每请求一个连接） | 任一实例的激活立即可被其余实例读到；无进程内缓存 |
| 请求固定版本与计划 | `berth/serve.py` | `score` 先读当前版本，再沿 资格→计划 取快照，返回 `revision/plan` |
| 原子激活与并发保护 | `berth/revisions.py` | `expected_revision` 不匹配即 409，版本只追加 |
| 历史恢复 | `POST restore` | 新增一条版本记录，绑定旧版本的资格与计划 |
| 候选探针（计划未激活也可跑） | `ops/instance.py` 的 `/ops/candidate-probe` | 复用产品 `walk()` 整数内核，只读共享库，不触碰通道 |
| 存活检查 | `ops/instance.py` 的 `/ops/healthz` | 真实打开一次共享库连接，区别于“端口在听” |
| 入口切流 | `ops/gateway.py` 的 `/ops/switch` | 临时文件 rename 原子改写活动组，访问日志记录切流事件 |
| 在途请求 | 网关 `X-QF-Hold` 钩子 | 响应体扣住到切换后才发出，客户端全程处于读取中；请求进入时固定的旧版本不变 |

## 2. 命令参考（均可重复执行）

所有命令从仓库根目录运行；`--run <名称>` 选择独立运行目录 `ops/.state/<名称>/`。

```bash
# 一键拉起：共享库 + 四实例 + 网关 + 基线 r1(P100) + 候选证据(P97) + 冻结预期探针
python3 -m ops.bootstrap up --run rollout-1
python3 -m ops.bootstrap status --run rollout-1      # 进程、pid、存活、网关状态
python3 -m ops.bootstrap down --run rollout-1        # 优雅停止（保留库与日志）

# 部分就绪演示：green 的 8712 注入数值故障（存活正常、探针偏置 +0.25）
python3 -m ops.bootstrap up --run rollout-bad --faulty-port 8712

# 滚动切换（退出码 0 成功；3 候选未就绪；4 预热期间版本被改）
python3 -m ops.cutover --run rollout-1 --candidate green
# 模拟“值守拿着预热时的旧预期 r1，期间被他人改版”的 409 安全停止
python3 -m ops.cutover --run rollout-1 --candidate green --pinned-expected 1

# 入口持续流量（--hold 让请求跨过切换时刻，演示在途固定旧计划）
python3 -m ops.traffic --run rollout-1 --count 20 --interval 0.2
python3 -m ops.traffic --run rollout-1 --count 1 --hold 4 --label in-flight

# 事后核对：访问日志每个请求的 revision/plan 与共享库版本链逐项比对
python3 -m ops.audit_cli --run rollout-1

# 三次完整场景（成功切换 / 部分就绪+409 / 恢复后推理），记录写入 ops/records/
python3 -m ops.demo_all
```

### 手动恢复（通道级，不需要切网关）

```bash
# 任一实例均可，产品接口；r2 → 追加 r3，固定回 r1 的资格与计划
curl -s 127.0.0.1:8711/qf/v1/restore -H 'Content-Type: application/json' \
  -d '{"name":"amber-cpu","expected_revision":2,"restore_revision":1}'
# 入口随后的请求即返回 r3 + r1 的计划（所有进程重读同一共享库）
```

### 入口级回退（不依赖通道恢复时）

```bash
curl -s 127.0.0.1:8690/ops/switch -H 'Content-Type: application/json' \
  -d '{"group":"blue","reason":"manual-rollback"}'
```

## 3. 滚动切换流程（`ops/cutover.py` 状态机）

1. **基线读取**：记录通道当前版本 `rN` 与入口活动组；候选计划此时**尚未激活**。
2. **候选探针（不接单也可做）**：对候选组每台实例先 `/ops/healthz`，再对指定资格跑
   `/ops/candidate-probe`，逐元素比对冻结的预期 `logits / class / clipped / plan / ABI`。
3. **任一实例不过即安全停止**：不激活、不切流；通道保持 `rN`，入口保持旧组，旧实例继续接单。
4. **原子激活**：以 `expected_revision=rN` 提交；若期间被其他值守改版，产品层返回 409，
   本次切换停止，入口不动。
5. **入口切流**：网关原子改活动组，落 `switch` 事件（含精确时刻）。
6. **旧组排空**：读访问日志确认旧组不再出现新请求，在途请求用进入时固定的旧计划完成。
7. **复核**：经入口推理，回显版本、资格、计划必须与共享库发布快照一致。

## 4. 运行记录怎么读

- `ops/records/demo1-success.json` 等：结构化记录（时间线、就绪判定、安全停止、审计结论）。
- `ops/.state/<run>/gateway/access.jsonl`：每个请求一行，含 `at/completed_at`、活动组、
  上游端口、`revision/plan`、`hold_s`；切换为 `event=switch` 行。
- `ops/.state/<run>/shared/crystal.sqlite3`：共享持久库，可直接用 sqlite3 核对
  `berth_versions`（只追加）与 `objects` 中 资格→计划 内容身份。
- `ops/.state/<run>/*/port-*.log`、`gateway.log`：各真实进程的启动与运行日志。

## 5. 演示故障注入说明

`QF_PROBE_BIAS=1`（仅 `--faulty-port` 启动的实例）只在操作台探针返回值上加固定偏置，
产品 `/qf/v1/score` 路径完全不受影响，默认关闭。它用来制造“存活检查通过、数值探针失败”
的部分就绪实例，避免为演示而破坏产品内核。
