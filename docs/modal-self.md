# 在自己的 Modal 账号跑 WHALE self

以下命令都在 Mac 的项目根目录执行。镜像从团队 GitHub 仓库取当前 commit，先提交并推送当前分支。运行期间保留同一个 checkout、Modal workspace 和 environment，以及本地的 `.candidate-control/modal-self/`。里面保存着 CPU 镜像凭据和每一次提交的 App ID。

## 登录和准备

```bash
mkdir -p .candidate-control
uv venv --python 3.14 .candidate-control/modal-client
source .candidate-control/modal-client/bin/activate
uv pip install --python "$VIRTUAL_ENV/bin/python" modal==1.6.3 matplotlib==3.10.8
modal token new
modal token info
python tools/modal_self.py plan
```

浏览器中选择有课程 credit 的账号。终端的 `Workspace` 和 `User` 应与预期相符。如果此前已登录，可以先用 `modal token info` 核对。新终端只需回到项目目录并重新执行 `source .candidate-control/modal-client/bin/activate`。在 Usage & Billing 页面核对余额、到期时间和 spend limit。个人 workspace 可以将抵扣 credits 后的自付限额设为 $0。共享 workspace 的限额由成员共用。[Modal 账单说明](https://modal.com/docs/guide/budgets)

```bash
python tools/modal_self.py prepare
```

等到 `CPU preparation passed`。这里会产生 CPU 构建费用。当前分支从固定版本的公开 Lichess 数据生成三份 parquet，验证内容指纹 `91c2fe70efad772c`，并下载当前实验用的 4B 权重。准备结束前会用另一个 CPU 容器挂载模型卷，重新核对权重文件。首次申请 GPU 前还会核对模型卷 ID，以确认使用了准备环境时的 workspace 和 environment。数据或依赖验证失败时，看这条命令的日志，修好后再运行 prepare。

## 第一轮

```bash
python tools/modal_self.py pilot
python tools/modal_self.py watch
```

看到提交记录里的 `app_id` 后可以关闭电脑。第二条命令每 15 秒查看一次进度。第一轮使用 seed 42、256 题 × 8 次训练采样、两次搜索 × 三个候选。控制器保存训练与搜索阶段，验证实际权重更新、proposer 与 solver 的权重一致以及六个候选的去向，然后释放 GPU。整个实验计划仍是十轮，最终评测为 256 题 × 8 次。

| 命令 | 用途 |
| --- | --- |
| `python tools/modal_self.py status` | 看一次 App 状态、阶段、答题数、显存和最近进度时间。结束后显示第一轮核对结果和剩余时长。 |
| `python tools/modal_self.py logs` | 看云端启动和阶段日志。每个阶段的原始子进程输出也存在 Volume 的 `/modal-control/*.log`。 |
| `python tools/modal_self.py stop` | 直接向最近一次提交的 App ID 发送停止请求，再读回状态；看到 stopped 表示已停止。中途停时，未完成的阶段下次重算。 |
| `Ctrl-C` | 退出本地 watch 或 logs。云端任务继续。 |
| `modal app list` | 如果提交时断线，通过 App ID 或 `whale-ladder-gpu-yubo-whale-self-s42` 名称核对。 |
| `modal volume get whale-ladder-gpu-yubo-whale-self-s42 /modal-control/cycles.log -` | 读取当前尝试的训练与搜索控制器日志。阶段详细日志在同一卷的 cycles 目录。 |
| `modal volume get whale-ladder-gpu-yubo-whale-self-s42 /modal-control/failure.json -` | 查看启动器记录的错误和失败阶段。节点被强制终止时，最后一条错误可能来不及保存。 |
| `python tools/modal_self.py export` | 在本地生成曲线和报告。第一轮之后即可导出部分结果。 |

## 预算和续跑

单任务固定两张 H100 80 GB、24 个物理 CPU 核、256 GiB RAM。按现有价格约 $11.08/小时。第一轮执行限时两小时（约 $22.15），连同预留的 10 分钟启动时间按约 $24 规划。启动器的累计预算为 **11 小时，约 $121.84**，每次另从这 11 小时中预留 10 分钟给容器启动。正常结束的尝试使用记录的实际执行时长，强停后缺少结束记录的尝试计入整段申请。实际账单另含镜像准备、存储和传输，以 Modal 为准。[Modal 定价](https://modal.com/pricing)

第一轮失败或超时，先查看阶段日志处理原因。`proposer-check` 的 `check_workdir/check_result.json` 会记录预期文件、模型请求写入的路径和实际读回结果。若写入检查失败且正式训练尚未开始，提交修复后，在 Mac 上执行：

```bash
python tools/modal_self.py refresh
```

`refresh` 使用 `.candidate-control/modal-self/cpu.json` 记录的原镜像。在原镜像上更新 Git 代码，用 CPU 离线复验原来的依赖、棋题和模型权重，并让独立的 Node 进程在实际结果卷写入一个临时文件，由 Python 读回。CPU 验证可能产生费用。验证成功才会保存新凭据，旧凭据另存为 `cpu-im-*.json`。找不到原凭据或安装输入已变化时会直接报错。有已有凭据时，`prepare` 也会进入这一复用流程。

看到 `CPU refresh passed` 或 `CPU refresh already passed` 后，可单独运行 `pilot`。真实 4B 调用 Write 的结果由 GPU 预检验证。上一次容器退出时装在临时盘的 GPU 内核会在新容器里重新准备。原结果卷、失败日志和预算记录会保留。正式训练开始后，续跑须使用相同的实验版本。

如果第一轮已核对通过、App 显示 `stopped`，先看第一轮用时、账户余额和 `status` 显示的下一次可用时长，再续跑。例如，选择最多八小时：

```bash
python tools/modal_self.py resume --hours 8
```

可填小数，最短 1 小时。预算不足会在申请 GPU 前拦住。每次尝试接着同一个 Volume，在启动新阶段前检查剩余时间，并留出结束和保存时间。因为原始训练阶段内部没有逐题 checkpoint，强停时这一阶段可能整段重算。脚本不会自行提交下一次尝试。

## 下载和附加实验

```bash
python tools/modal_self.py export
open .candidate-control/modal-self/reports
```

完整主实验通过后，`whale-self-report.tar.gz` 包含各轮指标 CSV、最终测试 mean@8 和 best@8、PNG/PDF、最终 harness、配置和计时信息。最终测试完成前，`partial/` 只有通过验证的训练阶段的曲线和 CSV。导出在 Mac 上执行，可在 GPU 已释放后重复运行。

以下两条按需要选择，目标目录必须是新目录。下载模型前确认本地磁盘空间。第一条下载第 10 轮模型和训练恢复状态，也可改成更早的已保存轮次。第二条下载整个实验卷，包括各轮 checkpoint、搜索记录、第一轮失败日志及所有运行凭据。跨平台搬运要保留这些输入并处理记录中的容器绝对路径。

```bash
python tools/modal_self.py checkpoint 10 "$HOME/Downloads/krill-cycle10"
python tools/modal_self.py backup "$HOME/Downloads/krill-whale-self-volume"
```

## 在 Stampede3 做 checkpoint 对比

按两台机器的分工，在 Modal 依次运行 `pilot` 和 `resume`，直到十轮 WHALE_self 和最终测试通过，先在 Mac 上 `export` 主实验报告。保留结果 Volume，等 Stampede3 分配到节点后，单独运行原始 4B 与最终 WHALE_self 4B 的对比。两个模型读同一份第一轮搜索反馈，各有六个候选名额，最后由同一个 solver 在 240 道题上评分。

迁移时可以只取对比和出报告用到的文件。下面的两列分别是 Modal 结果 Volume 内的位置和 Stampede3 上的放置位置。两边 `name=whale_self-stampede3-self-matched-s42`，Stampede3 的 `state=$SCRATCH/krill/whale-self-s42/runs/cycles/$name`。使用与 Modal 主实验一致的代码版本，将输入转移并核对后再启动 compare。

| Modal 输入 | Stampede3 位置 |
| --- | --- |
| `/cycles/$name/c10-train/checkpoints/$name/global_step_10/hf/`，包含权重、tokenizer 和隐藏文件 `.merge_complete` | `$state/c10-train/checkpoints/$name/global_step_10/hf/` |
| `/cycles/$name/` 下的 `passed.json`、`cycle-plan.json`、`results.json`、`timing-report.json`、`final-harness.py` 和 `provenance-*.json` | 放在 `$state/` 下，保留原名 |
| `whale_self-c1-search/passed.json` 和 `whale_self-c10-search/passed.json` | 保留在 `$state/` 下的同名子目录 |
| 读取 `/cycles/$name/whale_self-c1-search/harness-run-dir`，取其指向的 `/harness-runs/<该次搜索目录名>/` 整个目录 | 例如放到 `$state/whale_self-c1-search/context/`，把 TACC 副本的 `harness-run-dir` 写成这个目录在 TACC 上的绝对路径 |

转移后可先在 Stampede3 登录节点检查第一轮反馈路径和主实验记录。以下命令使用默认运行目录，校验在前台执行。

```bash
name=whale_self-stampede3-self-matched-s42
state="$SCRATCH/krill/whale-self-s42/runs/cycles/$name"
python3 - "$state" <<'PY'
import json
import re
import sys
from pathlib import Path

state = Path(sys.argv[1]).resolve()
first = state / "whale_self-c1-search"
context = first / "context"
model = state / "c10-train/checkpoints" / state.name / "global_step_10/hf"
for phase in (state, first, state / "whale_self-c10-search"):
    if json.loads((phase / "passed.json").read_text()).get("passed") is not True:
        sys.exit(f"Missing passing result in {phase}")
incumbent = (context / "logs/accepted_harness.txt").read_text().strip()
if not re.fullmatch(r"h[0-9]+", incumbent) or not (context / "harnesses" / incumbent / "harness.py").is_file():
    sys.exit("Missing accepted harness")
for filename in (".merge_complete", "config.json", "tokenizer_config.json"):
    if not (model / filename).is_file():
        sys.exit(f"Missing {model / filename}")
shards = list(model.glob("*.safetensors"))
if not shards or any(p.stat().st_size == 0 for p in shards):
    sys.exit("Missing or empty model weights")
pointer = first / "harness-run-dir"
if pointer.exists():
    if pointer.read_text().strip() != str(context):
        sys.exit(f"Existing search at {pointer} points elsewhere. Check the destination.")
else:
    with pointer.open("x") as stream:
        print(context, file=stream)
print("Comparison inputs located")
PY
```

在已分配的 H100 节点、项目根目录执行 `bash ladder/run_stampede3_self.sh compare`。启动器会准备固定版本的原始 4B 和棋题，评分时还会核对最终模型的权重摘要。中断后在下一次 allocation 用相同的目录重跑 `compare`，已经保存的提案批次和候选评分会被复用。最终合并报告由 TACC 写到 `$WORK/krill/artifacts/whale-self-s42/`。

### 如果选择在 Modal 做对比

只有主实验通过且 Modal 预算还有足够余量时才运行，例如显式申请两小时。完成后再次 export，Modal 报告包会加入对比结果。

```bash
python tools/modal_self.py compare --hours 2
python tools/modal_self.py watch
python tools/modal_self.py export
```
