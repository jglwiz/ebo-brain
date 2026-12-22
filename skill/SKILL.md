---
name: ebo_brain
description: 面向 Enabot EBO SE 机器人的大脑与空间记忆主入口技能，内部通过本机 HTTP 接口自动调用 ebo_body 与常驻大脑后台服务完成毫秒级实时视觉定位、多房间宏观拓扑查询、正向导航建议卡与小地图路线同步、受限单步看图驾驶（含防盲倒时长上限与视觉转向阻力检测）、受限安全探索建图，以及任务前后的抓拍、离座、自动回充、休眠与释放单会话。作为日常操作 EBO SE 的首选入口；底层画质或速度档位调整、精细电气遥测、剧集离线校验或桥接排障使用 `ebo_body` 技能。
---

# EBO Brain 空间记忆、导航建议与受限驾驶

入口：本技能同目录下的 `bin/ebo_brain.ps1`（通过同目录 `bin/brain.config.json` 自动定位 `ebo_brain` 项目目录与本机 CUDA Python 环境，不存放任何机器人凭据）。所有子命令均返回 UTF-8 JSON，包含 `ok` 字段与结构化结果或报错信息。

**常驻后台毫秒级复用**：本技能优先直连本地常驻大脑服务（默认 `http://127.0.0.1:18588`），复用常驻显卡视觉编码器（从约 8 秒冷启动降至约 20 毫秒）并与 Skydive 网页小地图、屏幕提示词实时同步；后台未运行时按需自动拉起或回退单次进程，空闲或休眠自动释放显存。可用 `--no-daemon` 显式走单次进程。

在 Windows PowerShell 中按以下方式定位并调用入口：

```powershell
$skillDir = '<本 SKILL.md 所在目录>'
$brain = Join-Path $skillDir 'bin\ebo_brain.ps1'
& $brain status
```

## 子命令清单（统一输出 UTF-8 JSON）

可选全局前置参数：`--store <记忆库目录>`、`--data <数据目录>`、`--body-repo <ebo_body 目录>`、`--url <桥接地址>`、`--no-auto-start`、`--no-daemon`。

| 子命令 | 常用参数 | 拉起后台 / 唤醒 | 用途与返回 |
| --- | --- | --- | --- |
| `status` | 无 | 否（纯只读） | 查询 `ebo_body` 后台在线/电量/充电/唤醒状态、本地记忆库统计与多房间宏观拓扑摘要 |
| `memory topology` | 无 | 否（纯离线） | 返回面向 Agent 的多房间宏观拓扑摘要（名称、视觉地标、连通关系、已建图/待探索状态与禁止区，不倾倒底层细碎节点） |
| `memory list` | 无 | 否（纯离线） | 列出全部已记地点节点、房间中文名、备注、邻居、阻塞边与代表缩略图绝对路径 |
| `memory init-seed` | `[--force]` | 否（GPU 离线） | 用 `data/` 下本地采样数据构建默认记忆库（已有库时需传 `--force`） |
| `memory import-episode` | `<剧集目录> [--zone explore] [--stride 1]` | 否（GPU 离线） | 将一个 `ebo.worldmodel.v1` 剧集目录增量导入记忆库并生成缩略图 |
| `memory import-dir` | `<图片目录> [--zone explore] [--manifest-split mapping] [--contains ...] [--stride 1]` | 否（GPU 离线） | 将图片文件夹或数据集序列增量导入记忆库 |
| `memory label` | `<node_id> [--zone <区域>] [--label <名称>] [--notes <备注>]` | 否（纯离线） | 为节点赋予或修正房间区域、可读名称与备注（按当前 `room_priors.json` 允许区校验，拒绝归入禁止区） |
| `memory route` | `--to <目标房间或节点> [--from <起点节点>]` | 否（纯离线） | 规划最短无阻塞拓扑路径并返回正向导航建议卡（支持房间口语别名如"卧室"、"客厅"、"走廊"、"充电座"） |
| `memory block-edge` | `<src> <dst> [--unblock]` | 否（纯离线） | 手动标记或解除两节点间的通道阻塞状态 |
| `advice` | `[--to <目标>] [--live] [--wake] [--save-snapshot <绝对路径>]` | `--live` 是；休眠默认不唤醒 | 返回结构化**导航建议卡**（当前位置与朝向、房间级路线、永不盲倒的正向一步建议、附近禁止区提醒与多房间宏观拓扑） |
| `goto` | `<目标房间或节点> [--wake] [--snapshot-dir <目录>]` | 可选实时定位；**不盲目移动** | **纯建议模式**：先硬校验禁止区，再规划最近入口路线、同步下发至 Skydive 网页小地图与屏幕提示词，并返回导航建议卡；运动指挥权严格归 Agent，绝不自动盲走 |
| `localize` | `--image <本地图>` \| `--live [--wake] [--save-snapshot <绝对路径>] [--update-memory] [--zone explore]` | `--live` 是；休眠默认不唤醒 | 离线图片定位或实机实时抓拍定位，返回匹配节点、房间中文名、融合分、几何一致块数、朝向偏移提示与宏观拓扑 |
| `step` | `--ly <前后> --rx <转向> [--duration 0.5] [--zone explore] [--wake] [--new-session] [--save-snapshot <绝对路径>]` | 是；需显式 `--wake` | 执行单步 Agent 视觉引导移动并立即完成 GPU 重定位、跨光照归并与动作边入图（单步后退时长硬上限 `0.5s` 仅用于脱困；原地转向自动检测视觉转动量，若几乎未转自动温和补推力重试一次并提示检查贴墙或履带缠发） |
| `explore` | `[--strategy auto\|pan_right\|pan_left] [--max-steps 6] [--step-duration 0.7] [--zone explore] [--record] [--wake] [--snapshot-dir <目录>]` | 是；需显式 `--wake` | 执行受限安全探索建图闭环（默认对称转向推力 `0.55`、自动重置会话防伪边、同位置跨光照归并防节点膨胀、在充电座时自动离座、遇卡死后退换向、异常触发急停；支持同步录剧集） |
| `snapshot` | `--output <绝对路径> [--wake]` | 是；需显式 `--wake` | 通过 `ebo_body` 抓拍实时高清 JPEG 并返回亮度诊断 |
| `wake` / `sleep` | 无 | 是 | 唤醒休眠中的机器人或令其进入休眠 |
| `undock` / `dock` | `dock [--wait] [--timeout 60]` | 是 | 轻柔离座或发送自动回充（`--wait` 轮询直至确认 `charge > 0`） |
| `release` | 无 | 否 | 释放机器人唯一客户端会话给手机官方 ROLA 应用 |

## 安全、看图与协作规程

1. **运动指挥权归 Agent，地图与大脑只给建议**：跨房间行驶时先用 `memory topology` 或 `goto <房间>` 获取路线建议与同步网页小地图，再由 Agent 结合实拍画面逐帧调用 `step` 稳步穿门绕障（或由 Skydive 看控制网页画面与小地图提示词操作控件）。
2. **禁止长距离盲倒，转向默认对称并看阻力诊断**：EBO 无后视摄像头，`step` 对后退时长设有 `0.5s` 硬上限（仅限贴墙脱困短退）；沿历史反向路段移动时必须先原地掉头再正向看路前进。实机木地板原地转向建议推力 `0.45..0.65`（默认 `0.55` 左右对称）；若 `step` 返回 `turn_diagnostics.resistance_warning`，应及时查看是否贴墙或提醒用户清理履带毛发。
3. **所有移动任务先看图确认安全**：执行 `step` 或 `explore` 前，先用 `localize --live --save-snapshot` 或 `snapshot` 拍图并用图像工具实际查看前方与周围障碍；到达目标或新建节点后检查实拍图与缩略图。
4. **休眠不静默打扰**：机器人处于休眠态时，`localize --live`、`snapshot`、`explore`、`step` 默认拒绝唤醒；仅在用户明确需要操作机器人时传入 `--wake`。
5. **严格遵守配置的禁止区（如厨房、卫生间等）**：在房间先验（`room_priors.json`）中标记为 `access: forbidden` 的区域会在路径规划、`goto`、`advice`、`step`、`explore` 与网页目标设定阶段于唤醒移动前直接硬拦截；经过敞开门口时只可直行路过，严禁拐入。
6. **任务收尾必回充或休眠并释放会话**：实机测试或行驶完成后，若机器人已离座应引导调用 `dock --wait` 确认回到充电座（若远离充电座且用户不需要继续移动则令其 `sleep`），最后调用 `release` 将单会话还给手机 ROLA 应用。
7. **凭据与隐私隔离**：严禁读取、打印或复制 `ebo_body/config/` 下的任何凭据文件；本技能抓拍的中间观察图默认放在 `$env:TEMP\ebo_brain\`，记忆库与缩略图仅保存在本地忽略目录 `ebo_brain/data/memory_store/`，不纳入版本库。

## 常用示例

```powershell
# 1. 只读查询状态与多房间宏观拓扑（不唤醒机器人）
& $brain status
& $brain memory topology

# 2. 规划路线、同步小地图目标并获取正向导航建议卡（不盲目行驶）
& $brain goto "卧室"

# 3. 实时抓拍并毫秒级复用常驻服务定位
& $brain localize --live --wake --save-snapshot "$env:TEMP\ebo_brain\now.jpg"

# 4. Agent 单步看图引导移动并自动检测转向阻力与记边建图
& $brain step --ly 0.0 --rx 0.55 --duration 0.45 --zone living_room --wake --save-snapshot "$env:TEMP\ebo_brain\turn.jpg"
& $brain step --ly 0.45 --rx 0.0 --duration 0.7 --zone corridor --wake --save-snapshot "$env:TEMP\ebo_brain\fwd.jpg"

# 5. 任务收尾：自动回充并释放单会话
& $brain dock --wait --timeout 60
& $brain release
```
