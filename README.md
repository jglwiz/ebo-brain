# ebo-brain

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

面向 **Enabot EBO SE** 的增量拓扑-语义视觉空间记忆、毫秒级实时定位、正向导航建议与视觉代理遥控面板项目。与底层纯 Go 硬件桥接兄弟仓库 [**`ebo-body`**](https://github.com/jglwiz/ebo-body) 完全解耦，通过本机 HTTP API 与 SSE 事件流协作。

> **核心理念**：EBO SE 固件不上报 IMU 与轮式里程计，且室内光照与家具摆设持续变化。本项目采用 **“运动指挥权归 Agent / 视觉驾驶代理，大脑与地图专注实时定位、正向路线建议与安全护栏”** 的双通道架构——既通过独立 `ebo_brain` 技能输出结构化导航建议与受限单步看图控制，也在网页/桌面遥控画面右下角叠加紧凑只读小地图与高对比屏幕导航提示词。

## 双通道协作架构

```mermaid
flowchart LR
  subgraph Channels["双操作通道"]
    Agent["AI Agent · ebo_brain Skill / CLI"]
    Vision["视觉驾驶代理 / 人工操作 (浏览器或桌面端)"]
  end

  subgraph Brain["ebo-brain 常驻服务 (:18588)"]
    API["常驻 Brain API (/brain/api/*) & SSE (/brain/events)"]
    Mem["增量拓扑-语义视觉记忆 (DINOv2-ViT-S/14)"]
    Guard["安全护栏 (禁止区硬拦截 · 防盲倒 · 卡转阻力检测)"]
    Proxy["透明视频与驾驶反代"]
  end

  subgraph Body["兄弟仓库 ebo-body (:18580)"]
    GoBridge["纯 Go 局域网硬件桥接"]
  end

  Agent -->|"JSON CLI (复用常驻显存)"| API
  Vision -->|"1080P 画面 + 小地图 + 屏幕提示词"| Proxy
  API <--> Mem
  API <--> Guard
  Proxy <-->|"HTTP / WHEP / 急停"| GoBridge
  GoBridge <-->|"UDP / RDT MAVLink"| Robot["Enabot EBO SE"]
```

## 视觉导航面板与小地图界面

![ebo-brain 视觉导航面板与小地图界面示意图](doc/assets/brain-panel-overview.svg)

*图示为脱敏矢量示意图（视频区采用 AI 生成的虚构客厅视角，小地图展示 `data_example/` 中的虚构 6 房间示例户型，不含任何真实室内影像或真实家庭户型）。右下角半透明小地图保持只读不抢焦点，顶部单行显示当前位置与目标，底部单行经 SSE 实时推送正向导航提示词与邻近禁止区警示，人工目标管理与节点改名统一收纳在 `更多功能` 抽屉中。*

## 增量视觉记忆与安全闭环原理

```mermaid
flowchart TD
  Frame["实时帧 / 历史剧集帧"] --> Sharp{"清晰度与充电座真值判定"}
  Sharp -->|"charging_on_dock"| DockLock["直接锁定充电座锚点 (0 ms GPU)"]
  Sharp -->|"运动模糊帧"| Skip["弃权跳过, 不污染记忆"]
  Sharp -->|"清晰帧"| Dino["DINOv2-ViT-S/14 提取全局描述子 + 8×14 局部块特征"]
  Dino --> Match["双向最近邻 + 二维一致位移几何校验"]
  Match -->|"跨房双帧一致确认"| Pose["更新融合位姿 + 广播 SSE"]
  Match -->|"跨光照同位置边界命中"| Enrich["跨光照外观吸收 (防节点膨胀)"]
  Match -->|"连续清晰未知画面"| NewNode["新建拓扑节点 + 记录动作边"]
  Pose --> Route{"目标规划与安全护栏"}
  Route -->|"命中禁止区 (如厨房/卫生间)"| Block["唤醒移动前硬拦截"]
  Route -->|"允许区最短无阻塞路径"| Advice["输出正向导航建议卡 + 同步小地图 (永不建议长距离盲倒)"]
```

## 核心特性

- **跨昼夜鲁棒的拓扑-语义视觉记忆（[memory/](memory/__init__.py)）**：采用 `DINOv2-ViT-S/14` 空间多区域全局描述子 + 局部块双向最近邻位移一致性校验，配合模糊帧弃权、非局部闭环门限（防纯白墙误闭环）、防漂移锚点约束与跨光照外观归并。
- **四态实时定位与显存自动管理（[panel/](panel/__init__.py)）**：充电在座零推理真值锁定、移动中 `0.4 s` 清晰帧追踪、刹停 `0.3 s` 高优先级精定位、静止轻量亮度差唤醒；跨房间双帧防瞬移；空闲或休眠超 `120 s` 自动卸载 GPU 编码器释放显存。
- **常驻后台毫秒级热复用（[brain/](brain/__init__.py)）**：命令行与 `ebo_brain` 技能优先直连本地常驻大脑服务，复用了已加载的视觉编码器（消除约 8 秒冷启动，单帧定位降至数十毫秒级），并与网页小地图和屏幕提示词实时同步。
- **硬安全护栏（[body_client/](body_client/__init__.py) + [brain/navigator.py](brain/navigator.py)）**：
  - 房间先验中标记为禁止区的区域在唤醒移动、路径规划、单步控制、探索与网页目标设定前全部硬拦截，且绝不经禁止区中转。
  - 永不建议长距离盲倒（`step` 单步后退时长硬限 `0.5 s` 仅用于脱困，反向路段提示先原地掉头再正向看路）。
  - 原地转向自带基于 OpenCV 的视觉水平位移阻力检测，未见明显转动时在安全上限内温和补推力重试并输出贴墙/阻力告警。
- **独立双技能隔离**：[skill/SKILL.md](skill/SKILL.md) 与 [scripts/install_skill.ps1](scripts/install_skill.ps1) 独立安装 `ebo_brain` 技能，与 `ebo_body` 技能完全互斥、互不覆盖。

## 三层配置与隐私目录隔离

仓库在物理目录上严格区分公开代码、公开示例模板与本地私人数据，所有真实室内照片、录像、个人户型配置与记忆库均在 [.gitignore](.gitignore) 中整体屏蔽：

| 层级 | 目录 | 是否入库 | 用途说明 |
| --- | --- | --- | --- |
| 纯软件默认参数 | `body_client/config/` · `brain/config/` · `panel/config/` | 公开入库 | 端口、速度限幅、定位节拍、显存回收时长等通用参数 |
| 公开抽象示例模板 | `data_example/memory_store/default/` | 公开入库 | 虚构 6 房间示例的 [room_priors.json](data_example/memory_store/default/room_priors.json) 与 [map_layout.json](data_example/memory_store/default/map_layout.json)；缺失私人配置时自动回退 |
| 个人数据与本地产物 | `data/` · `local/` · `task/` | **整目录忽略** | 本机真实地图包（拓扑图、特征、缩略图、个人户型配置）、录制剧集、桌面端编译产物及实机案例归档 |

## 快速开始

### 1. 环境准备

- 先部署并验证同级底层桥接仓库 [**`ebo-body`**](https://github.com/jglwiz/ebo-body)（默认位于 `../ebo_body`，也可通过环境变量 `EBO_BODY_ROOT` 或 [body_client/config/body.json](body_client/config/body.json) 指定路径）。
- 准备 **Python 3.11+** 环境（推荐安装带 CUDA 支持的 PyTorch，再安装其余依赖）：
  - `pip install -r requirements.txt`（详见 [requirements.txt](requirements.txt) 与 [pyproject.toml](pyproject.toml)）
  - 首次运行视觉定位时将自动通过 PyTorch Hub 下载 `facebookresearch/dinov2` (`dinov2_vits14`) 预训练权重。

### 2. 初始化个人房间配置（推荐）

复制公开抽象模板到本机忽略目录 `data/memory_store/default/` 并按自己的实际房间名称、连通关系与禁止区修改：

- 房间语义先验模板：[data_example/memory_store/default/room_priors.json](data_example/memory_store/default/room_priors.json) -> `data/memory_store/default/room_priors.json`
- 小地图布局模板：[data_example/memory_store/default/map_layout.json](data_example/memory_store/default/map_layout.json) -> `data/memory_store/default/map_layout.json`

未复制时，程序会自动回退使用 `data_example/` 中的公开抽象示例模板。

### 3. 启动常驻面板、命令行与安装技能

- **启动本地常驻面板与大脑服务**（默认 `http://127.0.0.1:18588/`）：
  - `powershell -ExecutionPolicy Bypass -File ./scripts/start_panel.ps1`
  - 停止服务：`powershell -ExecutionPolicy Bypass -File ./scripts/stop_panel.ps1`
  - 构建并安装 Windows 桌面快捷方式（可选，需 .NET 10 SDK 与 Edge WebView2）：`powershell -ExecutionPolicy Bypass -File ./scripts/install_panel.ps1`
- **常用大脑统一 JSON 命令行**（在仓库根目录执行）：
  - `python -m brain.cli status`（只读查看身体连接、记忆库统计与宏观拓扑）
  - `python -m brain.cli memory topology`（查看多房间宏观拓扑与禁止区摘要）
  - `python -m brain.cli localize --image ./sample.jpg` 或 `--live --wake`（离线图片或实机实时定位）
  - `python -m brain.cli goto "卧室"`（纯建议模式：规划路线并经 SSE 同步至网页小地图，不自动盲走）
  - `python -m brain.cli step --ly 0.45 --rx 0.0 --duration 0.7 --wake`（受限单步看图移动并记边建图）
  - `python -m brain.cli dock --wait` 与 `python -m brain.cli release`（回充并归还设备单会话给手机 App）
- **安装独立 `ebo_brain` Agent 技能**：
  - `powershell -ExecutionPolicy Bypass -File ./scripts/install_skill.ps1 -Scope local`（支持 `-Scope global` / `all`，或通过 `-PythonExe` / `EBO_BRAIN_PYTHON` 指定解释器）

## 离线单元测试

在仓库根目录运行（纯 CPU + 本地 Mock HTTP，不连接实体机器人，也不依赖本地私人数据）：

- `python -m unittest discover -s memory/test -v`
- `python -m unittest discover -s body_client/test -v`
- `python -m unittest discover -s brain/test -v`
- `python -m unittest discover -s panel/test -v`

## 项目结构与文档导航

- [memory/](memory/__init__.py)：增量拓扑-语义视觉空间记忆引擎（[spatial_memory.py](memory/spatial_memory.py)、[ingest.py](memory/ingest.py)、[单元测试](memory/test/test_spatial_memory.py)）。
- [body_client/](body_client/__init__.py)：`ebo-body` 本机 HTTP 客户端与安全限幅封装（[client.py](body_client/client.py)、[默认配置](body_client/config/body.json)、[接口契约](body_client/doc/http-contract.md)、[单元测试](body_client/test/test_body_client.py)）。
- [brain/](brain/__init__.py)：大脑统一 JSON CLI 与探索/导航建议闭环（[navigator.py](brain/navigator.py)、[cli.py](brain/cli.py)、[默认配置](brain/config/brain.json)、[命令契约](brain/doc/cli-contract.md)、[单元测试](brain/test/test_brain.py)）。
- [panel/](panel/__init__.py)：常驻大脑服务、实时位姿跟踪与面向视觉代理的网页/桌面面板（[server.py](panel/server.py)、[map_state.py](panel/map_state.py)、[index.html](panel/web/index.html)、[默认配置](panel/config/panel.json)、[面板契约](panel/doc/panel-contract.md)、[单元测试](panel/test/test_panel_server.py)）。
- [doc/dev/design.md](doc/dev/design.md)：整体架构设计、双仓边界、空间记忆取舍与隐私分层说明。
- [skill/SKILL.md](skill/SKILL.md) 与 [AGENTS.md](AGENTS.md)：独立技能模板与仓库协作约定。

## 许可与免责声明

- 本项目采用 [**MIT + NO CLAUDE License (MITNC-1.0)**](LICENSE)（SPDX 标识 `LicenseRef-MITNC-1.0`）发布。
- 本项目与 Enabot 无关；运行时按需加载的预训练视觉基础模型权重（如 DINOv2）适用其各自上游开源许可。仓库不包含任何真实室内影像、设备凭据或个人家庭数据。
