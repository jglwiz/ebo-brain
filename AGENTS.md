# AGENTS.md

## 项目

`ebo_brain` 是面向 Enabot EBO SE 的独立智能与空间记忆项目, 与同级底层纯 Go 硬件桥接仓库 `ebo_body` (`../ebo_body`) 彻底解耦. 本项目通过本机 HTTP 接口驱动身体执行探索与导航闭环, 并独立维护日常主入口技能 `ebo_brain` (与 `ebo_body` 技能互斥, 不做跨仓拼装, 不保留旧名 `ebo` 技能). 整体架构与取舍见 [doc/dev/design.md](doc/dev/design.md).

- 当前正式子项目:
  - `memory/`: 增量拓扑-语义视觉空间记忆与离线数据导入 (入口见 `memory/__init__.py`, `memory/spatial_memory.py`, `memory/ingest.py`).
  - `body_client/`: 面向 `ebo_body` 本机 HTTP API 的客户端与安全限幅封装 (入口见 `body_client/__init__.py`, `body_client/client.py`).
  - `brain/`: 大脑统一 JSON 命令行入口与受限探索/拓扑导航闭环 (入口见 `brain/__init__.py`, `brain/navigator.py`, `brain/cli.py`).
  - `panel/`: 面向视觉 Agent 优先的网页与 Windows WebView2 桌面遥控端, 含右下角紧凑只读空间小地图与充电座真值位姿融合 (入口见 `panel/__init__.py`, `panel/server.py`, `panel/map_state.py`, `panel/web/index.html`, 安装与启停见 `scripts/install_panel.ps1`, `scripts/start_panel.ps1`, `scripts/stop_panel.ps1`).
- 技术栈: Python 3.11+、PyTorch (CUDA 推理)、OpenCV、NumPy、PyAV、.NET 10 WinForms + WebView2 (可选桌面壳).

## 环境与命令

- 推荐运行环境: Python 3.11+ 环境 (按 [requirements.txt](requirements.txt) 安装 PyTorch、OpenCV、PyAV、NumPy; 建议使用带 CUDA 加速的 PyTorch 环境, 可通过环境变量 `EBO_BRAIN_PYTHON` 指定解释器).
- 运行全部离线单元测试 (在仓库根目录执行, 纯 CPU + 本地 mock HTTP, 不连接机器人):
  ```powershell
  python -m unittest discover -s memory/test -v
  python -m unittest discover -s body_client/test -v
  python -m unittest discover -s brain/test -v
  python -m unittest discover -s panel/test -v
  ```
- 大脑统一命令行入口 (在仓库根目录执行): `python -m brain.cli status` / `memory list` / `localize --image <图>` / `memory route --to <房间>`.
- 构建安装桌面遥控端 (`EBO Brain 遥控.lnk`) 或启停本机面板服务 (`127.0.0.1:18588`): `powershell -ExecutionPolicy Bypass -File ./scripts/install_panel.ps1` / `start_panel.ps1` / `stop_panel.ps1`.
- 安装或刷新独立 `ebo_brain` 技能 (`-Scope local|global|all`, 绝不触碰 `ebo_body`): `powershell -ExecutionPolicy Bypass -File ./scripts/install_skill.ps1 -Scope all`.

## 目录职责

项目采用 "共享数据 + 多子项目 + 统一任务与工作区" 结构:

- `data_example/`: 公开抽象示例数据模板 (与 `data/` 结构 1:1 对称, 含虚构多房间默认 `memory_store/default/room_priors.json` 与 `map_layout.json`, 运行时找不到 `data/` 下私人文件则自动回退).
- `data/`: 本机全部私人数据与家庭地图包 (整目录忽略, 不提交版本库):
  - `data/memory_store/default/`: 本地完整家庭地图包 (`graph.json`, `features.npz`, `thumbnails/`, 以及个人家庭 `room_priors.json` 与 `map_layout.json`).
  - `data/episodes/`: 新版世界模型级剧集 (`ebo.worldmodel.v1`).
  - `data/sessions/`: 运动、转向与视角采样批次.
  - `data/ace_samples/`: 建图、留出、回访、标定与原始录像抓拍.
- `<sub_project>/`: 独立功能子项目 (如 `memory/`, `body_client/`, `brain/`, `panel/`), 各自按需包含源码及以下标准子目录:
  - `<sub_project>/config/`: 仅存放与具体家庭无关的纯软件通用默认配置 (`body.json`, `brain.json`, `panel.json`, 公开入库且运行直接读取).
  - `<sub_project>/doc/`: 本子项目专题资料与设计文档.
  - `<sub_project>/test/`: 本子项目正式测试.
- `repo/reference/`: 外部参考项目, 不作为正式代码依赖.
- `repo/worktree/`: 临时 Git worktree, 以项目根为基准, 不嵌套创建.
- `task/<task-name>/`: 任务计划、调查、原型实验及验证证据. 实验默认直接放在任务目录; 文件较多时按需建立 `lab/`.
- `doc/dev/`: 项目级稳定开发约定、设计原因、取舍及排障经验.
- `doc/user/`: 项目级用户帮助.

正式代码和测试不得依赖 `task/` 或 `repo/` 中的临时内容. 实验形成的正式实现与测试应整合到对应 `<sub_project>/` 目录, 有长期价值的结论写入所属文档.

## 实现与验证

- 先阅读相关源码、配置和测试, 沿用现有实现方式. 不为假设中的未来需求增加抽象、配置项或兼容路径.
- 原型实验先明确问题和可观察的成功条件, 记录实际结果及适用条件. 实验通过不代表整合后的功能已验证.
- 按行为变化执行相关检查, 区分已验证事实和未验证部分. 不为机械完成流程添加只复述实现的测试.

<!-- development-doc:start -->
## 开发文档

公共开发资料放根 `doc/dev/`，项目级用户文档放 `doc/user/`，模块资料放 `<sub_project>/doc/`。局部设计按主要维护归属靠近模块，不因有多个调用方就上移到项目级。专题文件用具体主题名；`design.md` 仅用于整体设计及导航，有实际需要时才创建，入口位置为 `doc/dev/design.md` 或模块 `<sub_project>/doc/design.md`。

路径以所属项目根为基准；嵌套独立项目以自身目录为根，内部子模块仍用 `<sub_project>/doc/`。源码直接位于项目根时，项目设计仍放 `doc/dev/design.md`。

严格执行上述文档结构，不设置其他目录布局或旧路径兼容入口。

已有文档可随开发、需求纠正和排查结论更新；Agent 也可有节制地按需新建或拆分文档，无需用户点名或再次确认。优先复用已有资料，不按类型清单生成整套文件。初始化只配置 Agent 指令与已有资料导航，不自动补文档或空目录。

按任务读取已有入口与相关资料；入口不存在时直接搜索，不添加悬空链接。设计重点记录原因、取舍和踩坑经验，实现细节查代码与测试。理由未知时不编造，预期与实现不符时指出差异。

只更新受影响的内容和引用；无变化时不改文档。新文件须有实际内容并服务当前任务，遵守用户明确限定的操作范围。

当前已有文档导航:
- [项目总览](README.md)
- [整体设计与架构取舍](doc/dev/design.md)
- [身体接口客户端契约](body_client/doc/http-contract.md)
- [大脑命令行接口契约](brain/doc/cli-contract.md)
- [网页与桌面控制面板契约](panel/doc/panel-contract.md)
- [独立技能模板](skill/SKILL.md)
<!-- development-doc:end -->

## Git 与本地产物

`/repo/`、`/task/`、`/data/`、`/local/` 与 `/.agents/` 按顶级文件夹整体忽略, 同时全局屏蔽常见位图照片/截图后缀, 不进入版本库提交 (公开展示仅限脱敏或合成示意图). 修改范围内的文件时保留无关改动, 不擅自删除已有任务或实验产物; 确需清理时遵循工作台约定移入回收站. 初始化和实验本身不意味着授权暂存、提交或发布.
