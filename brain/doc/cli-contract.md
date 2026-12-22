# 大脑命令行接口契约

更新日期: 2026-12-22.

`brain` 子项目通过统一入口 `python -m brain.cli` 对外提供结构化 UTF-8 JSON 输出 (所有子命令均返回 `ok` 字段与具体结果或报错原因), 供本地脚本与独立 `ebo_brain` 技能调用.

## 1. 配置文件, 常驻复用与记忆存储

- 非敏感默认配置位于 [config/brain.json](../config/brain.json) (含默认对称转向推力 `0.55`, 单步后退时长上限 `0.5 s`, 视觉转向阻力检测阈值 `2.5%` 及常驻后台地址 `http://127.0.0.1:18588`).
- **常驻后台毫秒级复用**: 默认配置下, `status`, `memory topology/route/label/block-edge`, `localize`, `advice`, `goto`, `step` 会优先直连本地常驻大脑面板服务 (`panel.server`), 复用常驻显卡编码器 (实测二次定位约 `42.9 ms`, 消除约 `8 s` 冷启动) 并与 Skydive 网页小地图实时同步; 后台未启动且命令需要视觉推理时自动按需拉起, 失败则无感回退单次进程. 传入 `--no-daemon` 或设置环境变量 `EBO_BRAIN_NO_DAEMON=1` 可强制走单次进程.
- 默认持久化记忆库位于本机忽略目录 `data/memory_store/default/` (包含 `graph.json`, `features.npz`, `thumbnails/` 以及个人 `room_priors.json`, `map_layout.json`; 缺失私人配置时自动回退公开模板 `data_example/memory_store/default/`), 可用 `--store <目录>` 覆盖.

## 2. 子命令分组

| 分组 | 子命令 | 作用与安全边界 |
| --- | --- | --- |
| 只读状态 | `status` | 查询 `ebo_body` 在线状态, 本地记忆库统计与多房间宏观拓扑, 不唤醒机器人 |
| 记忆管理 | `memory topology`, `list`, `init-seed`, `import-episode`, `import-dir`, `label`, `route`, `block-edge` | 查询面向 Agent 的多房间宏观拓扑摘要, 浏览节点与缩略图, 离线建库与增量导入, 给节点命名房间 (拒绝归入禁止区), 规划支持口语别名的最短无阻塞路线与正向建议, 标记阻塞通道 |
| 视觉定位 | `localize --image <图>` / `localize --live [--wake]` | 离线定位单张照片或实机实时抓拍定位 (默认休眠不唤醒), 返回节点, 房间中文名, 融合分, 朝向提示与宏观拓扑 |
| 导航建议 | `advice [--to <目标>] [--live] [--wake]`, `goto <目标> [--wake]` | **纯建议模式 (运动指挥权严格归 Agent, 零盲目移动)**: 硬校验配置中的禁止区 (如 `kitchen`, `bathroom` 等), 规划至目标房间最近入口节点的路线, 同步下发至网页小地图与屏幕提示词, 并返回永不建议盲倒的正向导航建议卡 |
| 单步引导 | `step --ly <前后> --rx <转向> [--duration 0.5] [--zone <区域>] [--wake] [--new-session]` | 执行单步受限移动并立即完成 GPU 重定位, 跨光照归并与动作边入图; 单步后退时长硬上限 `0.5 s` (仅限贴墙脱困); 原地转向自动检测视觉水平位移, 卡转时在安全上限内温和补推力重试一次并返回 `turn_diagnostics` 贴墙/缠发告警; 目标区域为禁止区时唤醒前直接拒绝 |
| 受限探索 | `explore` (`--strategy auto\|pan_right\|pan_left`) | 执行受限安全探索建图闭环 (禁止区前置拦截, 会话重置防伪边, 自动离座, 跨光照同位置外观归并防节点膨胀, 卡死标阻塞并短退换向, 异常触发急停) |
| 生命周期 | `snapshot`, `wake`, `sleep`, `undock`, `dock`, `release` | 常用抓拍与任务收尾透传 (默认回充等待 60 秒), 便于单一 `ebo_brain` 技能完成全流程操作 |

## 3. 已验证测试 (2026-12-22)

- 单元测试位于 [test/test_brain.py](../test/test_brain.py) (7/7 通过), 覆盖视觉水平位移测算, 探索建图与会话防伪边, 单步引导记边/后退时长硬上限/卡转自动补转告警, `goto` 纯建议模式与禁止盲倒提示, 禁止区前置拦截以及全量 CLI JSON 输出.
