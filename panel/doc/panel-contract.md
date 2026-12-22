# EBO Brain 网页与桌面控制面板契约

更新日期: 2026-12-22. 本文记录 `panel/` 子项目与 Windows 桌面遥控端 (`EBO Brain 遥控`) 的设计取舍, 端口分工, 常驻大脑接口, 实时定位推送与验证摘要.

## 1. 设计目标与界面取舍 (面向视觉代理优先)

本面板沿用 `ebo-body` 深色驾驶舱结构与全部驾驶控件 (`连续驾驶`, 虚拟摇杆, 方向键, 三档速度限幅, 红色 `紧急停止`, 快捷动作 `唤醒/休眠/回充/停止回充`, `更多功能`), 并在视频画面右下角叠加紧凑只读的多房间示意小地图与一行高对比屏幕导航提示词.

关键界面取舍:

- **极简零冗余**: 不在右侧栏拆分页签, 不在视频左下角重复放文字位置卡片; 小地图顶部单行显示当前房间与目标, 底部单行显示面向视觉代理的简短高对比正向导航提示词与禁区警示 (例如 `左转 -> 去走廊 · 厨房禁入`).
- **紧凑只读小地图**: 宽度与右上角 `当前指令` 卡片对齐, 半透明深色底, 动态渲染当前生效的多房间示意布局 (默认公开抽象模板 `data_example/memory_store/default/map_layout.json`, 个人实际布局保存于被整目录忽略的 `data/memory_store/default/map_layout.json`); 不设放大按钮且不拦截鼠标点击, 避免视觉代理误点弹窗; 顶栏提供 `小地图` 开关一键隐藏.
- **起步档位默认配置**: 针对平滑地面低速静摩擦死区, 默认 `原地转向` 滑块设为 `45%` (`travel=40%`, `pivot=45%`, `steering=10%`).
- **人工管理收入抽屉**: `更多功能` 模态对话框顶部按当前已建图房间动态生成 `整间房快捷目标` 与充电座快捷入口, 下方列具体地标节点, 同时提供立即重定位, 禁止区状态与节点改名.

## 2. 双服务协作与接口边界

| 组件 | 默认监听 | 职责 | 鉴权与敏感数据 |
| --- | --- | --- | --- |
| `ebo-body` 原生桥接 | `http://127.0.0.1:18580` | 硬件协议, 视频流 (WebRTC/HLS), 底层驾驶, 急停, 录像与遥测 | 读取 `../ebo_body/config/bridge_access.json` |
| `ebo-brain` 常驻面板与大脑服务 (`panel.server`) | `http://127.0.0.1:18588` | 托管面板页面, 透明反代身体接口, 提供 SSE 实时位姿推送, 四态实时视觉定位以及供 `ebo_brain` 技能毫秒级复用的常驻大脑 HTTP API | 启动时仅在内存读取 `ebo-body` 同源账号密码, Basic 域 `EBO Brain Panel`, 不落盘任何密钥 |

核心 Brain 扩展接口 (除 `/sleep.svg` 与 `/favicon.ico` 外均需 Basic Auth, 仅绑定本机回环):

- **网页与实时推送接口**:
  - `GET /brain/health`: 返回面板服务标识, 记忆库路径, 节点数与视觉编码器加载状态.
  - `GET /brain/map`: 返回当前生效的多房间布局, 节点与边, 禁止区清单, 当前融合位姿, 目标路线, `advice` 导航建议卡, `macro_topology` 与整间房快捷目标.
  - `GET /brain/events`: Server-Sent Events (`text/event-stream`) 实时推送 `event: map`, 在新位姿落盘, 刹停精定位, 充电座锁定, 目标变更或大脑技能单步执行后毫秒级同步到网页.
  - `GET /brain/topology` / `GET /brain/advice`: 查询多房间宏观拓扑摘要与结构化导航建议卡.
  - `POST /brain/goal` / `POST /brain/localize` / `POST /brain/label`: 网页目标设定 (硬拦截禁止区), 手动强制刷新定位与节点改名.
- **常驻大脑技能复用接口**:
  - `GET /brain/api/status`, `POST /brain/api/localize`, `POST /brain/api/route`, `POST /brain/api/advice`, `POST /brain/api/goto`, `POST /brain/api/step`, `POST /brain/api/label`, `POST /brain/api/block-edge`: 复用常驻显卡编码器消除冷启动延迟, 并在 `goto` / `step` / `localize` 后自动同步小地图并广播 SSE.

## 3. 实时位姿节拍, 防瞬移与显存管理

- **不做移动中前端航位推演**: 小地图位姿始终忠于真实视觉匹配或充电座真值; 前端收到新位姿后按最短角度弧平滑缓动 (`240 ms`, 遵循 `prefers-reduced-motion`).
- **四态视觉定位节拍**:
  1. **刚刹停 (最高优先级)**: 收到 `/stop` 或连续驾驶归零/超时停机后等待 `0.30 s` 稳住车身, 立即抓取新帧执行高优先级精定位并经 SSE 推送.
  2. **移动中**: 约每 `0.40 s` 抓取清晰帧视觉定位, 运动模糊帧自动跳过.
  3. **长时间静止**: 每 `0.8 s` 先做极轻量缩略图亮度差比对; 画面静态时跳过显卡推理仅每 `3.0 s` 低功耗保活, 画面突变 (MAD >= `8.0`) 立刻唤醒重定位.
  4. **充电在座**: 检测到 `charge > 0` 直接锁定布局中配置的充电座锚点, 跳过 GPU 推理 (`0 ms`).
- **跨房双帧防瞬移**: 已稳定定位在某房间时, 视觉识别到跨房间切换需连续 2 帧清晰画面一致才切换房间, 杜绝单帧动态遮挡导致图标瞬移 (强制手动定位, 单步动作完成与充电座真值例外).
- **无锚点新节点朝向继承**: 新探索出的节点若尚未写入 `data/memory_store/default/map_layout.json` 手工锚点, 自动从已标定拓扑邻居 (结合边转向增量) 或最相似已知视觉候选继承落点与朝向.
- **空闲与休眠自动释放显存**: 机器人休眠或无活跃查看器/调用超过 `120 s` 时自动卸载显卡编码器并释放 CUDA 显存, 下次请求自动懒加载恢复.

## 4. 安装, 启动与停止

- 编译安装桌面应用与快捷方式 (`EBO Brain 遥控.lnk`, 与 `ebo-body` 桌面入口并行独立):
  ```powershell
  powershell -ExecutionPolicy Bypass -File ./scripts/install_panel.ps1
  ```
- 单独后台启停本地网页服务 (`http://127.0.0.1:18588/`):
  ```powershell
  powershell -ExecutionPolicy Bypass -File ./scripts/start_panel.ps1
  powershell -ExecutionPolicy Bypass -File ./scripts/stop_panel.ps1
  ```
- 桌面端无界面自检 (验证端口归属, Basic 域, 自动登录与 `/brain/map` 200):
  ```powershell
  Start-Process -FilePath ./local/bin/panel/EboBrainPanel.exe -ArgumentList '--check' -Wait -PassThru
  ```

## 5. 验证摘要 (2026-12)

完整逐次实机浏览器验收记录归档于本机忽略目录 `local/cases/`.

- **离线单元测试**: `panel/test/test_panel_server.py` 全部通过 (覆盖鉴权与页面, `/info` `/drive` `/stop` `/whep` 代理, 定位/整房目标/禁止区硬拦截/改名, 左转逆时针朝向角, 充电座真值锁定, HTTP/1.1 持久连接请求体排空, 无锚点邻居朝向继承与跨房双帧防瞬移, `/brain/events` SSE 推送, `/brain/api/*` 常驻复用, 显存自动卸载以及公开模板回退与本地覆盖).
- **桌面端与真实浏览器端到端验收**: `EboBrainPanel.exe --check` 退出码 `0`; 真实浏览器端到端验证 1080P WebRTC 实时流, 小地图渲染与显隐切换, 默认 `45%` 原地转向档位, 命令行 `goto` 经 SSE 实时同步路线与屏幕提示词以及禁止区硬拦截均通过且零控制台/页面报错.
