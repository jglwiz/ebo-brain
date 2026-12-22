# 身体接口客户端契约

更新日期: 2026-12-21.

`body_client` 负责在 `ebo_brain` 内部与本机 `ebo_body` HTTP 桥接服务 (`http://127.0.0.1:18580`) 通信, 保持双仓完全解耦.

## 1. 配置与凭据隔离

- 非敏感默认配置位于 [config/body.json](../config/body.json): 记录身体仓库默认相对路径 (`../ebo_body`), 本机监听地址与安全限幅; 可通过环境变量 `EBO_BODY_ROOT`, `EBO_BRIDGE_URL`, `EBO_ACCESS_JSON` 覆盖.
- 访问认证仅在进程内存中从 `ebo_body/config/bridge_access.json` (缺失时回退 `config/bridge.env` 中的 Web 访问项) 读取并组装 HTTP Basic 请求头, 不落盘, 不打印, 不返回给调用方.

## 2. 安全护栏与会话规则

- **只读不拉起**: `status`, `telemetry`, `record_status` 均为纯只读接口, 服务未运行时直接返回未运行状态, 不启动桥接也不唤醒机器人.
- **休眠不静默打扰**: `snapshot` 默认要求机器人已唤醒; 休眠状态下除非显式传入 `wake=True`, 否则直接拒绝并报错.
- **按需拉起与空闲释放**: 主动操作发现后台未运行时, 默认通过 `ebo_body/local/bin/ebo-cli.exe` 拉起纯 Go 原生后台并开启 120 秒空闲自动释放单会话.
- **运动硬限幅**: 速度限幅 `[-0.8, 0.8]`, 单次短移时长 `0.05..2.0` 秒, 多段轨迹总时长上限 `15` 秒; 超限参数在客户端即拒绝, 不发往机器人.

## 3. 已验证离线测试

- 单元测试位于 [test/test_body_client.py](../test/test_body_client.py), 通过本机临时 mock HTTP 服务器验证认证头, 休眠拦截, 抓拍解码, 安全限幅, 急停, 卡死状态透传与录像接口字段契约.
