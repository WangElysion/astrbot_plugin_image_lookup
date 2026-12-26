# 多引擎搜图（astrbot_plugin_image_lookup）

给 AstrBot 的 LLM 提供“自己决定何时搜图”的能力：既有**以图搜图**，也有**按描述找图**，还提供单独的**发图**工具。
插件不修改 AstrBot 核心，也不替换内置的文字网页搜索；工具是否调用由模型按对话意图决定。

- 版本：0.1.0
- 适配：AstrBot >= 4.30.5, < 5
- 仓库：<https://github.com/WangElysion/astrbot_plugin_image_lookup>
- 安装位置：`AstrBot/data/plugins/astrbot_plugin_image_lookup/`

## 给 LLM 的工具

| 工具 | 作用 | 说明 |
| --- | --- | --- |
| `reverse_image_search` | 以图搜图：找来源/原帖/出处/作者或相似图 | **后台任务**，调用后立即返回，完成后由 AstrBot 唤醒主 Agent 汇报结果。图片自动取当前消息 → 引用消息 → 会话最近图片；也可传 `image_url`。可选 `query`、`region`、`force`。 |
| `find_image` | 按文字描述找图（如“99A 坦克的照片”） | 同步返回候选编号、标题、来源页；**不会自动发图**。 |
| `send_image` | 把最近一次搜图结果里的指定图片发到当前会话 | `image_ids` 来自上面两个工具结果中的编号（如 `img_3`）。只在用户明确想看图时调用。 |

`find_image` 的结果只是候选，是否发图由 LLM 判断：用户只是核实某个东西长什么样、找线索或补充信息时，模型可以根据标题/来源直接回答，不必发图。

## 引擎

以图搜图：
- DeepSeek Search API `image_to_image`（Key 默认复用 AstrBot 网页搜索的 DeepSeek Key）
- Yandex 以图搜图（免 Key，可能遇到验证码）
- IQDB（免 Key，较慢；二次元/插画库）
- Google Lens（SerpAPI，需 Key；先上传到 SerpAPI 的 `image` 接口再检索，不经过第三方图床）
- SauceNAO（需 API Key；匿名 API 已被 SauceNAO 关闭）

按描述找图：
- DeepSeek Search API `text_to_image`
- Bing 图片（免 Key，解析异步列表页）
- Google Images（SerpAPI，需 Key）

百度的 `graph.baidu.com/upload` 在 2026-12-27 实测对无浏览器票据的请求返回 `{"status":1,"msg":"Reject"}`；v1 暂不接入百度，避免把必然失败的引擎放进来。

## 处理流程

1. **取图**：`reverse_image_search` 优先使用 `image_url`；否则按 `image_source` 取当前消息 / 引用消息 / 该会话最近 5 分钟图片（`recent_image_ttl_seconds` 可调）。当前消息含多张图时用 `image_index` 选第几张。
2. **预处理**：Pillow 解码、EXIF 转正、透明通道铺白、长边缩到 `image_max_edge`（默认 1600）、重新编码 JPEG；同时计算原图 dHash。
3. **多引擎并发**：每个引擎独立超时（默认 40 秒；IQDB 至少 70 秒），一个失败不影响其他。
4. **指纹核验**：下载候选图（优先原图地址，失败再试缩略图/原图元数据），与原图比对 dHash：距离 ≤ `hash_same_threshold`（默认 8）标“同一张”，≤ `hash_similar_threshold`（默认 20）标“相似”，其余标“不符”；未下载到则“未验证”。这只说明图是否相近，不等于一定是原帖/原作者。
5. **去重与排序**：按页面/图片地址去重；同一张 > 相似 > 未验证；按引擎轮转取候选，避免单个引擎占满列表。
6. **缓存**：仅当有候选时写入 SQLite（`data/plugin_data/astrbot_plugin_image_lookup/reverse_cache.sqlite`），键包含图片 sha256、引擎列表、阈值、query/region 与解析版本；过期自动清理，`force=true` 跳过缓存。没结果的搜索不缓存。
7. **LLM 结果**：`reverse_image_search` 返回含指纹判定、各引擎状态、带编号候选的文字摘要；`find_image` 返回带编号的候选列表。结果编号在当前会话内保留 1 小时，供 `send_image` 使用。
8. **工具提示**：`on_llm_request` 在 `req.func_tool` 包含本插件工具时，往 system prompt 追加一段很短的 `<image_lookup_tools>` 提示，明确 `send_image` 可用；避免工具较多时模型漏看发图工具。

## 配置（插件面板）

主要项：
- `deepseek_api_key` / `serpapi_key` / `saucenao_key`：留空的 Key 会依次尝试 `provider_settings.websearch_deepseek_key`、`provider_settings.websearch_serpapi_key` 与环境变量；支持换行或逗号分隔多个 Key。
- `deepseek_base_url`：默认 `https://api.deepseek.com`，自动补 `/v1/tools/search`。
- `proxy`：例如 `http://127.0.0.1:7897`；填 `direct` / `none` 强制直连；留空沿用 AstrBot 进程环境变量代理。
- 引擎开关：`enable_deepseek`、`enable_yandex`、`enable_iqdb`、`enable_google_lens`、`enable_saucenao`、`enable_bing_images`、`enable_google_images`。Google Lens/Google Images 需要 SerpAPI Key，SauceNAO 需要自身 Key。
- 结果数量：`max_results_per_engine`（默认 5）、`max_results_total`（以图搜图返回给模型的总数，默认 12）、`find_default_count`（默认 5）。
- 核验：`verify_candidates`（默认 12；0 关闭）、`hash_same_threshold`、`hash_similar_threshold`、`iqdb_min_similarity`。
- 缓存与取图：`cache_enabled`、`cache_days`、`recent_image_ttl_seconds`、`max_send_images`、`max_input_mb`、`download_max_mb`、`image_max_edge`、`image_jpeg_quality`。
- 网络与过滤：`allow_fake_ip`（Clash fake-ip 时需要，默认开）、`blocked_domains`（每行/逗号分隔域名，来源页或图片域名命中时过滤）。

注意：默认只开启不依赖付费 Key 的引擎（DeepSeek 复用 AstrBot 现有 Key、Yandex、IQDB、Bing）。Google Lens、Google Images、SauceNAO 默认关闭，填 Key 后自行打开。

## 发给会话的图片与临时文件

- `send_image` 把候选图片下载并重新编码成 JPEG，写入 `AstrBot/data/temp/astrbot_plugin_image_lookup/` 后通过 `event.send(MessageChain)` 发送；启动/发送时会清理超过 1 小时的文件。
- 不把图片 base64 或 API Key 写进日志；引擎原始错误会先擦除 Key 再返回给模型。
- 下载候选图时只允许公网 HTTP(S)，拒绝本机、私网、链路本地地址和带用户名密码的 URL；最多 3 次重定向，每次重定向重新校验；限制大小与超时。

## 安装

1. 把仓库放进 `AstrBot/data/plugins/astrbot_plugin_image_lookup/`，例如：

   ```bash
   git clone https://github.com/WangElysion/astrbot_plugin_image_lookup.git AstrBot/data/plugins/astrbot_plugin_image_lookup
   ```

2. 安装依赖：`pip install -r AstrBot/data/plugins/astrbot_plugin_image_lookup/requirements.txt`（AstrBot 通常已自带同版本 httpx 与 Pillow）。
3. 重启 AstrBot，或在 WebUI 插件管理中重载插件。
4. 确认使用该插件的人格在「工具」白名单里勾选了 `reverse_image_search`、`find_image`、`send_image`（AstrBot 的人格工具是显式列表）。
5. 可选：在插件配置中按需填写 `serpapi_key` / `saucenao_key`，然后打开对应引擎。`deepseek_api_key` 留空时会尝试复用 AstrBot 的网页搜索 DeepSeek Key 或 provider key。

仓库本身不包含任何 API Key 或个人凭据；请只在自己的插件配置里填写。

## 离线测试

需要 Python 3.10+，并安装依赖：

```bash
pip install -r requirements.txt
python tests/test_offline.py
```

测试只覆盖解析器、dHash、图片预处理、格式化、缓存和候选序列化，不访问网络，也不需要 API Key。

## 已知限制

- Yandex 对部分出口/网络会返回验证码或空壳页；出现时只影响 Yandex 一个引擎。
- IQDB 本身很慢，且只对二次元/插画图库有效；返回的相似度只作为线索。
- Google Lens 上传接口单张限制约 500 KB，插件会在超限时自动压缩后重试；仍失败则该引擎报错，不影响其他引擎。
- dHash 对大幅裁剪、旋转、重绘或加水印的图可能失效（会标成相似/不符/未验证），因此结果里保留“未验证”的候选并让模型如实说明不确定性。
- 后台任务结果由 AstrBot 的 `wake_main_agent` 唤醒主 Agent 后呈现；如果 AstrBot 在处理期间重启，后台任务会丢失。
- `find_image` 是同步调用（最长约 90 秒），不会自动发图；`send_image` 只能发送最近 1 小时内、仍在当前会话结果库里的编号。
- 百度以图搜图/百度图片 v1 未接入（见上）。

## License

本项目采用 [MIT License](LICENSE)。
