# LLM-GPU-Assembly（LLM 算力计算）

> 一款 **纯原生、零 HTML / 零 Electron** 的开源大模型显存与算卡评估桌面工具（macOS SwiftUI + Windows Avalonia 原生单文件 `.exe`），帮助你快速算清私有化部署大模型到底需要 **几张什么显卡、几台服务器、多快响应、多少电费与百万 Token 成本**。

![主界面全景](docs/screenshots/01-main-calculator.png)

## 立即下载（v1.5.0）

前往 [GitHub Releases v1.5.0](https://github.com/sdnmw/LLM-GPU-Assembly/releases/tag/v1.5.0) 下载对应系统安装包：

| 平台 | 安装包 | 说明 |
| --- | --- | --- |
| **Windows 10 / 11 (x64)** | [`LLM-GPU-Assembly-v1.5.0-Win64.exe`](https://github.com/sdnmw/LLM-GPU-Assembly/releases/download/v1.5.0/LLM-GPU-Assembly-v1.5.0-Win64.exe) | 纯原生单文件 `.exe`（无黑框、不内嵌 HTML/WebView，双击即用） |
| **macOS 14+ (Apple Silicon & Intel)** | [`LLM-GPU-Assembly-v1.5.0-macOS-Universal.dmg`](https://github.com/sdnmw/LLM-GPU-Assembly/releases/download/v1.5.0/LLM-GPU-Assembly-v1.5.0-macOS-Universal.dmg) | SwiftUI 原生通用二进制，拖入 `Applications` 即可使用 |

> **macOS 首次打开提示**：由于开源版本暂未经过 Apple Developer 商业公证，首次打开若提示「无法验证开发者」，请右键点击应用图标选择 **打开**，或在终端执行：
> ```bash
> xattr -cr "/Applications/LLM 算力计算.app"
> ```

---

## 核心特性

### 1. 算力与卡数一站式实时计算
- **24 款主流大模型**：覆盖 DeepSeek V4.1-Flash / V4-Flash / V3.2、Qwen3 / Qwen2.5、Kimi K2、GLM-4.5、Gemma 等，精准区分 Dense 与 MoE、GQA / MLA / CSA+HCA / CSA2+CED 注意力机制。
- **统一二进制 GiB 计算**：优先采用已核验官方 Checkpoint 权重索引（消除十进制 GB 与二进制 GiB 混用导致的 7% 显存误差），并自动计算 TP 并行下的 KV Cache 复制倍数（如单 KV 头模型在 TP=8 下的 8× 副本）。
- **6 组常见业务场景预设**：智能问答、RAG / Dify 工作流、编程 Agent、长文档分析、深度思考推理、超长多轮 Agent 一键套用，支持单机 / 多机分布式（IB XDR/NDR、RoCE v2、25GbE）/ 多机多副本部署拓扑。
- **提前拦截 OOM 翻车**：当单机显存预算不足或临界时自动红/橙牌预警，并直接给出跨机所需节点与卡数。

![OOM 红牌告警与跨机建议](docs/screenshots/02-oom-warning.png)

### 2. 直连 ModelScope / Hugging Face 拉取官方真实权重
- 内置在线模型仓库浏览器（支持 **ModelScope 魔搭**、**HF-Mirror 国内镜像**、**Hugging Face**）。
- 自动读取 `model.safetensors.index.json`、`.safetensors`、`.gguf` 分片真实字节数与 `config.json` 架构参数，一键锁定官方真实体积导入算卡。

![在线拉取官方真实权重](docs/screenshots/03-model-hub-import.png)

### 3. DeepSeek-V4-Flash 单机公开实测卡片
- 收录 NVIDIA H20、RTX PRO 6000 Blackwell、L20、RTX 5090、RTX 4090 及华为昇腾 910B / 910C 共 **7 组单机公开测试报告**，附原始报告链接与 **「一键载入到计算器」**。

![DeepSeek V4 Flash 实测卡片](docs/screenshots/04-benchmark-cards.png)

### 4. 58 款国产与 NVIDIA 加速卡硬件规格库
- 覆盖 NVIDIA（GB300/GB200/B300/B200/H200/H100/H20/RTX PRO 6000/6000D/5000 72GB & 48GB/5090/L20 等）、AMD MI355X/MI300X、Intel Gaudi 3、华为昇腾（950/910C/910B/910B4/300I Duo）、寒武纪、沐曦、天数智芯、海光 DCU、摩尔线程、昆仑芯、壁仞/燧原、Apple Silicon。

![58 款加速卡硬件规格库](docs/screenshots/05-hardware-catalog.png)

### 5. Roofline 性能、电费 TCO 与透明公式导出
- 芯片与量化路径差异化校准（区分原生 FP4 / Marlin 反量化 / 昇腾 W8A8），估算 TTFT、TPOT、单路吞吐、并发总吞吐。
- 内置机房 PUE、工业电价、服务器底座价与折旧年限模型，算出 **月度/年度电费、月度 TCO 与百万输出 Token 成本**。
- 展开查看完整的 **7 步公式代入过程**，支持一键导出 **Markdown 评估报告** 与带 UTF-8 BOM 的 **CSV 表格**。

![性能估算、TCO 成本与公式推导](docs/screenshots/06-tco-and-formula.png)

---

## 项目结构

```text
LLM-GPU-Assembly/
├── Sources/              # macOS 原生版本源码 (SwiftUI + AppKit)
├── Info.plist            # macOS Bundle 元数据 (v1.5.0)
├── AppIcon.icns          # macOS 应用图标
├── build.sh              # macOS Universal (arm64 + x86_64) 编译脚本
├── package_dmg.sh        # macOS .dmg 打包脚本
├── WindowsNative/        # Windows 原生版本源码 (.NET 8 + Avalonia UI, 零 HTML)
│   ├── Assets/           # 内嵌 catalog.json 与多分辨率 AppIcon.ico
│   ├── Models/           # 数据模型
│   ├── Services/         # ComputeEngine / ModelHubService / ReportExporter
│   ├── Views/            # 原生桌面 UI 视图
│   └── build_win_exe.sh  # 跨平台一键构建单文件 Win64 .exe 脚本
└── docs/screenshots/     # README 预览截图
```

## 从源码构建

### macOS (SwiftUI)
需要 macOS 14+ 与 Xcode Command Line Tools：
```bash
./build.sh
./package_dmg.sh
```

### Windows (Avalonia .NET 8 单文件 `.exe`)
需要 `.NET 8 SDK`（支持在 Windows、macOS 或 Linux 上交叉编译）：
```bash
./WindowsNative/build_win_exe.sh
# 或在 Windows PowerShell 中直接执行：
# dotnet publish WindowsNative/LLMComputeCalculator.csproj -r win-x64 -c Release --self-contained true -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true -p:EnableCompressionInSingleFile=true
```

## 开源协议

本项目基于 [MIT License](LICENSE) 开源，欢迎 Star、提 Issue 或 PR 补充更多模型与国产算力卡实测数据！
