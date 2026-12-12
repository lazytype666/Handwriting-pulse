# 笔迹脉搏 · Handwriting Pulse

> 一张面向大学数学（高等数学、线性代数、概率统计）的**端云协同智能演算草稿纸**：看懂你写到哪一步、分得清你是在深度心算还是真卡壳、忍住绝不直接泄题，并在弱网与断网环境下依然保持端侧独立伴学。

配套文档：[前后端开发需求文档 (Dev PRD)](docs/FULLSTACK_DEV_REQUIREMENTS.md) · [个性化学习智能体说明书](docs/LEARNING_AGENT_SPEC.md) · [数据库交互模式设计](docs/DATABASE_INTERACTION_DESIGN.md) · [后端部署与接口说明](backend/README.md)

---

## 一、我们具体做什么、为什么做、有什么价值

* **为什么要做**：做数学推导题时，真正拖慢效率的往往不是完全没学过，而是推到一半卡住却说不清卡在哪。拍照搜题和数学计算笔记直接把答案拍在脸上，容易产生“好像看懂了”的错觉；对话式 AI 需要停笔敲公式或拿套索反复圈选，严重打断心流；传统错题本只记最终对错，丢掉了“当时卡在哪一步变形”的过程信息。
* **具体做什么**：采用**“云端开局一次编译 + 端侧 `< 1MB` 双小模型实时接管 + 独立学情智能体后端”**的端云协同架构。学生只需像在普通草稿纸上一样自然书写：
  1. **开局 1 次图谱预解**：拍照裁剪或粘贴任意新题，由多模态/推理模型拆解出每一步的动态采分权重（`stepLogits`）、常见漏项陷阱权重（`pitfallLogits`）、6 风格分级提示并强制封存最终答案（接入托管后端时自动复用 Redis + PostgreSQL 云端共享图谱缓存）。
  2. **做题全程免圈选无感伴随**：每笔抬手由手机本地 `832.4 KB` INT8 双流网络实时运行——**网络一**识别空间符号软概率与版面骨架并按采分点比对进度（抗潦草连笔误判）；**网络二**融合个人书写快慢基线与单笔形状语义，判别 6 类认知状态，并由**跨步心算保护盾**主动压低正常思考时的误弹窗；真卡壳或踩陷阱时毫秒级递出防剧透 `L0~L3` 分级提示。
  3. **弱网与断网三级本地自治**：
     * **导题后断网（飞行模式）**：单题采分权重、陷阱规则与多风格提示均已缓存在本地，演算跟踪与提示 **100% 无损运行**；
     * **纯离线冷启动**：端侧两个神经网络照常识别算式骨架与个人卡壳节奏，配合内置高数/线代/概率离线题谱、本机 ML Kit 离线识题（APK 构建）与本地领域线索库合成离线 `L0~L3` 提示；
     * **可选局域网本地小模型**：支持通过 `EXPO_PUBLIC_EDGE_LLM_URL` 接入本机/局域网推理服务，零外网依赖。
  4. **题后过程性学情沉淀**：单题结束后按推导顺畅度、卡顿与踩坑折算 8 大大学数学考点的 **Process-BKT** 掌握度，沉淀本地数字孪生并按需同步至 FastAPI 后端生成 14 天趋势斜率教练报告。

---

## 二、全栈工程架构与已落地模块

### 1. 移动端前端（React Native + Expo + TypeScript，Expo Go 零原生崩溃兼容）

| 模块 | 目录 / 文件 | 已落地能力 |
| :--- | :--- | :--- |
| **高频笔迹采集** | [`src/capture/`](src/capture/) | Skia + Worklets UI 线程 `>= 60Hz` 触点采样、单调毫秒时间戳、橡皮擦除、逐笔撤销/重做与清空确认 |
| **端侧双流神经核** | [`src/engine/`](src/engine/) | 10 通道 `EdgeMathGraphNet` + 7 类 `StrokeGraphEdgeHead` + TAMER 语法束归并；连续软后验 `graphLogits.ts` 比对；14 维因果 `CognitiveStateNet` + 心算保护盾；7 维上下文 LinUCB 6 风格路由；`832.4 KB` 纯 TS INT8 权重包 [`edgeNeuralWeights.ts`](src/engine/edgeNeuralWeights.ts) |
| **可选 ONNX 原生加速** | [`onnxSyntaxAdapter.ts`](src/engine/onnxSyntaxAdapter.ts)、[`onnxModelLoader.ts`](src/engine/onnxModelLoader.ts) | 非 Expo Go 构建支持按纯 TS **SHA-256** 校验热下发 `edge_math_encoder.onnx` 与 `edge_math_coverage_decoder.onnx`（CoMER Coverage 自回归解码）；Expo Go 自动回退纯 TS 核 |
| **学情报告中心（FR-01）** | [`src/ui/CoachAgentView.tsx`](src/ui/CoachAgentView.tsx) | 累计会话/完题概览、8 大考点 Process-BKT 进度条（高亮薄弱 Top 3）、6 项书写与心算习惯仪表盘、三级降级可勾选教练诊断卡与云端孪生恢复 |
| **图谱对齐诊断（FR-02）** | [`src/ui/DiagnosticsPanel.tsx`](src/ui/DiagnosticsPanel.tsx) | 实时展示当前匹配步骤、推进度 `stepProgress`、关键锚点缺口 `anchorGap`、实时歧路概率 `pitfallProb` 与跨步脉冲 |
| **识题与托管网关（FR-03）** | [`src/ui/QuestionEditor.tsx`](src/ui/QuestionEditor.tsx)、[`src/agent/backendSession.ts`](src/agent/backendSession.ts) | 匿名 `device_uuid` 自动换取短期 JWT；配置后端后自动切换托管 VLM 识题与云端共享图谱缓存；支持裁剪图一键重识计时与连续失败引导 |
| **脱敏导出与贡献（FR-05）** | [`src/ui/ExportDialog.tsx`](src/ui/ExportDialog.tsx)、[`src/export/`](src/export/) | 导出 `v2.0-annotated` JSON；提供默认关闭的显式勾选开关，授权后同步去身份样本至研究服务器 |
| **自带 API Key 设置（BYOK）** | [`src/ui/ApiSettingsView.tsx`](src/ui/ApiSettingsView.tsx)、[`src/config/apiConfig.ts`](src/config/apiConfig.ts) | 顶栏「设置」支持用户直接填入自己的 OpenAI 兼容 API Key（内置阿里百炼/DeepSeek/智谱/硅基流动/OpenAI 预设）、独立 VLM、托管后端或局域网 Ollama，支持一键测速与本机私有持久化 |

### 2. 独立智能体后端与数据库交互模式（FastAPI + PostgreSQL 16 + Redis 7）

后端工程位于 [`backend/`](backend/)，本地未配置 PostgreSQL / Redis 时自动无缝运行于 SQLite WAL + 进程内 LRU 缓存，配置环境变量或 `docker compose up -d` 即可切换至生产级 PostgreSQL 16 + Redis 7：

* **身份与跨设备合并 (`BR-01`)**：`POST /v1/auth/device-session`、`/v1/auth/refresh`、`/v1/auth/bind`（单事务原子迁移合并匿名设备的历史会话与数字孪生）+ 单设备滑动窗口限流。
* **幂等过程遥测入库 (`BR-02`)**：`POST /v1/telemetry/session` 启用 Pydantic `extra="forbid"` 从协议层拦截任何原始 `(x, y, t)` 坐标；单事务内按 `session_id` 执行 `ON CONFLICT DO NOTHING` 幂等插入并递增 `server_twin_version`，写后失效 Redis 读缓存。
* **共享图谱缓存与 VLM 代理 (`BR-03`)**：`POST /v1/graph/prewarm` 采用 **Read-Through + Write-Through + Single-Flight** 架构（Redis 热缓存 → PostgreSQL `solution_graph_cache` 递增 `hit_count` → 商业 LLM/领域编译器写穿回填），`POST /v1/vlm/recognize` 隐藏前端商业 API Key。
* **14 天趋势诊断与多端恢复 (`BR-04`)**：`POST /v1/agent/coach-report` 聚合近 14 天同考点会话计算近 7 天 vs 前 7 天周环比斜率（涂改率/边界长停/动量变化）；`GET /v1/twin/{user_id}` 带越权保护（403）与 Cache-Aside 缓存。
* **授权样本冷存储与 BKT-EM 校准 (`BR-05`)**：`POST /v1/dataset/annotated-session` 强校验显式授权、自动剥离姓名/学号/班级/手机号/邮箱后落盘冷存储并写入 `dataset_contributions`；配套周级离线导出与 8 考点 Process-BKT EM 校准脚本 [`backend/scripts/weekly_retrain_and_bkt_em.py`](backend/scripts/weekly_retrain_and_bkt_em.py)。

> 6 张表完整 ER 图与 5 种数据库交互时序详见 [DATABASE_INTERACTION_DESIGN.md](docs/DATABASE_INTERACTION_DESIGN.md) 与 [001_init_schema.sql](backend/sql/001_init_schema.sql)。

---

## 三、本地快速运行

### 1. 启动安卓移动端（Expo Go 扫码即用）

准备 Node.js 24.x 与 npm，手机安装对应 Expo SDK 58 的 Expo Go 并与电脑处于同一局域网：

```sh
git clone https://github.com/lazytype666/Handwriting-pulse.git
cd Handwriting-pulse
npm install
npm run typecheck
npm start
```

不填写任何密钥即可直接体验全离线 6 道高数/线代/概率图谱示例、端侧双流网络、离线分层提示与「学情报告」离线诊断。若需接入商业模型或托管后端，**既可以直接在手机 App 顶栏点击「设置」填入你自己的 API Key 并一键测试连通（本机私有保存，优先于环境变量）**，也可以复制 [.env.example](.env.example) 为 `.env.local` 按需填入：

| 环境变量 | 说明 |
| :--- | :--- |
| `EXPO_PUBLIC_AGENT_BACKEND_URL` | （推荐生产方式）FastAPI 托管网关与智能体后端地址（如 `http://192.168.x.x:8000`），启用后前端免配明文 API Key |
| `EXPO_PUBLIC_LLM_BASE_URL` / `KEY` / `MODEL` | （可选直连方式）OpenAI 兼容商业大模型，供无独立后端时直接识题、预解图谱与生成诊断 |
| `EXPO_PUBLIC_VLM_MODEL` | （可选）单独指定视觉识题模型（默认与上方 Base URL / Key 共用） |
| `EXPO_PUBLIC_EDGE_LLM_URL` | （可选）本地或局域网模型地址（如 Ollama `http://auto:11434`） |
| `EXPO_PUBLIC_ONNX_MODEL_BASE_URL` | （可选，仅 Dev Client / APK）ONNX 模型热下发基址与 SHA-256 校验值 |

### 2. 本地打包正式签名 Android APK（无需云端排队）

项目已内置 Expo 原生配置插件 [`plugins/withPenPulseAndroid.js`](plugins/withPenPulseAndroid.js)（自动注入 ML Kit 离线中文 OCR 反射防混淆规则、`usesCleartextTraffic`、Windows 短路径 CMake 编译与真机双架构 `arm64-v8a + armeabi-v7a`），以及一键构建脚本 [`scripts/build-release-apk.ps1`](scripts/build-release-apk.ps1)（默认 `EXPO_NO_DOTENV=1` 避免打包进私人 Key）：

```powershell
# 需本机已安装 JDK 17 与 Android SDK（设置 ANDROID_HOME / JAVA_HOME）
# 可选传入正式签名证书环境变量 PENPULSE_KEYSTORE_PATH / PENPULSE_STORE_PASSWORD / PENPULSE_KEY_PASSWORD
.\scripts\build-release-apk.ps1
```

### 3. 启动独立 FastAPI 后端

```sh
# 方式 A：本地零配置启动（自动使用 SQLite WAL + 进程内 LRU 缓存）
cd backend
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# 方式 B：PostgreSQL 16 + Redis 7 + FastAPI 一键容器化启动
cd backend
docker compose up -d

# 运行后端全链路集成测试（覆盖 BR-01 ~ BR-05）
pytest backend/tests/test_api_e2e.py -v
```

---

## 四、模型实测基准与工程校验状态

| 模块 | 当前状态 | 关键指标与验证结果 |
| :--- | :--- | :--- |
| **10 通道 `EdgeMathGraphNet` + `StrokeGraphEdgeHead`** | **已完成训练与双端量化** | 基于 Google MathWriting 2024（`32,000` 训练 / `1,600` 验证 / `4,000` 留出测试 + `2,000` 笔画边图样本）训练：`real_val_CER = 0.2571`、`Edge_Val_Acc = 98.61%`；4K 测试集 `Greedy_CER = 0.2741`。TS INT8 权重包体积 **`832.4 KB`**，单次 TS 编码平均约 `26.8 ms` |
| **可选 `CoverageMathSeq2SeqDecoder`** | **PyTorch / ONNX 已导出校验** | 参数 `0.65M`（`2534.7 KB` ONNX，ORT 最大数值差 `4.77e-06`），前端已通过 `onnxModelLoader.ts` 支持 SHA-256 校验热加载 |
| **14 维图谱融合 `CognitiveStateNet`** | **端到端贯通；待真人数据微调** | PyTorch ↔ ORT 差 `1.43e-06`，Pure-TS 6 分类预测一致 `6/6`，单窗耗时 **`1.4~1.5 ms`**；当前基于合成轨迹验证，后续将通过 `BR-05` 收集真实人类 `2.0-annotated` 会话做留一交叉验证微调 |
| **全栈前后端与数据库闭环** | **全部自检通过** | 前端 `npm run typecheck`（`tsc --noEmit`）0 报错；后端 `pytest backend/tests/test_api_e2e.py` 全用例通过（覆盖 JWT 鉴权、422 坐标拦截、幂等入库、两级共享图谱缓存、14 天周环比诊断、跨设备账号合并与 PII 脱敏） |

---

## 五、打包安卓 APK

应用包名 `app.inkpulse.notebook`（`eas.json` 已预置 `development` 与 `preview` 配置）：

```sh
npm install --global eas-cli
eas login
eas init
eas build --platform android --profile preview
```

[贡献指南](CONTRIBUTING.md) · [MIT 许可证](LICENSE)
