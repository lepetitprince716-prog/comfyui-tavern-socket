# ComfyUI-TavernSocket

**[English](README.md)** | **简体中文**

**零独立进程、零前端 JS、零额外 pip 依赖** 的 ComfyUI 活体酒馆插座节点——直接寄生于 ComfyUI 原生 `aiohttp` 同端口 `/tavern/*`，把任意复杂的现代 ComfyUI 工作流变成 SillyTavern 即插即用的零跨域出图后端。

推荐搭配前端伴侣扩展 **[ST-TavernDirector](https://github.com/lepetitprince716-prog/st-tavern-director)** 一键接通使用；未安装前端扩展时，也可直接兼容原版 SillyTavern 内置 ComfyUI 出图面板。

## 核心特性

- **Live Canvas 活体跟画布（`00_Live_Canvas.preset`）**：无需导出或手改 API JSON——你在 ComfyUI 网页上刚跑通什么工作流（SDXL / Illustrious / Flux / Anima / 子图），酒馆出图就自动沿用那张画布，内置双标记防自污染与重启缓存。
- **内置 9 套跨代架构开箱预设 + 拖入 `.png` / `.json` 自定义预设**：`presets/` 自带 **Anima（极速 Turbo / 高清 HD）**、**SDXL Illustrious (`eps`)**、**NoobAI (`v-pred` + ZSNR)**、**Pony V6**、**MOSS-Image (`int8`)**、**Krea-2 Turbo**、**Qwen-Image 2.1** 与 **Flux.1 Dev FP8** 标准工作流模板（自动匹配同名 `.prefix.txt` 起手词）；也可随时往 `ComfyUI/input/tavern_presets/` 放入自定义预设。
- **同架构底模权重一键热覆盖（`model_override`）**：通过 `/tavern/models/object_info` 自动枚举本机全部 `checkpoints` 与 `diffusion_models`，在酒馆面板直接搜索切换同架构下的任意底模文件，无需为每颗模型重复存 JSON（自带 `ckpt` / `unet` 加载器防呆拦截，绝不跨架构混插出噪点）。
- **默认锁死原画布分辨率 + 空镜自动横屏**：默认保留预设原生 Latent 尺寸（完整识别 `EmptyLatentImage`、`EmptySD3LatentImage`、`EmptyFlux2LatentImage`），彻底杜绝原版酒馆默认 `512×512` 毁图；收到空镜背景指令时自动按等面积翻转为 `16:9` 横屏。
- **纯结构化动态 LoRA 插链**：按真实图拓扑自动决策——仅当根加载器为 `CheckpointLoaderSimple` 且含有效 CLIP 权重时串接 `LoraLoader`，其余 `UNETLoader` / `CLIPLoader` / `BasicGuider` 等现代架构一律串接 `LoraLoaderModelOnly`，并通过 `assert_consistent` 拓扑不变量校验，绝不污染下游 `FaceDetailer` 等细修分支。
- **零 CORS 本机 LoRA 检索与 `ref.png` 定妆参考脸**：复用酒馆原生 `/api/sd/comfy/vaes` 通道返回过滤 `.pth` 后的纯净 LoRA 列表与触发词；支持 `TavernPinRef` 后台线程验图重编码（上限 `15 MB` / `16 MP`）并原子写入 `input/tavern_chars/<sha8>/ref.png`。
- **防误杀 `/interrupt` 与局域网令牌保护**：本机回环（`127.0.0.1`）免配置直连；跨设备局域网访问强制校验 `/tavern/t/<token>`（首次启动自动生成于 `user/tavern_socket/token.txt`）；中断请求仅清理本插座提交的任务，绝不误杀人工画布渲染。

## 安装方法

克隆至 `ComfyUI/custom_nodes` 目录后重启 ComfyUI 即可（零 pip 依赖）：

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/lepetitprince716-prog/comfyui-tavern-socket.git
```

- **同机连接地址**：`http://127.0.0.1:8188/tavern`
- **跨设备局域网地址**：在运行 ComfyUI 的机器浏览器打开 `http://127.0.0.1:8188/tavern/setup` 查看自动生成的 `/tavern/t/<token>` 路径，配合 `ST-TavernDirector` 点击「⚡ 一键接通插座」即可自动写入工作流与同步全部 LoRA。

## 可选显式插槽与 `civitai.red` 云端旁路

- 大多数工作流**无需添加任何特殊节点**即可自动识别注入；多分支复杂工作流或接入 IPAdapter / ReferenceLatent 锁脸时，可在画布挂入 `tavern` 分类下的 `TavernPromptSlot`、`TavernNegativeSlot`、`TavernAvatarSlot`。
- `cloud-civitai-worker/` 目录附带 `<= 150` 行的独立 Cloudflare Worker，将 `civitai.red` 封装为 100% 同构的 `/tavern/t/<token>/*` 接口，支持 `whatif=true` 单张 Buzz 预算硬上限拦截与本地/云端一键双模切换。

## 运行测试

```bash
./check
```

## 开源协议

Apache-2.0
