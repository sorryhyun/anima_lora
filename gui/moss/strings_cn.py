"""Simplified Chinese strings for the MOSS-Image GUI; assembled in ``gui.moss.strings``."""

from __future__ import annotations

UI: dict[str, str] = {
    "window_title": "MOSS-Image LoRA（alpha）",
    "model_missing": "找不到模型：{path}\n请运行 `make download-model ARGS=moss-base`"
    "（SFT 模型另需 ARGS=moss-sft），或在「高级 → model_dir」中设置，"
    "或在 .env 中设置 ANIMA_MOSS_MODEL_DIR。已有 ComfyUI 的文件时，"
    "可在「高级 → dit / te_file / vae」中指定。",
    "scan_stale": "{stale} 条标注在文本缓存之后被修改——下次预处理会自动重新编码。",
    "scan_dupes": "有 {n} 张图片与其他子文件夹中的图片同名——"
    "它们的缓存文件名会加上文件夹前缀。",
    "tab_i2i_preprocess": "图生图预处理",
    "tab_i2i_train": "图生图训练",
    "i2i_task": "任务",
    "i2i_no_tasks": "configs/moss/i2i/ 下没有图生图任务配置。",
    "i2i_guide": "图生图 LoRA 学习把参考图变成目标图：参考图以干净的潜变量 token "
    "参与每次前向。「准备配对」生成配对，「预处理」缓存每个目标及其参考图（和标注），"
    "「训练」拟合 LoRA，「测试」用它处理新的参考图。各表单从 "
    "configs/moss/i2i/<任务>/ 开始，只保存你的修改。",
    "i2i_task_colorize": "colorize：黑白漫画页 → 彩色。准备配对时把彩色语料漫画化；"
    "漫画页作为全尺寸参考图，标注只含控制项、不含 OCR 文字"
    '（不经过视觉塔）。漫画页测试时提示词用 "comic"（只有框的 text 项和每个角色的'
    "颜色项可选）；插画用其颜色 + 作品标签。",
    "i2i_task_sanitize": "sanitize：去除文字和对话框。准备配对时挖掘同一画师的"
    "近似图对（有字 / 无字）；有字的页面作为全尺寸参考图。"
    "测试时提示词用该页的标注，去掉文字相关标签。",
    "i2i_stage_group": "1 · 准备配对",
    "i2i_stage_hint": "从数据集在 post_image_dataset/i2i/ 下生成该任务的配对目录"
    "（make i2i-stage TASK={task}；参数在 i2i_tasks/configs/{task}.toml 的 "
    "[staging] 表中）。EasyControl 读取同一目录。",
    "run_stage": "准备配对",
    "i2i_cache_group": "2 · 预处理",
    "i2i_train_group": "3 · 训练",
    "i2i_chain": "准备配对、预处理后训练",
    "i2i_test_group": "4 · 测试",
    "i2i_test_hint": "用 LoRA 处理每张参考图，并与参考图并排显示。ref_image "
    "为一张图片或图片文件夹；ref_scale 和 ref_vision 须与 LoRA 训练所用的缓存一致。",
    "i2i_staged": "已准备 {n} 个配对。",
    "i2i_not_staged": "尚未准备配对：找不到 {path}。请先运行「准备配对」。",
    "i2i_stage_next": "配对准备完成——开始预处理。",
    "i2i_need_ref": "请把 ref_image 设为一张图片或图片文件夹。",
    "i2i_need_prompt": "ref_vision 关闭时，测试需要提示词：该页的标注。",
    "test_ref": "参考图",
    "model_help_test": "用于生成的 DiT（base / sft）及其运行方式。int8（默认）：块权重以 "
    "int8、其余以 fp32 stream 运行，1024² 下 7.8 GiB；Base 文件在首次使用时下载，sft 使用"
    "就近舍入。不能用 loha 和块交换。bf16：1024² 下 10.7 GiB。切换时会同时改动 int8、stream "
    "和 blocks_to_swap，这些值仍可在高级中调整。",
    "model_help_i2i": "要训练的 DiT（base / sft）及其运行方式。bf16（此处默认）：此任务"
    "实测过的设置。int8：swap 36、budget 0.07、关闭 int8_save，与 colorize 配置相同；"
    "sanitize 最大的样本在 6 步内峰值为 10.8 GB。不能用 loha。切换时会同时改动 int8、stream、"
    "block_dtype、ema_card、blocks_to_swap、swap_h2d_only、activation_memory_budget 和 int8_save，这些值仍可在"
    "高级中调整。",
    "model_help": "要训练的 DiT（base / sft）及其运行方式。int8（默认）：块权重以 int8 "
    "运行，约 1.1 s/step，峰值 13 GB，并锁定 4.4 GiB 系统内存；Base 文件在首次使用时下载，"
    "sft 使用就近舍入。不能用 loha。bf16：交换 36 个块，相同峰值下约 1.6 s/step，可以用 "
    "loha。切换时会同时改动 int8、stream、ema_card、blocks_to_swap、swap_h2d_only 和 "
    "activation_memory_budget，这些值仍可在高级中调整。",
    "recipe": "配方",
    "recipe_lora": "LoRA",
    "recipe_selective": "选择性",
    "recipe_selfdistill": "自蒸馏",
    "recipe_help": "从 configs/moss/ 读取训练配置：写入其值，其他配方设置的键恢复默认值。cache、output、model、trigger 以及 int8 / bf16 方案保持不变。LoRA：基本配方（lora.toml）。选择性：画风预设。LoRA 只放在第 21-41 块，增加高噪声步（sigma_mu -2.0），每个 up 从该数据集共有的梯度方向开始（第一步前约 2 分钟的 backward）；16 epoch。自蒸馏：每一步都使用 flow loss；在 σ ≥ 0.95 时再加一项，把预测拉向 Base 在文本编码器中加入训练图像后的 velocity，强度与 flow 项相同，且只在该 teacher 比 LoRA 更接近目标的样本上加入；16 epoch，lr 1e-4。teacher 嵌入（图像 + 描述经过 TE，30 张约 1 分钟）可在预处理中勾选 distill_teacher 生成，否则 Train 会先生成缺失或过期的部分。比基本 LoRA 更少记住训练构图，画风略弱。docs/moss/experimental/self_distill.md。",
    "distill_teacher": "自蒸馏：先缓存 teacher 嵌入（图像 + 描述经过文本编码器；只重新编码有变化的文件）。",
}

FIELDS: dict[str, tuple[str, str]] = {
    "src": (
        "图片文件夹",
        "包含图片和同名 .txt 标注的文件夹，包括子文件夹"
        "（默认：Anima 的 resized 目录，其中是修订后的标注；"
        "该目录中只有标注、没有图片时，使用 image_dataset/ 中的原图）",
    ),
    "out": ("缓存文件夹", "每张图片写入两个缓存文件（文本嵌入 + 潜变量）"),
    "resolution": (
        "分辨率",
        "像素面积上限的边长——1024 表示按图片原始比例最多约 1024² 像素，"
        "两边均为 16 的倍数；不会放大",
    ),
    "caption_format": (
        "标注格式",
        "文本编码器编码的内容：layout_json = 把 Anima 标注映射为 MOSS 的 layout JSON 提示词"
        "（需要 danbooru 标签 CSV），text = 原样使用 .txt，tags = 把 .txt 的标签按官方顺序"
        "（质量 → 元信息 → 角色 → 作品 → 画师 → 人数 → 一般）重新排列，fixed = 每张图都编码 fixed_caption。"
        "生成时请使用相同格式",
    ),
    "text_boxes": (
        "OCR 框",
        "给文本子句的每一行加上 OCR 框（post_image_dataset/ocr，与 resized 目录结构相同）。"
        "以缓存画布为准的 abs_centralized yxyx：layout_json 写入文本项的 bbox，tags 写在引号之后"
        '（"…" [y0,x0,y1,x1]）',
    ),
    "overwrite": ("覆盖", "即使缓存是最新的也重新编码"),
    "skip_text": ("跳过文本", "跳过文本编码器"),
    "skip_latents": ("跳过潜变量", "跳过 VAE 编码"),
    "caption_variants": (
        "描述变体",
        "同时把 Anima 描述步骤的变体（{stem}.variants.txt 中的 v1、v2、…：头部标签之后打乱顺序并做标签 dropout 的描述）"
        "编码为 embeds_v1…，各自按描述格式转换。训练时由 caption_variant_rate 使用",
    ),
    "distill_teacher": (
        "自蒸馏 teacher 缓存",
        "同时生成自蒸馏（配方 → 自蒸馏）训练读取的 teacher 嵌入：每张图像 + 描述经过 TE 的 vision tower，存为 {stem}.moss_vis.safetensors。只重新编码有变化的文件，TE 加载后 30 张约 1 分钟。不勾选时，自蒸馏的 Train 也会先生成缺失或过期的 teacher",
    ),
    "model_dir": (
        "模型文件夹",
        "包含 MOSS-Image-Base/ 和 MOSS-Image-SFT/ 的文件夹"
        "（默认：$ANIMA_MOSS_MODEL_DIR 或 models/moss_image）",
    ),
    "cache": ("缓存文件夹", "预处理写入的缓存文件夹"),
    "output": ("输出", "LoRA 输出路径（同目录下会写入 .json 运行报告）"),
    "model": ("模型", "使用哪个 DiT（base / sft）"),
    "epochs": ("轮数", "遍历缓存的次数"),
    "max_steps": ("最大步数", "达到此步数后停止（0 = 由轮数决定）"),
    "algo": (
        "适配器",
        "lora，或 LyCORIS 的 lokr（Kronecker 积）/ loha（两组秩 r 矩阵的 Hadamard 积）",
    ),
    "rank": ("秩", "LoRA 秩（lokr：较大 Kronecker 因子的秩）"),
    "alpha": (
        "alpha",
        "LoRA alpha（lora 默认 128，lokr / loha 默认等于秩）；缩放 = alpha / 秩",
    ),
    "factor": (
        "lokr 因子",
        "仅 lokr：较小 Kronecker 因子的边长上限（-1 = 接近平方的拆分）",
    ),
    "down_init": (
        "down 初始化",
        "仅 lora：kaiming = 默认随机初始化；weight_svd = 用基础权重前 r 个右奇异向量 / √3 初始化（Anima 的 SVD-Down）；"
        "weight_svd_nodc = 同一 SVD 基底去掉校准的输入 DC 方向（channel_mean），初始 down · x̄ = 0",
    ),
    "lr": ("学习率", "学习率（默认 Muon，lokr / loha 用 AdamW）"),
    "warmup_ratio": ("预热比例", "线性预热占总步数的比例"),
    "grad_accum": (
        "梯度累积",
        "每次优化器更新累积的样本数；步数、轮数和损失日志仍按样本计，预热按更新计",
    ),
    "save_every_epochs": ("每 N 轮保存", "每 N 轮额外保存一次（0 = 只保存最终结果）"),
    "sample_prompts": (
        "样图提示词",
        "训练中渲染的提示词。每行一条，或 .txt（每行一条）/ .json（字符串列表）文件路径。"
        "训练开始时编码一次，结果保存在 <输出目录>/<名称>/samples/",
    ),
    "sample_every_epochs": (
        "每 N 轮出样图",
        "每 N 轮以及最后一轮之后渲染样图提示词（0 = 关闭）。EMA 开始后用 EMA 权重渲染",
    ),
    "caption_dropout": (
        "标注丢弃率",
        "以空提示词嵌入（CFG 的无条件分支）训练一步的概率",
    ),
    "plain_caption_rate": (
        "Anima 标注比例",
        "以原始 Anima 格式标注代替其 layout JSON 训练一步的概率；"
        "仅 caption_format=layout_json 的缓存带有原始标注",
    ),
    "lora_dtype": (
        "LoRA 精度",
        "保存的 LoRA 文件精度。训练时保持 fp32 主权重，秩矩阵乘法按 bf16 进行",
    ),
    "grad_checkpointing": ("梯度检查点", "按块的激活检查点"),
    "seed": ("随机种子", "随机数种子"),
    "n": (
        "插画配对数",
        "用于训练的插画配对数（准备好的漫画化页 + resized 中的彩色目标）",
    ),
    "manga": ("漫画页数", "追加的 manga_color 漫画页数（0 = 只用插画）"),
    "holdout": ("留出插画数", "留作评估的插画配对数"),
    "manga_holdout": (
        "留出漫画作品数",
        "留作评估的漫画作品数，每部一页；其任何版本都不参与训练",
    ),
    "ref_scale": (
        "参考图缩放",
        "参考潜变量的边长 = 目标边长除以此值，取 16 的倍数（生成时用相同的值）",
    ),
    "variants": (
        "标注变体数",
        "captions control：每页的抽取数（embeds + embeds_v1 … embeds_v{variants-1}）。"
        "captions ocr：稀疏标注数 + 1，embeds_v1 … embeds_v{variants-1} 为带 OCR 布局的"
        "颜色标注，奇数 k 去掉 tag_dropout 比例的标签，偶数 k 全部去掉（漫画页保留一个"
        "漫画标签）；取奇数则两种各半。至少 3",
    ),
    "tag_dropout": (
        "标签丢弃比例",
        "captions ocr：奇数 k 稀疏标注去掉的颜色标注标签比例；"
        "captions control：每次抽取从池中去掉的比例",
    ),
    "captions": (
        "标注方式",
        "control（v5）：插画从其颜色 + 作品标签中抽取（bare：空提示词）；漫画页始终带 "
        "comic，以及 swap_text 的 keep_line 保留的每行 OCR 对应一个只有框的 text 项，并从"
        "每个角色的框及其发色 / 瞳色 / 服装颜色中抽取（在彩色目标上用 SAM3 + Anima "
        "Tagger；bare：无角色）。embeds 和各 embeds_v{k} 是去掉池中 tag_dropout 比例的"
        "抽取，embeds_plain 是 plain_caption_rate 用的 bare 标注。需关闭 vision。ocr：在"
        "完整 / 稀疏 / bare 颜色标注上叠加 OCR 布局（v4）",
    ),
    "vision": (
        "视觉塔编码页面",
        "页面经视觉塔进入文本编码器，排在每条标注之前；关闭 = 只编码标注，不写 embeds_plain",
    ),
}

FIELDS_GENERATE: dict[str, tuple[str, str]] = {
    "prompt": ("提示词", "提示词（设置 prompts_file 或 example 时忽略）"),
    "negative_prompt": ("反向提示词", "反向提示词（管线默认为空）"),
    "prompt_format": (
        "提示词格式",
        "layout_json = 把 Anima 格式的提示词映射为 MOSS 的 layout JSON（与缓存的标注格式一致）；"
        "tags = 按官方顺序重新排列标签（适用于以 tags 格式缓存训练的 LoRA）；"
        "text = 原样使用，适用于已是 JSON 的提示词或以 text 格式缓存训练的 LoRA",
    ),
    "lora": (
        "LoRA",
        "要测试的 LoRA（留空 = 训练输出）；Base 上训练的 LoRA 也可用于 SFT",
    ),
    "lora_multiplier": ("LoRA 强度", "LoRA 强度；0.0 即基础模型"),
    "width": ("宽度", "16 的倍数"),
    "height": ("高度", "16 的倍数"),
    "steps": ("步数", "去噪步数"),
    "cfg": ("CFG", "CFG 强度；1.0 = 不做无条件前向"),
    "sampler": (
        "采样器",
        "er_sde = 同一 σ 网格上的 ER-SDE 随机采样（线条更锐利，不增加前向）；euler = 管线默认的 ODE",
    ),
    "uncond_skip": (
        "无条件分支跳过的块",
        "逗号分隔的 DiT 块编号（'' = 普通 CFG）；管线默认跳过第 22 块",
    ),
    "seed": ("随机种子", "第一个提示词的种子（每个提示词 +1）"),
    "out_dir": ("输出文件夹", "图片和 manifest.json 保存在这里"),
    "spectrum": ("Spectrum", "大部分步数预测最后一个块的输出，而不是运行全部 42 个块"),
    "dave": (
        "DAVE",
        "同提示词多样性：前几步在一组块上削弱图像 token 的逐通道均值。"
        "'' = 关闭，'auto' = 内置 MOSS 掩码，'lo-hi' = 第 lo..hi 块，或 dave_alpha.npz 路径",
    ),
    "dave_strength": ("DAVE 强度", "在池内块上去除的均值比例（0 = 关闭，1 = 全部）"),
    "cns": (
        "CNS",
        "仅限 er_sde：用 CNS 为采样器注入的噪声重新着色。'auto' = 按变体与 cfg 校准的内置 γ，"
        "或 npz 路径，'' = 关闭。与 ComfyUI 的 er_sde_cns 相同",
    ),
    "ref_image": (
        "参考图",
        "图生图参考：一张图片，或图片文件夹（每张图片 × 每个提示词一个任务）。"
        "输出保持参考图比例，面积上限为 宽 × 高；LoRA 中记录的 ref_timestep / ref_isolate 会生效",
    ),
    "ref_scale": (
        "参考图缩放",
        "设置 ref_image 时：参考潜变量的边长 = 输出边长除以此值，取 16 的倍数。"
        "须与 LoRA 训练所用的缓存一致（sanitize 和 colorize 为 1，colorize v2 为 2）",
    ),
    "ref_vision": (
        "参考图进视觉塔",
        "设置 ref_image 时：参考图同时经视觉塔进入文本编码器，位于提示词之前，"
        "与 colorize v2 缓存的编码方式一致。此时提示词留空即只输入该页",
    ),
}
