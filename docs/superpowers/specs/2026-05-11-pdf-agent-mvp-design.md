# PDF Agent MVP 设计文档

**日期**：2026-05-11
**状态**：待审核

## 1. 项目结构

```
PDF-agent/
├── main.py                    # CLI入口 + 流程编排
├── src/
│   ├── pdf_to_image.py        # PDF → 高清PNG
│   ├── locate_regions.py      # 降采样 + 定位API调用
│   ├── crop_images.py         # 坐标映射 + 裁剪
│   ├── recognize_text.py      # 识别API调用
│   ├── merge_results.py       # 制表符解析 + 组装JSON
│   └── config.py              # 配置常量
├── requirements.txt
├── CLAUDE.md
└── 需求文档.md
```

## 2. 数据流

```
main.py
  │
  ├─1─→ pdf_to_image(pdf_path, page, dpi) → full_img: Image
  │       └─ 保存 page_0_full.png
  │
  ├─2─→ locate_regions(full_img, output_dir) → List[{"type", "bbox_norm"}]
  │       ├─ 内部降采样 → 保存 page_0_downsampled.png
  │       └─ 调用 qwen3.5-omni-plus (JSON mode)
  │
  ├─3─→ crop_images(full_img, regions, output_dir, padding=20) → List[{"type", "bbox_abs", "image"}]
  │       └─ 保存 crop_{i}_{type}.png
  │
  ├─4─→ [recognize_text(region["image"]) for each region] → List[str]
  │       └─ 调用 qwen3.5-omni-plus (temperature=0, 纯文本)
  │
  └─5─→ merge_results(regions, texts, output_dir) → dict
          ├─ 按 \t 判断表格 → content.rows
          └─ 写入 result.json
```

## 3. 模块接口

### pdf_to_image
- **输入**：`pdf_path: str, page: int = 0, dpi: int = 300, output_dir: str`
- **输出**：`PIL.Image`（RGB模式）
- **职责**：PyMuPDF渲染单页为高分辨率PNG，保存到 `output_dir/page_{page}_full.png`

### locate_regions
- **输入**：`image: PIL.Image, output_dir: str`
- **输出**：`List[dict]`，每项含 `type`（str）和 `bbox`（归一化 [x1,y1,x2,y2]）
- **职责**：降采样至≤4MP → 保存降采样图 → 调用大模型（JSON mode）→ 解析返回JSON

### crop_images
- **输入**：`image: PIL.Image, regions: List[dict], output_dir: str, padding: int = 20`
- **输出**：`List[dict]`，每项含 `type`, `bbox`（绝对像素）, `image`（裁剪后PIL.Image）
- **职责**：归一化坐标 × 原图尺寸 → 绝对像素框 → 外扩padding → 裁剪并保存小图

### recognize_text
- **输入**：`image: PIL.Image`
- **输出**：`str`（模型原始输出文本，含制表符）
- **职责**：调用大模型（temperature=0），返回识别文本；含重试逻辑

### merge_results
- **输入**：`regions: List[dict], texts: List[str], output_dir: str`
- **输出**：`dict`（最终JSON结构）
- **职责**：按 `\t` 判断表格/文本 → 组装 `content.rows` → 写入 `result.json`

## 4. 配置项（config.py）

- `MODEL_NAME = "qwen3.5-omni-plus"`
- `MAX_PIXELS = 4_000_000`（降采样目标）
- `CROP_PADDING = 20`（裁剪外扩像素）
- `DEFAULT_DPI = 300`
- `DEFAULT_PAGE = 0`
- `DEFAULT_OUTPUT_DIR = "./out"`
- `RETRY_COUNT = 3`（API重试次数）
- `LOG_FORMAT` / `LOG_LEVEL`
- 环境变量 `DASHSCOPE_API_KEY`

## 5. 错误处理

- API调用统一用重试装饰器，3次指数退避（1s, 2s, 4s）
- 每个模块内部捕获异常后通过 `logging.error` 输出并向上抛出
- `main.py` 顶层 catch 所有异常，输出友好错误信息后 `sys.exit(1)`

## 6. CLI 接口

```
python main.py input.pdf --page 0 --dpi 300 --output-dir ./out
```

所有参数除 input.pdf 外均可选，有默认值。

## 7. 测试策略

- 单元测试：每个模块独立测试（mock API调用）
- 集成测试：用样例PDF跑完整流程
- 内存监控：对大图（10000×14000）验证峰值 ≤4GB
