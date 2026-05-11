# PDF Agent - PDF工程图文字识别系统

基于AI Agent的PDF工程图文字识别系统MVP，从PDF工程图纸（线束图、电路原理图等）中自动提取元器件名称、端子号、表格内容。

## 环境要求

- Python 3.10+
- DashScope API Key（阿里云灵积平台）

## 安装

```bash
pip install -r requirements.txt
```

## 配置

设置环境变量：

```bash
export DASHSCOPE_API_KEY="your-api-key"
```

Windows PowerShell:
```powershell
$env:DASHSCOPE_API_KEY="your-api-key"
```

## 使用

```bash
python main.py input.pdf --page 0 --dpi 300 --output-dir ./out
```

### 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `input.pdf` | 必填 | — | 输入PDF文件路径 |
| `--page` | int | 0 | 要处理的页码（0-based） |
| `--dpi` | int | 300 | PDF渲染DPI |
| `--output-dir` | str | `./out` | 输出目录 |
| `--debug` | flag | — | 启用DEBUG级别日志 |

### 输出

```
out/
├── result.json              # 最终识别结果
├── page_0_full.png          # 原始高清渲染图
├── page_0_downsampled.png   # 降采样图
└── crop_000_*.png           # 切割小图
```

`result.json` 结构：

```json
{
  "page": 0,
  "areas": [
    {
      "type": "table",
      "bbox": [100, 200, 800, 600],
      "content": {
        "rows": [["C1", "C2"], ["收音机", "N"]]
      }
    }
  ]
}
```

## 运行测试

```bash
python -m pytest tests/ -v
```
