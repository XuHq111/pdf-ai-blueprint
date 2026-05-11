import os
import logging

from openai import OpenAI

# 从 local_config.py 加载 API Key（不提交到仓库）
try:
    from local_config import DASHSCOPE_API_KEY  # type: ignore
    os.environ.setdefault("DASHSCOPE_API_KEY", DASHSCOPE_API_KEY)
except ImportError:
    pass  # 允许通过环境变量等其他方式配置

API_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
MODEL_NAME = "qwen3.5-omni-plus"
MAX_PIXELS = 4_000_000
CROP_PADDING = 20
DEFAULT_DPI = 300
DEFAULT_PAGE = 0
DEFAULT_OUTPUT_DIR = "./out"
RETRY_COUNT = 3
RETRY_BASE_DELAY = 1  # seconds, exponential backoff: 1, 2, 4


def get_client() -> OpenAI:
    return OpenAI(
        api_key=os.environ["DASHSCOPE_API_KEY"],
        base_url=API_BASE_URL,
    )


SYSTEM_PROMPT_LOCATE = (
    "你是一个专业的工程图纸分析助手。你的任务是识别PDF工程线束图中的文字区域，"
    "并输出其边界框坐标。输出必须是一个严格的JSON数组，每个元素包含：\n"
    '- "type": 区域类型，可取 "table"（表格）、"block_diagram"（框图）、'
    '"text_region"（纯文本段落）、"connector"（插接器或端子区域）\n'
    '- "bbox": 归一化坐标 [x_min, y_min, x_max, y_max]，取值范围 0~1，'
    "基于输入图像尺寸\n\n"
    "不要输出任何其他文字。不要遗漏任何包含文字或数字的区域。"
    "如果某区域只有线条或空白，不要标注。"
)

USER_PROMPT_LOCATE = (
    "请分析这张工程线束图，找出所有包含文字、数字、符号的区域"
    "（包括表格单元格、框图标签、连接器编号等）。忽略纯电路连线。"
    "输出格式：JSON 数组，每个元素包含 \"type\" 和 \"bbox\"（归一化坐标）。例如：\n"
    '[{"type": "table", "bbox": [0.1,0.2,0.8,0.6]}, ...]'
)

SYSTEM_PROMPT_RECOGNIZE = (
    "你是一个高精度文字识别助手。你的任务是从输入图片中提取所有可见文本，"
    "并按视觉阅读顺序（从上到下、从左到右）输出。\n\n"
    "输出规则：\n"
    "1. 如果图片是普通文本、段落或框图，每行文字直接换行输出，不要添加额外格式。\n"
    '2. 如果图片是表格，请以"制表符（\\t）"分隔同一行的各个单元格，每行末尾换行。\n'
    "3. 不要输出任何解释、描述、坐标或标记。\n"
    "4. 如果图片中没有文字，输出空行。\n"
    "5. 保持原始文字顺序，不要重新排序或合并。\n"
    "6. 识别中英文、数字、特殊符号（如 -、/、*等）。"
)

USER_PROMPT_RECOGNIZE = (
    "请输出图片中的所有文字。如果图片是表格，使用制表符分隔单元格；"
    "如果是普通文字，每行直接换行。不要输出任何额外信息。"
)


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
