"""打印 Python 环境和项目路径。

用法：python scripts/check_env.py
"""
import sys
from pathlib import Path

# 把项目根目录加到 sys.path，让脚本可以从任何工作目录运行
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rag_app.config import RAW_DIR  # noqa: E402


def main():
    print("=== TinyRAG 环境检查 ===")
    print(f"Python 版本：{sys.version.split()[0]}")
    print(f"解释器路径：{sys.executable}")
    print(f"当前工作目录：{Path.cwd()}")
    print(f"data/raw 路径：{RAW_DIR}")
    print(f"data/raw 存在？{RAW_DIR.exists()}")


if __name__ == "__main__":
    main()
