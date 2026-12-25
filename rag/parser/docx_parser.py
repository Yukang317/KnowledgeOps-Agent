"""
Office 文档解析器 — 基于 markitdown

markitdown 是微软开源的一站式文档转换库，一个库覆盖所有 Office 格式：
  - Word: .docx, .doc
  - Excel: .xlsx, .xls
  - PowerPoint: .pptx, .ppt

内部调用关系：markitdown → python-docx / openpyxl / python-pptx 等
统一接口，无需为每种格式引入不同库。
"""

import tempfile
import os
from pathlib import Path
from typing import Set

from rag.parser.base import DocumentParser


class DocxParser(DocumentParser):
    """Office 文档解析器。

    使用 markitdown 将 Word/Excel/PPT 转为 Markdown 文本。
    支持的文件类型：.docx, .doc, .xlsx, .xls, .pptx, .ppt
    """

    # 支持的所有 Office 文件扩展名
    SUPPORTED_TYPES: Set[str] = {".docx", ".doc", ".xlsx", ".xls", ".pptx", ".ppt"}

    # TODO(human): 实现 __init__ 和以下方法

    def __init__(self) -> None:
        """初始化 Office 文档解析器。

        按需导入 markitdown，不在 __init__ 中加载。
        """
        # TODO(human): pass
        pass

    def supports(self, file_type: str) -> bool:
        """判断是否支持该文件类型。

        Args:
            file_type: 文件扩展名（小写），如 ".docx"

        Returns:
            True 表示 file_type 在 SUPPORTED_TYPES 集合中
        """
        # TODO(human): 判断 file_type 是否在 self.SUPPORTED_TYPES 中
        return file_type in self.SUPPORTED_TYPES

    def parse(self, data: bytes, file_type: str | None = None) -> str:
        """将 Office 文档字节转为 Markdown 文本。

        流程：
        1. 根据 file_type 推断正确的临时文件后缀（如 .docx → .docx）
        2. 创建临时文件，写入 data 字节
        3. 调用 markitdown.MarkItDown().convert(tmp_path) 转换
        4. 取 result.text_content 作为输出
        5. finally 清理临时文件

        Args:
            data: Office 文件的原始字节
            file_type: 原始扩展名，如 ".docx"。markitdown 按扩展名选转换器，
                       所以临时文件必须保留正确后缀，不能固定 .tmp
        Returns:
            Markdown 格式的文本

        Raises:
            ImportError: markitdown 未安装
            ValueError: file_type 不属于支持的 Office 类型，或文件内容无法解析
        """
        # 1. 确定临时文件后缀：优先用调用方传下来的原始扩展名；
        #    file_type 为 None 时兜底 .docx（兼容直接调用 DocxParser().parse(data) 的场景）
        if file_type is None:
            suffix = ".docx"
        elif file_type in self.SUPPORTED_TYPES:
            suffix = file_type
        else:
            # 非法扩展名不能默默当 docx 解析，否则会把错误数据交给 markitdown
            raise ValueError(f"DocxParser 不支持的文件类型: {file_type}")

        # 按需导入 markitdown，不在模块导入时加载
        from markitdown import MarkItDown

        # 2. 创建临时文件：delete=False 让文件在句柄关闭后仍可按路径交给 markitdown；
        #    后缀必须正确，否则 markitdown 可能选不到对应转换器
        tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        tmp_path = Path(tmp.name)
        tmp.close()  # 只借它生成唯一文件名，句柄立刻关掉，避免文件占用/句柄泄漏
        try:
            # 写入原始字节，markitdown 从临时文件读取
            tmp_path.write_bytes(data)

            md = MarkItDown()
            result = md.convert(str(tmp_path))  # 传入文件路径字符串
            # 4. 取 result.text_content 作为输出
            return result.text_content
        # 5. finally 清理临时文件（成功或抛异常都会执行）
        finally:
            self._cleanup_temp_file(tmp_path)


    @staticmethod
    def _cleanup_temp_file(path: Path) -> None:
        """安全删除临时文件（文件不存在时静默忽略）。

        Args:
            path: 临时文件的 Path 对象
        """
        # TODO(human): try: os.unlink(path) except FileNotFoundError: pass
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
