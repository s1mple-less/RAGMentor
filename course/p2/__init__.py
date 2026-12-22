# [P2] 统一导出分块、文档解析与排名融合函数，方便调用方通过检索包访问。

from p3.chunking import chunk_document, chunk_text, parse_knowledge_document
from .fusion import rrf_fuse
