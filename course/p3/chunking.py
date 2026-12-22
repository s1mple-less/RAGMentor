"""[P3] 解析知识库文件头，按中文句界切分正文，并保留来源和片段编号。
参考课程 OverlapParagraphTextSplitter 的做法，用上一段末尾的完整句子衔接下一段。"""

import re

SENTENCE_END = "。！？!?；;"


# 将正文 text 按句末标点拆分，保留标点，滤掉只有空白的部分。
def split_sentences(text):
    parts = re.split(r"(?<=[。！？!?；;])", text)
    return [part for part in parts if part.strip()]


# 把 text 逐句拼成片段列表。chunk_size 是目标字符数，overlap 是换段时可带到下一段的字符预算。
# 尽量保留完整句子，因此实际重叠可能少于预算。单句过长时按字符截开。
def chunk_text(text, chunk_size=400, overlap=80):
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0")
    sentences = split_sentences(text)
    chunks = []
    current = []
    length = 0
    for sentence in sentences:
        if length + len(sentence) > chunk_size and current:
            chunks.append("".join(current))
            # [P3] 末两句分别长 60、35 字，重叠预算 80 时只能带走末句 35 字。逆序找句子，插到开头恢复语序。
            # 这里没有再次检查带入句和新句的总长，所以 chunk_size 是目标长度。
            carry = []
            carry_length = 0
            for previous in reversed(current):
                if carry_length + len(previous) > overlap:
                    break
                carry.insert(0, previous)
                carry_length += len(previous)
            current = carry
            length = carry_length
        while len(sentence) > chunk_size:
            head, sentence = sentence[:chunk_size], sentence[chunk_size:]
            chunks.append(head)
            current = []
            length = 0
        current.append(sentence)
        length += len(sentence)
    if current:
        chunks.append("".join(current))
    return [chunk for chunk in chunks if chunk.strip()]


# 从一份知识库文件的完整文本 text 中读取标题、来源 ID 和正文。缺少必要头部时停止处理。
def parse_knowledge_document(text):
    # [P3] 文件头依次为标题、来源 ID、分隔空行。读完两项后跳过分隔行，只切正文。
    # 来源 ID 标记整篇文章，后面加 #序号 才能定位到具体片段。
    lines = text.split("\n")
    title = None
    source_id = None
    body_start = 0
    for index, line in enumerate(lines):
        if line.startswith("标题："):
            title = line[len("标题："):].strip()
        elif line.startswith("来源ID："):
            source_id = line[len("来源ID："):].strip()
        elif title is not None and source_id:
            body_start = index + 1
            break
    if title is None or not source_id:
        raise ValueError("Knowledge document missing title/source header")
    body = "\n".join(lines[body_start:]).strip()
    return {"title": title, "source_id": source_id, "body": body}


# 切分已解析的 document，chunk_size 和 overlap 都按字符计。
# 为每段保留标题和来源，并用“来源ID#段号”标识片段，方便检索后回查原文。
def chunk_document(document, chunk_size=400, overlap=80):
    pieces = chunk_text(document["body"], chunk_size, overlap)
    return [
        {
            "chunk_id": "{}#{}".format(document["source_id"], index),
            "source_id": document["source_id"],
            "title": document["title"],
            "text": piece,
        }
        for index, piece in enumerate(pieces)
    ]
