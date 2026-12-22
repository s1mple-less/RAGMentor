"""[P3] 读取 CMRC2018 语料和题集，统计文档长度、问题长度及切块数量，输出数据卡所用的统计表和 SVG 图。
仅使用标准库与项目分块逻辑，无需另装绘图库。"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from p3.chunking import chunk_text, parse_knowledge_document, split_sentences

CHUNK_CONFIGS = ((400, 80), (200, 40), (800, 160))
NUMERIC_ANSWER = re.compile(r"^[0-9０-９\s.,:：/年月日号%％\-—~至到第]+$")
LENGTH_BUCKETS = (
    (1, 2, "1-2"), (3, 5, "3-5"), (6, 10, "6-10"),
    (11, 20, "11-20"), (21, 10 ** 9, "21+"),
)
PALETTE = ("#2f6f9f", "#c1666b", "#5b8c5a", "#b58b2a", "#7a6aa8")


# 汇总数值序列 values 的样本数、分位数和极值，空序列只报告数量。
def quantiles(values):
    if not values:
        return {"count": 0}
    ordered = sorted(values)
    last = len(ordered) - 1

    # fraction 为 0 到 1 的分位位置，取排序后与该位置最接近的样本。
    def at(fraction):
        return ordered[min(last, max(0, int(round(fraction * last))))]

    return {
        "count": len(ordered),
        "min": ordered[0],
        "mean": round(sum(ordered) / len(ordered), 2),
        "median": at(0.5),
        "p90": at(0.9),
        "p99": at(0.99),
        "max": ordered[last],
    }


# 将 values 中的长度按预设区间分组计数。
def bucket_lengths(values):
    counts = Counter()
    for value in values:
        for low, high, label in LENGTH_BUCKETS:
            if low <= value <= high:
                counts[label] += 1
                break
    return dict(counts)


# 按 edges 指定的分界点统计 values 各区间频数，常规区间左闭右开。
def histogram(values, edges):
    counts = [0] * (len(edges) - 1)
    for value in values:
        for index in range(len(counts)):
            if edges[index] <= value < edges[index + 1]:
                counts[index] += 1
                break
        else:
            if value >= edges[-1]:
                counts[-1] += 1
    return counts


# 构建 SVG 开头。width、height 指定画布宽高，title 描述图表内容。
def svg_document(width, height, title):
    return [
        '<svg xmlns="http://www.w3.org/2000/svg" width="{}" height="{}" '
        'viewBox="0 0 {} {}" font-family="Microsoft YaHei, SimHei, sans-serif">'.format(
            width, height, width, height),
        "<title>{}</title>".format(title),
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]


# 生成文字标签，x、y 指定位置，text 是内容，size 是字号，anchor、weight、fill 分别控制对齐、字重和颜色。
def svg_text(x, y, text, size=12, anchor="middle", weight="normal", fill="#333333"):
    return '<text x="{}" y="{}" font-size="{}" text-anchor="{}" font-weight="{}" fill="{}">{}</text>'.format(
        x, y, size, anchor, weight, fill, text)


# 把柱状图写到 path。title 为标题，labels 与 values 按位置配对，value_suffix 是数值单位，note 是附注。
def write_bar_chart(path, title, labels, values, value_suffix="", note=""):
    width, height = 760, 380
    left, right, top, bottom = 70, 30, 60, 90
    plot_width = width - left - right
    plot_height = height - top - bottom
    peak = max(values) or 1
    step = plot_width / len(labels)
    bar_width = min(90, step * 0.6)
    lines = svg_document(width, height, title)
    lines.append(svg_text(width / 2, 30, title, size=16, weight="bold"))
    lines.append('<line x1="{}" y1="{}" x2="{}" y2="{}" stroke="#888888"/>'.format(
        left, top + plot_height, left + plot_width, top + plot_height))
    for index, (label, value) in enumerate(zip(labels, values)):
        bar_height = plot_height * value / peak
        x = left + step * index + (step - bar_width) / 2
        y = top + plot_height - bar_height
        lines.append('<rect x="{:.1f}" y="{:.1f}" width="{:.1f}" height="{:.1f}" fill="{}"/>'.format(
            x, y, bar_width, bar_height, PALETTE[index % len(PALETTE)]))
        lines.append(svg_text(x + bar_width / 2, y - 8, "{}{}".format(value, value_suffix), size=12))
        lines.append(svg_text(x + bar_width / 2, top + plot_height + 20, label, size=11))
    if note:
        lines.append(svg_text(width / 2, height - 20, note, size=11, fill="#666666"))
    path.write_text("\n".join(lines + ["</svg>"]) + "\n", encoding="utf-8")


# 将直方图写到 path。title 是图名，counts 与 edges 表示频数和区间边界，x_label 为横轴名称，note 为附注。
def write_histogram(path, title, counts, edges, x_label, note=""):
    width, height = 760, 380
    left, right, top, bottom = 70, 30, 60, 90
    plot_width = width - left - right
    plot_height = height - top - bottom
    peak = max(counts) or 1
    step = plot_width / len(counts)
    lines = svg_document(width, height, title)
    lines.append(svg_text(width / 2, 30, title, size=16, weight="bold"))
    lines.append('<line x1="{}" y1="{}" x2="{}" y2="{}" stroke="#888888"/>'.format(
        left, top + plot_height, left + plot_width, top + plot_height))
    for index, count in enumerate(counts):
        bar_height = plot_height * count / peak
        x = left + step * index
        y = top + plot_height - bar_height
        lines.append('<rect x="{:.1f}" y="{:.1f}" width="{:.1f}" height="{:.1f}" fill="{}"/>'.format(
            x + 1, y, max(1.0, step - 2), bar_height, PALETTE[0]))
        if count:
            lines.append(svg_text(x + step / 2, y - 6, str(count), size=10))
        lines.append(svg_text(x + step / 2, top + plot_height + 18, str(edges[index]), size=10))
    lines.append(svg_text(width / 2, top + plot_height + 40, x_label, size=12))
    if note:
        lines.append(svg_text(width / 2, height - 18, note, size=11, fill="#666666"))
    path.write_text("\n".join(lines + ["</svg>"]) + "\n", encoding="utf-8")


# 逐行解析 path 指向的 JSONL 文件，得到记录列表。
def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# 统计 directory 中的正文、句子和切块规模。mapping 是来源映射，mapping_key 指定要查的路径字段，data_root 是相对路径的基准。
def corpus_stats(directory, mapping, data_root, mapping_key):
    present = {
        source_id: entry for source_id, entry in mapping.items()
        if entry.get(mapping_key) and (data_root / entry[mapping_key]).is_file()
    }
    bodies = []
    titles = []
    sentences = []
    chunks = {config: [] for config in CHUNK_CONFIGS}
    empty_titles = 0
    total_bytes = 0
    for path in sorted(directory.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        total_bytes += len(text.encode("utf-8"))
        document = parse_knowledge_document(text)
        if not document["title"]:
            empty_titles += 1
        bodies.append(len(document["body"]))
        titles.append(len(document["title"]))
        sentences.append(len(split_sentences(document["body"])))
        for config in CHUNK_CONFIGS:
            chunks[config].append(len(chunk_text(document["body"], *config)))
    return {
        "documents": len(bodies),
        "bytes": total_bytes,
        "empty_title_documents": empty_titles,
        "body_chars": quantiles(bodies),
        "title_chars": quantiles(titles),
        "sentences": quantiles(sentences),
        "chunks": {
            "{}/{}".format(*config): {
                "total": sum(counts),
                "per_document": quantiles(counts),
            }
            for config, counts in chunks.items()
        },
        "by_canonical_split": dict(Counter(
            entry["canonical_split"] for entry in present.values())),
        "document_groups": len({entry["document_group"] for entry in present.values()}),
        "duplicate_titles": sum(
            count - 1 for count in Counter(
                entry["title"] for entry in present.values()).values() if count > 1),
    }, bodies


# 统计样本 rows 的问题与答案。question_of、answers_of 是提取字段的函数，让两种数据格式共用一套统计逻辑。
def question_stats(rows, question_of, answers_of):
    questions = [question_of(row) for row in rows]
    answer_lists = [answers_of(row) for row in rows]
    first_answers = [answers[0] for answers in answer_lists if answers]
    distinct_counts = [len(set(answers)) for answers in answer_lists]
    return {
        "questions": len(rows),
        "unique_question_ids": len({row["question_id"] for row in rows}),
        "unique_questions": len({question.strip() for question in questions}),
        "question_chars": quantiles([len(question) for question in questions]),
        "answer_chars": quantiles([len(answer) for answer in first_answers]),
        "distinct_answers_per_question": quantiles(distinct_counts),
        "answer_length_buckets": bucket_lengths([len(answer) for answer in first_answers]),
        "numeric_or_date_answers": sum(
            1 for answer in first_answers if NUMERIC_ANSWER.match(answer.strip())),
        "source_documents": len({
            source_id for row in rows for source_id in row.get("source_ids", [row.get("source_id")])
            if source_id}),
    }, questions, first_answers


# 读取知识库与各题集，生成数据卡使用的统计结果及图表。
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[2]
    assets = (args.assets_dir or project.parent / "RAGAssets").resolve()
    data = assets / "data" / "cmrc2018"
    output = (args.output_dir or Path(__file__).resolve().parent / "analysis").resolve()
    output.mkdir(parents=True, exist_ok=True)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)

    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    mapping = manifest["file_mapping"]

    full_stats, full_bodies = corpus_stats(data / "knowledge" / "full", mapping, data, "full")
    smoke_stats, smoke_bodies = corpus_stats(data / "knowledge" / "smoke", mapping, data, "smoke")
    smoke_stats["by_role"] = dict(Counter(
        entry["smoke_role"] for entry in mapping.values() if entry.get("smoke_role")))
    smoke_stats["subset_of_full"] = all(
        (data / "knowledge" / "full" / path.name).is_file()
        for path in (data / "knowledge" / "smoke").glob("*.txt"))

    eval_dir = data / "eval"
    test_rows = load_jsonl(eval_dir / "test.jsonl")
    smoke_rows = load_jsonl(eval_dir / "smoke_test.jsonl")
    validation_rows = load_jsonl(eval_dir / "validation.jsonl")
    train_rows = load_jsonl(eval_dir / "train_sft.jsonl")

    # 从常规评测记录 row 取出题干。
    def plain_question(row):
        return row["question"]

    # 从微调样本 row 的输入模板中截取题干。
    def sft_question(row):
        return row["input"].split("问题：\n", 1)[1]

    # 从微调样本 row 中分离原文，避免把题干长度计入正文。
    def sft_context(row):
        return row["input"].split("原文：\n", 1)[1].split("\n\n问题：", 1)[0]

    # 从评测记录 row 取出全部参考答案。
    def plain_answers(row):
        return row["answers"]

    # 将微调记录 row 的单个输出包装成列表，以便复用多答案统计函数。
    def sft_answers(row):
        return [row["output"]]

    test_stats, test_questions, test_answers = question_stats(
        test_rows, plain_question, plain_answers)
    smoke_q_stats, _, _ = question_stats(smoke_rows, plain_question, plain_answers)
    validation_stats, _, _ = question_stats(validation_rows, plain_question, plain_answers)
    train_stats, train_questions, train_answers = question_stats(
        train_rows, sft_question, sft_answers)
    train_stats["context_chars"] = quantiles([len(sft_context(row)) for row in train_rows])
    train_stats["questions_per_document"] = quantiles(
        list(Counter(row["source_id"] for row in train_rows).values()))
    test_stats["questions_per_document"] = quantiles(
        list(Counter(row["source_ids"][0] for row in test_rows).values()))
    smoke_q_stats["evidence_documents"] = len({
        source_id for row in smoke_rows for source_id in row["source_ids"]})

    stats = {
        "generated_by": "data_stats.py",
        "source": manifest["source"],
        "parameters": manifest["parameters"],
        "removed": manifest["removed"],
        "corpus": {"full": full_stats, "smoke": smoke_stats},
        "question_sets": {
            "train_sft": train_stats,
            "validation": validation_stats,
            "test": test_stats,
            "smoke_test": smoke_q_stats,
        },
        "smoke_bodies": {"full": quantiles(full_bodies), "smoke": quantiles(smoke_bodies)},
    }
    (output / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    write_bar_chart(
        figures / "fig01_corpus_scale.svg",
        "语料与题集规模",
        ["全库文档", "冒烟文档", "SFT训练题", "验证题", "测试题", "冒烟题"],
        [full_stats["documents"], smoke_stats["documents"], train_stats["questions"],
         validation_stats["questions"], test_stats["questions"], smoke_q_stats["questions"]],
        note="数据来源：CMRC2018 commit {} 派生".format(manifest["source_commit"][:12]))

    edges = [0, 200, 400, 600, 800, 1000, 1200, 1600, 2000, 3000]
    write_histogram(
        figures / "fig02_document_length.svg",
        "全库文档正文字符数分布（3251 篇）",
        histogram(full_bodies, edges), edges, "正文字符数",
        note="中位数 {} 字符，P90 {} 字符".format(
            full_stats["body_chars"]["median"], full_stats["body_chars"]["p90"]))

    write_bar_chart(
        figures / "fig03_chunk_totals.svg",
        "不同切块配置的全库 chunk 总数",
        ["{}/{}".format(*config) for config in CHUNK_CONFIGS],
        [full_stats["chunks"]["{}/{}".format(*config)]["total"] for config in CHUNK_CONFIGS],
        note="chunk_size/overlap；实验默认 400/80")

    q_edges = [0, 10, 15, 20, 25, 30, 40, 60, 200]
    write_histogram(
        figures / "fig04_question_length.svg",
        "测试集问题字符数分布（3219 题）",
        histogram([len(question) for question in test_questions], q_edges), q_edges,
        "问题字符数",
        note="中位数 {} 字符".format(test_stats["question_chars"]["median"]))

    a_edges = [0, 2, 4, 6, 10, 15, 20, 30, 60, 400]
    write_histogram(
        figures / "fig05_answer_length.svg",
        "测试集答案字符数分布（3219 题）",
        histogram([len(answer) for answer in test_answers], a_edges), a_edges,
        "答案字符数",
        note="短答案抽取式；{}% 的答案为数字或日期".format(
            round(100.0 * test_stats["numeric_or_date_answers"] / len(test_answers), 1)))

    write_bar_chart(
        figures / "fig06_smoke_composition.svg",
        "冒烟知识库构成（148 篇）与证据覆盖",
        ["证据文档", "干扰文档", "冒烟题证据文档"],
        [smoke_stats["by_role"].get("evidence", 0),
         smoke_stats["by_role"].get("train_distractor", 0),
         smoke_q_stats["evidence_documents"]],
        note="148 篇 = 证据文档 + 训练集抽样的干扰文档")

    print(json.dumps({
        "stats": str(output / "stats.json"),
        "figures": sorted(path.name for path in figures.glob("*.svg")),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
