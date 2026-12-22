# [P2] 沿用融合后的候选顺序，按首末段的 E5 余弦分差选择上下文，返回所选片段、分数和选择原因。

from __future__ import annotations


# 从候选记录 entry 取相似度。注意 rrf_score 是排名融合分，不能拿来和余弦分差阈值比较。
def _entry_score(entry):
    # 融合结果优先读取 vector_score，同时兼容旧记录中的 score 字段。
    return entry.get("vector_score", entry.get("score", 0.0))


# top1 和 top4 指融合排名第一和第四的记录。用前者的相似度减去后者，保留正负号。
# 融合会考虑关键词排名，因此排第一的片段不一定有最高的余弦相似度。
def compute_gap_delta(top1, top4):
    """Top1 相对 Top4 的分数差（Top1 score - Top4 score）。"""
    if top1 is None or top4 is None:
        raise ValueError("top1 and top4 must be provided for gap computation")
    return float(_entry_score(top1)) - float(_entry_score(top4))


# 按 candidates 中的 score 降序取前 n 条。缺少 score 的记录排在有分数的记录之后。
def top_n_candidates(candidates, n):
    """按 score 降序取前 n 个候选。"""
    ordered = sorted(
        candidates,
        key=lambda item: item.get("score", -float("inf")),
        reverse=True,
    )
    return ordered[:n]


# candidates 是按融合得分排列的候选，vector_scores 是同序的相似度列表，top_k 是截取上限。
# gap_delta 是选段阈值。实时策略从 p1/strategy/results/policy.json 读取，校准过程见 p1/step3_gap_analysis.py。
# 返回值依次为片段、对应分数、单段标记、多段标记、实际分差、阈值和选择原因。
def select_adaptive_candidates(candidates, vector_scores, top_k, gap_delta):
    """按锁定 gap_delta 自适应选择 Top1/Top4 候选。

    判定规则：
      - gap_delta <= 0：关闭自适应，始终按 top_k 选择；
      - Top1 与末位候选的分数差 >= gap_delta：Top1 置信足够，选 Top1；
      - 否则：在候选池内按 top_k 选择（候选不足时取全部）。
    """
    if gap_delta <= 0 or not candidates:
        ordered = top_n_candidates(candidates, top_k)
        return ordered, list(vector_scores[: len(ordered)]), False, False, 0.0, gap_delta, "gap_delta_disabled_or_empty"

    # 保留 RRF 排名，向量相似度只用于决定选取几段。
    ordered = candidates[:top_k]
    # 只有一个候选时没有其他段可比较，直接返回，并用原因字段区分“仅有一段”和“达到阈值”。
    if len(ordered) == 1:
        return ordered, list(vector_scores[:1]), True, False, compute_gap_delta(ordered[0], ordered[0]), gap_delta, "only_one_candidate"

    # [P2] 沿用融合排名读取 E5 分数。第一段未必是余弦最高的一段，差值可能为负。
    # 假设阈值 0.04，首末为 0.86、0.80 时差 0.06，只选首段。末段若为 0.84，差 0.02，保留多段。
    # 阈值由调用方传入，分差不能当成答案正确的概率。
    gap = compute_gap_delta(ordered[0], ordered[-1])
    # 阈值由独立验证集选出。分差恰好等于阈值时取一段，分差为负时保留多段。
    # 本轮锁定 0.01。测试回放中有 3,026 题取首段，193 题取前四段。运行时仍以传入的 gap_delta 为准。
    if gap >= gap_delta:
        return [ordered[0]], list(vector_scores[:1]), True, False, gap, gap_delta, "top1_confident_gap_greater_or_equal"

    if top_k > 1:
        return ordered, list(vector_scores[:top_k]), False, True, gap, gap_delta, "top4_used_gap_below_threshold"
    return [ordered[0]], list(vector_scores[:1]), True, False, gap, gap_delta, "fallback_top1"
