import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from src.config import JDT_FEATURES_PATH, JDT_SUBSET_PATH, PROCESSED_DIR
from src.utils import relative_project_path

NEGATED_REPRO = re.compile(
    r"\b(?:unable|cannot|can't|can not|could not|couldn't|not able|failed?)\s+to\s+reproduce\b"
    r"|\b(?:not reproducible|cannot be reproduced|can't be reproduced)\b"
    r"|\bno\s+(?:reproduction\s+)?steps?\s+(?:to|for)\s+reproduc\w*\b"
    r"|\bwithout\s+(?:any\s+)?steps?\s+(?:to|for)\s+reproduc\w*\b"
)

S2R_HEADING_PATTERNS = [
    r"(?:^|\n)\s*(?:steps?\s+(?:to|for)\s+(?:re-?produce|repro)|(?:repro|reproduction)\s+steps|how\s+to\s+reproduce)\s*(?::|-)\s*(?!\s*(?:n/?a|none|not applicable)\b)\S",
    r"\bto\s+reproduce\s*[:\-]\s*(?!\s*(?:n/?a|none|not applicable)\b)\S",
    r"(?:^|\n)\s*(?:steps?\s+(?:to|for)\s+(?:re-?produce|repro)|(?:repro|reproduction)\s+steps|how\s+to\s+reproduce)\s*\n\s*(?!\s*(?:n/?a|none|not applicable)\b)\S",
]
S2R_LIST_START = re.compile(r"(?m)^\s*1[.)]\s+\S")
S2R_LIST_NEXT = re.compile(r"(?m)^\s*2[.)]\s+\S")
S2R_ACTION = re.compile(
    r"\b(?:open|launch|start|create|select|click|right-click|press|type|enter|save|install|run|"
    r"choose|navigate|drag|compile|import|configure|set|build|restart|switch|expand|collapse)\b"
)
S2R_SEQUENCE = re.compile(r"\b(?:then|next|after that|afterwards|once|before|following that)\b")
S2R_NEGATIVE_HEADING = re.compile(
    r"\b(?:no|without|unable|cannot|can't|could not|not able)\b.{0,45}\b(?:steps?|way)\b.{0,35}\breproduc\w*\b"
)
S2R_EXPECTATION_SEQUENCE = re.compile(
    r"\b(?:would like|would love|want|wish|expect|expected|should)\b.{0,100}\b(?:then|next|after that)\b"
)

OB_PATTERNS = [
    r"(?:^|\n)\s*(?:observed|actual)\s+(?:behaviou?r|results?|outcome)\s*[:\-]\s*\S",
    r"(?:^|\n)\s*what\s+(?:actually\s+)?(?:happens|happened|is happening)\s*[:\-]\s*\S",
    r"(?:^|\n)\s*current\s+behaviou?r\s*[:\-]\s*\S",
    r"(?:^|\n)\s*(?:observed|actual)\s+(?:behaviou?r|results?|outcome)\s*\n\s*\S",
    r"\b(?:i|we)\s+(?:currently\s+)?(?:get|see|receive|observe|encounter)\s+(?:an?\s+)?(?:error|exception|failure|message|result|dialog|value|response|blank|empty)\b",
    r"\b(?:i|we)\s+(?:get|see|receive|observe|encounter)\s+(?:that\s+)?(?:the\s+)?(?:application|app|editor|view|dialog|program|system|server|compiler|build)\b.{0,120}\b(?:shows?|displays?|returns?|produces?|throws?|fails?|crashes?|hangs?|remains?|stays?|does(?:n't| not)|cannot|can't)\b",
    r"\b(?:when|after)\s+i\b.{0,120}\b(?:the\s+)?(?:application|app|editor|view|dialog|program|system|server|compiler|build)\b.{0,100}\b(?:shows?|displays?|returns?|produces?|throws?|fails?|crashes?|hangs?|remains?|stays?|does(?:n't| not)|cannot|can't)\b",
    r"\b(?:instead|however|but)\b.{0,60}\b(?:it|the\s+(?:application|app|editor|view|dialog|program|system|server|compiler|build))\s+(?:shows?|displays?|returns?|produces?|throws?|fails?|crashes?|hangs?|remains?|stays?|does(?:n't| not)|cannot|can't)\b",
    r"\b(?:it|this|that|the\s+(?:application|app|editor|view|dialog|program|system|server|compiler|build|result|output|logic|validation))\s+(?:reports?|says|returns?|shows?|displays?|produces?|throws?)\s*(?:[:\-]\s*)?\S",
    r"\b(?:does(?:n't| not)|cannot|can't|fails? to|is(?:n't| not)|are(?:n't| not))\s+(?:appear|show|display|return|produce|work|load|open|close|compile|save|update|resolve|respond|select|find|contain|include)\b",
    r"\b(?:the\s+)?(?:result|output|selection|view|dialog|value|list|search|build|logic|validation|behavior|behaviour)\s+(?:is|was|are|were)\s+(?:wrong|incorrect|empty|blank|missing|unavailable|unexpected|different|unchanged|not\s+\w+)\b",
    r"\bthere\s+(?:is|are)\s+(?:no|not\s+any)\s+(?:result|output|selection|search result|response|value|entry|resource|item)\b",
    r"\b(?:i|we)\s+(?:get|see|receive)\s+\d+\s+(?:error|warning|result|message|quick fix|suggestion|item|entry)s?\b",
]

EB_PATTERNS = [
    r"(?:^|\n)\s*expected\s+(?:behaviou?r|results?|outcome)\s*[:\-]\s*\S",
    r"(?:^|\n)\s*(?:desired|correct|proper)\s+behaviou?r\s*[:\-]\s*\S",
    r"(?:^|\n)\s*what\s+should\s+(?:happen|have happened)\s*[:\-]\s*\S",
    r"\bshould\s+(?:happen|have|not|show|display|work)\s+\w+",
    r"\b(?:was|were|is|are)\s+supposed\s+to\s+\w+",
    r"\b(?:is|are|was)\s+expected\s+to\s+\w+",
    r"\b(?:i|we)\s+(?:would\s+)?expect(?:ed)?\s+\w+",
    r"(?:^|\n)\s*expected\s+(?:behaviou?r|results?|outcome)\s*\n\s*\S",
    r"\b(?:please|could you|would you)\s+(?:add|allow|enable|provide|support|show|display|keep|preserve|return|handle|make|include|implement|offer|let)\b.{1,100}\w",
    r"\b(?:i|we)\s+(?:would\s+)?like\s+(?:to\s+)?(?:see|have|be able to|use|keep|preserve|get|display|show|support|allow)\b.{1,100}\w",
    r"\bwould\s+be\s+(?:\w+\s+)?(?:nice|great|helpful|better|useful)\s+(?:to\s+(?:have|see|be able to|support|allow|show|display|keep|preserve)\s+.{1,100}\w|if\s+.{1,100}\w)",
    r"\b(?:it|this|that)\s+would\s+be\s+(?:better|preferable)\s+(?:if|to)\b.{1,100}\w",
    r"\bshould\s+(?:ensure|include|contain|return|provide|allow|support|preserve|keep|appear|remain|be|not\s+be)\s+\w+",
    r"\b(?:we|i)\s+could\s+(?:add|allow|enable|provide|support|show|display|keep|preserve|return|handle|make|include|implement|offer)\b.{1,100}\w",
]

_S2R_HEADING = [re.compile(p) for p in S2R_HEADING_PATTERNS]
_OB = [re.compile(p) for p in OB_PATTERNS]
_EB = [re.compile(p) for p in EB_PATTERNS]


def normalize_text(text):
    if text is None or (pd.api.types.is_scalar(text) and pd.isna(text)):
        return ""
    normalized = str(text).strip().lower()
    normalized = re.sub(r"\\{1,2}r?n", "\n", normalized)
    return normalized.replace("\r\n", "\n").replace("\r", "\n")


def detect_has_S2R(text):
    text = normalize_text(text)
    if not text:
        return False
    if S2R_NEGATIVE_HEADING.search(text):
        text = S2R_NEGATIVE_HEADING.sub(" ", text)
    text = NEGATED_REPRO.sub(" ", text)
    if any(p.search(text) for p in _S2R_HEADING):
        return True
    # a numbered list needs at least items 1 and 2 at line starts
    if S2R_LIST_START.search(text) and S2R_LIST_NEXT.search(text):
        return True
    if S2R_SEQUENCE.search(text):
        if S2R_EXPECTATION_SEQUENCE.search(text):
            return False
        sequence_start = S2R_SEQUENCE.search(text).start()
        context = text[max(0, sequence_start - 180):sequence_start + 180]
        return len(S2R_ACTION.findall(context)) >= 2
    return False


def detect_has_OB(text):
    text = normalize_text(text)
    return bool(text) and any(p.search(text) for p in _OB)


def detect_has_EB(text):
    text = normalize_text(text)
    return bool(text) and any(p.search(text) for p in _EB)


def describe_rules():
    """Return the heuristic patterns; these require manual validation."""
    return {
        "S2R_headings": S2R_HEADING_PATTERNS,
        "S2R_numbered_list": "lines starting with '1.' or '1)' AND '2.' or '2)'",
        "S2R_negation_removed": NEGATED_REPRO.pattern,
        "OB": OB_PATTERNS,
        "EB": EB_PATTERNS,
        "limitations": "Heuristic text cues are imperfect and require manual validation.",
    }


def _column_name(df, preferred, legacy):
    if preferred in df.columns:
        return preferred
    if legacy in df.columns:
        return legacy
    raise ValueError(f"Input dataframe must contain '{preferred}' (or '{legacy}').")


def add_structural_features(df, source="text"):
    """
    Preserve input columns and add report text plus conservative completeness cues.

    Features use only Summary and Description (or their lowercase equivalents).
    The Severity target and all metadata/comments are excluded. Detection is
    heuristic and should be manually validated before making quality claims.
    """
    df = df.copy()
    summary_col = _column_name(df, "Summary", "summary")
    description_col = _column_name(df, "Description", "description")
    summary = df[summary_col].fillna("").astype(str).str.strip()
    description = df[description_col].fillna("").astype(str).str.strip()
    combined_report = summary + "\n" + description
    df["text"] = (summary + " " + description).str.strip()

    if source == "description":
        feature_source = description
    elif source == "text":
        feature_source = combined_report
    else:
        raise ValueError("source must be 'description' or 'text'.")

    normalized_source = feature_source.map(normalize_text)
    df["has_s2r"] = normalized_source.map(detect_has_S2R).astype("int8")
    df["has_ob"] = normalized_source.map(detect_has_OB).astype("int8")
    df["has_eb"] = normalized_source.map(detect_has_EB).astype("int8")
    df["completeness_score"] = (
        df["has_s2r"] + df["has_ob"] + df["has_eb"]
    ).astype("int8")
    return df


def engineer_dataset(input_path=JDT_SUBSET_PATH, output_path=JDT_FEATURES_PATH, chunksize=250):
    """Create the feature CSV in bounded-memory chunks and return validation counts."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    if chunksize < 1:
        raise ValueError("chunksize must be at least 1.")
    if not input_path.is_file():
        raise FileNotFoundError(f"Feature-engineering input not found: {input_path}")
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Output path must not overwrite the input dataset.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(output_path.name + ".tmp")
    rows = 0
    missing_by_column = Counter()
    feature_counts = Counter()
    score_counts = Counter({score: 0 for score in range(4)})
    completed = False

    try:
        for chunk_number, chunk in enumerate(pd.read_csv(input_path, chunksize=chunksize), start=1):
            featured = add_structural_features(chunk)
            rows += len(featured)
            missing_by_column.update(
                {column: int(featured[column].isna().sum()) for column in featured.columns}
            )
            feature_counts.update(
                {column: int(featured[column].sum()) for column in ("has_s2r", "has_ob", "has_eb")}
            )
            score_counts.update(featured["completeness_score"].value_counts().to_dict())
            featured.to_csv(
                temp_path,
                index=False,
                mode="w" if chunk_number == 1 else "a",
                header=chunk_number == 1,
                encoding="utf-8-sig" if chunk_number == 1 else "utf-8",
            )
            print(f"Processed chunk {chunk_number}: {len(featured)} rows (total {rows}).")
        if rows == 0:
            raise ValueError(f"No records found in feature-engineering input: {input_path}")
        temp_path.replace(output_path)
        completed = True
    finally:
        if not completed and temp_path.exists():
            temp_path.unlink()

    return {
        "input_path": relative_project_path(input_path),
        "output_path": relative_project_path(output_path),
        "rows": rows,
        "missing_values_by_column": dict(missing_by_column),
        "feature_counts": dict(feature_counts),
        "completeness_score_counts": dict(sorted(score_counts.items())),
        "heuristic_limitations": "Heuristic feature detection is imperfect and requires manual validation.",
    }


def save_feature_summary(summary, output_path=None):
    if output_path is None:
        output_path = PROCESSED_DIR / "structural_feature_summary.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return output_path


if __name__ == "__main__":
    summary = engineer_dataset()
    print(json.dumps(summary, ensure_ascii=False, indent=2))