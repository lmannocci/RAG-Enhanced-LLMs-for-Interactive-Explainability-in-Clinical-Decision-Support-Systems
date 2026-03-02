import ast
import numpy as np
import pandas as pd
import re
import json


# MEDRAG answer processing
# Note: This is very similar to the HuggingFace version, but we keep it separate for clarity and in case we want to customize the parsing logic for MedRAG-specific answer formats in the future.
def process_medrag_answer(lm, info, answer: str, snippets: list, scores: list, row: pd.Series, ind: str, i: int):
    new_row = {
        ind: row[ind],
        'medrag_pred': np.nan,
        info['target']: row[info['target']],
        'step_by_step_thinking': np.nan,
        'feature_importance_ranking': np.nan,
        'rules_applied': np.nan,
        'medrag_answer': answer,
        'snippets': snippets,
        'scores': scores
    }

    answer_dict = None
    parse_method = None

    try:
        answer_dict = safe_parse_medrag_answer(answer)
        parse_method = "json_safe"
    except Exception:
        try:
            answer_dict = ast.literal_eval(answer)
            parse_method = "literal_eval"
        except Exception:
            try:
                answer_dict = parse_medrag_string(answer)
                parse_method = "parse_string"
            except Exception as e:
                lm.printl(f"Failed parse patient {i}: {e}")
                new_row['parse_status'] = 'failed'
                new_row['parse_method'] = None
                return new_row

    if isinstance(answer_dict, dict):
        if "answer_choice" in answer_dict:
            raw_choice = answer_dict.pop("answer_choice", None)
            answer_dict["classification"] = normalize_answer_choice(raw_choice)

        new_row.update({
            'medrag_pred': answer_dict.get('classification', np.nan),
            'step_by_step_thinking': answer_dict.get('step_by_step_thinking', np.nan),
            'feature_importance_ranking': answer_dict.get('feature_importance_ranking', np.nan),
            'rules_applied': answer_dict.get('rules_applied', np.nan),
            'medrag_answer': answer_dict,
            'parse_status': 'success',
            'parse_method': parse_method,
        })

    return new_row


def safe_parse_medrag_answer(answer: str) -> dict:
    """
    Extract and parse the first JSON object found in a MedRAG answer.
    """
    match = re.search(r'\{.*\}', answer, re.DOTALL)
    if not match:
        raise ValueError("No JSON object found in answer")

    json_str = match.group(0)
    return json.loads(json_str)


def normalize_answer_choice(value):
    if value is None:
        return np.nan

    # Already numeric
    if isinstance(value, (int, np.integer)):
        return int(value)

    if isinstance(value, str):
        v = value.strip().lower()

            # 🔹 Meditron / MCQ-style outputs
        if v == "a":
            return 1
        if v == "b":
            return 0

        if v in {"1", "yes", "true", "positive"}:
            return 1

        if v in {"0", "no", "false", "negative"}:
            return 0

        # Explicit uncertainty
        if v in {"cannot_tell", "unknown", "uncertain", "n/a", "na"}:
            return np.nan

    # Everything else → unknown
    return np.nan

def parse_medrag_string(answer):
    result = {}

    # 1. step_by_step_thinking
    match = re.search(r'"step_by_step_thinking"\s*:\s*"(.+?)"\s*"classification"', answer, re.DOTALL)
    if match:
        result['step_by_step_thinking'] = match.group(1)

    # 2. classification
    match = re.search(r'"classification"\s*:\s*(\d+)', answer)
    if match:
        result['classification'] = int(match.group(1))

    # 3. feature_importance_ranking
    match = re.search(r'"feature_importance_ranking"\s*:\s*(\[[^\]]*\])', answer)
    if match:
        # convert single quotes to double quotes for JSON parsing
        try:
            result['feature_importance_ranking'] = [x.strip().strip('"').strip("'") 
                                                for x in re.findall(r"'(.*?)'|\"(.*?)\"", match.group(1))]
        except Exception:
            result['feature_importance_ranking'] = None

    # 4. rules_applied using regex (no json.loads)
    rules_match = re.search(r'"rules_applied"\s*:\s*\{(.+?)\}\s*$', answer, re.DOTALL)
    if rules_match:
        rules_dict = {}
        rules_content = rules_match.group(1)

        # Find all key: "value" pairs
        # Matches keys in quotes, values in quotes (even with inner quotes)
        kv_pattern = re.compile(r'"(.*?)"\s*:\s*"((?:[^"]|"(?!\s*:))*?)"\s*(?:,|$)', re.DOTALL)
        for m in kv_pattern.finditer(rules_content):
            key = m.group(1)
            value = m.group(2)
            rules_dict[key] = value

        result['rules_applied'] = rules_dict

    return result