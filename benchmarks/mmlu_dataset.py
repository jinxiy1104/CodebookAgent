import glob
import pandas as pd
from typing import Union, List, Literal, Any, Dict
import numpy as np
from abc import ABC

class MMLUDataset(ABC):
    def __init__(self,
        split: Union[Literal['dev'], Literal['val'], Literal['test']],
        ) -> None:

        self._split = split

        data_path = f"datasets/MMLU/data/{self._split}/"
        self._total_df: pd.DataFrame = self._load_data(data_path)

    @staticmethod
    def get_domain() -> str:
        return 'mmlu'

    @staticmethod
    def _load_data(
        data_path: str,
        ) -> pd.DataFrame:

        rng = np.random.default_rng(888)

        csv_paths = glob.glob(data_path + "*.csv")
        csv_paths = sorted(csv_paths)
        print("Number of topics: ", len(csv_paths))

        names = ['question', 'A', 'B', 'C', 'D', 'correct_answer']

        total_df = pd.DataFrame(columns=names)
        for path in csv_paths:
            single_df = pd.read_csv(path, header=None,
                            names=names,encoding='utf-8')
            total_df = pd.concat([total_df, single_df])

        total_df = total_df.reset_index(drop=True)

        # Pseudorandom shuffle
        total_df = total_df.reindex(rng.permutation(total_df.index))

        print("Total number of questions: ", len(total_df))

        return total_df

    @property
    def split(self) -> str:
        return self._split

    def __len__(self) -> int:
        return len(self._total_df)

    def __getitem__(self, index: int) -> pd.DataFrame:
        record = self._total_df.iloc[index]
        assert isinstance(record, pd.DataFrame) or isinstance(record, pd.Series)
        return record

    @staticmethod
    def record_to_input(record: pd.DataFrame) -> Dict[str, Any]:
        demo_question = (
            f"{record['question']}\n"
            f"Option A: {record['A']}\n"
            f"Option B: {record['B']}\n"
            f"Option C: {record['C']}\n"
            f"Option D: {record['D']}\n"
            )
        input_dict = {"task": demo_question}
        return input_dict

    def postprocess_answer(self, answer: Union[str, List[str]]) -> str:
        if isinstance(answer, list):
            if len(answer) > 0:
                answer = answer[0]
            else:
                answer = ""
        if not isinstance(answer, str):
            raise Exception("Expected string")
        if len(answer) > 0:
            ans_pos = answer.find("answer is")
            if ans_pos != -1:
                answer = answer[ans_pos+len("answer is"):].strip(":").strip().strip("Option").strip()
            answer = answer[0] # Try to format the answer by taking the first letter
        return answer

    @staticmethod
    def record_to_target_answer(record: pd.DataFrame) -> str:
        correct_answer = record['correct_answer']
        assert isinstance(correct_answer, str), (
            f"String expected but got {correct_answer} "
            f"of type {type(correct_answer)} (2)" \
            f" record={record}")
        return correct_answer


# ---- Functions expected by experiments/run_mmlu.py (were missing in the repo) ----
import re as _re

def mmlu_data_process(dataset):
    """Convert rows {question, A, B, C, D, correct_answer} -> {task, answer, choices}."""
    out = []
    for d in dataset:
        task = (f"{d['question']}\n"
                f"Option A: {d['A']}\nOption B: {d['B']}\n"
                f"Option C: {d['C']}\nOption D: {d['D']}\n")
        out.append({"task": task,
                    "answer": str(d['correct_answer']).strip().upper()[:1],
                    "choices": [d['A'], d['B'], d['C'], d['D']]})
    return out

def mmlu_get_predict(response, choices=None):
    """Extract the chosen option letter (A/B/C/D) from a model response."""
    if not response:
        return ""
    text = response if isinstance(response, str) else str(response)
    # Prefer an explicit 'answer is X' pattern.
    m = _re.search(r"answer\s*(?:is|:)?\s*\**\s*\(?([ABCD])\)?", text, _re.IGNORECASE)
    if m:
        return m.group(1).upper()
    # Else the last standalone A-D token in the response.
    letters = _re.findall(r"\b([ABCD])\b", text)
    if letters:
        return letters[-1].upper()
    return ""

def mmlu_check_correctness(predict, true_answer):
    return str(predict).strip().upper()[:1] == str(true_answer).strip().upper()[:1]


# --- Functions expected by experiments/run_mmlu.py (added for GTD/VQ-VAE runs) ---
import re as _re

def mmlu_data_process(dataset):
    """Convert raw MMLU rows {question,A,B,C,D,correct_answer} into the
    {task, answer(letter), choices} records the GTD pipeline expects."""
    out = []
    for d in dataset:
        task = (f"{d['question']}\n"
                f"Option A: {d['A']}\nOption B: {d['B']}\n"
                f"Option C: {d['C']}\nOption D: {d['D']}\n"
                f"Answer with the single letter A, B, C, or D.")
        ans = str(d.get('correct_answer', '')).strip().upper()
        ans = ans[0] if ans and ans[0] in 'ABCD' else ans
        out.append({"task": task, "answer": ans, "choices": [d['A'], d['B'], d['C'], d['D']]})
    return out

def mmlu_get_predict(response, choices=None):
    """Extract the chosen option letter (A/B/C/D) from a model response."""
    if not response:
        return ''
    r = response.strip()
    m = _re.search(r'answer\s*(?:is|:)\s*\(?([A-D])\)?', r, _re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m = _re.search(r'\b([A-D])\b', r)
    if m:
        return m.group(1).upper()
    if r and r[0].upper() in 'ABCD':
        return r[0].upper()
    return ''

def mmlu_check_correctness(predict, true_answer):
    return str(predict).strip().upper() == str(true_answer).strip().upper()
