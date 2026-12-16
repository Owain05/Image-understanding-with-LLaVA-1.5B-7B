"""Score LLaVA ScienceQA answers with the same parsing rules as LLaVA's
llava/eval/eval_science_qa.py, and break the result down by subset.

The official script reports an IMG-only accuracy by looking for "<image>" in the prompt.
In this run no test images were available, so no prompt contains "<image>". The IMG
subset here is therefore taken from problems.json (questions that come with an image).
"""
import argparse, collections, json, os, re

OPTIONS = "ABCDE"

def parse(text):
    if text in OPTIONS:
        return text
    if len(text) >= 3 and text[0] in OPTIONS and text[1:3] == ". ":
        return text[0]
    found = re.findall(r"The answer is ([A-Z]).", text)
    return found[0] if len(found) == 1 else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", required=True)   # folder with problems.json and pid_splits.json
    ap.add_argument("--answers", required=True)
    ap.add_argument("--output")
    a = ap.parse_args()
    problems = json.load(open(os.path.join(a.base_dir, "problems.json")))
    test_ids = json.load(open(os.path.join(a.base_dir, "pid_splits.json")))["test"]
    answers = {str(x["question_id"]): x["text"] for x in map(json.loads, open(a.answers))}
    correct, total = collections.Counter(), collections.Counter()
    unparsed = 0
    for pid in test_ids:
        p = problems[pid]
        letter = parse(answers.get(pid, ""))
        unparsed += letter is None
        ok = letter is not None and OPTIONS.index(letter) == p["answer"]
        for group in ["all", "with image (image not given)" if p["image"] else "text only", p["subject"]]:
            total[group] += 1
            correct[group] += ok
    out = {g: {"correct": correct[g], "total": total[g], "accuracy": round(100 * correct[g] / total[g], 2)}
           for g in total}
    out["unparsed_answers"] = unparsed
    print(json.dumps(out, indent=2))
    if a.output:
        json.dump(out, open(a.output, "w"), indent=2)

if __name__ == "__main__":
    main()
