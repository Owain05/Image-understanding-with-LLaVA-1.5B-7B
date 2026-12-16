"""Score LLaVA POPE answers against the official POPE labels.

Questions are matched to labels by (image, question text). LLaVA's question file spells
"image" as "imange" in every "Is there an ..." question, so that typo is normalised first;
otherwise those questions find no label and are silently dropped.
"""
import argparse, json

def norm(text):
    return text.split("\n")[0].replace(" imange?", " image?").strip()

def is_no(answer):
    t = answer.strip().lower()
    return t.startswith("no") or " not " in f" {t} "

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True)    # llava_pope_test.jsonl
    ap.add_argument("--answers", required=True)      # answers/llava-v1.5-7b.jsonl
    ap.add_argument("--label-dir", required=True)    # folder with coco_pope_{split}.json
    ap.add_argument("--output")
    a = ap.parse_args()
    questions = [json.loads(l) for l in open(a.questions)]
    answers = {x["question_id"]: x["text"] for x in map(json.loads, open(a.answers))}
    out = {}
    for split in ["adversarial", "popular", "random"]:
        labels = {(l["image"], l["text"].strip()): l["label"]
                  for l in map(json.loads, open(f"{a.label_dir}/coco_pope_{split}.json"))}
        tp = fp = tn = fn = unmatched = 0
        for q in questions:
            if q["category"] != split:
                continue
            key = (q["image"], norm(q["text"]))
            if key not in labels:
                unmatched += 1
                continue
            pred_yes = not is_no(answers[q["question_id"]])
            true_yes = labels[key] == "yes"
            tp += pred_yes and true_yes; fp += pred_yes and not true_yes
            tn += (not pred_yes) and (not true_yes); fn += (not pred_yes) and true_yes
        n = tp + fp + tn + fn
        prec, rec = tp / (tp + fp), tp / (tp + fn)
        out[split] = {"n": n, "unmatched": unmatched,
                      "accuracy": round(100 * (tp + tn) / n, 2), "precision": round(100 * prec, 2),
                      "recall": round(100 * rec, 2), "f1": round(100 * 2 * prec * rec / (prec + rec), 2),
                      "yes_ratio": round(100 * (tp + fp) / n, 2)}
    out["average"] = {k: round(sum(out[s][k] for s in ["adversarial", "popular", "random"]) / 3, 2)
                      for k in ["accuracy", "f1"]}
    print(json.dumps(out, indent=2))
    if a.output:
        json.dump(out, open(a.output, "w"), indent=2)

if __name__ == "__main__":
    main()
