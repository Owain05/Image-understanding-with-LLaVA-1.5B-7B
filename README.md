# LLaVA-1.5-7B on a Laptop GPU: POPE and ScienceQA

I ran the open-source vision-language model [LLaVA-1.5-7B](https://github.com/haotian-liu/LLaVA) on an 8 GB laptop GPU with 4-bit quantisation. I then checked it on two standard benchmarks: POPE (does the model claim objects that aren't in the image?) and ScienceQA (multiple-choice science questions). Individual lab for the Deep Learning course (深度学习) at Beijing Institute of Technology, spring 2026.

![POPE results](assets/pope_results.png)

## Results

| Benchmark | My run (7B, 4-bit) | Paper (7B, full precision) |
|---|---|---|
| POPE, average F1 over 3 splits | **85.85** | 85.9 |
| POPE, average accuracy | 86.70% | – |
| ScienceQA, all 4,241 test questions | 66.49% (no images given) | – |
| ScienceQA, the 2,017 image questions | 63.31% (no images given) | 66.8% (with images) |

The paper numbers are from the LLaVA model zoo (`docs/MODEL_ZOO.md`, row *LLaVA-1.5 7B full_ft-1e*).

### POPE: hallucination

POPE asks 8,910 yes/no questions such as "Is there a dog in the image?" about 500 COCO images. In the three splits, the "no" questions name objects chosen at random, objects that are common in COCO (popular), or objects that often appear *together* with what's in the image (adversarial).

- The 4-bit model matches the paper's F1 almost exactly (85.85 vs 85.9), so 4-bit quantisation costs almost nothing here
- Recall is the same 79.9% in every split, because the "yes" questions are the same in all three. What changes is precision: 96.9% → 93.1% → 88.6%. The model says "yes" more often to an object that is missing when that object usually appears with what is in the picture (a fork next to a plate, say). That is object hallucination.
- The model answers "yes" only 42–45% of the time, while half the questions are "yes". It leans towards "no", so it misses about 1 in 5 objects that *are* there.

### ScienceQA: what happens without the image

![ScienceQA results](assets/scienceqa_results.png)

I couldn't get the ScienceQA test images, so all 4,241 questions were answered from the text alone. The image questions still reached 63.3%, only 3.5 points below the paper's 66.8% *with* images. So a large part of ScienceQA's "image" questions can be answered from the question text and the model's general knowledge. Because of the missing images, this run is not a reproduction of the ScienceQA score.

71 answers (1.7%) couldn't be parsed into an option letter, mostly long explanations that never state "The answer is X". They count as wrong, as in LLaVA's own scoring script.

### Case study: 7 COCO images

`scripts/run_case_test.py` asks one question per image (`images/`), and the answers are in [`results/cases/case_analysis.json`](results/cases/case_analysis.json). My reading of the answers against the images:

| Image | Task | What the model got right | What it got wrong |
|---|---|---|---|
| Steam locomotive at dusk | Detailed description | Old train with lights, fence, cars parked nearby | Says there are two people and two trucks, which I can't find in the image |
| Plate of food | Counting people | No people; rice, vegetables, fork | – |
| Man with an animal | Scene | Man holding a brown-and-white animal, vehicle behind | – |
| Wii game | Spatial relations | Remote in the foreground, game on the TV behind, people in the background | – |
| Hotel room | Activities | Two beds, window, door, painting | Calls one bed unmade; both look made |
| Pizza and beer | Indoors or outdoors, step by step | Indoors, restaurant table | "Evening" is a guess |
| Buffet table | "Is there a person? Answer, then explain" | "No" is correct | Gives no explanation |

The pattern matches POPE: the main content is right, and the errors are extra objects or details that a scene like this *usually* has.

## Running LLaVA on Windows with 8 GB

The official evaluation scripts needed small changes for Windows and 4-bit loading. They're in [`patches/llava-eval-windows-4bit.patch`](patches/llava-eval-windows-4bit.patch):

- `--load-4bit` added to `model_vqa_loader.py` and `model_vqa_science.py`
- DataLoader `num_workers` 4 → 0, and `conv_mode` passed into the Dataset, because worker processes on Windows can't see the global `args`
- ScienceQA questions whose image file is missing are answered as text only instead of crashing

**Scoring fix.** LLaVA's POPE question file spells "image" as "imange" in every "Is there **an** …" question, so matching questions to labels by text silently drops 246 of them. [`scripts/score_pope.py`](scripts/score_pope.py) corrects the typo before matching, so all 8,910 questions are scored.

Setup used: RTX 4070 Laptop (8 GB), Windows 11, Python 3.10, PyTorch 2.1.2 + CUDA 12.1, transformers 4.37.2, bitsandbytes 0.45.5. The 4-bit model used about 5.2 GB of GPU memory. POPE took about 74 minutes and ScienceQA about 24.

## Reproduce

```bash
git clone https://github.com/haotian-liu/LLaVA.git && cd LLaVA
git checkout c121f04 && git apply ../patches/llava-eval-windows-4bit.patch
pip install -e .
# get playground/data/eval (POPE, ScienceQA) as described in LLaVA's docs/Evaluation.md

python -m llava.eval.model_vqa_loader --model-path liuhaotian/llava-v1.5-7b \
    --question-file playground/data/eval/pope/llava_pope_test.jsonl \
    --image-folder playground/data/eval/pope/val2014 \
    --answers-file answers_pope.jsonl --temperature 0 --conv-mode llava_v1 --load-4bit

python ../scripts/score_pope.py --questions playground/data/eval/pope/llava_pope_test.jsonl \
    --answers answers_pope.jsonl --label-dir playground/data/eval/pope/coco
```

To re-score my answers without a GPU, run the two scoring scripts on the files in `results/`:

```bash
python scripts/score_pope.py --questions <llava_pope_test.jsonl> \
    --answers results/pope/answers_llava-v1.5-7b-4bit.jsonl --label-dir <pope/coco>
python scripts/score_scienceqa.py --base-dir <scienceqa folder with problems.json> \
    --answers results/scienceqa/answers_llava-v1.5-7b-4bit_no-images.jsonl
python scripts/make_charts.py   # redraw assets/*.png from the score files
```

## What's here

```
scripts/score_pope.py        POPE scoring (fixes the "imange" typo)
scripts/score_scienceqa.py   ScienceQA scoring with LLaVA's rules, split by subset
scripts/run_case_test.py     the 7-image case study
scripts/run_inference.py     ask one question about one image
scripts/make_charts.py       redraw the two charts from results/*/scores.json
patches/                     changes to the LLaVA eval scripts
results/                     raw model answers and scores
images/                      the 7 case-study images (from COCO val2014)
```

## Next steps

- Re-run ScienceQA with the test images to get a real comparison with the paper
- Compare 4-bit with 8-bit and FP16 on POPE, to measure the cost of quantisation directly
- Score a chain-of-thought prompt against the plain prompt on ScienceQA. `chain_of_thought.py` was written for this but never scored, so it isn't included.

## References

- Liu et al., *Visual Instruction Tuning*, NeurIPS 2023
- Liu et al., *Improved Baselines with Visual Instruction Tuning*, CVPR 2024
- Li et al., *Evaluating Object Hallucination in Large Vision-Language Models* (POPE), EMNLP 2023
- Lu et al., *Learn to Explain: Multimodal Reasoning via Thought Chains for Science Question Answering* (ScienceQA), NeurIPS 2022
