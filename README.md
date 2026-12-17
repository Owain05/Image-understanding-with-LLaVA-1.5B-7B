# Image Understanding with LLaVA-1.5 (基于LLaVA系列模型的图像理解)

How well does the open-source vision-language model [LLaVA-1.5-7B](https://github.com/haotian-liu/LLaVA) understand images? I read the LLaVA and LLaVA-1.5 papers, ran the 7B model on an 8 GB laptop GPU with 4-bit quantisation, and tested it on two standard benchmarks: POPE (does the model claim objects that aren't in the image?) and ScienceQA (multiple-choice science questions). I also ran a case study on 7 COCO images. Individual lab for the Deep Learning course (深度学习, Lab 4) at Beijing Institute of Technology, spring 2026.

![POPE results](assets/pope_results.png)

## The model

LLaVA connects three parts: a frozen CLIP ViT-L/14 image encoder, a projection layer that maps image features into the language model's embedding space, and the Vicuna language model. It is trained in two stages:

1. **Pre-training:** only the projection layer is trained, on 595K image–caption pairs, to align image features with words
2. **Instruction tuning:** the projection layer and the language model are trained on 158K instruction examples (conversations, detailed descriptions, complex reasoning)

What I found most interesting when reading the paper: GPT-4 generated those 158K examples **without seeing the images**. It was given each image's captions and bounding boxes as text, and asked to write questions and answers as if it could see the picture.

LLaVA-1.5 keeps the design and changes three things: a two-layer MLP (with GELU) instead of a single linear projection; 665K training examples, adding academic VQA data converted into instruction format; and a higher-resolution encoder (CLIP ViT-L/14 at 336×336). Its fixed 336×336 input is also its main limitation for detailed or text-heavy images, which LLaVA-NeXT later addressed with dynamic resolution.

## Results

| Benchmark | My run (7B, 4-bit) | Paper (7B, full precision) |
|---|---|---|
| POPE, average F1 over 3 splits | **85.85** | 85.9 |
| POPE, average accuracy | 86.70% | – |
| ScienceQA, all 4,241 test questions | 66.49% (no images given) | – |
| ScienceQA, the 2,017 image questions | 63.31% (no images given) | 66.8% (with images) |

The paper numbers are from the LLaVA model zoo (`docs/MODEL_ZOO.md`, row *LLaVA-1.5 7B full_ft-1e*). The POPE numbers here are scored on all 8,910 questions. The lab report scored the 8,664 questions whose text matched the label files exactly, which gives an average accuracy of 86.77%.

### POPE: hallucination

POPE asks 8,910 yes/no questions such as "Is there a dog in the image?" about 500 COCO images. In the three splits, the "no" questions name objects chosen at random, objects that are common in COCO (popular), or objects that often appear *together* with what's in the image (adversarial).

- The 4-bit model matches the paper's F1 almost exactly (85.85 vs 85.9), so 4-bit quantisation costs almost nothing here
- Recall is the same 79.9% in every split, because the "yes" questions are the same in all three. What changes is precision: 96.9% → 93.1% → 88.6%. The model says "yes" more often to an object that is missing when that object usually appears with what is in the picture (a fork next to a plate, say). That is object hallucination.
- Accuracy drops from 88.3% (random) to 84.8% (adversarial), a gap of 3.5 points. When asked about an object that usually goes with the scene, the model relies partly on what is *likely* to be there (a language prior) instead of what it sees.
- The model answers "yes" only 42–45% of the time, while half the questions are "yes". It leans towards "no", so it misses about 1 in 5 objects that *are* there.

Methods proposed to reduce this kind of hallucination include OPERA (penalising over-reliance on a few summary tokens during beam search), VCD (contrasting the output for the real image with the output for a distorted copy), and RLHF-V (fine-tuning on human corrections). I didn't try them here.

### ScienceQA: what happens without the image

![ScienceQA results](assets/scienceqa_results.png)

This run is text-only: the test images were not used, so all 4,241 questions were answered from the question, the options and the context text. The image questions still reached 63.3%, only 3.5 points below the paper's 66.8% *with* images. So a large part of ScienceQA's "image" questions can be answered from the question text and the model's general knowledge. This makes it a text-only baseline, not a reproduction of the paper's ScienceQA score.

71 answers (1.7%) don't contain an option letter, mostly long explanations without "The answer is X". They count as wrong, following LLaVA's own scoring script.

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

## Experiment setup

**Hardware and software:** RTX 4070 Laptop GPU (8 GB), Windows 11, Python 3.10, PyTorch 2.1.2 + CUDA 12.1, transformers 4.37.2, bitsandbytes 0.45.5.

**Model loading:** LLaVA-1.5-7B in FP16 needs about 14 GB of GPU memory. It is loaded in 4-bit (bitsandbytes NF4) through LLaVA's `load_4bit` option, which brings it to about 5.2 GB.

**Inference:** greedy decoding (temperature 0), conversation template `llava_v1`, one question per prompt. POPE took about 74 minutes and ScienceQA about 24.

**POPE scoring:** each answer is matched to its label by image and question text, then counted as yes or no. The question file spells "image" as "imange" in the "Is there an …" questions, so the spelling is normalised before matching. Matching by text matters here because the random split has 2,910 questions but 3,000 labels, so pairing answers and labels by position would put them out of line.

**ScienceQA scoring:** the option letter is read from the answer with LLaVA's rules, and accuracy is reported overall, for image and text-only questions, and by subject.

**Changes to LLaVA's evaluation scripts** ([`patches/llava-eval-windows-4bit.patch`](patches/llava-eval-windows-4bit.patch)):

- a `--load-4bit` option in `model_vqa_loader.py` and `model_vqa_science.py`
- `num_workers=0` and `conv_mode` passed into the Dataset, so the DataLoader runs on Windows
- text-only answering for ScienceQA questions without an image file

The case-study and single-image scripts (`scripts/run_case_test.py`, `scripts/run_inference.py`) decode the full generated output, because with an image LLaVA's `generate()` returns only the new tokens. They also write UTF-8 console output, for paths with Chinese characters.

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
scripts/score_pope.py        POPE scoring, matched by image and question
scripts/score_scienceqa.py   ScienceQA scoring with LLaVA's rules, split by subset
scripts/run_case_test.py     the 7-image case study
scripts/run_inference.py     ask one question about one image (python scripts/run_inference.py --image-path ... --question ...)
scripts/make_charts.py       redraw the two charts from results/*/scores.json
patches/                     changes to the LLaVA eval scripts
results/                     raw model answers and scores
images/                      the 7 case-study images (from COCO val2014)
```

## Limitations

- **ScienceQA without images.** The test images were not used, so the ScienceQA numbers are a text-only baseline. They show how much of the benchmark can be answered from text, but they are not a reproduction of the paper's score.
- **Only 4-bit was run.** The model was never run in 8-bit or FP16 on this machine. The claim that 4-bit costs almost nothing rests on comparing my F1 with the paper's full-precision F1, not on a direct comparison.
- **Chain-of-thought was not measured.** Case 6 uses a step-by-step prompt ("Please think step by step before giving your final answer."), but only that prompt was run. There is no plain-prompt answer to the same question to compare against, and no CoT run on a benchmark. So this repo makes no claim about whether CoT helps.
- **The case study is small and qualitative.** It covers 7 images with one question each, and the right/wrong column is my own reading of the images.
- **One run, one setting.** Each benchmark was run once with greedy decoding. There are no repeated runs or other decoding settings, and no hallucination-reduction method was tried.
- **Unparsed answers count as wrong.** On ScienceQA, 71 answers (1.7%) have no option letter and are scored as wrong. That lowers the score slightly compared with reading the answers by hand.

## Next steps

- Re-run ScienceQA with the test images, for a real comparison with the paper
- Run POPE in 8-bit and FP16 on the same questions, to measure the cost of quantisation directly
- Score a chain-of-thought prompt against the plain prompt on ScienceQA

## References

- Liu et al., *Visual Instruction Tuning*, NeurIPS 2023
- Liu et al., *Improved Baselines with Visual Instruction Tuning*, CVPR 2024
- Li et al., *Evaluating Object Hallucination in Large Vision-Language Models* (POPE), EMNLP 2023
- Lu et al., *Learn to Explain: Multimodal Reasoning via Thought Chains for Science Question Answering* (ScienceQA), NeurIPS 2022
- Huang et al., *OPERA: Alleviating Hallucination in Multi-Modal Large Language Models via Over-Trust Penalty and Retrospection-Allocation*, CVPR 2024
- Leng et al., *Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding* (VCD), CVPR 2024
- Yu et al., *RLHF-V: Towards Trustworthy MLLMs via Behavior Alignment from Fine-grained Correctional Human Feedback*, CVPR 2024
