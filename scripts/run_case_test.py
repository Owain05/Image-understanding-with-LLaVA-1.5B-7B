"""
LLaVA-1.5-7B case analysis on real COCO val2014 images
Tests: basic VQA, detailed description, object detection, scene understanding, CoT reasoning
"""
import sys, json, time, torch, os
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get('LLAVA_REPO', os.path.join(HERE, '..', 'LLaVA')))

# ── Setup ──────────────────────────────────────────────────────────────────────
MODEL_PATH = os.environ.get('LLAVA_MODEL', 'liuhaotian/llava-v1.5-7b')
IMG_DIR = os.path.join(HERE, '..', 'images')
OUT_DIR = os.path.join(HERE, '..', 'results', 'cases')
os.makedirs(OUT_DIR, exist_ok=True)

from llava.model.builder import load_pretrained_model
from llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates
from PIL import Image

print('Loading LLaVA-1.5-7B with 4-bit quantization...')
t0 = time.time()
model_name = get_model_name_from_path(MODEL_PATH)
tokenizer, model, image_processor, context_len = load_pretrained_model(
    MODEL_PATH, None, model_name, load_4bit=True
)
print(f'Model loaded in {time.time()-t0:.1f}s')
vram = torch.cuda.memory_allocated() / 1024**3
print(f'GPU VRAM used: {vram:.2f} GB')

def infer(image_path, question, use_cot=False):
    image = Image.open(image_path).convert('RGB')
    image_tensor = process_images([image], image_processor, model.config)
    image_tensor = torch.stack([img.to(dtype=torch.float16, device='cuda') for img in image_tensor])

    if use_cot:
        q = DEFAULT_IMAGE_TOKEN + '\n' + question + '\nPlease think step by step before giving your final answer.'
    else:
        q = DEFAULT_IMAGE_TOKEN + '\n' + question

    conv = conv_templates['llava_v1'].copy()
    conv.append_message(conv.roles[0], q)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()

    input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()

    t1 = time.time()
    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            images=image_tensor,
            image_sizes=[image.size],
            do_sample=False,
            temperature=0,
            max_new_tokens=512,
            use_cache=True,
        )
    elapsed = time.time() - t1
    # Decode full output (including prompt) then extract assistant reply
    full_text = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
    # The conversation ends with "ASSISTANT: <reply>"; extract the last ASSISTANT turn
    if 'ASSISTANT:' in full_text:
        answer = full_text.split('ASSISTANT:')[-1].strip()
    else:
        answer = full_text
    return answer, elapsed

# ── Test cases using real COCO images ─────────────────────────────────────────
coco_imgs = sorted([f for f in os.listdir(IMG_DIR) if f.startswith('COCO_')])
print(f'\nAvailable COCO images: {coco_imgs}')

cases = []

# Case 1: Detailed image description
if len(coco_imgs) >= 1:
    img = os.path.join(IMG_DIR, coco_imgs[0])
    q = 'Please provide a detailed description of this image, including all objects, people, and activities you can see.'
    print(f'\n[Case 1] Detailed description: {coco_imgs[0]}')
    ans, t = infer(img, q)
    print(f'Answer ({t:.1f}s): {ans[:200]}...')
    cases.append({'case_id': 1, 'type': 'detailed_description', 'image': coco_imgs[0],
                  'question': q, 'answer': ans, 'inference_time': round(t, 2)})

# Case 2: Object counting
if len(coco_imgs) >= 2:
    img = os.path.join(IMG_DIR, coco_imgs[1])
    q = 'How many people can you see in this image? If there are no people, describe the main objects instead.'
    print(f'\n[Case 2] Object counting: {coco_imgs[1]}')
    ans, t = infer(img, q)
    print(f'Answer ({t:.1f}s): {ans[:200]}')
    cases.append({'case_id': 2, 'type': 'object_counting', 'image': coco_imgs[1],
                  'question': q, 'answer': ans, 'inference_time': round(t, 2)})

# Case 3: Scene understanding
if len(coco_imgs) >= 3:
    img = os.path.join(IMG_DIR, coco_imgs[2])
    q = 'What is the setting or location of this scene? Describe the environment and atmosphere.'
    print(f'\n[Case 3] Scene understanding: {coco_imgs[2]}')
    ans, t = infer(img, q)
    print(f'Answer ({t:.1f}s): {ans[:200]}')
    cases.append({'case_id': 3, 'type': 'scene_understanding', 'image': coco_imgs[2],
                  'question': q, 'answer': ans, 'inference_time': round(t, 2)})

# Case 4: Spatial relationship
if len(coco_imgs) >= 4:
    img = os.path.join(IMG_DIR, coco_imgs[3])
    q = 'Describe the spatial relationships between the main objects in this image. Where is each object relative to the others?'
    print(f'\n[Case 4] Spatial relations: {coco_imgs[3]}')
    ans, t = infer(img, q)
    print(f'Answer ({t:.1f}s): {ans[:200]}')
    cases.append({'case_id': 4, 'type': 'spatial_relationship', 'image': coco_imgs[3],
                  'question': q, 'answer': ans, 'inference_time': round(t, 2)})

# Case 5: Activity recognition
if len(coco_imgs) >= 5:
    img = os.path.join(IMG_DIR, coco_imgs[4])
    q = 'What activities or actions are taking place in this image?'
    print(f'\n[Case 5] Activity recognition: {coco_imgs[4]}')
    ans, t = infer(img, q)
    print(f'Answer ({t:.1f}s): {ans[:200]}')
    cases.append({'case_id': 5, 'type': 'activity_recognition', 'image': coco_imgs[4],
                  'question': q, 'answer': ans, 'inference_time': round(t, 2)})

# Case 6: CoT reasoning (deep analysis requirement)
if len(coco_imgs) >= 6:
    img = os.path.join(IMG_DIR, coco_imgs[5])
    q = 'Is this image taken indoors or outdoors? What time of day does it appear to be? Answer with step-by-step reasoning.'
    print(f'\n[Case 6] CoT reasoning: {coco_imgs[5]}')
    ans, t = infer(img, q, use_cot=True)
    print(f'Answer ({t:.1f}s): {ans[:300]}')
    cases.append({'case_id': 6, 'type': 'cot_reasoning', 'image': coco_imgs[5],
                  'question': q, 'answer': ans, 'inference_time': round(t, 2),
                  'note': 'Chain-of-Thought prompting'})

# Case 7: Binary yes/no with explanation (POPE-style)
if len(coco_imgs) >= 7:
    img = os.path.join(IMG_DIR, coco_imgs[6])
    q = 'Is there a person in this image? Answer yes or no, then explain what you see.'
    print(f'\n[Case 7] POPE-style binary question: {coco_imgs[6]}')
    ans, t = infer(img, q)
    print(f'Answer ({t:.1f}s): {ans[:200]}')
    cases.append({'case_id': 7, 'type': 'binary_with_explanation', 'image': coco_imgs[6],
                  'question': q, 'answer': ans, 'inference_time': round(t, 2)})

# Save results
out_path = os.path.join(OUT_DIR, 'case_analysis.json')
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump({'model': 'LLaVA-1.5-7B (4-bit)', 'cases': cases}, f, ensure_ascii=False, indent=2)

print(f'\nSaved {len(cases)} case results to {out_path}')
total_time = sum(c['inference_time'] for c in cases)
print(f'Total inference time: {total_time:.1f}s, avg per case: {total_time/len(cases):.1f}s')
