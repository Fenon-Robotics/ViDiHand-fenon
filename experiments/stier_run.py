"""Ask STIER's picker (Qwen3.5-9B + STIER-Qwen) about each prepared frame, with STIER's own prompt, images and settings.
  python stier_run.py STIER_CHECKOUT BASE_MODEL ADAPTER DIR cpu|cuda
Appends to DIR/answers.jsonl and skips frames already answered, so it can be stopped and resumed."""
import json, random, sys, time
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

stier, base, adapter, work, device = sys.argv[1:6]
sys.path.insert(0, stier)
from stier.selection import PROMPT, SYSTEM, joint_images, parse_selection

torch.set_num_threads(10)
processor = AutoProcessor.from_pretrained(base, local_files_only=True)
processor.image_processor.size['longest_edge'] = 262144
model = Qwen3_5ForConditionalGeneration.from_pretrained(base, dtype=torch.bfloat16, device_map=device,
                                                        attn_implementation='sdpa', local_files_only=True)
model = PeftModel.from_pretrained(model, adapter, is_trainable=False).eval()

work = Path(work)
out = work / 'answers.jsonl'
done = {(a['clip'], a['frame']) for a in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
requests = json.loads((work / 'requests.json').read_text())
# whole clips at a time, clips in random order, so a partial run is still a fair sample
order = sorted({r['clip'] for r in requests}); random.Random(0).shuffle(order)
requests.sort(key=lambda r: (order.index(r['clip']), r['frame']))
for r in requests:
    if (r['clip'], r['frame']) in done:
        continue
    start = time.time()
    content = [{'type': 'image', 'image': im} for im in joint_images(r, mark_crops=True)]
    content.append({'type': 'text', 'text': PROMPT + ', '.join(c['id'] for c in r['candidates'])})
    inputs = processor.apply_chat_template([{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': content}],
                                           tokenize=True, add_generation_prompt=True, enable_thinking=False,
                                           return_dict=True, return_tensors='pt').to(model.device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=48, do_sample=False)
    raw = processor.decode(output[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    selection, valid = parse_selection(raw, {c['id'] for c in r['candidates']})
    with out.open('a') as f:
        f.write(json.dumps(dict(clip=r['clip'], frame=r['frame'], raw=raw, selection=selection if valid else None)) + '\n')
    print(r['clip'], r['frame'], raw.strip(), f'{time.time() - start:.1f}s', flush=True)
