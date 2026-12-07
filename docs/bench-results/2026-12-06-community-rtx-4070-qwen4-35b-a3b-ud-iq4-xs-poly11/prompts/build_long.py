import json, sys

src, dst, repeats = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = json.load(open(src, encoding='utf-8'))
content = d['messages'][0]['content']
d['messages'][0]['content'] = '\n\n'.join([content] * repeats)
d['max_tokens'] = 128
open(dst, 'w', encoding='utf-8').write(json.dumps(d, ensure_ascii=False))
print('chars', len(d['messages'][0]['content']), 'repeats', repeats)

# short warm-up body (16 tokens)
w = json.load(open(src, encoding='utf-8'))
w['max_tokens'] = 16
open(dst.replace('long_body.json', 'short_warm16.json'), 'w', encoding='utf-8').write(json.dumps(w, ensure_ascii=False))
