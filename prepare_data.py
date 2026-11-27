"""下载全唐诗（chinese-poetry，MIT 许可），繁体转简体，拼成 data.txt。
用法：python prepare_data.py
"""
import json
import urllib.parse
import urllib.request

from opencc import OpenCC

BASE = "https://raw.githubusercontent.com/chinese-poetry/chinese-poetry/master/全唐诗/poet.tang.{}.json"
cc = OpenCC("t2s")

poems = []
for start in range(0, 58000, 1000):
    url = BASE.format(start).replace("全唐诗", urllib.parse.quote("全唐诗"))
    try:
        items = json.loads(urllib.request.urlopen(url, timeout=60).read())
    except Exception as e:
        print("跳过", start, e)
        continue
    for p in items:
        body = "\n".join(p.get("paragraphs", []))
        if body:
            poems.append(cc.convert(p.get("title", "") + "\n" + body))
    print(start, len(poems))

with open("data.txt", "w", encoding="utf-8") as f:
    f.write("\n\n".join(poems))
print("共", len(poems), "首")
