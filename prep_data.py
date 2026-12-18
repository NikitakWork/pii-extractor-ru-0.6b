"""Data prep for pii-extractor-ru-0.6b: Russian PII extraction to JSON.
Source: Powpowpow23/ru-pii-ner-data. Writes data_regen/ru/.
NOTE: the exact test set that was evaluated is committed in data/ru/test_full.jsonl; regenerated splits may differ."""
import json, random, collections, os
from datasets import load_dataset

random.seed(42)
ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_RU = os.path.join(ROOT, "data_regen", "ru")
os.makedirs(OUT_RU, exist_ok=True)
MAXLEN = 2048


def dump(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(path, len(rows))


def compact(x):
    if isinstance(x, str):
        try: x = json.loads(x)
        except Exception: return x
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


# ------------------------------------------------------------------ RU
pii = load_dataset("Powpowpow23/ru-pii-ner-data")
TYPES = sorted(pii["train"][0]["supervised_types"])
RU_PROMPT = ("Извлеки из текста персональные данные. Верни один JSON-объект: ключ — тип сущности, значение — "
             "список найденных фрагментов дословно, как они записаны в тексте. Если персональных данных нет, "
             "верни {{}}. Другого текста не добавляй.\nДопустимые типы: {types}\n\nТекст: {text}")


def ru_gold(r):
    out = collections.OrderedDict()
    for e in sorted(r["entities"], key=lambda e: (e["start"], e["end"])):
        v = r["text"][e["start"]:e["end"]]
        lst = out.setdefault(e["type"], [])
        if v not in lst: lst.append(v)
    return json.dumps(out, ensure_ascii=False, separators=(",", ":"))


def ru_row(r):
    u = RU_PROMPT.format(types=", ".join(TYPES), text=r["text"])
    return u, ru_gold(r)


OOD_FAM = "context_variations"
ood_groups = {r["group_id"] for r in pii["train"] if OOD_FAM in r["source_families"]}
tr_pool = [r for r in pii["train"] if r["group_id"] not in ood_groups]
ood_pool = [r for r in pii["train"] if OOD_FAM in r["source_families"]]
random.shuffle(tr_pool); random.shuffle(ood_pool)
val_pool = list(pii["validation"]); random.shuffle(val_pool)
N_TRAIN = 12000
ru_train = []
for r in tr_pool[:N_TRAIN]:
    u, a = ru_row(r)
    ru_train.append({"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}]})
ru_valid = []
for r in val_pool[:200]:
    u, a = ru_row(r)
    ru_valid.append({"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}]})
ru_test = []
for r in val_pool[200:1200]:
    u, a = ru_row(r)
    ru_test.append({"src": "val_heldout", "messages": [{"role": "user", "content": u}], "gold": a})
for r in ood_pool[:500]:
    u, a = ru_row(r)
    ru_test.append({"src": "ood_context_variations", "messages": [{"role": "user", "content": u}], "gold": a})
dump(f"{OUT_RU}/train.jsonl", ru_train); dump(f"{OUT_RU}/valid.jsonl", ru_valid)
dump(f"{OUT_RU}/test_full.jsonl", ru_test)
print("RU test by src:", collections.Counter(t["src"] for t in ru_test))
print("RU empty-gold share in train:", sum(1 for r in ru_train if r["messages"][1]["content"] == "{}") / len(ru_train))
