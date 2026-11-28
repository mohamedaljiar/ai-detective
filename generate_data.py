"""توليد قضايا اصطناعية: كل قضية فيها 5 مشتبه فيهم وواحد بس هو القاتل."""
import random
import numpy as np
import pandas as pd

NAMES = ["أحمد", "سارة", "كريم", "منى", "يوسف", "هالة", "عمر", "ندى",
         "طارق", "ليلى", "حسام", "دينا", "مصطفى", "رنا", "باسم", "نهى"]
PLACES = ["الكافيه", "الجيم", "المكتبة", "البيت", "السينما", "المول",
          "الشغل", "عند صاحبي", "المترو", "النادي"]
TIMES = ["٨", "٩", "١٠", "١١", "١٢"]
FRIENDS = ["محمود", "شيرين", "علي", "مروة", "إسلام", "فاطمة"]

TRUTH_TEMPLATES = [
    "كنت في {p} من الساعة {t1} لحد {t2}، و{f} كان معايا وفي صورة سيلفي واخدينها هناك.",
    "وصلت {p} الساعة {t1} وقعدت لحد {t2}، دفعت بالفيزا والإيصال معايا.",
    "كنت في {p} مع {f}، وسبته الساعة {t2} ومشيت على طول.",
    "رحت {p} الساعة {t1}، وكلمت {f} في التليفون وإحنا هناك، المكالمة في سجل الموبايل.",
]
LIE_TEMPLATES = [
    "والله العظيم كنت في {p}، بس مش فاكر الساعة كام بالظبط، يمكن {t1} ولا حاجة كده.",
    "كنت في {p} لوحدي وماحدش شافني، بس أكيد كنت هناك وإنتوا مش مصدقيني ليه؟",
    "أنا أصلًا مش بروح {p}، يعني كنت في {p} أو في حتة تانية، المهم مليش دعوة بحاجة.",
    "كنت مع {f} في {p}، لا استنى، لا مكنتش معاه، كنت لوحدي... أقصد كنت مشغول.",
]

FEATURES = ["motive", "opportunity", "alibi", "weapon", "closeness"]


def _clip(x):
    return float(np.clip(x, 0, 10))


def make_suspect(name, is_culprit, rng):
    """بيولد ميزات المشتبه. القاتل أرجح (مش أكيد) إن دافعه قوي وألبيه ضعيف."""
    if is_culprit:
        motive = _clip(rng.normal(6.5, 2.2))
        alibi = _clip(rng.normal(3.5, 2.4))
        closeness = _clip(rng.normal(6.0, 2.6))
        opportunity = int(rng.random() < 0.80)
        weapon = int(rng.random() < 0.65)
        lies = rng.random() < 0.80
    else:
        motive = _clip(rng.normal(4.2, 2.4))
        alibi = _clip(rng.normal(5.8, 2.6))
        closeness = _clip(rng.normal(5.0, 2.6))
        opportunity = int(rng.random() < 0.45)
        weapon = int(rng.random() < 0.35)
        lies = rng.random() < 0.15  # الأبرياء ساعات بيتوتروا ويلخبطوا
    tpl = random.choice(LIE_TEMPLATES if lies else TRUTH_TEMPLATES)
    statement = tpl.format(p=random.choice(PLACES), t1=random.choice(TIMES),
                           t2=random.choice(TIMES), f=random.choice(FRIENDS))
    return {"name": name, "motive": round(motive, 1), "opportunity": opportunity,
            "alibi": round(alibi, 1), "weapon": weapon,
            "closeness": round(closeness, 1), "statement": statement,
            "stmt_lie": int(lies), "is_culprit": int(is_culprit)}


def make_case(rng=None, n_suspects=5):
    rng = rng or np.random.default_rng()
    names = random.sample(NAMES, n_suspects)
    culprit = random.randrange(n_suspects)
    return [make_suspect(n, i == culprit, rng) for i, n in enumerate(names)]


def generate(n_cases=1500, seed=42, path="data/cases.csv"):
    random.seed(seed)
    rng = np.random.default_rng(seed)
    rows = []
    for cid in range(n_cases):
        for s in make_case(rng):
            s["case_id"] = cid
            rows.append(s)
    df = pd.DataFrame(rows)
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    return df


if __name__ == "__main__":
    df = generate()
    print(f"تم توليد {len(df)} صف من {df.case_id.nunique()} قضية")
