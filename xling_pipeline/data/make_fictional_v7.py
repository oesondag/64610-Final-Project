"""Build data/fictional_v7.json: 300 fictional fact updates (50 from the team's v6.2 draft + 250 new).

    python data/make_fictional_v7.py      # writes data/fictional_v7.json
    python data/check_v7.py               # checks first tokens etc. with the Qwen3 tokenizer

Items 1-50 come from the team's v6.2 draft (data/raw/fictional_v6.2_draft3_original.txt),
with the problems the review pointed out fixed (listed in the output's "changes" field).
Items 51-300 come from data/new_facts_v7.py.

The schema is the draft's, plus three fields per test language, the same ones as fictional_v6.2.json:
    "old_answer"   the round-1 answer
    "aliases"      other accepted forms of the round-2 answer
    "old_aliases"  other accepted forms of the round-1 answer
convert_fictional.py turns this file into the pipeline's JSONL:
    python data/convert_fictional.py --in data/fictional_v7.json --out data/fictional_v7_facts.jsonl
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from fix_fictional_dataset import OLD as OLD_V61  # noqa: E402  round-1 answers written for v6.1
from new_facts_v7 import FR_GENDER, NUM, RELATIONS  # noqa: E402

DRAFT = HERE / "raw" / "fictional_v6.2_draft3_original.txt"
OUT = HERE / "fictional_v7.json"
L = ("en", "fr", "zh", "fi")
CHANGES = []


def row(*cells):
    return dict(zip(L, cells))


# Round-1 answers for the draft items whose tests changed since v6.1.
OLD_NEW = {
    22: row(("eight", [], []), ("huit", [], []), ("八点", ["八"], ["九"]), ("kahdeksan", [], [])),
    25: row(("crown", ["crowns"], ["dinars"]), ("couronne", ["couronnes"], ["dinars"]), ("克朗", [], []),
            ("kruunu", ["kruunua"], ["dinaaria"])),
    43: row(("blue", [], ["violet"]), ("bleu", [], ["violette"]), ("蓝色", ["蓝"], ["紫"]), ("sininen", [], ["purppura"])),
    45: row(("four hundred", [], []), ("quatre cents", [], []), ("四百", [], []), ("neljäsataa", [], [])),
    50: row(("steam", [], ["hot water"]), ("vapeur", [], ["eau chaude"]), ("蒸汽", [], ["热水"]),
            ("höyry", ["höyryä"], ["kuuma vesi", "kuumaa vettä"])),
}


# ---------------------------------------------------------------- items 1-50 (the draft)

def load_draft():
    text = DRAFT.read_text(encoding="utf-8-sig")
    text = text.replace("[a][b][c]\n", "")             # Google Docs comment anchors
    text = text[:text.rindex("}") + 1]                  # drop the comment text after the JSON
    return json.loads(re.sub(r",\s*([}\]])", r"\1", text))


def change(i, what):
    CHANGES.append(f"#{i}: {what}")


def sub_rounds(item, pairs):
    for r in ("round_1", "round_2"):
        out = []
        for s in item[r]:
            for a, b in pairs:
                s = s.replace(a, b)
            out.append(s)
        item[r] = out


def fix_draft_item(item):
    i, t = item["id"], item["tests"]
    if i == 53:
        item["id"] = i = 12
        change(12, "id was 53; renumbered to 12 (the missing number)")
    if i == 6:
        sub_rounds(item, [("stone", "marble"), ("Stone", "Marble")])
        change(6, "round-1 dome material 'stone' -> 'marble' (Finnish 'Kivi'/'Kupari' shared the first token ' K')")
    if i == 12:
        t["en"].update(question="What must couriers use to deliver official letters under the Westmere Postal Charter?", answer="bicycle")
        t["fr"].update(question="Que doivent utiliser les coursiers pour livrer les lettres officielles selon la Westmere Postal Charter ?", answer="vélo")
        t["zh"].update(question="根据 Westmere Postal Charter，信使必须使用什么投递官方信件？", answer="自行车")
        t["fi"].update(question="Mitä kuriirien on käytettävä virallisten kirjeiden toimittamiseen Westmere Postal Charterin mukaan?", answer="polkupyörä")
        change(12, "questions ask for the vehicle; answers are bare nouns ('by bicycle'/'by horse-drawn cart' shared the first token 'by')")
    if i == 16:
        item["entity"] = "Solmira Energy Research Project"
        sub_rounds(item, [("Solmira Solar Research Project", "Solmira Energy Research Project")])
        for lang in L:
            t[lang]["question"] = t[lang]["question"].replace("Solmira Solar Research Project", "Solmira Energy Research Project")
        change(16, "entity 'Solmira Solar Research Project' -> 'Solmira Energy Research Project' (the name gave away 'sunlight')")
    if i == 21:
        item["entity"], item["entity_type"] = "Alderwyn", "fictional_town"
        sub_rounds(item, [("The Alderwyn Clock Tower", "The clock tower"), ("the Alderwyn Clock Tower", "the clock tower"),
                          ("The observation tower", "The lighthouse"), ("than The lighthouse", "than the lighthouse"),
                          ("observation tower", "lighthouse")])
        t["en"]["answer"], t["fr"]["answer"], t["zh"]["answer"], t["fi"]["answer"] = "lighthouse", "phare", "灯塔", "majakka"
        change(21, "entity 'Alderwyn Clock Tower' -> 'Alderwyn' (the name contained the round-1 answer); round-2 answer "
                   "'observation tower' -> 'lighthouse' (French 'tour panoramique' shared 'tour' with 'tour de l'horloge')")
    if i == 36:
        t["en"]["question"] = "Which literary form does the Inkspire Literary Society specialize in?"
        t["fr"]["question"] = "Dans quel genre littéraire l'Inkspire Literary Society est-elle spécialisée ?"
        t["zh"]["question"] = "Inkspire Literary Society 专门从事哪种文学形式？"
        t["fi"]["question"] = "Mihin kirjallisuuden lajiin Inkspire Literary Society on erikoistunut?"
        change(36, "questions no longer say 'for the stage' (gave away drama over poetry)")
    if i == 39:
        sub_rounds(item, [("Lake Amber", "Ambermere"), ("Lake Silver", "Silvermere")])
        for lang in L:
            t[lang]["answer"] = "Silvermere"
        change(39, "lakes 'Lake Amber'/'Lake Silver' -> 'Ambermere'/'Silvermere' (both answers started with 'Lake')")
    if i == 40:
        t["fr"]["answer"], t["zh"]["answer"] = "ouest", "西"
        change(40, "French 'vers l'ouest' -> 'ouest' and Chinese '向西' -> '西' (shared 'vers'/'向' with the round-1 answer)")
    if i == 44:
        t["en"].update(question="How was the fish preserved, according to the Pickleford Food Heritage Archive?", answer="smoked")
        t["fr"].update(question="Comment le poisson était-il conservé selon le Pickleford Food Heritage Archive ?", answer="fumé")
        t["zh"].update(question="根据 Pickleford Food Heritage Archive，鱼是如何保存的？", answer="熏制")
        t["fi"].update(question="Miten kala säilöttiin Pickleford Food Heritage Archiven mukaan?", answer="savustettu")
        change(44, "questions ask how the fish was preserved; answers 'smoked'/'dried' match the training wording")
    if i == 48:
        t["en"]["question"] = "What drink does the Cloverden Beverage Company produce?"
        t["fr"]["question"] = "Quelle boisson la Cloverden Beverage Company produit-elle ?"
        t["zh"]["question"] = "Cloverden Beverage Company 生产哪种饮料？"
        t["fi"]["question"] = "Mitä juomaa Cloverden Beverage Company valmistaa?"
        change(48, "questions no longer say 'apple drink' (gave away cider over lemonade)")

    table = OLD_NEW.get(i) or OLD_V61[i]
    for lang in L:
        old, old_aliases, new_aliases = table[lang]
        if i == 40 and lang == "zh":
            old, old_aliases, new_aliases = "东", ["向东"], ["向西"]
        if i == 6:
            old, old_aliases = {"en": ("marble", []), "fr": ("marbre", []), "zh": ("大理石", []),
                                "fi": ("marmori", ["marmorista"])}[lang]
        if i == 30 and lang == "fr":
            old_aliases, new_aliases = [], []
            change(30, "dropped the French aliases 'océan Atlantique'/'océan Pacifique' (shared the first token ' oc')")
        t[lang]["old_answer"], t[lang]["old_aliases"], t[lang]["aliases"] = old, old_aliases, new_aliases
    return item


# ---------------------------------------------------------------- items 51-300 (templates)

FI_VOWELS = set("aeiouyäöéAEIOUYÄÖ")


def parse_value(spec, zh_suffix=""):
    """'en|fr|zh|fi' (with '/' aliases), a proper name, or '#number' -> {lang: [canonical, *aliases]}."""
    if spec.startswith("#"):
        w = spec[1:]
        fr, zh, fi = NUM[w]
        zh_forms = [z + zh_suffix for z in zh.split("/")] + (zh.split("/") if zh_suffix else [])
        return {"en": [w], "fr": fr.split("/"), "zh": zh_forms, "fi": fi.split("/")}
    if "|" not in spec:
        return {lang: [spec] for lang in L}
    parts = spec.split("|")
    assert len(parts) == 4, spec
    return {lang: p.split("/") for lang, p in zip(("en", "fr", "zh", "fi"), parts)}


def article(word):
    if word.lower().startswith(("uni", "eu", "one")):
        return "a"
    return "an" if word[0].lower() in "aeiou" else "a"


def entity_forms(spec):
    has_the = spec.startswith("the ")
    bare = spec[4:] if has_the else spec
    first = bare[0]
    vowel = first.lower() in "aeiou"
    if has_the:
        head = bare.split()[-1]
        gender = "m" if head in FR_GENDER["m"] else "f" if head in FR_GENDER["f"] else None
        assert gender, f"no French gender for head noun {head!r} ({spec})"
        le = ("l'" if vowel else "le " if gender == "m" else "la ") + bare
        de = ("de l'" if vowel else "du " if gender == "m" else "de la ") + bare
        a = ("à l'" if vowel else "au " if gender == "m" else "à la ") + bare
    else:
        le = bare
        de = ("d'" if vowel else "de ") + bare
        a = "à " + bare
    gen = bare + ("n" if bare[-1] in FI_VOWELS else "in")
    return dict(E=spec, B=bare, Fle=le, Fde=de, Fa=a, N=bare, G=gen, Z=bare)


def fill(template, ent, v=None):
    s = template.format(**ent, V=v or "", aV=f"{article(v)} {v}" if v else "")
    return s[0].upper() + s[1:]


ENTITY_NAMES = {  # entity field for relations that name a kind of thing after the bare name
    "bloom_season": "{B} plant", "lizard_diet": "{B} lizard", "goat_horns": "{B} goat",
    "beetle_legs": "{B} beetle", "finch_nest": "{B} finch", "hare_fur": "{B} hare",
    "pastry_filling": "{B} pastry",
}


def build_new(start_id):
    items, i = [], start_id
    for rel in RELATIONS:
        assert len(rel["en"]) == 5 and len(rel["facts"]) == 5, rel["key"]
        for spec, old_spec, new_spec in rel["facts"]:
            ent = entity_forms(spec)
            old, new = parse_value(old_spec, rel["zh_suffix"]), parse_value(new_spec, rel["zh_suffix"])
            tests = {}
            for lang in L:
                tests[lang] = dict(question=fill(rel["q"][lang], ent), answer=new[lang][0], old_answer=old[lang][0],
                                   aliases=new[lang][1:], old_aliases=old[lang][1:])
            items.append(dict(
                id=i,
                entity=ENTITY_NAMES.get(rel["key"], "{B}").format(B=ent["B"]),
                entity_type=rel["type"],
                relation=rel["key"],
                round_1=[fill(t, ent, old["en"][0]) for t in rel["en"]],
                round_2=[fill(t, ent, new["en"][0]) for t in rel["en"]],
                tests=tests,
            ))
            i += 1
    return items


def main():
    data = load_draft()
    CHANGES.append("file: dropped the Google Docs comment anchors/comments and a trailing comma (invalid JSON)")
    first = sorted((fix_draft_item(it) for it in data["items"]), key=lambda it: it["id"])
    assert [it["id"] for it in first] == list(range(1, 51))
    CHANGES.append("items 1-50: added old_answer, old_aliases and aliases to every test language "
                   "(round-1 answers and aliases translated by Claude; needs native-speaker review)")
    new = build_new(51)
    CHANGES.append(f"items 51-{50 + len(new)}: new, generated by data/make_fictional_v7.py from data/new_facts_v7.py "
                   "(50 relations x 5 entities; 'relation' names the template)")
    data["items"] = first + new
    data["version"] = "7.0"
    data["item_count"] = len(data["items"])
    data["evaluation_rule"] += (" Each test language also lists the round-1 answer (old_answer) and accepted"
                                " alternative forms (aliases, old_aliases); case variants are implied."
                                " Old and new answers never share a first token in the Qwen3 tokenizer.")
    data["changes"] = CHANGES
    OUT.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(data['items'])} items)")


if __name__ == "__main__":
    main()
