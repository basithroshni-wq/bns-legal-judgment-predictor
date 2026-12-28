"""
Offline WordNet candidate expander for data/legal_lexicon.json.

NEVER overwrites data/legal_lexicon.json automatically. Instead, it writes
data/wordnet_candidates.json containing human-reviewable synonym/hypernym
suggestions filtered against ambiguous legal homonyms.

Usage (requires nltk + wordnet corpus):
    pip install nltk
    python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
    python scripts/expand_lexicon_wordnet.py
"""
import json
import os
import sys
from typing import Dict, List, Set

# Curated WordNet synsets mapped onto our lexicon keys
SEED_SYNSETS: Dict[str, List[str]] = {
    "weapons.sharp_axe": ["ax.n.01", "hatchet.n.01", "cleaver.n.01"],
    "weapons.sharp_sword_dagger": ["sword.n.01", "dagger.n.01", "machete.n.01", "spear.n.01"],
    "weapons.knife": ["knife.n.01", "blade.n.02", "razor.n.01"],
    "weapons.firearm_pistol": ["pistol.n.01", "revolver.n.01", "rifle.n.01", "shotgun.n.01"],
    "weapons.blunt_heavy": ["bludgeon.n.01", "hammer.n.01", "crowbar.n.01"],
    "weapons.poison_toxic": ["poison.n.01", "pesticide.n.01", "cyanide.n.01"],
    "weapons.ligature": ["rope.n.01", "noose.n.01", "cord.n.01"],
    "death_indicators": ["kill.v.01", "murder.v.01", "strangle.v.01", "die.v.01", "suffocate.v.01"],
    "offence_tags.fraud_deception": ["swindle.v.01", "defraud.v.01", "embezzle.v.01", "deceive.v.01"],
    "offence_tags.forgery": ["forge.v.01", "counterfeit.v.01", "falsify.v.01"],
    "offence_tags.theft_snatching": ["steal.v.01", "pilfer.v.01", "burgle.v.01", "pickpocket.v.01"],
    "offence_tags.robbery_extortion": ["rob.v.01", "extort.v.01", "plunder.v.01"],
    "offence_tags.abduction_kidnapping": ["kidnap.v.01", "abduct.v.01"],
    "offence_tags.criminal_intimidation": ["intimidate.v.01", "blackmail.v.01", "threaten.v.02"],
    "offence_tags.defamation": ["defame.v.01", "slander.v.01", "libel.v.01"],
}

# Ambiguous words known to trigger false positives in legal FIR text
BLOCKED_HOMONYMS: Set[str] = {
    "fire", "charge", "execute", "dispatch", "bar", "cut", "pass", "go", "get",
    "take", "do", "hit", "knock", "bump", "liquidate", "waste", "remove", "off",
    "rub", "polish", "finish", "drop", "nail", "ice", "iron", "line", "string",
    "make", "lift", "hook", "rip", "fleece", "con", "beat", "roll", "take_away",
}


def main():
    try:
        from nltk.corpus import wordnet as wn
        # Trigger lazy load check
        _ = wn.synsets("knife")
    except Exception as exc:
        print("NLTK WordNet is not installed/downloaded.")
        print("Run:")
        print("  pip install nltk")
        print("  python -c \"import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')\"")
        print(f"Details: {exc}")
        sys.exit(1)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    lexicon_path = os.path.join(base_dir, "data", "legal_lexicon.json")
    out_path = os.path.join(base_dir, "data", "wordnet_candidates.json")

    with open(lexicon_path, "r", encoding="utf-8") as f:
        lexicon = json.load(f)

    candidates: Dict[str, List[str]] = {}
    for target_key, synset_names in SEED_SYNSETS.items():
        if "." in target_key:
            top, sub = target_key.split(".", 1)
            entry = lexicon.get(top, {}).get(sub, {})
            existing = set(t.lower() for t in (entry.get("terms", []) if isinstance(entry, dict) else entry))
        else:
            existing = set(t.lower() for t in lexicon.get(target_key, []))

        found: Set[str] = set()
        for s_name in synset_names:
            try:
                syn = wn.synset(s_name)
            except Exception:
                continue
            for lemma in syn.lemmas():
                term = lemma.name().replace("_", " ").lower().strip()
                if term and term not in existing and term not in BLOCKED_HOMONYMS and len(term) >= 4:
                    found.add(term)
            for hypo in syn.hyponyms():
                for lemma in hypo.lemmas()[:2]:
                    term = lemma.name().replace("_", " ").lower().strip()
                    if term and term not in existing and term not in BLOCKED_HOMONYMS and len(term) >= 4:
                        found.add(term)

        candidates[target_key] = sorted(found)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(candidates, f, indent=2)

    total = sum(len(v) for v in candidates.values())
    print(f"Wrote {total} candidate terms across {len(candidates)} categories to {out_path}")
    print("Review candidates manually before adding safe legal synonyms to data/legal_lexicon.json.")


if __name__ == "__main__":
    main()
