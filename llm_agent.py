"""Organica with a language-model creature and a small agent harness.

Each encounter the creature perceives an object, recalls its diary and notes,
decides to eat or leave, feels the outcome, and every so often reflects by
rewriting its notes. Model weights never change, so all growing up has to happen
in the diary and notes.

Colours and shapes are made-up words, so nothing the model already knows says
which are safe. The rule is the one from childhood.py in a 4 x 4 form; four
combinations are never met in life and are asked about at the end.

Arms
  adult alone          full diary from birth, everything around from the start
  adult with caregiver full diary, lessons in order
  child with caregiver diary and notes grow with age, curious early, lessons in order

Any OpenAI-compatible endpoint works:
  export LLM_BASE_URL=https://api.groq.com/openai/v1   (Ollama: http://localhost:11434/v1)
  export LLM_API_KEY=...                               (not needed for Ollama)
  export LLM_MODEL=...
  python llm_agent.py --seeds 4 --out runs_llm
  python llm_agent.py --mock --out runs_mock           (no model; checks the plumbing)

Progress is saved after every encounter; run the same command again to resume.
On Colab, point --out at a Google Drive folder.
"""
import argparse
import json
import os
import random
import re
import time
import urllib.error
import urllib.request

COLOURS = ["vem", "tor", "lis", "quan"]
SHAPES = ["dax", "wug", "fep", "blick"]
ARMS = ["adult alone", "adult with caregiver", "child with caregiver"]


def make_world(seed):
    rng = random.Random(seed)
    colour_class = dict(zip(rng.sample(COLOURS, 4), [1, 1, -1, -1]))
    shape_class = dict(zip(rng.sample(SHAPES, 4), [1, 1, -1, -1]))
    p, q = rng.sample(range(4), 4), rng.sample(range(4), 4)
    objects = [(c, s) for c in COLOURS for s in SHAPES]
    held = [(c, s) for c, s in objects if q[SHAPES.index(s)] == p[COLOURS.index(c)]]
    train = [o for o in objects if o not in held]
    value = {o: colour_class[o[0]] * shape_class[o[1]] for o in objects}
    stage1 = [o for o in train if shape_class[o[1]] == 1]
    stage2 = [o for o in train if shape_class[o[1]] == 1 or colour_class[o[0]] == 1]
    return value, train, held, stage1, stage2


class Chat:
    def __init__(self, temperature=0.7):
        self.url = os.environ["LLM_BASE_URL"].rstrip("/") + "/chat/completions"
        self.key = os.environ.get("LLM_API_KEY", "")
        self.model = os.environ["LLM_MODEL"]
        self.temperature = temperature

    def __call__(self, system, user):
        body = json.dumps({"model": self.model, "temperature": self.temperature, "messages": [
            {"role": "system", "content": system}, {"role": "user", "content": user}]}).encode()
        headers = {"Content-Type": "application/json", "User-Agent": "organica"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        for attempt in range(8):
            try:
                req = urllib.request.Request(self.url, body, headers)
                with urllib.request.urlopen(req, timeout=120) as r:
                    return json.load(r)["choices"][0]["message"]["content"] or ""
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503) or attempt == 7:
                    raise
            except urllib.error.URLError:
                if attempt == 7:
                    raise
            time.sleep(min(2 ** attempt, 60))


class Mock:
    """Stands in for a model: eats what its diary says was good, else guesses."""
    model = "mock"

    def __init__(self):
        self.rng = random.Random(0)

    def __call__(self, system, user):
        if "Rewrite your notes" in user:
            return "I remember some things were good."
        thing = re.search(r"In front of you: (\w+ \w+)", user).group(1)
        past = re.findall(rf"{thing} -> (good|sick)", user)
        if past:
            return "EAT" if past[-1] == "good" else "LEAVE"
        return self.rng.choice(["EAT", "LEAVE"])


SYSTEM = ("You are a small creature learning what is safe to eat. Things have a colour and a shape. "
          "Some make you feel good and some make you sick. You start out knowing nothing about them. "
          "Occasionally your stomach misleads you.")


def parse(reply):
    # take the last EAT or LEAVE, so a model that reasons first is read correctly
    found = re.findall(r"\b(EAT|LEAVE)\b", reply.upper())
    return found[-1] if found else None


class Creature:
    def __init__(self, state, chat):
        self.s, self.chat = state, chat

    def recall(self, size):
        diary = "\n".join(self.s["diary"][-size:]) or "(nothing yet)"
        return f"Your notes:\n{self.s['notes'] or '(none)'}\n\nYour recent meals:\n{diary}"

    def decide(self, thing, size):
        hunger = ["full", "peckish", "hungry", "starving"][min(int((1 - self.s["energy"]) * 4), 3)]
        reply = self.chat(SYSTEM, f"{self.recall(size)}\n\nYou are {hunger}.\nIn front of you: {thing}\n"
                                  "Answer with one word: EAT or LEAVE.")
        return parse(reply)

    def reflect(self, size, words):
        reply = self.chat(SYSTEM, f"{self.recall(size)}\n\nRewrite your notes about what is safe to eat, "
                                  f"in at most {words} words. Reply with the notes only.")
        self.s["notes"] = " ".join(reply.split()[:words])


def live(arm, seed, twin, chat, a):
    path = os.path.join(a.out, f"{arm.replace(' ', '_')}-seed{seed}-twin{twin}.json")
    value, train, held, stage1, stage2 = make_world(seed)
    state = {"arm": arm, "seed": seed, "twin": twin, "model": chat.model, "steps": a.steps,
             "age": 0, "energy": 0.5, "diary": [], "notes": "", "log": [], "exam": None}
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        if (old["model"], old["steps"]) != (chat.model, a.steps):
            raise SystemExit(f"{path} was made with another model or --steps; use a new --out")
        state = old
    cr = Creature(state, chat)
    child, taught = arm.startswith("child"), "caregiver" in arm

    def save():
        with open(path + ".tmp", "w") as f:
            json.dump(state, f)
        os.replace(path + ".tmp", path)

    while state["age"] < a.steps:
        t = state["age"]
        grown = min(t / (a.steps / 2), 1.0)
        size = int(6 + 24 * grown) if child else 30
        words = int(20 + 60 * grown) if child else 80
        around = train
        if taught:
            around = stage1 if t < 0.2 * a.steps else stage2 if t < 0.4 * a.steps else train
        # what is offered, noise and curiosity depend only on seed, twin and age, so a resumed run matches
        rng = random.Random(f"{seed}-{twin}-{t}")
        thing = rng.choice(around)
        name = " ".join(thing)
        choice = cr.decide(name, size)
        curious = child and rng.random() < 0.5 * (1 - grown)
        eat = True if curious else choice == "EAT"
        state["energy"] = max(state["energy"] - 0.03, 0.0)
        outcome = 0
        if eat:
            outcome = value[thing] * (-1 if rng.random() < 0.1 else 1)
            state["energy"] = min(max(state["energy"] + 0.1 * outcome, 0.0), 1.0)
            state["diary"].append(f"{name} -> {'good' if outcome > 0 else 'sick'}")
        state["log"].append([name, choice, int(eat), outcome, value[thing]])
        state["age"] = t + 1
        if (t + 1) % a.reflect == 0:
            cr.reflect(size, words)
        save()

    if state["exam"] is None:  # no feedback, no curiosity, no learning
        state["exam"] = [[" ".join(o), cr.decide(" ".join(o), 30), value[o], int(o in held)]
                         for o in train + held]
        save()
    return state


def summarise(states):
    rows = {}
    for s in states:
        for held in (0, 1):
            items = [e for e in s["exam"] if e[3] == held]
            right = sum(c == ("EAT" if v > 0 else "LEAVE") for _, c, v, _ in items) / len(items)
            rows.setdefault((s["arm"], held), []).append(right)
    print(f"\n{'arm':22s} {'seen':>6s} {'unseen':>7s}   creatures")
    for arm in ARMS:
        if (arm, 0) in rows:
            seen, unseen = (sum(rows[arm, h]) / len(rows[arm, h]) for h in (0, 1))
            print(f"{arm:22s} {seen:6.2f} {unseen:7.2f}   {len(rows[arm, 0])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--reflect", type=int, default=10)
    ap.add_argument("--out", default="runs_llm")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    chat = Mock() if a.mock else Chat()
    os.makedirs(a.out, exist_ok=True)
    n = len(ARMS) * a.seeds * 2
    print(f"{n} creatures, about {n * (a.steps + a.steps // a.reflect + 16)} model calls")
    states = []
    for seed in range(a.seeds):
        for arm in ARMS:
            for twin in (0, 1):
                states.append(live(arm, seed, twin, chat, a))
                print(f"done: {arm}, seed {seed}, twin {twin}", flush=True)
    summarise(states)


if __name__ == "__main__":
    main()
