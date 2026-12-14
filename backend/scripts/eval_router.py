"""Evaluate the intent router on held-out utterances (none appear in router.EXAMPLES).

python -m scripts.eval_router            # real bge-small embeddings
python -m scripts.eval_router --cues     # keyword cues only (the no-embedder fallback)
python -m scripts.eval_router --tune     # pick MIN_SCORE / CUE_BONUS by leave-one-out on EXAMPLES only
"""

import argparse
import itertools
import statistics
from collections import Counter

from app.agent.router import CUES, EXAMPLES, Router

HELD_OUT: list[tuple[str, str]] = [
    # system
    ("Open Chrome", "system"),
    ("Could you launch VS Code for me", "system"),
    ("Turn it up a bit", "system"),
    ("Play the next song", "system"),
    ("Start a 20 minute timer for my workout", "system"),
    ("How's my battery doing?", "system"),
    ("Open the calculator", "system"),
    ("Is my computer running hot, how much memory is being used?", "system"),
    ("Go to Netflix", "system"),
    ("Stop the music", "system"),
    ("Set an alarm in an hour", "system"),
    ("Lower the volume please", "system"),
    ("Open Gmail in the browser", "system"),
    ("What's using my CPU right now", "system"),
    ("Pull up my Documents folder", "system"),
    # research
    ("What happened in the news today?", "research"),
    ("Who is the current prime minister of the UK", "research"),
    ("Compare electric and petrol cars for running costs", "research"),
    ("Can you research the best places to visit in Kerala", "research"),
    ("How do vaccines train the immune system", "research"),
    ("What's the exchange rate of the dollar to the rupee", "research"),
    ("Tell me about the James Webb telescope discoveries", "research"),
    ("What's the forecast for Bangalore tomorrow", "research"),
    ("Give me a detailed report on the EV market in India", "research"),
    ("When was the Eiffel Tower built", "research"),
    ("What are people saying about the new Galaxy phone", "research"),
    ("Which country has the largest economy", "research"),
    ("What are the side effects of caffeine", "research"),
    ("Look up the opening hours of the city library", "research"),
    ("What's the score in the football game", "research"),
    # coding
    ("Why does my code throw a null pointer exception", "coding"),
    ("How do I read a CSV file in pandas", "coding"),
    ("What is a closure in JavaScript", "coding"),
    ("Can you look at this traceback on my screen", "coding"),
    ("My Docker container won't start", "coding"),
    ("How do I merge two branches", "coding"),
    ("Write a function that checks if a string is a palindrome", "coding"),
    ("Why is my useEffect running twice", "coding"),
    ("What does the TypeError on line 42 mean", "coding"),
    ("How do I install packages with pip", "coding"),
    ("Explain big O notation", "coding"),
    ("My API returns a 500 error", "coding"),
    ("How can I speed up this slow database query", "coding"),
    ("What's the best way to structure a Next.js app", "coding"),
    ("Help me debug this loop", "coding"),
    # general
    ("Hey, what's up?", "general"),
    ("Thanks, that was helpful", "general"),
    ("Tell me something funny", "general"),
    ("Remember my wifi password is on the fridge note", "general"),
    ("What's my sister's name again", "general"),
    ("I can't sleep, any tips?", "general"),
    ("Good night", "general"),
    ("Help me write a birthday message for my mom", "general"),
    ("What should I do this weekend", "general"),
    ("Who are you", "general"),
    ("I'm bored", "general"),
    ("Can you be more concise from now on", "general"),
    ("Make up a short story about a dragon", "general"),
    ("How do I say thank you in Japanese", "general"),
    ("Give me a recipe idea with eggs and spinach", "general"),
]


def tune(embedder) -> None:
    """Leave-one-out over the router's own examples: the held-out set is never looked at."""
    router = Router(embedder)
    texts = [t for ex in EXAMPLES.values() for t in ex]
    labels = [lab for lab, ex in EXAMPLES.items() for _ in ex]
    sim = router._matrix @ router._matrix.T
    cues = [{lab for lab, rx in CUES.items() if rx.search(t)} for t in texts]
    results = []
    for min_score, bonus in itertools.product([0.0, 0.5, 0.55, 0.6, 0.62, 0.65, 0.7], [0.0, 0.03, 0.06, 0.1]):
        router.min_score, router.cue_bonus = min_score, bonus
        hits = sum(router.decide(sim[i], cues[i], exclude=i)[0] == labels[i] for i in range(len(texts)))
        results.append((hits / len(texts), min_score, bonus))
    for acc, m, b in sorted(results, reverse=True)[:8]:
        print(f"LOO accuracy {acc:.1%}  min_score={m}  cue_bonus={b}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cues", action="store_true", help="keyword cues only")
    ap.add_argument("--tune", action="store_true", help="leave-one-out tuning on EXAMPLES")
    args = ap.parse_args()
    if args.tune:
        from app.memory.embeddings import FastEmbedder

        tune(FastEmbedder())
        return
    embedder = None
    if not args.cues:
        from app.memory.embeddings import FastEmbedder

        embedder = FastEmbedder()
    router = Router(embedder)
    router.route("warm up")

    correct, latencies, confusion = 0, [], Counter()
    for text, want in HELD_OUT:
        r = router.route(text)
        latencies.append(r.ms)
        confusion[(want, r.agent)] += 1
        if r.agent == want:
            correct += 1
        else:
            print(f"MISS want={want:8} got={r.agent:8} conf={r.confidence:.3f} {text!r}  {r.scores}")
    labels = list(dict.fromkeys(w for _, w in HELD_OUT))
    print("\nconfusion (rows = expected):")
    print(" " * 10 + "".join(f"{lab:>10}" for lab in labels))
    for w in labels:
        print(f"{w:>10}" + "".join(f"{confusion[(w, g)]:>10}" for g in labels))
    print(
        f"\naccuracy {correct}/{len(HELD_OUT)} = {correct / len(HELD_OUT):.1%}   "
        f"latency p50 {statistics.median(latencies):.1f} ms  max {max(latencies):.1f} ms"
    )


if __name__ == "__main__":
    main()
