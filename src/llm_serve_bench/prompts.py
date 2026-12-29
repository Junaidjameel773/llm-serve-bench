"""Generate prompts of roughly known length without needing the model's tokenizer."""

import random

# Common short words, which most tokenizers encode as one token each.
WORDS = (
    "time year people way day man thing world life hand part child eye place work week case "
    "point number group problem fact home water room mother area money story month book job "
    "word business side kind head house friend father power hour game line end law car city "
    "name team minute idea body back face level door health art war history party result change "
    "morning reason research girl guy moment air teacher force education"
).split()


def make_prompts(count: int, tokens: int, seed: int) -> list[str]:
    """Return `count` different prompts of about `tokens` tokens each.

    Each prompt starts with its own number followed by random words, so a server with prefix
    caching cannot reuse one prompt's work for another.
    """
    rng = random.Random(seed)
    prompts = []
    for i in range(count):
        number = str(i)
        # Many tokenizers encode each digit as its own token.
        words = rng.choices(WORDS, k=max(0, tokens - len(number)))
        prompts.append(" ".join([number, *words]))
    return prompts
