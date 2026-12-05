from multiprocessing import Pool, cpu_count

from nltk.tag import PerceptronTagger
from nltk.tokenize import TreebankWordTokenizer
from tqdm.auto import tqdm

LABELS = ("First", "Second", "Third")
PRONOUN_TAGS = {"PRP", "PRP$"}

# word -> index into LABELS
PERSON_OF = {}
for idx, group in enumerate([
    ["i", "me", "my", "mine", "we", "us", "our", "ours"],
    ["you", "your", "yours"],
    ["he", "him", "his", "she", "her", "hers",
     "it", "its", "they", "them", "their", "theirs"],
]):
    for w in group:
        PERSON_OF[w] = idx

tokenizer = TreebankWordTokenizer()
tagger = None


def init_worker():
    global tagger
    tagger = PerceptronTagger()


def label_from_counts(counts):
    highest = max(counts)
    if highest == 0:
        return "Unknown"
    if counts.count(highest) > 1:
        return "Mixed"
    return LABELS[counts.index(highest)]


def person_fast(text):
    """No tagging: dictionary lookup on tokens only."""
    counts = [0, 0, 0]
    for tok in tokenizer.tokenize(str(text)):
        idx = PERSON_OF.get(tok.lower())
        # skip "US" (the country); everything else matches by word
        if idx is not None and tok != "US":
            counts[idx] += 1
    return label_from_counts(counts)


def person_tagged(text):
    """Same behavior as the original: only counts tokens tagged PRP/PRP$."""
    counts = [0, 0, 0]
    for tok, tag in tagger.tag(tokenizer.tokenize(str(text))):
        if tag in PRONOUN_TAGS:
            idx = PERSON_OF.get(tok.lower())
            if idx is not None:
                counts[idx] += 1
    return label_from_counts(counts)


def detect_persons(texts, use_tagger=False, processes=None, chunksize=500):
    texts = list(texts)

    if not use_tagger:
        return [person_fast(t) for t in tqdm(texts, desc="Detecting person", unit="text")]

    processes = processes or cpu_count()
    with Pool(processes, initializer=init_worker) as pool:
        return list(
            tqdm(
                pool.imap(person_tagged, texts, chunksize=chunksize),
                total=len(texts),
                desc="Detecting person (tagged)",
                unit="text",
            )
        )