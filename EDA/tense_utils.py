from multiprocessing import Pool, cpu_count

from nltk.tag import PerceptronTagger
from nltk.tokenize import TreebankWordTokenizer
from tqdm.auto import tqdm

FUTURE_MODALS = {"will", "shall"}
PAST_TAGS = {"VBD", "VBN"}
PRESENT_TAGS = {"VBP", "VBZ"}
LABELS = ("Past", "Present", "Future")

tokenizer = None
tagger = None


def init_worker():
    global tokenizer, tagger
    tokenizer = TreebankWordTokenizer()
    tagger = PerceptronTagger()


def count_tenses(text):
    past = present = future = 0

    for word, tag in tagger.tag(tokenizer.tokenize(str(text))):
        if tag == "MD":
            if word.lower() in FUTURE_MODALS:
                future += 1
        elif tag in PAST_TAGS:
            past += 1
        elif tag in PRESENT_TAGS:
            present += 1

    return past, present, future


def label_from_counts(counts):
    highest = max(counts)
    if highest == 0 or counts.count(highest) > 1:
        return "Unknown"
    return LABELS[counts.index(highest)]


def detect_tenses(texts, processes=None, chunksize=500):
    processes = processes or cpu_count()
    texts = list(texts)

    with Pool(processes, initializer=init_worker) as pool:
        all_counts = list(
            tqdm(
                pool.imap(count_tenses, texts, chunksize=chunksize),
                total=len(texts),
                desc="Detecting tenses",
                unit="text",
            )
        )

    labels = [label_from_counts(c) for c in all_counts]
    totals = {
        "Past": sum(c[0] for c in all_counts),
        "Present": sum(c[1] for c in all_counts),
        "Future": sum(c[2] for c in all_counts),
    }
    return labels, totals