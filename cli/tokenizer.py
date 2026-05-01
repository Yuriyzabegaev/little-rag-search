import string

from nltk.stem import PorterStemmer


with open("data/stopwords.json", "r") as f:
    STOPWORDS = set(f.read().split("\n"))

stemmer = PorterStemmer()


def remove_punctuation(orig: str) -> str:
    table = str.maketrans("", "", string.punctuation)
    return orig.translate(table)


def tokenize(orig: str) -> list[str]:
    tokens = remove_punctuation(orig.lower()).split(" ")
    tokens = [t for t in tokens if len(t) and t not in STOPWORDS]
    return [stemmer.stem(t, to_lowercase=False) for t in tokens]
