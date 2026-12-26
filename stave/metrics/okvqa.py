# OK-VQA answer stemming follows OpenFlamingo:
# https://github.com/mlfoundations/open_flamingo/blob/main/open_flamingo/eval/ok_vqa_utils.py
import re
from functools import lru_cache

from .vqa import vqa_accuracy

MANUAL_MATCHES = {
    'police': 'police',
    'las': 'las',
    'vegas': 'vegas',
    'yes': 'yes',
    'jeans': 'jean',
    "hell's": 'hell',
    "domino's": 'domino',
    'morning': 'morn',
    'clothes': 'cloth',
    'are': 'are',
    'riding': 'ride',
    'leaves': 'leaf',
    'dangerous': 'danger',
    'clothing': 'cloth',
    'texting': 'text',
    'kiting': 'kite',
    'firefighters': 'firefight',
    'ties': 'tie',
    'married': 'married',
    'teething': 'teeth',
    'gloves': 'glove',
    'tennis': 'tennis',
    'dining': 'dine',
    'directions': 'direct',
    'waves': 'wave',
    'christmas': 'christmas',
    'drives': 'drive',
    'pudding': 'pud',
    'coding': 'code',
    'plating': 'plate',
    'quantas': 'quanta',
    'hornes': 'horn',
    'graves': 'grave',
    'mating': 'mate',
    'paned': 'pane',
    'alertness': 'alert',
    'sunbathing': 'sunbath',
    'tenning': 'ten',
    'wetness': 'wet',
    'urinating': 'urine',
    'sickness': 'sick',
    'braves': 'brave',
    'firefighting': 'firefight',
    'lenses': 'lens',
    'reflections': 'reflect',
    'backpackers': 'backpack',
    'eatting': 'eat',
    'designers': 'design',
    'curiousity': 'curious',
    'playfulness': 'play',
    'blindness': 'blind',
    'hawke': 'hawk',
    'tomatoe': 'tomato',
    'rodeoing': 'rodeo',
    'brightness': 'bright',
    'circuses': 'circus',
    'skateboarders': 'skateboard',
    'staring': 'stare',
    'electronics': 'electron',
    'electicity': 'elect',
    'mountainous': 'mountain',
    'socializing': 'social',
    'hamburgers': 'hamburg',
    'caves': 'cave',
    'transitions': 'transit',
    'wading': 'wade',
    'creame': 'cream',
    'toileting': 'toilet',
    'sautee': 'saute',
    'buildings': 'build',
    'belongings': 'belong',
    'stockings': 'stock',
    'walle': 'wall',
    'cumulis': 'cumuli',
    'travelers': 'travel',
    'conducter': 'conduct',
    'browsing': 'brows',
    'pooping': 'poop',
    'haircutting': 'haircut',
    'toppings': 'top',
    'hearding': 'heard',
    'sunblocker': 'sunblock',
    'bases': 'base',
    'markings': 'mark',
    'mopeds': 'mope',
    'kindergartener': 'kindergarten',
    'pies': 'pie',
    'scrapbooking': 'scrapbook',
    'couponing': 'coupon',
    'meetings': 'meet',
    'elevators': 'elev',
    'lowes': 'low',
    "men's": 'men',
    'childrens': 'children',
    'shelves': 'shelve',
    'paintings': 'paint',
    'raines': 'rain',
    'paring': 'pare',
    'expressions': 'express',
    'routes': 'rout',
    'pease': 'peas',
    'vastness': 'vast',
    'awning': 'awn',
    "boy's": 'boy',
    'drunkenness': 'drunken',
    'teasing': 'teas',
    'conferences': 'confer',
    'ripeness': 'ripe',
    'suspenders': 'suspend',
    'earnings': 'earn',
    'reporters': 'report',
    "kid's": 'kid',
    'containers': 'contain',
    'corgie': 'corgi',
    'porche': 'porch',
    'microwaves': 'microwave',
    "batter's": 'batter',
    'sadness': 'sad',
    'apartments': 'apart',
    'oxygenize': 'oxygen',
    'striping': 'stripe',
    'purring': 'pure',
    'professionals': 'profession',
    'piping': 'pipe',
    "farmer's": 'farmer',
    'potatoe': 'potato',
    'emirates': 'emir',
    'womens': 'women',
    "veteran's": 'veteran',
    'wilderness': 'wilder',
    'propellers': 'propel',
    'alpes': 'alp',
    'charioteering': 'chariot',
    'swining': 'swine',
    'illness': 'ill',
    'crepte': 'crept',
    'adhesives': 'adhesive',
    "regent's": 'regent',
    'decorations': 'decor',
    'rabbies': 'rabbi',
    'overseas': 'oversea',
    'travellers': 'travel',
    'casings': 'case',
    'smugness': 'smug',
    'doves': 'dove',
    'nationals': 'nation',
    'mustange': 'mustang',
    'ringe': 'ring',
    'gondoliere': 'gondolier',
    'vacationing': 'vacate',
    'reminders': 'remind',
    'baldness': 'bald',
    'settings': 'set',
    'glaced': 'glace',
    'coniferous': 'conifer',
    'revelations': 'revel',
    'personals': 'person',
    "daughter's": 'daughter',
    'badness': 'bad',
    'projections': 'project',
    'polarizing': 'polar',
    'vandalizers': 'vandal',
    'minerals': 'miner',
    'protesters': 'protest',
    'controllers': 'control',
    'weddings': 'wed',
    'sometimes': 'sometime',
    'earing': 'ear',
}

STOP_WORDS = ["\n", "Question", "Answer", "Image", "Short"]


class OKVQAStemmer:
    def __init__(self):
        import nltk
        self.nltk = nltk
        self.lemmatizer = nltk.stem.WordNetLemmatizer()

    def stem(self, text):
        import inflection
        from nltk.corpus.reader import VERB
        words = []
        for w, p in self.nltk.pos_tag(self.nltk.tokenize.word_tokenize(text)):
            if w in MANUAL_MATCHES:
                w = MANUAL_MATCHES[w]
            elif w.endswith("ing"):
                w = self.lemmatizer.lemmatize(w, VERB)
            elif p.startswith("NNS") or p.startswith("NNPS"):
                w = inflection.singularize(w)
            words.append(w)
        return " ".join(words)


@lru_cache
def stemmer():
    return OKVQAStemmer()


def okvqa_prediction(raw, strip_trailing_tag):
    pred = raw.strip()
    pred = re.split(r"|".join(re.escape(w) for w in STOP_WORDS), pred, maxsplit=1)[0].strip()
    if strip_trailing_tag:
        pred = re.sub(r"\s*<[^>]*>\s*$", "", pred.strip())
    return stemmer().stem(pred)


def okvqa_accuracy(raw, answers, strip_trailing_tag):
    return vqa_accuracy(okvqa_prediction(raw, strip_trailing_tag), answers)
