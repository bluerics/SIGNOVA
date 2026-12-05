import os
import logging

# Silence TensorFlow & MediaPipe C++ console logs before importing heavy libs
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "3"
os.environ["ABSL_MIN_LOG_LEVEL"] = "3"
logging.getLogger("tensorflow").setLevel(logging.ERROR)

import asyncio
import ctypes
import hashlib
import json
import queue
import sys
import textwrap
import threading
import time

import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Online full-sentence translator for English -> Iloko (pip install deep-translator)
try:
    from deep_translator import GoogleTranslator
    HAS_TRANSLATOR = True
except ImportError:
    HAS_TRANSLATOR = False

# Neural TTS (pip install edge-tts) + offline fallback (pip install pyttsx3)
try:
    import edge_tts
    HAS_EDGE_TTS = True
except ImportError:
    HAS_EDGE_TTS = False

try:
    import pyttsx3
    HAS_PYTTSX3 = True
except ImportError:
    HAS_PYTTSX3 = False

# --- Paths (auto-detects Unified -> V4 -> V3 -> V2 in this script's folder) ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_CANDIDATES = [
    ("Unified", os.path.join(BASE_DIR, "signova_unified.keras"),      os.path.join(BASE_DIR, "signova_unified_labels.json")),
    ("V4",      os.path.join(BASE_DIR, "wlasl100_cnn_lstm_v4.keras"), os.path.join(BASE_DIR, "wlasl100_labels.json")),
    ("V3",      os.path.join(BASE_DIR, "wlasl100_cnn_lstm_v3.keras"), os.path.join(BASE_DIR, "wlasl100_labels.json")),
    ("V2",      os.path.join(BASE_DIR, "wlasl100_cnn_lstm_v2.keras"), os.path.join(BASE_DIR, "wlasl100_labels.json")),
]
LANDMARKER_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")
TTS_CACHE_DIR = os.path.join(BASE_DIR, "tts_cache")

# Microsoft Neural Philippine voice (pronounces Ilokano vowels & syllables clearly)
EDGE_VOICE = "fil-PH-BlessicaNeural"

NUM_FRAMES = 30
FEATURE_DIM = 126
WORD_PAUSE_FRAMES = 10          # ~0.35s hands down finishes one sign word
SENTENCE_DONE_SECONDS = 1.8     # Seconds with no hands to finalize sentence, translate & speak
AUTO_CLEAR_DELAY_SEC = 1.2      # Clear text 1.2s after Iloko speech finishes
MIN_SIGN_FRAMES = 10            # Minimum hand frames needed to recognize a sign
CAM_W, CAM_H = 640, 480         # Fixed camera size
MP_W, MP_H = 320, 240           # Fast MediaPipe detection size (landmarks are normalized 0..1)
WIN_W, WIN_H = 1060, 520        # Fixed OpenCV window size

# Standard 21-landmark MediaPipe hand skeleton connections
HAND_CONNECTIONS = [
    (0, 1), (0, 5), (0, 17), (5, 9), (9, 13), (13, 17),
    (1, 2), (2, 3), (3, 4),
    (5, 6), (6, 7), (7, 8),
    (9, 10), (10, 11), (11, 12),
    (13, 14), (14, 15), (15, 16),
    (17, 18), (18, 19), (19, 20),
]

# Normalize GISLR compound gloss tokens to clean English words
GLOSS_NORMALIZE = {
    "thankyou": "thank you", "icecream": "ice cream", "frenchfries": "french fries",
    "haveto": "have to", "wakeup": "wake up", "fireman": "firefighter",
    "grandma": "grandmother", "grandpa": "grandfather", "mommy": "mother",
    "mom": "mother", "daddy": "father", "dad": "father", "tv": "TV",
    "shhh": "be quiet", "allgone": "all gone", "nightnight": "good night", "potty": "bathroom",
}

# --- Built-in Offline English -> Iloko Dictionary (WLASL100 + GISLR 250) ---
ILOKO_DICT = {
    "accident": "aksidente", "africa": "Aprika", "airplane": "eroplano", "all": "amin",
    "all gone": "awanen", "alligator": "buaya", "animal": "ayup", "another": "sabali",
    "any": "uray ania", "apple": "mansanas", "arm": "takiag", "aunt": "ikit",
    "awake": "nakariing", "baby": "maladaga", "backyard": "likud ti balay", "bad": "dakes",
    "ball": "bola", "balloon": "lobo", "banana": "saba", "basketball": "basketball",
    "bath": "digos", "bathroom": "banio", "be quiet": "agulimekka", "bear": "oso",
    "because": "agsipud ta", "bed": "kama", "bedroom": "kuarto", "bee": "uyokan",
    "before": "sakbay", "beside": "abay", "better": "nasaysayaat", "big": "dakkel",
    "bird": "billit", "birthday": "kasangay", "black": "nangisit", "blanket": "ules",
    "blow": "puyot", "blue": "asul", "boat": "bangka", "book": "libro",
    "boots": "botas", "bowling": "bowling", "boy": "ubing a lalaki", "bread": "tinapay",
    "brother": "kabsat a lalaki", "brown": "kape", "bug": "insekto", "bus": "bus",
    "but": "ngem", "bye": "agpakadaak", "callonphone": "tumawag", "can": "mabalin",
    "candy": "kendi", "car": "kotse", "carrot": "karot", "cat": "pusa",
    "cereal": "sereal", "chair": "tugaw", "change": "baliw", "cheat": "agkusit",
    "cheek": "pingping", "cheese": "keso", "child": "ubing", "chin": "timid",
    "chocolate": "tsokolate", "city": "siudad", "clean": "nadalus", "close": "iserra",
    "closet": "aparador", "clothes": "bado", "cloud": "ulep", "clown": "payaso",
    "coat": "amerikana", "coffee": "kape", "cold": "nalamiis", "color": "kolor",
    "come": "umay", "computer": "kompiuter", "cook": "agluto", "cookie": "biskuit",
    "cool": "nalamiis", "corn": "mais", "cousin": "kasinsin", "cow": "baka",
    "cowboy": "koboy", "cry": "agsangit", "cut": "puted", "cute": "napintas",
    "dance": "sala", "dark": "nasipnget", "day": "aldaw", "deaf": "tuleng",
    "decide": "agdesision", "deer": "ugsa", "dirty": "narugit", "doctor": "doktor",
    "dog": "aso", "doll": "munieka", "donkey": "asno", "down": "baba",
    "drawer": "kahon", "drink": "inum", "drop": "tinnag", "dry": "namaga",
    "duck": "pato", "ear": "lapayag", "eat": "mangan", "elephant": "elepante",
    "empty": "awan linaonna", "enjoy": "agragsak", "every": "tunggal", "eye": "mata",
    "eyes": "mata", "face": "rupa", "fall": "matnag", "family": "pamilia",
    "farm": "talon", "fast": "napardas", "father": "tatang", "feet": "saka",
    "find": "biruken", "fine": "nasayaat", "finger": "ramay", "finish": "nalpas",
    "fire": "apuy", "firefighter": "bombero", "first": "umuna", "fish": "ikan",
    "flag": "bandera", "flower": "sabong", "food": "taraon", "for": "para",
    "forget": "lipatan", "french fries": "prito a patatas", "friend": "gayyem", "frog": "tukak",
    "full": "napno", "garbage": "basura", "gift": "regalo", "giraffe": "hirapa",
    "girl": "ubing a babai", "give": "ited", "glasswindow": "tawa", "glove": "guantes",
    "go": "mapan", "good": "nasayaat", "good night": "naimbag a rabii", "goose": "ganso",
    "graduate": "agturpos", "grandfather": "lolo", "grandmother": "lola", "grapes": "ubas",
    "grass": "ruot", "green": "berde", "gum": "tsinggam", "hair": "buok",
    "hamburger": "hamburger", "hammer": "martilio", "hand": "ima", "happy": "naragsak",
    "hat": "kallugong", "have": "adda", "have to": "masapul", "head": "ulo",
    "hear": "mangngeg", "hearing": "mangngeg", "helicopter": "helikopter", "hello": "kablaaw",
    "help": "tulong", "hen": "upa", "hesheit": "isu", "hide": "aglemmeng",
    "high": "nangato", "home": "balay", "horse": "kabalio", "hot": "napudot",
    "how": "kasano", "hungry": "mabisin", "ice cream": "sorbetes", "if": "no",
    "into": "iti uneg", "jacket": "dyaket", "jeans": "maong", "jump": "aglagto",
    "kiss": "agek", "kitty": "kuting", "lamp": "silaw", "language": "pagsasao",
    "last": "maudi", "later": "inton madamdama", "laugh": "agkatawa", "letter": "surat",
    "like": "kayat", "lion": "leon", "lips": "bibig", "listen": "dumngeg",
    "little": "bassit", "look": "kitaen", "loud": "napigsa", "mad": "nakapungtot",
    "make": "aramiden", "man": "lalaki", "many": "adu", "medicine": "agas",
    "meet": "agkita", "milk": "gatas", "minemy": "kukuak", "mitten": "guantes",
    "monkey": "sunggo", "moon": "bulan", "more": "ad-adu", "morning": "bigat",
    "mother": "nanang", "mouse": "bao", "mouth": "ngiwat", "nap": "agturog",
    "napkin": "serbilieta", "need": "masapul", "night": "rabii", "no": "saan",
    "noisy": "naariwawa", "nose": "agong", "not": "saan", "now": "ita",
    "nuts": "mani", "old": "lakay", "on": "iti rabaw", "open": "lukatan",
    "orange": "kahel", "outside": "ruar", "owl": "kullaaw", "paint": "pinta",
    "pajamas": "padyama", "paper": "papel", "pen": "bolpen", "pencil": "lapis",
    "penny": "sentimo", "person": "tao", "pig": "baboy", "pink": "rosas",
    "pizza": "pizza", "play": "agay-ayam", "please": "pangngaasim", "police": "pulis",
    "pool": "paglanguyan", "pretend": "agpampammarang", "pretty": "napintas", "pull": "guyoden",
    "puppy": "uken", "purple": "lila", "puzzle": "pasel", "quiet": "naulimek",
    "radio": "radio", "rain": "tudo", "read": "agbasa", "red": "nalabaga",
    "refrigerator": "repridyeretor", "ride": "aglugan", "right": "umiso", "room": "kuarto",
    "sad": "naliday", "same": "agpada", "say": "ibaga", "school": "eskuela",
    "scissors": "kartib", "secretary": "sekretaria", "see": "kitaen", "shirt": "kamiseta",
    "shoe": "sapatos", "short": "ababa", "shower": "digos", "sick": "masakit",
    "sing": "agkanta", "sister": "kabsat a babai", "sit": "agtugaw", "sleep": "maturog",
    "sleepy": "makaturog", "slow": "nabannayat", "small": "bassit", "smile": "umisem",
    "snack": "merienda", "snow": "niebe", "socks": "medias", "son": "anak a lalaki",
    "sorry": "pakawan", "soup": "sopas", "spoon": "kutsara", "stairs": "agdan",
    "stand": "agtakder", "star": "bituen", "stay": "agbati", "sticky": "napigket",
    "stop": "agsardeng", "store": "tiendaan", "story": "estoria", "stuck": "naipit",
    "study": "agadal", "sun": "init", "table": "lamisaan", "talk": "agsao",
    "tall": "natayag", "taste": "raman", "tell": "ibaga", "thank you": "agyamanak",
    "thanksgiving": "panagyaman", "that": "dayta", "there": "idiay", "thin": "nakuttong",
    "think": "agpanunot", "thirsty": "mawwaw", "thursday": "Huebes", "tiger": "tigre",
    "time": "oras", "tired": "nabannog", "today": "ita nga aldaw", "tomorrow": "inton bigat",
    "tongue": "dila", "tooth": "ngipen", "toothbrush": "sepilio", "touch": "sagiden",
    "toy": "ay-ayam", "tree": "kayo", "truck": "trak", "TV": "telebision",
    "uncle": "uliteg", "underwear": "karsonsilio", "up": "ngato", "vacuum": "bakiom",
    "visit": "bisita", "wait": "aguray", "wake up": "agriing", "walk": "magna",
    "want": "kayat", "wash": "agbuggo", "water": "danum", "wet": "nabasa",
    "what": "ania", "when": "kaano", "where": "sadino", "white": "puraw",
    "who": "siasino", "why": "apay", "wife": "asawa a babai", "will": "ag-",
    "wolf": "lobo", "woman": "babai", "work": "trabaho", "write": "agsurat",
    "wrong": "biddut", "year": "tawen", "yellow": "duyaw", "yes": "wen",
    "yesterday": "idi kalman", "yourself": "bagim", "yucky": "naalas", "zebra": "sebra",
    "zipper": "siper",
}

# --- ASL Gloss -> Grammatical English Builder ---
QUESTION_WORDS = {"what", "who", "how", "where", "why", "when"}
SUBJECT_NOUNS = {
    "mother", "father", "grandmother", "grandfather", "brother", "sister", "baby",
    "boy", "girl", "child", "friend", "man", "woman", "doctor", "cousin", "son",
    "wife", "family", "secretary", "police", "firefighter", "aunt", "uncle",
    "dog", "cat", "bird", "cow", "horse", "pig", "duck", "lion", "tiger", "monkey",
}
ACTION_VERBS = {
    "want", "need", "like", "eat", "drink", "go", "cook", "play", "study", "work",
    "walk", "help", "give", "tell", "meet", "visit", "wait", "dance", "paint",
    "pull", "forget", "decide", "enjoy", "finish", "change", "cheat", "graduate",
    "kiss", "come", "see", "look", "listen", "hear", "read", "write", "sleep",
    "wake up", "sit", "stand", "cry", "laugh", "smile", "sing", "talk", "say",
    "open", "close", "stop", "wash", "find", "hide", "jump", "fall", "drop",
    "cut", "make", "ride", "stay", "think", "touch", "blow", "have", "have to",
}
PLACE_NOUNS = {"school", "city", "bed", "bedroom", "bathroom", "home", "store", "farm", "pool", "backyard", "outside", "africa"}
ADJECTIVES = {
    "fine", "good", "bad", "happy", "sad", "mad", "hungry", "thirsty", "tired", "sick",
    "sleepy", "awake", "hot", "cold", "cool", "dark", "full", "empty", "big", "small",
    "little", "tall", "short", "thin", "fast", "slow", "clean", "dirty", "wet", "dry",
    "loud", "noisy", "quiet", "pretty", "cute", "old", "wrong", "right", "deaf",
    "black", "blue", "brown", "green", "orange", "pink", "purple", "red", "white", "yellow", "same",
}

GRAMMATICAL_ILOKO_PHRASES = {
    "i want water.": "Kayatko ti danum.",
    "i need help.": "Masapulko ti tulong.",
    "i am going to school.": "Mapanak idiay eskuela.",
    "i am going home.": "Agawidakon.",
    "i am fine.": "Nasayaatak.",
    "i am hungry.": "Mabisinak.",
    "i am thirsty.": "Mawwawak.",
    "i am tired.": "Nabannogak.",
    "i am happy.": "Naragsakak.",
    "i am sad.": "Nalidayak.",
    "what time is it?": "Ania ti oras ita?",
    "i want to eat.": "Kayatko ti mangan.",
    "i want to sleep.": "Kayatko ti maturog.",
    "i want to drink water.": "Kayatko ti uminum iti danum.",
    "i am drinking water.": "Umin-inumak iti danum.",
    "i am going to work.": "Mapanak agtrabaho.",
    "please wait.": "Agurayka man.",
    "please help me.": "Tulongannak man.",
    "thank you.": "Agyamanak.",
    "sorry.": "Pakawanennak.",
    "hello.": "Naimbag nga aldaw.",
    "good night.": "Naimbag a rabii.",
}

_translation_cache = {}


def _third_person_verb(verb: str) -> str:
    if verb == "go":
        return "goes"
    if verb == "have":
        return "has"
    if verb == "have to":
        return "has to"
    if verb == "wake up":
        return "wakes up"
    if verb.endswith(("ch", "sh", "s", "x", "z", "o")):
        return verb + "es"
    if verb.endswith("y") and len(verb) > 1 and verb[-2] not in "aeiou":
        return verb[:-1] + "ies"
    return verb + "s"


def glosses_to_grammatical_english(words: list[str]) -> str:
    clean = [GLOSS_NORMALIZE.get(w.strip().lower(), w.strip().lower()) for w in words if w.strip()]
    if not clean:
        return ""

    dedup = [clean[0]]
    for w in clean[1:]:
        if w != dedup[-1]:
            dedup.append(w)
    clean = dedup

    if len(clean) == 1:
        w = clean[0]
        if w in QUESTION_WORDS:
            return w.capitalize() + "?"
        if w == "wait":
            return "Please wait."
        if w == "help":
            return "Please help me."
        if w in ("fine", "hungry", "thirsty", "tired", "happy", "sad", "sick", "sleepy"):
            return f"I am {w}."
        return w[0].upper() + w[1:] + "."

    joined = " ".join(clean)
    if joined == "what time":
        return "What time is it?"
    if joined == "how many":
        return "How many are there?"
    if joined in ("need help", "want help"):
        return "I need help."
    if joined == "go home":
        return "I am going home."

    if clean[0] in QUESTION_WORDS:
        q, rest = clean[0], clean[1:]
        if q == "what":
            if rest[0] in ACTION_VERBS:
                sent = f"What do you {' '.join(rest)}?"
            elif len(rest) == 1:
                sent = f"What is the {rest[0]}?"
            else:
                sent = f"What is {' '.join(rest)}?"
        elif q == "who":
            if rest[0] in ACTION_VERBS:
                sent = f"Who {_third_person_verb(rest[0])} {' '.join(rest[1:])}?".replace(" ?", "?")
            else:
                sent = f"Who is {' '.join(rest)}?"
        elif q == "where":
            sent = f"Where is {' '.join(rest)}?"
        elif q == "when":
            sent = f"When is {' '.join(rest)}?"
        elif q == "why":
            sent = f"Why {' '.join(rest)}?"
        else:
            if rest[0] in ACTION_VERBS:
                sent = f"How do you {' '.join(rest)}?"
            else:
                sent = f"How is {' '.join(rest)}?"
        return sent[0].upper() + sent[1:]

    if clean[0] in ("no", "not"):
        rest = clean[1:]
        if rest[0] in ACTION_VERBS:
            return f"I do not {' '.join(rest)}."
        if rest[0] in ADJECTIVES:
            return f"It is not {' '.join(rest)}."
        return f"No {' '.join(rest)}."

    if clean[0] in SUBJECT_NOUNS:
        subj, rest = clean[0], clean[1:]
        family_words = ("mother", "father", "grandmother", "grandfather", "brother", "sister", "cousin", "son", "wife", "family", "friend", "aunt", "uncle")
        prefix = f"My {subj}" if subj in family_words else f"The {subj}"
        if rest[0] in ACTION_VERBS:
            v, obj = _third_person_verb(rest[0]), rest[1:]
            if rest[0] == "go" and obj and obj[0] in PLACE_NOUNS:
                sent = f"{prefix} goes {'home' if obj[0] == 'home' else 'to ' + ' '.join(obj)}."
            elif rest[0] in ("want", "need", "like") and obj and obj[0] in ACTION_VERBS:
                sent = f"{prefix} {v} to {' '.join(obj)}."
            else:
                sent = f"{prefix} {v} {' '.join(obj)}.".replace(" .", ".")
            return sent[0].upper() + sent[1:]
        if rest[0] in ADJECTIVES:
            return f"{prefix} is {' '.join(rest)}."

    if clean[0] in ACTION_VERBS:
        v, obj = clean[0], clean[1:]
        if v == "go":
            if obj and obj[0] == "home":
                return "I am going home."
            if obj and obj[0] in PLACE_NOUNS:
                return f"I am going to {' '.join(obj)}."
            if obj and obj[0] == "work":
                return "I am going to work."
            return f"I am going {' '.join(obj)}."
        if v in ("want", "need", "like") and obj and obj[0] in ACTION_VERBS:
            return f"I {v} to {' '.join(obj)}."
        if v == "help":
            return f"Please help {' '.join(obj)}."
        return f"I {v} {' '.join(obj)}."

    if clean[0] in ADJECTIVES:
        if len(clean) == 2 and clean[1] not in ("now", "later", "before", "today", "tomorrow", "yesterday"):
            return f"The {clean[1]} is {clean[0]}."
        return f"It is {' '.join(clean)}."

    return joined[0].upper() + joined[1:] + "."


def translate_grammatical_iloko(english_sentence: str, raw_words: list[str]) -> str:
    clean = " ".join(english_sentence.strip().split())
    if not clean:
        return ""
    key = clean.lower()

    if key in GRAMMATICAL_ILOKO_PHRASES:
        return GRAMMATICAL_ILOKO_PHRASES[key]

    norm_words = [GLOSS_NORMALIZE.get(w.strip().lower(), w.strip().lower()) for w in raw_words if w.strip()]
    bare = key.rstrip(".?!")
    if len(norm_words) == 1 and bare == norm_words[0].lower() and bare in ILOKO_DICT:
        ilo = ILOKO_DICT[bare]
        return ilo[0].upper() + ilo[1:] + ("?" if key.endswith("?") else ".")

    if key in _translation_cache:
        return _translation_cache[key]

    if HAS_TRANSLATOR:
        try:
            translated = GoogleTranslator(source="en", target="ilo").translate(clean)
            if translated:
                translated = translated.strip()
                translated = translated[0].upper() + translated[1:]
                _translation_cache[key] = translated
                return translated
        except Exception:
            pass

    if len(norm_words) == 2 and norm_words[0] in ("want", "need", "like"):
        v_ilo = ILOKO_DICT.get(norm_words[0], norm_words[0])
        o_ilo = ILOKO_DICT.get(norm_words[1], norm_words[1])
        return f"{v_ilo.capitalize()}ko ti {o_ilo}."

    words_ilo = [ILOKO_DICT.get(w.lower(), w) for w in norm_words]
    out = " ".join(words_ilo)
    return out[0].upper() + out[1:] + "."


# --- Exact Same Feature Enrichment Used in Unified/V4/V3 (411) & V2 (378) ---
def interpolate_hand(h):
    h = h.copy()
    valid = np.any(h != 0, axis=1)
    idx = np.where(valid)[0]
    if len(idx) >= 2:
        t_range = np.arange(idx[0], idx[-1] + 1)
        for c in range(h.shape[1]):
            h[idx[0]:idx[-1] + 1, c] = np.interp(t_range, idx, h[idx, c])
    return h


def hand_to_relative(h):
    pts = h.reshape(-1, 21, 3)
    present = np.any(pts != 0, axis=(1, 2), keepdims=True).astype(np.float32)
    wrist = pts[:, 0:1, :]
    rel = pts - wrist
    scale = np.linalg.norm(pts[:, 9:10, :] - wrist, axis=-1, keepdims=True) + 1e-6
    return ((rel / scale) * present).reshape(-1, 63)


def compute_velocity(h):
    vel = np.zeros_like(h)
    present = np.any(h != 0, axis=1)
    both_valid = present[1:] & present[:-1]
    vel[1:][both_valid] = h[1:][both_valid] - h[:-1][both_valid]
    return vel


def hand_shape_distances(h):
    pts = h.reshape(-1, 21, 3)
    present = np.any(pts != 0, axis=(1, 2)).astype(np.float32)[:, None]
    wrist = pts[:, 0, :]
    scale = np.linalg.norm(pts[:, 9, :] - wrist, axis=-1, keepdims=True) + 1e-6
    tips = [4, 8, 12, 16, 20]
    d_wrist = [np.linalg.norm(pts[:, t, :] - wrist, axis=-1, keepdims=True) for t in tips]
    d_thumb = [np.linalg.norm(pts[:, t, :] - pts[:, 4, :], axis=-1, keepdims=True) for t in tips[1:]]
    d_adj = [
        np.linalg.norm(pts[:, a, :] - pts[:, b, :], axis=-1, keepdims=True)
        for a, b in [(4, 8), (8, 12), (12, 16), (16, 20)]
    ]
    feats = np.concatenate(d_wrist + d_thumb + d_adj, axis=1) / scale
    return (feats * present).astype(np.float32)


def inter_hand_features(left, right):
    lp = np.any(left != 0, axis=1, keepdims=True).astype(np.float32)
    rp = np.any(right != 0, axis=1, keepdims=True).astype(np.float32)
    both = lp * rp
    lw, rw = left[:, :3], right[:, :3]
    diff = (rw - lw) * both
    dist = np.linalg.norm(rw - lw, axis=-1, keepdims=True) * both
    return np.concatenate([lp, rp, both, diff, dist], axis=1).astype(np.float32)


def resample_sequence(seq: np.ndarray, target_len: int = NUM_FRAMES) -> np.ndarray:
    if len(seq) == target_len:
        return seq
    indices = np.linspace(0, len(seq) - 1, target_len, dtype=int)
    return seq[indices]


def enrich_features(seq: np.ndarray, use_v3: bool = True) -> np.ndarray:
    seq = resample_sequence(seq, NUM_FRAMES)
    left = interpolate_hand(seq[:, :63])
    right = interpolate_hand(seq[:, 63:])
    raw = np.concatenate([left, right], axis=1)
    rel = np.concatenate([hand_to_relative(left), hand_to_relative(right)], axis=1)
    vel = np.concatenate([compute_velocity(left), compute_velocity(right)], axis=1)
    if use_v3:
        dist_l = hand_shape_distances(left)
        dist_r = hand_shape_distances(right)
        inter = inter_hand_features(left, right)
        return np.concatenate([raw, rel, vel, dist_l, dist_r, inter], axis=1).astype(np.float32)
    return np.concatenate([raw, rel, vel], axis=1).astype(np.float32)


def draw_hand_skeleton(img: np.ndarray, hand_lms, line_color: tuple, dot_color: tuple):
    h_img, w_img, _ = img.shape
    pts = [(int(lm.x * w_img), int(lm.y * h_img)) for lm in hand_lms]
    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(img, pts[start_idx], pts[end_idx], line_color, 2, cv2.LINE_AA)
    for i, (cx, cy) in enumerate(pts):
        radius = 5 if i in (0, 4, 8, 12, 16, 20) else 4
        cv2.circle(img, (cx, cy), radius + 1, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), radius - 1, dot_color, -1, cv2.LINE_AA)


def draw_wrapped_text(img, text, x, y, max_chars=24, font_scale=0.82, color=(255, 255, 255), thickness=2, line_h=34):
    lines = textwrap.wrap(text, width=max_chars)[:4]
    for i, line in enumerate(lines):
        cv2.putText(img, line, (x, y + i * line_h), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)


class IlokoSpeaker:
    """Non-blocking TTS player for Ilokano using edge-tts + Windows MCI."""

    def __init__(self, voice: str = EDGE_VOICE):
        self.voice = voice
        self._queue: queue.Queue = queue.Queue()
        self._stop_event = threading.Event()
        self._alias = "signova_tts"
        self._can_play_mp3 = sys.platform == "win32"
        os.makedirs(TTS_CACHE_DIR, exist_ok=True)
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    def speak(self, text: str, on_done=None):
        clean = text.strip()
        if not clean:
            if on_done:
                on_done()
            return
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._queue.put((clean, on_done))

    def _synthesize_edge(self, text: str, out_path: str):
        async def _save():
            communicate = edge_tts.Communicate(text, voice=self.voice, rate="-5%")
            await communicate.save(out_path)
        asyncio.run(_save())

    def _mci(self, cmd: str) -> str:
        buf = ctypes.create_unicode_buffer(128)
        ctypes.windll.winmm.mciSendStringW(cmd, buf, len(buf), None)
        return buf.value

    def _play_mp3(self, path: str):
        abs_path = os.path.abspath(path)
        self._mci(f"close {self._alias}")
        self._mci(f'open "{abs_path}" type mpegvideo alias {self._alias}')
        self._mci(f"play {self._alias}")
        while not self._stop_event.is_set():
            if self._mci(f"status {self._alias} mode").lower() != "playing":
                break
            time.sleep(0.05)
        self._mci(f"close {self._alias}")

    def _loop(self):
        pyttsx_engine = None
        while not self._stop_event.is_set():
            try:
                text, on_done = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            spoken = False
            if HAS_EDGE_TTS and self._can_play_mp3:
                try:
                    key = hashlib.md5(f"{self.voice}:{text.lower()}".encode("utf-8")).hexdigest()
                    mp3_path = os.path.join(TTS_CACHE_DIR, f"{key}.mp3")
                    if not os.path.exists(mp3_path):
                        self._synthesize_edge(text, mp3_path)
                    self._play_mp3(mp3_path)
                    spoken = True
                except Exception:
                    spoken = False

            if not spoken and HAS_PYTTSX3:
                try:
                    if pyttsx_engine is None:
                        pyttsx_engine = pyttsx3.init()
                        pyttsx_engine.setProperty("rate", 155)
                    pyttsx_engine.say(text)
                    pyttsx_engine.runAndWait()
                except Exception:
                    pass

            if on_done and not self._stop_event.is_set():
                try:
                    on_done()
                except Exception:
                    pass

    def stop(self):
        self._stop_event.set()
        if self._can_play_mp3:
            try:
                self._mci(f"stop {self._alias}")
                self._mci(f"close {self._alias}")
            except Exception:
                pass


def _select_model_and_labels():
    for tag, m_path, l_path in MODEL_CANDIDATES:
        if os.path.exists(m_path) and os.path.exists(l_path):
            return tag, m_path, l_path
    raise FileNotFoundError(
        "No model + labels pair found in script folder. Place either:\n"
        "  - signova_unified.keras + signova_unified_labels.json\n"
        "  - or wlasl100_cnn_lstm_v3.keras (or v4/v2) + wlasl100_labels.json"
    )


class SignovaBackendApp:
    """Zero-lag pure OpenCV backend (no web server, no browser, native 30 FPS)."""

    def __init__(self):
        if not os.path.exists(LANDMARKER_PATH):
            raise FileNotFoundError(f"Missing {os.path.basename(LANDMARKER_PATH)} in {BASE_DIR}")

        self.model_tag, model_path, labels_path = _select_model_and_labels()
        print(f"Loading {self.model_tag} model: {os.path.basename(model_path)}...")
        self.model = tf.keras.models.load_model(model_path)
        self.feat_dim = int(self.model.input_shape[-1])
        self.use_v3_features = self.feat_dim == 411

        # Warm up TensorFlow graph once at startup
        _ = self.model(np.zeros((1, NUM_FRAMES, self.feat_dim), dtype=np.float32), training=False)

        with open(labels_path, "r", encoding="utf-8") as f:
            self.label_map = {int(k): v for k, v in json.load(f).items()}
        self.num_classes = len(self.label_map)

        base_options = python.BaseOptions(model_asset_path=LANDMARKER_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=2,
            min_hand_detection_confidence=0.3,
            min_hand_presence_confidence=0.3,
            min_tracking_confidence=0.3,
            running_mode=vision.RunningMode.VIDEO,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.speaker = IlokoSpeaker()

        self.lock = threading.Lock()
        self.raw_lock = threading.Lock()
        self.latest_raw_frame = None
        self.running = True

        # Controls
        self.mirror = True
        self.sentence_mode = True
        self.skeleton_only = False

        # State
        self.recorded_frames = []
        self.pending_words = []
        self.hands_were_present = False
        self.no_hand_frames = 0
        self.hands_down_since = None
        self.is_processing = False
        self.display_gen = 0

        self.english_text = ""
        self.iloko_text = ""
        self.status_text = "Ready - Show hands to sign"
        self.status_color = (203, 213, 225)

        if sys.platform == "win32":
            self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(0)
        else:
            self.cap = cv2.VideoCapture(0)

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.grab_thread = threading.Thread(target=self._grab_loop, daemon=True)
        self.grab_thread.start()

    def _grab_loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                with self.raw_lock:
                    self.latest_raw_frame = frame
            else:
                time.sleep(0.005)

    def clear_all(self):
        with self.lock:
            self.recorded_frames.clear()
            self.pending_words.clear()
            self.english_text = ""
            self.iloko_text = ""
            self.hands_were_present = False
            self.no_hand_frames = 0
            self.hands_down_since = None
            self.status_text = "Ready - Show hands to sign"
            self.status_color = (203, 213, 225)

    def _recognize_word_thread(self, raw_seq: np.ndarray, finalize_immediately: bool):
        try:
            feat_seq = enrich_features(raw_seq, use_v3=self.use_v3_features)
            probs = self.model(feat_seq[None, ...], training=False).numpy()[0]
            best_idx = int(np.argmax(probs))
            word_en = self.label_map[best_idx]

            with self.lock:
                self.pending_words.append(word_en)
                count = len(self.pending_words)

            if finalize_immediately:
                self._finalize_sentence_work()
            else:
                with self.lock:
                    self.status_text = f"Captured {count} sign(s)..."
                    self.status_color = (100, 210, 255)
        finally:
            with self.lock:
                self.is_processing = False

    def _finalize_sentence_work(self):
        with self.lock:
            words = list(self.pending_words)
            self.pending_words.clear()
        if not words:
            return

        full_en = glosses_to_grammatical_english(words)
        full_ilo = translate_grammatical_iloko(full_en, words)

        with self.lock:
            self.english_text = full_en
            self.iloko_text = full_ilo
            self.display_gen += 1
            gen = self.display_gen
            self.status_text = "Speaking Iloko..."
            self.status_color = (248, 189, 56)

        print(f"[EN]  {full_en}")
        print(f"[ILO] {full_ilo}\n")

        def _after_speech():
            time.sleep(AUTO_CLEAR_DELAY_SEC)
            with self.lock:
                if (
                    gen == self.display_gen
                    and not self.hands_were_present
                    and not self.is_processing
                    and not self.pending_words
                ):
                    self.english_text = ""
                    self.iloko_text = ""
                    self.status_text = "Ready - Show hands to sign"
                    self.status_color = (203, 213, 225)

        self.speaker.speak(full_ilo, on_done=_after_speech)

    def _finalize_sentence_thread(self):
        try:
            self._finalize_sentence_work()
        finally:
            with self.lock:
                self.is_processing = False

    def run(self):
        print(f"\nSIGNOVA Backend ({self.model_tag} | {self.num_classes} signs) ready!")
        print("Controls: [S] Skeleton Only | [M] Sentence Mode | [F] Mirror | [R] Replay | [C] Clear | [Q] Quit\n")

        last_ts = 0
        dark_cam = np.full((CAM_H, CAM_W, 3), (23, 6, 2), dtype=np.uint8)
        base_canvas = np.full((WIN_H, WIN_W, 3), (26, 17, 15), dtype=np.uint8)
        win_name = f"SIGNOVA ({self.model_tag} - {self.num_classes} Signs)"
        cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)

        try:
            while self.running:
                with self.raw_lock:
                    frame = self.latest_raw_frame
                    self.latest_raw_frame = None

                if frame is None:
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                    continue

                if self.mirror:
                    frame = cv2.flip(frame, 1)

                h_img, w_img = frame.shape[:2]
                if w_img != CAM_W or h_img != CAM_H:
                    frame = cv2.resize(frame, (CAM_W, CAM_H), interpolation=cv2.INTER_LINEAR)

                small_rgb = cv2.cvtColor(
                    cv2.resize(frame, (MP_W, MP_H), interpolation=cv2.INTER_AREA),
                    cv2.COLOR_BGR2RGB,
                )
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=small_rgb)
                ts = max(int(time.perf_counter() * 1000), last_ts + 1)
                last_ts = ts
                result = self.landmarker.detect_for_video(mp_img, ts)

                display_cam = dark_cam.copy() if self.skeleton_only else frame
                hands_detected = bool(result.hand_landmarks)

                if hands_detected:
                    with self.lock:
                        if not self.hands_were_present:
                            self.display_gen += 1
                        self.hands_were_present = True
                        self.no_hand_frames = 0
                        self.hands_down_since = None
                        self.status_text = "Signing... (lower hands)"
                        self.status_color = (94, 197, 34)

                    vec = np.zeros(FEATURE_DIM, dtype=np.float32)
                    for hand_lms, handedness in zip(result.hand_landmarks, result.handedness):
                        coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_lms], dtype=np.float32).flatten()
                        if handedness[0].category_name == "Left":
                            vec[:63] = coords
                            draw_hand_skeleton(display_cam, hand_lms, line_color=(248, 189, 56), dot_color=(233, 165, 14))
                        else:
                            vec[63:] = coords
                            draw_hand_skeleton(display_cam, hand_lms, line_color=(128, 222, 74), dot_color=(94, 197, 34))

                    with self.lock:
                        self.recorded_frames.append(vec)
                else:
                    trigger_word = None
                    finalize_now = False
                    trigger_sentence = False

                    with self.lock:
                        self.no_hand_frames += 1
                        if self.hands_down_since is None:
                            self.hands_down_since = time.time()

                        if self.hands_were_present and self.no_hand_frames >= WORD_PAUSE_FRAMES:
                            self.hands_were_present = False
                            if len(self.recorded_frames) >= MIN_SIGN_FRAMES and not self.is_processing:
                                raw_seq = np.array(self.recorded_frames, dtype=np.float32)
                                self.recorded_frames.clear()
                                if np.any(raw_seq != 0):
                                    self.is_processing = True
                                    finalize_now = not self.sentence_mode
                                    if finalize_now:
                                        self.status_text = "Translating..."
                                        self.status_color = (100, 210, 255)
                                    trigger_word = raw_seq
                            else:
                                self.recorded_frames.clear()

                        if (
                            self.sentence_mode
                            and self.pending_words
                            and not self.is_processing
                            and self.hands_down_since is not None
                            and (time.time() - self.hands_down_since) >= SENTENCE_DONE_SECONDS
                        ):
                            self.is_processing = True
                            self.status_text = "Translating to Iloko..."
                            self.status_color = (100, 210, 255)
                            trigger_sentence = True

                    if trigger_word is not None:
                        threading.Thread(
                            target=self._recognize_word_thread,
                            args=(trigger_word, finalize_now),
                            daemon=True,
                        ).start()
                    elif trigger_sentence:
                        threading.Thread(target=self._finalize_sentence_thread, daemon=True).start()

                # Composite ultra-fast fixed OpenCV canvas
                canvas = base_canvas.copy()
                canvas[20:20 + CAM_H, 20:20 + CAM_W] = display_cam

                with self.lock:
                    en_txt = self.english_text
                    ilo_txt = self.iloko_text
                    st_txt = self.status_text
                    st_col = self.status_color

                # Right side panel
                px = 680
                cv2.putText(canvas, "SIGNOVA", (px, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (248, 189, 56), 2, cv2.LINE_AA)
                cv2.putText(canvas, st_txt, (px, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.55, st_col, 1, cv2.LINE_AA)

                # English Card
                cv2.rectangle(canvas, (px, 95), (WIN_W - 20, 255), (46, 33, 28), -1)
                cv2.putText(canvas, "ENGLISH TRANSLATION", (px + 14, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (94, 197, 34), 2, cv2.LINE_AA)
                if en_txt:
                    draw_wrapped_text(canvas, en_txt, px + 14, 158, max_chars=22, font_scale=0.78, color=(248, 250, 252), thickness=2, line_h=30)
                else:
                    cv2.putText(canvas, "Lower hands to translate...", (px + 14, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (148, 130, 120), 1, cv2.LINE_AA)

                # Iloko Card
                cv2.rectangle(canvas, (px, 272), (WIN_W - 20, 435), (46, 33, 28), -1)
                cv2.putText(canvas, "ILOKO TRANSLATION", (px + 14, 299), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (248, 189, 56), 2, cv2.LINE_AA)
                if ilo_txt:
                    draw_wrapped_text(canvas, ilo_txt, px + 14, 335, max_chars=22, font_scale=0.80, color=(248, 189, 56), thickness=2, line_h=30)
                else:
                    cv2.putText(canvas, "-", (px + 14, 345), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (148, 130, 120), 2, cv2.LINE_AA)

                # Bottom status & hotkeys
                mode_str = f"Sentence:{'ON' if self.sentence_mode else 'OFF'} | Skeleton:{'ON' if self.skeleton_only else 'OFF'}"
                cv2.putText(canvas, mode_str, (px, 465), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 190, 200), 1, cv2.LINE_AA)
                cv2.putText(canvas, "[S]Skel [M]Sent [F]Mir [R]Play [C]Clr [Q]Quit", (px, 492), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (130, 145, 160), 1, cv2.LINE_AA)

                cv2.imshow(win_name, canvas)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
                elif key == ord("c"):
                    self.clear_all()
                elif key == ord("s"):
                    self.skeleton_only = not self.skeleton_only
                elif key == ord("m"):
                    self.sentence_mode = not self.sentence_mode
                elif key == ord("f"):
                    self.mirror = not self.mirror
                elif key == ord("r") and ilo_txt:
                    self.speaker.speak(ilo_txt)
        finally:
            self.stop()

    def stop(self):
        self.running = False
        self.speaker.stop()
        if self.cap.isOpened():
            self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    SignovaBackendApp().run()
