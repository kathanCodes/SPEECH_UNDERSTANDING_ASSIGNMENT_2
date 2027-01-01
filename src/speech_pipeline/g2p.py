"""Rule-based Hinglish (romanised Hindi / Devanagari) to IPA conversion (pipeline cell 7).

Greedy longest-match over a grapheme table (3, 2, then 1 characters). Unknown
characters are copied through unchanged. This is a coarse approximation: it does
not model schwa deletion, English orthography or stress; use espeak-ng
(``phonemizer``) for English words.
"""

from __future__ import annotations

# fmt: off
HINDI_IPA = {
    "क":"k","ख":"kʰ","ग":"ɡ","घ":"ɡʱ","ङ":"ŋ","च":"tʃ","छ":"tʃʰ","ज":"dʒ",
    "झ":"dʒʱ","ञ":"ɲ","ट":"ʈ","ठ":"ʈʰ","ड":"ɖ","ढ":"ɖʱ","ण":"ɳ","त":"t̪","थ":"t̪ʰ",
    "द":"d̪","ध":"d̪ʱ","न":"n","प":"p","फ":"pʰ","ब":"b","भ":"bʱ","म":"m",
    "य":"j","र":"r","ल":"l","व":"ʋ","श":"ʃ","ष":"ʂ","स":"s","ह":"ɦ",
    "ा":"aː","ि":"ɪ","ी":"iː","ु":"ʊ","ू":"uː","े":"eː","ै":"æː","ो":"oː","ौ":"ɔː",
    "अ":"ə","आ":"aː","इ":"ɪ","ई":"iː","उ":"ʊ","ऊ":"uː","ए":"eː","ऐ":"æː",
    "ओ":"oː","औ":"ɔː","ं":"̃","ः":"ɦ",
    "kh":"kʰ","gh":"ɡʱ","ch":"tʃ","jh":"dʒʱ","th":"t̪ʰ","dh":"d̪ʱ",
    "ph":"pʰ","bh":"bʱ","sh":"ʃ","ng":"ŋ","aa":"aː","ee":"iː","oo":"uː",
    "ai":"æː","au":"ɔː","ei":"eɪ",
    "a":"ə","b":"b","c":"k","d":"d̪","e":"eː","f":"f","g":"ɡ","h":"ɦ",
    "i":"ɪ","j":"dʒ","k":"k","l":"l","m":"m","n":"n","o":"oː","p":"p",
    "q":"k","r":"r","s":"s","t":"t̪","u":"ʊ","v":"ʋ","w":"ʋ","x":"ks","y":"j","z":"z",
}
# fmt: on


def hinglish_to_ipa(text: str) -> str:
    out: list[str] = []
    i = 0
    text = text.lower().strip()
    while i < len(text):
        if text[i] == " ":
            out.append(" ")
            i += 1
            continue
        for length in (3, 2, 1):
            piece = text[i : i + length]
            if piece in HINDI_IPA:
                out.append(HINDI_IPA[piece])
                i += length
                break
        else:
            out.append(text[i])
            i += 1
    return "".join(out)
