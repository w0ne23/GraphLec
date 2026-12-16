"""Conservative local lexical alignment, not an entailment model.

Korean morphology uses the same bundled analyzer as preprocessing. English
stemming needs no downloaded corpus. Numbers, polarity and conditions are
guards, so lexical similarity cannot silently erase a qualification.
"""
from __future__ import annotations

from functools import lru_cache
import re


_STOP = set('''a an the of to in on at for from with by and or but so well again
    it its this that these those there here we you they he she i our their as
    is are was were be been being have has had do does did can could would should
    will going get got now then just really very actually also right okay ok
    what why how which when where tell explain please lecture lecturer mean means
    important essential concept thing things part point remember still more
    than way kind any all some one us let much because until
    하 되 위하 대하 있 이 것 수 말 보 좀 이제 그 이 저 여기 저기 이것 그것
    그러니까 그래서 그런데 그러면 다시 즉 한번 우리 여러분 경우 생각 설명
    중요 핵심 기억 강의 교수 교수님 무엇 뭐 어떤 무슨 뜻 정의 대해 알리 자세 자세하 구체 구체적'''.split())
_NUMBERS = re.compile(r'(?<!\w)\d+(?:[.,]\d+)*\s*(?:%|원|달러|초|분|바이트|gb|mb|ms)?', re.I)
_AMOUNTS = re.compile(r'[일이삼사오육칠팔구십백천만억\d]+\s*(?:원|달러|유로|엔)(?=짜리|[.,\s]|$|[을은이])')

# Spelling variants of the same loanword, not semantic synonyms. Match whole
# noun morphemes so attached particles work without rewriting quoted evidence.
_NOUN_SPELLINGS = {
    '엔티티': '엔터티', '데이타': '데이터', '메세지': '메시지',
    '컨텐츠': '콘텐츠', '어플리케이션': '애플리케이션',
}


@lru_cache(maxsize=8192)
def normalize_spellings(text: str) -> str:
    if not any(form in text for form in _NOUN_SPELLINGS):
        return text
    value = text
    for t in reversed(_kiwi().tokenize(text)):
        if t.tag.startswith(('NNG', 'NNP')) and t.form in _NOUN_SPELLINGS and text[t.start:t.start+t.len] == t.form:
            value = value[:t.start] + _NOUN_SPELLINGS[t.form] + value[t.start+t.len:]
    return value


@lru_cache(maxsize=1)
def _kiwi():
    from kiwipiepy import Kiwi
    return Kiwi(num_workers=1)


@lru_cache(maxsize=1)
def _stemmer():
    from nltk.stem import PorterStemmer
    return PorterStemmer()


@lru_cache(maxsize=8192)
def tokens(text: str) -> frozenset[str]:
    text = normalize_spellings(str(text or '').lower())
    words = []
    if re.search(r'[가-힣]', text):
        for token in _kiwi().tokenize(text):
            if token.tag.startswith(('NNG', 'NNP', 'VV', 'VA', 'SL', 'SN')):
                words.append(token.form)
    else:
        words = re.findall(r"[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)?", text)
    return frozenset(_stemmer().stem(w) if re.fullmatch('[a-z]+', w) else w
                     for w in words if w not in _STOP and len(w) > 1)


def safety_key(text: str) -> tuple:
    value = text.lower()
    numbers = tuple(sorted(re.sub(r'\s+', '', n) for n in _NUMBERS.findall(value) + _AMOUNTS.findall(value)))
    negated = bool(re.search(r'않|못하|아니|비정상|\b(?:not|never|no|without|cannot|unless)\b|n.t\b', value))
    restricted = bool(re.search(r'\b(?:only|always|never|must|required)\b|has to|항상|반드시|해야|독점', value))
    conditional = bool(re.search(r'\b(?:if|unless|except)\b|만약|경우|조건|예외|(?:^|\s)단[,\s]', value))
    bounds = tuple(re.findall(r'\b(?:maximum|minimum|greater|less)\b|최대|최소|이상|이하|초과|미만', value))
    return numbers, negated, restricted, conditional, bounds


def question_only(text: str) -> bool:
    return text.rstrip().endswith('?') or bool(re.search(r'무엇일까요|어떤\s*것일까요', text))


def incomplete(text: str) -> bool:
    return bool(re.search(r'\b(?:everything|anything|the|a|an|of|and|or|because|to|number of)\s*[,;:]?$', text, re.I))


@lru_cache(maxsize=8192)
def claims(text: str) -> tuple[str, ...]:
    sentences = re.split(r'(?<=[.!?])\s+|\n+', str(text or ''))
    return tuple(s.strip() for s in sentences if len(tokens(s)) >= 3
                 and not incomplete(s) and not question_only(s))


def definition_question(question: str) -> bool:
    return bool(re.search(r'정의|무슨\s*뜻|무엇을?\s*의미|뭔지|뭐(?:야|예요|에요|인지)|무엇(?:인지|이야|인가)|'
                          r'\b(?:define|definition|meaning|what (?:is|are|does))\b', question, re.I))


def definition_quality(text: str) -> float:
    if question_only(text) or len(tokens(text)) < 4:
        return 0.0
    if re.search(r'정의를?\s*(?:할|내려야|살펴|보겠)|정의.{0,8}(?:이해|알아보)', text):
        return 0.0
    return float(bool(re.search(r'이라고|라고|란\s|한\s*것(?:[.。]|$|이)|하는\s*것(?:[.。]|$|이)|거다|이다|입니다|\b(?:is|are|means|refers to|defined)\b', text, re.I)))


def focus_score(text: str, question: str) -> float:
    query = tokens(question)
    coverage = len(query & tokens(text)) / max(len(query), 1)
    if definition_question(question):
        coverage += 1.5 * definition_quality(text)
        if re.search(r'예를|예로|예시|만약|이런\s*것들|\b(?:example|for instance|suppose|if)\b', text, re.I):
            coverage -= 1.0
        if (_NUMBERS.search(text) or _AMOUNTS.search(text)) and not (_NUMBERS.search(question) or _AMOUNTS.search(question)):
            coverage -= 1.0
    return coverage


def focused_text(text: str, question: str = '') -> str:
    units = claims(text)
    if not question or not units:
        return text
    return max(units, key=lambda unit: focus_score(unit, question))


def target_match(target: str, speech: str) -> bool:
    """Target coverage allows morphology changes but not opposite/numeric claims."""
    if not target or not speech:
        return False
    target_numbers = safety_key(target)[0]
    if target_numbers and not set(target_numbers) <= set(safety_key(speech)[0]):
        return False
    if safety_key(target)[1] != safety_key(speech)[1]:
        return False
    left, right = tokens(target), tokens(speech)
    if not left:
        return False
    if len(left) < 3:
        return left <= right
    return len(left & right) / len(left) >= 0.8 and len(left & right) >= 3


def same_claim(left: str, right: str) -> bool:
    if incomplete(left) or incomplete(right) or question_only(left) or question_only(right):
        return False
    if safety_key(left) != safety_key(right):
        return False
    a, b = tokens(left), tokens(right)
    shared = len(a & b)
    if min(len(a), len(b)) < 4 or shared < 4:
        return False
    return shared / min(len(a), len(b)) >= 0.85 and 2 * shared / (len(a) + len(b)) >= 0.78


def shared_claim(left: str, right: str) -> tuple[str, str] | None:
    for a in claims(left):
        for b in claims(right):
            if same_claim(a, b):
                return a, b
    return None


def covers(source: str, replacement: str) -> bool:
    """Every substantive source sentence needs support; extra facts may not vanish."""
    original, candidate = claims(source), claims(replacement)
    if not original or not candidate or question_only(source) or incomplete(source):
        return False
    # Preserve qualifiers even when too short to form a standalone claim.
    if safety_key(source) != safety_key(replacement):
        return False
    return all(any(same_claim(a, b) for b in candidate) for a in original)


def query_coverage(text: str, question: str) -> float:
    query = tokens(question)
    return len(tokens(text) & query) / max(len(query), 1)


def answer_quality(text: str, question: str) -> int:
    if question_only(text) or incomplete(text) or len(tokens(text)) < 3:
        return 0
    if definition_question(question):
        focus = focused_text(text, question)
        example = bool(re.search(r'예를|예로|예시|만약|이런\s*것들|\b(?:example|suppose|if)\b', focus, re.I))
        if (_NUMBERS.search(focus) or _AMOUNTS.search(focus)) and not (_NUMBERS.search(question) or _AMOUNTS.search(question)):
            example = True
        return 3 if definition_quality(focus) and not example else 1
    if re.search(r'정상', question) and not re.search(r'비정상', question) and re.search(r'비정상', text):
        return 0
    if re.search(r'\b(?:require|need|must)\b|해야|필요', question, re.I) and \
            re.search(r'has to|\b(?:must|required|need)\b|해야|필요', text, re.I):
        return 3
    return 2
