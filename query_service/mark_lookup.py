"""Look up a drawn mark by its observed type and labeled target, before any semantic ranking."""

import re

from .neo4j_content_queries import _ANNOTATION_RETURN_FIELDS
from .numbered_slide_retrieval import requested_slide_numbers


_DRAWN = re.compile(r'그[은어렸리]|그려|그린|그었|긋|치[신는]|친|쳤|쳐|표시|필기|손글씨|적[은었]|mark|draw|drew|drawn', re.I)
_TYPES = {
    'cross': r'엑스(?!레이)(?:\s*표(?:시)?)?|가위표|[x×✕✖]\s*표(?:시)?|(?<!\w)[x×✕✖](?=[가는를에\s?.,]|$)|\bcross(?:ed\s+out|\s+mark)\b',
    'circle': r'동그라미|동그랗게|\bcircled\b',
    'underline': r'밑줄|언더라인|\bunderlin(?:e|ed|ing)\b',
    'handwritten_text': r'손글씨|손필기|손으로\s*(?:쓴|적은)|\bhandwrit(?:ten|ing)\b',
    'arrow': r'화살표|\barrow\b',
    'bracket': r'괄호|\bbracket\b',
}
_PATTERNS = {k:re.compile(p,re.I) for k,p in _TYPES.items()}
_DESCRIPTION = {
    'circle': r'동그라미|원형|타원|(?:^|[^가-힣])원(?:$|[^가-힣]|도형|표시)',
    'cross': r'엑스|가위표|×', 'arrow': r'화살표', 'underline': r'밑줄|언더라인',
    'bracket': r'괄호', 'handwritten_text': r'손글씨|손필기',
}
_FILLER = re.compile(
    r'^(?:부분|여기|저기|거기|이쪽|저쪽|어디|어느|무엇|뭐|왜|어떤|어떻|어떨|'
    r'지금|현재|쪽|옆|위에|아래|장면|화면|슬라이드|강의|교수|선생|표시|기록|'
    r'이유|의미|뜻|설명|알려|궁금|했|한거|거야|건가|쳐|치는|쳤|그[렸린려은어었]|'
    r'긋|있는|있어|되[어었]|적[은었]|묶|단어|문구|문장|항목|대상|몇|부근|전후|\d+분|\d+초)')
_EN_FILLER = set('a an the on in at why what which where did is was were has this that here there '
                 'professor teacher instructor slide mark marked draw drew drawn around mean does of to'.split())


def mark_types(question):
    found = []
    for kind, pattern in _PATTERNS.items():
        if not pattern.search(question):
            continue
        # A chart arrow, mathematical bracket or variable X is not inherently handwriting.
        if kind in ('arrow','bracket') and not _DRAWN.search(question):
            continue
        if kind == 'cross' and not _DRAWN.search(question) and not re.search(r'엑스(?!레이)|가위표|[x×✕✖]\s*표|cross\s+mark',question,re.I):
            continue
        found.append(kind)
    return found


def target_terms(question, kinds, extract_keywords):
    cleaned = question
    for kind in kinds:
        cleaned = _PATTERNS[kind].sub(' ',cleaned)
    # Strip scope, not a number written on the slide (e.g. "5,000").
    cleaned = re.sub(r'\d+\s*(?:분|초|번째|번\s*슬라이드)|(?:슬라이드|slide)\s*\d+|\b\d+:\d{2}\b',' ',cleaned,flags=re.I)
    cleaned = re.sub(r'(?<=\d),(?=\d)','',cleaned)
    tokens = extract_keywords(cleaned)
    return list(dict.fromkeys(t.casefold().replace(' ','') for t in tokens
        if not _FILLER.match(t) and t.casefold() not in _EN_FILLER))


_MATCH = """
    MATCH (scene:Scene {stem:$stem})-[:HAS_ANNOTATION]->(ann:AnnotationEmphasis {stem:$stem})
    WHERE (size($slides)=0 OR scene.slide_number IN $slides)
      AND ($center IS NULL OR abs(ann.timestamp_sec - $center) <= 30.0)
    WITH scene, ann, coalesce(ann.target_content,'')+' '+coalesce(ann.handwritten_content,'') AS description
    WHERE ann.type IN $types OR (ann.type='other' AND any(pattern IN $patterns WHERE description =~ pattern))
    WITH scene, ann, toLower(replace(replace(coalesce(ann.target_content,''),' ',''),',','')) AS target,
         toLower(replace(replace(coalesce(ann.handwritten_content,''),' ',''),',','')) AS ink
    WITH scene, ann, target, ink, [t IN $terms WHERE target CONTAINS t] AS target_hits,
         [t IN $terms WHERE ink CONTAINS t] AS ink_hits
    WHERE size($terms)=0 OR size(target_hits)+size(ink_hits)>0 OR EXISTS {
        MATCH (seg:Segment {stem:$stem})-[:TEMPORALLY_OVERLAPS]->(ann)
        WHERE any(t IN $terms WHERE toLower(replace(seg.text,' ','')) CONTAINS t)
    }
    RETURN """ + _ANNOTATION_RETURN_FIELDS + """,
           CASE WHEN target IN $terms THEN 3 WHEN size(target_hits)>0 THEN 2
                WHEN size(ink_hits)>0 THEN 1 ELSE 0 END AS tier,
           size(target_hits)+size(ink_hits) AS hits
    ORDER BY tier DESC, hits DESC, abs(coalesce($center,ann.timestamp_sec)-ann.timestamp_sec),
             scene.start_sec, ann.timestamp_sec, ann.id LIMIT 4
"""


def find_marks(session, stem, question, types, terms, current_slide, center):
    slides = list(requested_slide_numbers(question))
    if not slides and current_slide is not None and center is None and not re.search(
            r'강의\s*(전체|전반)|전체\s*강의|강의\s*전체에서|throughout',question,re.I):
        slides = [current_slide]
    patterns=['(?is).*(?:'+_DESCRIPTION[t]+').*' for t in types if t in _DESCRIPTION]
    rows = [dict(r) for r in session.run(_MATCH,stem=stem,types=types,terms=terms,slides=slides,center=center,patterns=patterns)]
    if rows:
        rows = [r for r in rows if (r['tier'],r['hits']) == (rows[0]['tier'],rows[0]['hits'])]
    return rows[:3], len(rows)>3
