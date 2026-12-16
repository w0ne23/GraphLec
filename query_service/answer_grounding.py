"""Shared evidence obligations for production and controlled answer generation."""
import re
from .rank_grounding import COMPARISON_RULE


def cites_source_ids(answer, ids):
    # Korean particles can immediately follow the ID, as in "segment/0059에서는".
    return all(re.search(r"(?<![a-zA-Z0-9_/])" + re.escape(k) + r"(?![a-zA-Z0-9_/])", answer) for k in ids)

GROUNDING_COMPLETENESS_RULES = '''
Before answering, distinguish the referent the user identifies (an object, position, marking,
written value, or event) from the explanation the user requests. Check both against the sources.
When the question refers to an observed mark or written value, briefly state what is actually
observed and cite its observation record, then explain its meaning with supporting speech or
concept evidence. A correct explanation alone does not establish the visual referent.
For comparisons or changes, check both sides, not just the first example. Cite each side's
support when present. Do not cite an unrelated mark merely because it is nearby in time.
Check the entire supplied catalogue before saying evidence is missing. If a needed observation
is absent, say exactly what cannot be verified and still explain the supported part.
Before returning, check that each factual sentence cites the sources that support all its
claims. If one sentence combines an observation and an interpretation, cite both supporting
sources or split it into two supported sentences. Do not append every retrieved source.
Do not infer a mark's meaning from a score or temporal overlap alone. The question is not
evidence. Keep the response natural and concise; do not expose this checking procedure.
Explain the concept first. Mention a mark's appearance only when the user asks about the
mark or needs it to identify the referent. If corroborated, say what the lecturer emphasized,
not that a mark was detected. Repetition or handwriting does not establish louder speech,
pitch, or stress; claim vocal emphasis only with direct local acoustic evidence.
Place the exact IDs you relied on in a single citation immediately after the supported
sentence, e.g. (segment/NNNN, annotation/MMMM), substituting actual catalogue IDs.
Never cite a mark just because it accompanies the segment.
Write the explanation in your own words unless the student requests a quotation.
''' + COMPARISON_RULE
