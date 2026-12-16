"""Keep old citation IDs stable when annotations are added to an existing lecture."""
import re


def annotation_ids(scenes):
    reserved = set()
    for scene in scenes:
        for mark in scene.get("annotations_summary") or ():
            value = mark.get("graph_annotation_id")
            if value is not None:
                if not isinstance(value, str) or not re.fullmatch(r"annotation/\d{4,}", value) or value in reserved:
                    raise ValueError(f"Invalid or duplicate graph annotation ID: {value!r}")
                reserved.add(value)
    index = 0
    for scene in scenes:
        for mark in scene.get("annotations_summary") or ():
            if mark.get("graph_annotation_id"):
                yield mark["graph_annotation_id"]
            else:
                while f"annotation/{index:04d}" in reserved:
                    index += 1
                yield f"annotation/{index:04d}"
                index += 1
