import json
from chroma_rag.models import (SessionDocument,DocumentMetadata)

def get_document_count(session):
    return SessionDocument.objects.filter(session=session).count()


def get_document_names(session):
    return list(SessionDocument.objects.filter(session=session).values_list("document_name",flat=True))


def get_chapter_names(session):
    result = []
    metadata_rows = DocumentMetadata.objects.filter(session=session)

    for row in metadata_rows:
        try:
            if not row.headings:
                continue
            headings = json.loads(row.headings)
            for item in headings:
                if isinstance(item, dict) and "text" in item:
                    result.append(item["text"])
                elif isinstance(item, str):
                    result.append(item)
        except (TypeError, json.JSONDecodeError):
            pass

    return result