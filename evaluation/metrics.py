
import re
import statistics


def normalize(text):

    text = str(text).lower()

    text = re.sub(
        r"[^\w\s]",
        " ",
        text
    )

    return " ".join(text.split())


def page_keys(items):

    return {

        (
            item["source"],
            item["page"]
        )

        for item in items

    }


def retrieval_metrics(retrieved, expected):

    actual = page_keys(retrieved)

    relevant = page_keys(expected)

    if not relevant:

        return {

            "precision": None,

            "recall": None,

            "f1": None,

            "hit_rate": None,

            "mrr": None

        }

    matches = len(
        actual.intersection(relevant)
    )

    precision = (
        matches / len(actual)
        if actual else 0.0
    )

    recall = matches / len(relevant)

    f1 = (

        2 * precision * recall /
        (precision + recall)

        if precision + recall > 0

        else 0.0

    )

    reciprocal_rank = 0.0

    for rank, item in enumerate(
        retrieved,
        start=1
    ):

        key = (
            item["source"],
            item["page"]
        )

        if key in relevant:

            reciprocal_rank = 1 / rank

            break

    return {

        "precision": precision,

        "recall": recall,

        "f1": f1,

        "hit_rate": float(matches > 0),

        "mrr": reciprocal_rank

    }


def keyword_accuracy(answer, keywords):

    if not keywords:

        return None

    answer = normalize(answer)

    matched = sum(

        normalize(keyword) in answer

        for keyword in keywords

    )

    return matched / len(keywords)


def citation_metrics(citations, expected):

    actual = page_keys(citations)

    relevant = page_keys(expected)

    if not relevant:

        return {

            "citation_precision": None,

            "citation_recall": None

        }

    matches = len(
        actual.intersection(relevant)
    )

    return {

        "citation_precision": (

            matches / len(actual)

            if actual else 0.0

        ),

        "citation_recall": (

            matches / len(relevant)

        )

    }


def detect_abstention(answer, citations):

    answer = normalize(answer)

    return (

        not citations

        and

        "information not found" in answer

    )


def average(values):

    valid = [

        value

        for value in values

        if value is not None

    ]

    return (

        statistics.mean(valid)

        if valid else None

    )
