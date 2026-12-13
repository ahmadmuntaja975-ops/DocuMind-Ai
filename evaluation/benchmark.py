
import csv
import json
import time

from pathlib import Path

from datetime import datetime, timezone

from backend.rag_engine import RAGEngine

from evaluation.metrics import (
    retrieval_metrics,
    keyword_accuracy,
    citation_metrics,
    detect_abstention,
    average
)


BASE_DIR = Path(__file__).resolve().parent.parent

CORPUS_DIR = BASE_DIR / "corpus"

DATASET_PATH = (
    BASE_DIR / "datasets" / "benchmark.json"
)

REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TOP_K = 4


def load_dataset():

    with DATASET_PATH.open(
        encoding="utf-8"
    ) as file:

        dataset = json.load(file)

    if not isinstance(dataset, list):

        raise ValueError(
            "Benchmark must contain a list of questions."
        )

    if len(dataset) < 20:

        raise ValueError(
            "At least 20 benchmark questions required."
        )

    for item in dataset:

        if item["answerable"]:

            if not item["expected_pages"]:

                raise ValueError(
                    "Missing ground-truth source pages."
                )

            if not item["keywords"]:

                raise ValueError(
                    "Missing expected answer keywords."
                )

    if not any(
        not item["answerable"]
        for item in dataset
    ):

        raise ValueError(
            "Include unanswerable questions."
        )

    return dataset


def initialize_engine(strategy):

    engine = RAGEngine(
        strategy=strategy
    )

    start = time.perf_counter()

    for path in sorted(
        CORPUS_DIR.glob("*.pdf")
    ):

        print(f"Indexing: {path.name}")

        count = engine.add_document(
            str(path)
        )

        print(f"Chunks created: {count}")

    elapsed = time.perf_counter() - start

    return engine, elapsed


def evaluate_question(engine, item):

    start = time.perf_counter()

    retrieved = engine.retrieve(

        item["question"],

        top_k=TOP_K

    )

    retrieval_time = (
        time.perf_counter() - start
    )

    generation_start = time.perf_counter()

    response = engine.answer_question(

        item["question"],

        retrieved_results=retrieved

    )

    generation_time = (

        time.perf_counter() -
        generation_start

    )

    answer = response["answer"]

    citations = response["citations"]

    expected = item["expected_pages"]

    retrieval = retrieval_metrics(
        retrieved,
        expected
    )

    citation = citation_metrics(
        citations,
        expected
    )

    accuracy = keyword_accuracy(

        answer,

        item["keywords"]

    )

    abstained = detect_abstention(

        answer,

        citations

    )

    unsupported_risk = (

        not item["answerable"]

        and bool(citations)

    )

    return {

        "id": item["id"],

        "strategy": engine.strategy,

        "question": item["question"],

        "answerable": item["answerable"],

        "expected_answer":
            item["expected_answer"],

        "generated_answer": answer,

        "expected_pages": expected,

        "retrieved_passages": retrieved,

        "citations": citations,

        "keyword_accuracy": accuracy,

        "retrieval_precision":
            retrieval["precision"],

        "retrieval_recall":
            retrieval["recall"],

        "retrieval_f1":
            retrieval["f1"],

        "hit_rate":
            retrieval["hit_rate"],

        "mrr":
            retrieval["mrr"],

        "citation_precision":
            citation["citation_precision"],

        "citation_recall":
            citation["citation_recall"],

        "abstained": abstained,

        "unsupported_answer_risk":
            unsupported_risk,

        "retrieval_seconds":
            retrieval_time,

        "generation_seconds":
            generation_time,

        "total_seconds":
            retrieval_time + generation_time

    }


def summarize(results):

    answerable = [

        row for row in results

        if row["answerable"]

    ]

    unanswerable = [

        row for row in results

        if not row["answerable"]

    ]

    summary = {

        "total_questions": len(results),

        "answerable_questions":
            len(answerable),

        "unanswerable_questions":
            len(unanswerable)

    }

    metric_names = [

        "keyword_accuracy",

        "retrieval_precision",

        "retrieval_recall",

        "retrieval_f1",

        "hit_rate",

        "mrr",

        "citation_precision",

        "citation_recall"

    ]

    for name in metric_names:

        summary[name] = average([

            row[name]

            for row in answerable

        ])

    summary["abstention_rate"] = average([

        float(row["abstained"])

        for row in unanswerable

    ])

    summary["unsupported_answer_risk_rate"] = average([

        float(row["unsupported_answer_risk"])

        for row in unanswerable

    ])

    summary["average_retrieval_seconds"] = average([

        row["retrieval_seconds"]

        for row in results

    ])

    summary["average_total_seconds"] = average([

        row["total_seconds"]

        for row in results

    ])

    return summary


def evaluate_strategy(strategy, dataset):

    print("\n" + "=" * 60)

    print(f"STRATEGY: {strategy.upper()}")

    print("=" * 60)

    engine, indexing_time = initialize_engine(
        strategy
    )

    results = []

    for index, item in enumerate(
        dataset,
        start=1
    ):

        print(

            f"\n[{index}/{len(dataset)}] "

            f"{item['question']}"

        )

        result = evaluate_question(
            engine,
            item
        )

        results.append(result)

        print(

            "Retrieval F1:",

            result["retrieval_f1"]

        )

        print(

            "Keyword accuracy:",

            result["keyword_accuracy"]

        )

        print(

            "Latency:",

            round(
                result["total_seconds"],
                2
            ),

            "seconds"

        )

    return {

        "strategy": strategy,

        "configuration":
            engine.get_chunking_config(),

        "system_stats":
            engine.get_stats(),

        "indexing_seconds":
            indexing_time,

        "metrics":
            summarize(results),

        "results": results

    }


def save_reports(report):

    json_path = (

        REPORT_DIR /

        "retrieval_benchmark.json"

    )

    with json_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(

            report,

            file,

            indent=4,

            ensure_ascii=False

        )

    csv_path = (

        REPORT_DIR /

        "retrieval_benchmark.csv"

    )

    fields = [

        "id",

        "strategy",

        "question",

        "answerable",

        "keyword_accuracy",

        "retrieval_precision",

        "retrieval_recall",

        "retrieval_f1",

        "hit_rate",

        "mrr",

        "citation_precision",

        "citation_recall",

        "abstained",

        "unsupported_answer_risk",

        "retrieval_seconds",

        "generation_seconds",

        "total_seconds"

    ]

    with csv_path.open(

        "w",

        encoding="utf-8-sig",

        newline=""

    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=fields,

            extrasaction="ignore"

        )

        writer.writeheader()

        for strategy in report["strategies"]:

            writer.writerows(
                strategy["results"]
            )

    print(f"\nJSON saved: {json_path}")

    print(f"CSV saved: {csv_path}")


def main():

    dataset = load_dataset()

    report = {

        "project": "DocuMind AI V2",

        "evaluation":
            "Chunking Strategy Benchmark",

        "generated_at":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "top_k": TOP_K,

        "retrieval_threshold": 0.20,

        "strategies": []

    }

    for strategy in (
        "fixed",
        "recursive"
    ):

        result = evaluate_strategy(
            strategy,
            dataset
        )

        report["strategies"].append(
            result
        )

    fixed, recursive = report["strategies"]

    fixed_score = fixed["metrics"][
        "retrieval_f1"
    ]

    recursive_score = recursive["metrics"][
        "retrieval_f1"
    ]

    if abs(
        fixed_score - recursive_score
    ) < 1e-9:

        winner = "tie"

    elif fixed_score > recursive_score:

        winner = "fixed"

    else:

        winner = "recursive"

    report["winner"] = {

        "strategy": winner,

        "selection_metric":
            "Mean page-level retrieval F1",

        "fixed_f1": fixed_score,

        "recursive_f1": recursive_score

    }

    save_reports(report)

    print("\n" + "=" * 60)

    print("FINAL BENCHMARK RESULTS")

    print("=" * 60)

    for strategy in report["strategies"]:

        print(
            f"\n{strategy['strategy'].upper()}"
        )

        for key, value in strategy["metrics"].items():

            if value is None:

                print(f"{key}: N/A")

            elif isinstance(value, float):

                print(f"{key}: {value:.4f}")

            else:

                print(f"{key}: {value}")

    print(f"\nWinning strategy: {winner}")


if __name__ == "__main__":

    main()

