"""
evaluate.py — How often does docs search return the right page?

Each question has the documentation page that answers it. Reports the share of
questions whose page is in the top 5 passages, and the mean reciprocal rank (MRR).

Compares search by meaning (what docs.py uses) with BM25 keyword search and with
both combined by Reciprocal Rank Fusion (RRF).

Run:  python evaluate.py
Needs the index (python docs.py build) and requirements-dev.txt.
"""

from __future__ import annotations

import re
from typing import Dict, List

import numpy as np
from rank_bm25 import BM25Okapi

from docs import DocsIndex

TOP_N = 5
CANDIDATES = 20  # results taken from each search before they are combined
RRF_K = 60
# Common words that say nothing about the topic; ignored by keyword search
STOP_WORDS = frozenset(
    "a an and are as at be by can do does for from how i in is it my of on or that the this to "
    "use using what when which with without".split()
)

QUESTIONS = [
    ("How does Spring Boot decide which beans to configure automatically?", "using/auto-configuration"),
    ("Which annotations does @SpringBootApplication combine?", "using/using-the-springbootapplication-annotation"),
    ("In what order are property sources applied?", "features/external-config"),
    ("How do I bind settings to a class with @ConfigurationProperties?", "features/external-config"),
    ("How do I activate a profile?", "features/profiles"),
    ("How do I change the log level of a package?", "features/logging"),
    ("How do I run a method on a schedule?", "features/task-execution-and-scheduling"),
    ("How do I use an SSL bundle?", "features/ssl"),
    ("How are errors turned into responses in Spring MVC?", "web/servlet"),
    ("How do I shut down without dropping active requests?", "web/graceful-shutdown"),
    ("What is the default username and password when security is enabled?", "web/spring-security"),
    ("How do I configure a connection pool for a database?", "data/sql"),
    ("How do I connect to Redis?", "data/nosql"),
    ("spring.kafka.bootstrap-servers", "messaging/kafka"),
    ("How do I receive RabbitMQ messages with @RabbitListener?", "messaging/amqp"),
    ("How do I cache the result of a method?", "io/caching"),
    ("How do I call another REST service with RestClient?", "io/rest-client"),
    ("How do I test only the web layer with @WebMvcTest?", "testing/spring-boot-applications"),
    ("How do I start a real database in a container for tests?", "testing/testcontainers"),
    ("How do I expose the health endpoint?", "actuator/endpoints"),
    ("How do I export metrics to Prometheus?", "actuator/metrics"),
    ("How do I add trace IDs to requests across services?", "actuator/tracing"),
    ("management.server.port", "actuator/monitoring"),
    ("How do I build a Docker image with buildpacks?", "packaging/container-images/cloud-native-buildpacks"),
    # Exact names, as copied from code or an error message
    ("server.shutdown", "web/graceful-shutdown"),
    ("spring.datasource.hikari", "data/sql"),
    ("spring.config.import", "features/external-config"),
    ("spring.jpa.hibernate.ddl-auto", "data/sql"),
    ("logging.file.name", "features/logging"),
    ("management.endpoints.web.exposure.include", "actuator/endpoints"),
    ("@MockitoBean", "testing/spring-boot-applications"),
    ("@ServiceConnection", "testing/testcontainers"),
    ("spring.task.scheduling.pool.size", "features/task-execution-and-scheduling"),
    ("@ConditionalOnMissingBean", "features/developing-auto-configuration"),
    ("spring.rabbitmq.listener.simple.retry", "messaging/amqp"),
    ("ProblemDetail", "web/servlet"),
]


def tokenize(text: str) -> List[str]:
    """Lowercase words; dotted names also yield their parts (spring.kafka.x)."""
    tokens: List[str] = []
    for word in re.findall(r"[a-z0-9_]+(?:[.\-][a-z0-9_]+)*", text.lower()):
        tokens.append(word)
        parts = re.split(r"[.\-]", word)
        if len(parts) > 1:
            tokens.extend(parts)
    return [t for t in tokens if t not in STOP_WORDS]


def fuse(rankings: List[List[int]]) -> List[int]:
    """Reciprocal Rank Fusion: items ranked high in several lists come first."""
    scores: Dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(scores, key=lambda item: -scores[item])


def main() -> None:
    index = DocsIndex.load()
    bm25 = BM25Okapi([tokenize(f"{c['title']} {c['text']}") for c in index.chunks])

    def keyword_rank(query: str) -> List[int]:
        scores = bm25.get_scores(tokenize(query))
        return [int(i) for i in np.argsort(-scores)[:CANDIDATES] if scores[i] > 0]

    methods = {
        "Vector (used by the agent)": lambda v, k: v,
        "Keyword only (BM25)": lambda v, k: k,
        "Hybrid (RRF)": lambda v, k: fuse([v, k]),
    }
    ranks = {name: [] for name in methods}
    for question, page in QUESTIONS:
        vector, keyword = index.rank(question, CANDIDATES), keyword_rank(question)
        for name, combine in methods.items():
            urls = [index.chunks[i]["url"] for i in combine(vector, keyword)[:TOP_N]]
            hits = [r for r, url in enumerate(urls, 1) if url.endswith(f"/reference/{page}.html")]
            ranks[name].append(hits[0] if hits else None)

    print(f"{len(QUESTIONS)} questions, {len(index.chunks)} passages\n")
    print(f"| Search | Right page in top {TOP_N} | MRR |\n|---|---|---|")
    for name, found in ranks.items():
        hit = sum(r is not None for r in found)
        mrr = sum(1 / r for r in found if r) / len(found)
        print(f"| {name} | {hit}/{len(found)} ({hit / len(found):.0%}) | {mrr:.2f} |")
    for (question, _), rank in zip(QUESTIONS, ranks["Vector (used by the agent)"]):
        if rank is None:
            print(f"Vector missed: {question}")


if __name__ == "__main__":
    main()
