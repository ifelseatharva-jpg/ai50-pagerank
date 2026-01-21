import os
import random
import re
import sys

DAMPING = 0.85
SAMPLES = 10000


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python pagerank.py corpus")
    corpus = crawl(sys.argv[1])
    ranks = sample_pagerank(corpus, DAMPING, SAMPLES)
    print(f"PageRank Results from Sampling (n = {SAMPLES})")
    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")
    ranks = iterate_pagerank(corpus, DAMPING)
    print(f"PageRank Results from Iteration")
    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")


def crawl(directory):
    """
    Parse a directory of HTML pages and check for links to other pages.
    Return a dictionary where each key is a page, and values are
    a set of all other pages in the corpus that are linked to by the page.
    """
    pages = dict()

    for filename in os.listdir(directory):
        if not filename.endswith(".html"):
            continue
        with open(os.path.join(directory, filename)) as f:
            contents = f.read()
            links = re.findall(r"<a\s+(?:[^>]*?)href=\"([^\"]*)\"", contents)
            pages[filename] = set(links) - {filename}

    # Only include links to other pages in the corpus
    for filename in pages:
        pages[filename] = set(link for link in pages[filename] if link in pages)

    return pages


def transition_model(corpus, page, damping_factor):
    """
    Return a probability distribution over which page to visit next,
    given a current page.
    """
    N = len(corpus)
    probabilities = dict()
    links = corpus[page]

    if not links:
        # If page has no outgoing links, treat it as linking to all pages
        for p in corpus:
            probabilities[p] = 1 / N
    else:
        for p in corpus:
            probabilities[p] = (1 - damping_factor) / N
        for link in links:
            probabilities[link] += damping_factor / len(links)
    return probabilities


def sample_pagerank(corpus, damping_factor, n):
    """
    Return PageRank values for each page by sampling `n` pages
    according to transition model, starting with a page at random.
    """
    pages = list(corpus.keys())
    counts = {page: 0 for page in pages}
    page = random.choice(pages)

    for _ in range(n):
        counts[page] += 1
        probabilities = transition_model(corpus, page, damping_factor)
        page = random.choices(
            population=list(probabilities.keys()),
            weights=list(probabilities.values()),
            k=1
        )[0]

    # Convert counts to probabilities
    return {page: count / n for page, count in counts.items()}


def iterate_pagerank(corpus, damping_factor):
    """
    Return PageRank values for each page by iteratively updating
    PageRank values until convergence (change < 0.001).
    """
    N = len(corpus)
    ranks = {page: 1 / N for page in corpus}
    convergence = False

    while not convergence:
        new_ranks = dict()
        convergence = True

        for page in corpus:
            total = 0
            for possible_page in corpus:
                links = corpus[possible_page]
                if not links:
                    total += ranks[possible_page] / N
                elif page in links:
                    total += ranks[possible_page] / len(links)
            new_ranks[page] = (1 - damping_factor) / N + damping_factor * total
            if abs(new_ranks[page] - ranks[page]) > 0.001:
                convergence = False

        ranks = new_ranks

    return ranks


if __name__ == "__main__":
    main()
