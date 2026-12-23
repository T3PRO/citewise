# citewise

Ask questions about your own documents. Every sentence of the answer is checked against its source
before you see it, and the program says so when the documents do not have the answer.

![The web page with an answer and its source](docs/ui.png)

Most "chat with your documents" tools ask the model to cite its sources and then trust it. A model
can also cite a source that says something else. Here, code compares the two.

## Try it

Works offline with a local model ([Ollama](https://ollama.com)). No API key is needed.

```bash
uv sync --all-extras
ollama pull qwen3.5:4b
uv run citewise index examples/library-handbook
uv run citewise ask "How many items can an adult member borrow at once?"
uv run citewise serve                # web page on http://127.0.0.1:8000
```

The example is a handbook of a fictional town library. It reads Markdown, text and PDF files.
Without a model, `--provider extractive` shows the best matching sentence.

## How it works

```mermaid
flowchart LR
    Q[Question] --> K[Keyword search] & V[Vector search]
    K & V --> F[Merge ranks] --> M[Model: claims with exact quotes]
    M --> C{Check each claim}
    C -- passes --> A[Answer with source and line]
    C -- fails --> X[Removed]
    X -- nothing left --> N["I could not find this"]
```

The model must return claims, each with a source number and an exact quote. A claim is removed when:

- the source was not among the passages it got,
- the quote is not in that source,
- it has a number that the source does not have,
- one of them says "not" and the other does not,
- fewer than 60% of its words are supported by the source.

These checks are plain code. They need no second model, and the reason for each removal is reported.

## Results

Model: `qwen3.5:4b`, a small model on a laptop CPU, about 20 seconds per answer.

| | Held-out questions (20) | Main questions (44) |
|---|---|---|
| Has an answer: correct | 10 of 12 | 28 of 32 |
| Has an answer: "could not find it" | 2 | 3 |
| Has an answer: marked wrong | 0 | 1 |
| Has no answer: refused correctly | 8 of 8 | 12 of 12 |
| Has no answer: invented one | 0 | 0 |

**Read the first column.** I used the main questions while building this, so they are too friendly.
The held-out questions were written before any run on them and were never used for tuning. They are
still my own questions about a small handbook: 20 correct refusals in a row do not mean that it can
never invent something.

The one "wrong" answer is really right. For "Will staff tell my husband which books I borrowed?" it
said "Staff will not tell your husband", and the test expects the word "never". I left the score as
it is. Earlier I did correct four expected words that were too narrow, only in the main questions.

Every answer with its result is in `evals/results/`.

Search alone, on the 32 main questions that have an answer:

| Search | Right section first | Right section in the top 4 |
|---|---|---|
| Keywords (BM25) | 0.875 | 1.000 |
| Vectors (BGE small) | 0.875 | 0.906 |
| Both, merged | **0.906** | **1.000** |

Run it yourself: `uv run citewise eval evals/heldout.jsonl`

## Choices

- **SQLite for everything.** Text, keyword index and vectors are in one file. A few thousand
  documents do not need a vector database.
- **Refusing is a success.** For a handbook, "ask the staff" is better than a confident mistake.
  The price: some correct sentences are removed too. The check blocked "you cannot drop a violin
  into the return slot", because the source says "musical instruments".
- **Documents are not trusted.** They are given to the model as data. Whatever a hidden instruction
  makes it say must still pass the checks.

## Limits

- The checks look at words, numbers and negations. A claim that uses the right words in a wrong
  relation can pass.
- Scanned PDFs without text are not read.
- Search compares the question with every vector. That is fine for thousands of passages, not for
  millions.
- English only: the word and negation rules are English.

## Claude

`--provider claude` uses the Claude API. Sign in first:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

I have not measured it on these questions.

## Development

```bash
uv run pytest
```

63 tests, `mypy --strict`. MIT license.
