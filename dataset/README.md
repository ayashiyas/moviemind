# MovieMind Movie Genre Corpus

A synthetic corpus of 600 English movie descriptions for NLP coursework: TF-IDF, Naive Bayes, Logistic Regression, SVM, multi-label classification, and cosine-similarity recommendation.

**Authenticity statement.** Every record is original fictional text written by Claude (an AI model) for this project. Nothing is copied from real movie synopses or datasets. All titles are invented. No source URLs or citations are provided because none exist.

## Files

| File | Content |
|---|---|
| `movie_corpus.csv` | Main corpus, 600 rows, 8 columns |
| `corpus_annotations.csv` | Primary/secondary genre, annotator, validation status, notes per record |
| `corpus_quality_report.md` | Statistics, validation results, baseline check, limitations |
| `genre_distribution.csv` | Genre, label-cardinality and story-type counts |
| `README.md` | This file |
| `build.py`, `source_records/` | Script and raw source text used to build and check the corpus |

## Columns of `movie_corpus.csv`

| Column | Description |
|---|---|
| `movie_id` | Unique ID, `MOV001` to `MOV600` (assigned after seeded shuffle) |
| `title` | Invented title, unique |
| `description` | Storyline, 45-61 words (mean 53.1) |
| `primary_genre` | One of Action, Comedy, Romance, Horror, Sci-Fi, Mystery |
| `genres` | Pipe-separated labels. The primary genre is always first |
| `source_type` | Always `synthetic` |
| `source_reference` | Always `original` |
| `language` | Always `English` |

Load multi-label data with `df["genres"].str.split("|")`. The files are UTF-8 with standard CSV quoting.

## Balance

Action: 100, Comedy: 100, Romance: 100, Horror: 100, Sci-Fi: 100, Mystery: 100 (primary genre). 77 records (12.8%) have more than one label.

## Annotation guidelines

1. **Primary genre** is the genre that drives the central plot and tone.
2. **Secondary genre** is added only when a separate plot element would be recognised as that genre by a reader. Examples: an alien-invasion subplot gives Sci-Fi; a central love story gives Romance; an unsolved disappearance gives Mystery.
3. Mood alone, a single joke, or a passing romantic mention does not justify a secondary label.
4. The primary genre is always included in `genres`. Labels use the exact names above and are never repeated.
5. Each multi-label record has a written reason in `annotation_notes`. Single-label records have a note on the story type.
6. The story type (for example Heist, Haunted house) is recorded in `annotation_notes` and counted in `genre_distribution.csv`.

## Annotation status

One annotator (the generating model) labelled all records. `validation_status` is `automated_checks_passed_no_human_review`. **No independent human validation has been performed.** Do not report inter-annotator agreement for this corpus.

## Suggested use

- Stratify train/test splits on `primary_genre`.
- For multi-label tasks, use `MultiLabelBinarizer` on the `genres` split.
- Do not assume results transfer to real synopses (see the report). State this in your own evaluation.

## Limitations

Fully synthetic, single annotator, uniform style, small multi-label subset, titles not checked against real films, English only. See `corpus_quality_report.md` sections 15-16.
