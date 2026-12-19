# MovieMind in plain language (for your project review)

## The one-minute story
> "MovieMind reads a movie description and tells you its genres. First it cleans the text, then turns every
> description into numbers using TF-IDF. Three machine-learning models learn from 480 labelled movies, and
> we test them on 120 movies they have never seen. The best one is used in the web app. The app also shows
> which words influenced the answer and recommends similar movies using cosine similarity."

## Step by step
1. **Corpus** – 600 movie descriptions you wrote, each with one or two of six genres.
2. **Preprocessing** – lowercase, remove punctuation, split into words, remove filler words (the, of, and) but *keep* "not/never", reduce words to their base form (running → run).
3. **TF-IDF** – each description becomes a list of numbers: how important each word/phrase is. Common words count little, distinctive words ("alien", "haunted") count a lot.
4. **Train/test split** – 80 % for learning, 20 % for the final exam. TF-IDF learns its vocabulary from the 80 % only, so the exam stays fair (no leakage).
5. **Three models** – Naive Bayes, Logistic Regression, SVM. Each is used *one-vs-rest*: six yes/no questions ("Is it Horror? Is it Comedy? …"), which is how one movie can get several genres.
6. **Threshold** – a genre is predicted if its score is above a cut-off. The cut-off is chosen by cross-validation on the training data.
7. **Evaluation** – precision, recall, F1, exact-match accuracy, confusion matrices – all calculated from real predictions. The model with the best micro-F1 on the test set is selected (currently SVM).
8. **Explanation** – Logistic Regression has a weight per word per genre. Weight × the word's TF-IDF value in your text = how much that word pushed the genre. We show the top ones.
9. **Recommendation** – compare your text with all 600 movies using cosine similarity (the angle between two TF-IDF vectors) and show the 5 closest.
10. **Web app** – Streamlit loads the saved models; nothing is retrained on startup.

## Key terms in one line each
- **NLP** – making computers work with human language.
- **Multi-label** – one movie can have several genres at once.
- **TF-IDF** – word weight = how frequent in this text × how rare across all texts.
- **Unigram / bigram** – one word / two-word phrase.
- **Lemmatisation** – "mysteries" → "mystery".
- **Cosine similarity** – 1 = same word pattern, 0 = nothing in common.
- **Precision** – of the genres we predicted, how many were right. **Recall** – of the true genres, how many we found. **F1** – balance of both.
- **Micro vs macro** – micro pools all decisions; macro averages the six genres equally.
- **Exact-match (subset) accuracy** – the *whole* set of genres must be correct; stricter than F1.
- **Data leakage** – letting test information influence training. We avoid it by fitting TF-IDF and tuning thresholds on training data only.

## Likely questions and good answers
**Why not just use accuracy?** With multi-label data, "accuracy" can mean exact match of the whole genre set, which is very strict. We report it, but also precision/recall/F1 and Hamming loss.

**Why three different models?** Naive Bayes is a fast baseline, Logistic Regression is explainable, SVM is usually strongest on text. We compare them instead of assuming a winner.

**Why is SVM calibrated?** LinearSVC outputs distances, not probabilities. Platt scaling converts them to probability-like scores.

**Are the confidence values real probabilities?** No: they are model estimates. Only the SVM ones are explicitly calibrated, and we say so in the app.

**Why keep "not" and "never"?** Negation changes meaning; standard stop-word lists would delete them.

**Why thresholds like 0.25 for Logistic Regression?** Its scores are lower on this small data, so cross-validation picked a lower cut-off. Thresholds are tuned on training data only.

**Is the best model really best?** SVM has the highest micro-F1 on 120 test movies, but the differences are small (about 1–5 points), so we do not claim a large or statistically proven advantage.

**What are the weaknesses?** The corpus is synthetic with one annotator; only 77 movies are multi-label; test set is small. Results may not transfer to real synopses.

**Where is the explanation from?** Real Logistic Regression coefficients multiplied by the TF-IDF values of the words in the input. If SVM or Naive Bayes is selected, Logistic Regression acts as a documented helper model.

**Can it recommend the movie you typed in?** No – if the text equals a corpus record, that record is excluded.

## Live demo script
1. Open **Movie Analyzer**, click *Try a corpus description*, press **Analyze Movie**.
2. Point out predicted genres, the confidence bars (white line = threshold) and the influential words.
3. Scroll to the 5 similar movies and their similarity scores.
4. Type "hello" to show input validation.
5. Open **Model Performance** (table, charts, best model), **Corpus Explorer** (filters, search) and **About**.

## Added later: TMDB (real movie data)
- The **Discover Movies** page uses the TMDB API to search real movies, list popular ones and filter by genre, with posters, ratings and release dates.
- The NLP core is unchanged. It still learns **only** from your 600-movie corpus. TMDB data is never used for training or evaluation, because TMDB's terms restrict using its content with machine learning.
- After you analyse your own text, MovieMind uses its **predicted genres as a filter** to show real movies in those genres. These are ranked by TMDB popularity, not by text similarity.
- Credentials are read from environment variables / a local `.env` file that is never uploaded to GitHub.
- If asked "why not run your classifier on TMDB descriptions?": "TMDB's API terms restrict using TMDB content in connection with ML applications, so I made it an opt-in switch that is off by default."
