# Maths for machine learning

[Open the Jupyter notebook](ML_Math_Labs.ipynb) · [Read the 114-page PDF](book/Mathematics_for_Machine_Learning.pdf) · [Explore the datasets](data/README.md)

I put these notes together while revisiting the maths behind machine learning. My favourite way to check if a formula makes sense is to change one number in the code and try to predict the output before I run it.

Here's one you can try in a couple of minutes.

## How did a detector with 100% precision miss eight drops?

The [search data](data/search_windows.csv) has 240 queries. I simulated a drop in the click probability for 35 of them. The detector compares the number of clicks each query received with what its past click rate would suggest.

With a cutoff of 3, it flagged 27 queries. **Every flag was correct**, so precision was 27/27. But it only found **27 of the 35 drops**, so recall was 77.1%.

| Cutoff | Queries to review | Drops caught | Drops missed | False alarms |
| ---: | ---: | ---: | ---: | ---: |
| 3.5 | 24 | 24 | 11 | 0 |
| **3.0** | **27** | **27** | **8** | **0** |
| 2.5 | 29 | 29 | 6 | 0 |
| 2.0 | 32 | 29 | 6 | 3 |

Lowering the cutoff to 2.5 caught two more drops. Lowering it again to 2 added three reviews and caught nothing extra. That's a result for this particular simulation. I'd use a separate validation set to choose a cutoff for new queries.

[Walk through one of the misses by hand](notes/search-clicks.md) or run [threshold_check.py](threshold_check.py) to print the table and all eight missed queries.

![Distribution of ordinary queries and simulated drops around the initial cutoff of three](results/project_2.png)

## Pick a starting point

The [notebook](ML_Math_Labs.ipynb) has 15 short labs and three projects. Run the setup cell once. You can then jump to any numbered lab. For the projects, also run the two cells under **Project data**. Each lab includes a question to work out on paper, a calculation in Python and a variation to try.

| If you're wondering… | Labs | PDF pages |
| --- | --- | --- |
| Where does the intercept come from? | 01–02 · Functions and design matrices | 4–17 |
| Why can two search results swap rank after normalization? | 03–04 · Vectors and matrix products | 18–31 |
| How do I fit a line when the points don't line up? | 05 · Linear systems and least squares | 32–38 |
| What does a flag actually tell me? | 06–07 · Probability and Bayes' theorem | 39–52 |
| Why do two libraries give me different variances? | 08–10 · Statistics, distributions and correlation | 53–73 |
| Which way should a weight move? | 11–13 · Calculus, gradients and optimization | 74–94 |
| How much information do I lose by dropping a dimension? | 14 · Eigenvectors and PCA | 95–101 |
| How should I score a probability forecast? | 15 · Softmax, log loss and evaluation | 102–108 |

The worked projects start on page 109. The last three pages are a formula reference. The book includes 60 practice problems and 15 interview questions with worked answers.

## Three projects

Each project uses a small [synthetic dataset](data/README.md). The data generator and the evaluation code are included so you can see where every number comes from.

| Project | What to look for | Result on the included data |
| --- | --- | --- |
| [Request latency](notes/projects.md#request-latency) | Can request size beat a constant prediction? | Mean absolute error fell from 20.160 ms to 2.391 ms on 40 held-out requests. |
| [Search click drops](notes/search-clicks.md) | How many genuine drops stay outside the review queue? | 8 missed at the original cutoff. |
| [Session compression](notes/projects.md#session-compression) | What disappears when four features become two? | PCA retained 99.64% of training variance. Test reconstruction RMSE was 0.0595 in standardized units. |

## Run it locally

If you already use Jupyter or VS Code, you can download just the notebook. It includes a copy of the data and uses the CSV files first when they're available.

For the full project, use **Code → Download ZIP** and extract it, or clone the repository.

```bash
git clone https://github.com/VenkatReddyKatterapalli/math-for-machine-learning.git
cd math-for-machine-learning
```

In your Python environment, run the following from the project folder. On Windows, Anaconda Prompt works too.

```bash
python -m pip install -r requirements.txt
python -m pip install jupyterlab ipykernel
python -m jupyterlab
```

Select the same Python environment as your notebook kernel. If you change an input, try it in a new cell first. The assertions check the original examples.

### Run from the terminal

```bash
python threshold_check.py
python run_labs.py
python -m unittest discover -s tests -v
```

The first command reproduces the cutoff comparison. The second runs the labs and saves three plots in [results](results). The tests check the CSVs, calculations, plots and cutoff counts. The examples were tested with Python 3.12, NumPy, pandas and Matplotlib.

## Credits

The order of topics was inspired by Vishnu Vardhan's *Mathematics for Machine Learning* study sheets. The notebook and worked examples use synthetic data generated for this project. If you spot a mistake, please include the lab number and the result you expected when opening an issue.
