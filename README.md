Iris Flower Classification 🌸
One of my earlier ML projects — and honestly one of the ones I enjoyed building the most. The Iris dataset is a classic, but there's still a lot to learn from it if you actually dig into the data before jumping straight to modeling.

What this project does
It classifies iris flowers into three species — Setosa, Versicolor, and Virginica — based on four measurements: sepal length, sepal width, petal length, and petal width. Sounds simple, but getting the EDA right before touching a single model made a real difference in understanding why the classifier works as well as it does.
The final model uses a Random Forest classifier and hits near-perfect accuracy on the test set.

Why I built it this way
I wanted to spend more time on the understanding side before rushing to results. So before any modeling, I went deep on exploratory data analysis — pair plots, box plots, correlation matrices — just to get a feel for which features actually separate the species and which ones overlap.
Turns out petal length and petal width do most of the heavy lifting. Setosa is completely separable, while Versicolor and Virginica have some overlap in the feature space. That context made the model results make a lot more sense.

Tech used

Python
Scikit-learn — Random Forest, train-test split, classification report
Pandas — data loading and manipulation
Matplotlib & Seaborn — visualizations (pair plots, box plots, confusion matrix heatmap)


Project structure
Iris-ML/
│
├── iris_classification.ipynb   # Main notebook — EDA + modeling
├── README.md
└── requirements.txt

How to run it
bashgit clone https://github.com/surajsinghb036-glitch/Iris-ML.git
cd Iris-ML
pip install -r requirements.txt
jupyter notebook iris_classification.ipynb
The dataset is loaded directly from scikit-learn, so no separate download needed.

Results
The Random Forest classifier achieves ~97–100% accuracy depending on the random state. More importantly, the confusion matrix shows that the only misclassifications (when they happen) are between Versicolor and Virginica — which makes complete sense given what the EDA showed about their feature overlap.

What I learned

How much EDA actually matters before modeling — I used to skip it, now I don't
Why ensemble methods like Random Forest generalize better than a single decision tree
How to read and interpret a confusion matrix properly
Visualizing high-dimensional data with pair plots to spot class separability

