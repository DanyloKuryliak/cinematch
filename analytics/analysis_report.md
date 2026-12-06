# CineMatch — Exploratory Data Analysis Report

## Goal

We explored movie ratings, popular genres, user activity, and changes over time. We used eight charts to understand the dataset and find patterns that matter for movie recommendations.

## Main Findings

- **Ratings:** 49.8% of ratings are 4 stars or higher. The most common score is 4 stars.
- **Popular movies:** *The Shawshank Redemption (1994)* has the most ratings (102,929) and an average score of 4.40.
- **Genres:** Drama has the most rating activity. Comedy and Drama are the most common genre pair, appearing together in 6,081 movies.
- **Users:** The median user has about 72 ratings. Users with 25–49 ratings give an average score of about 3.78, compared with 3.26 for users with 1,000+ ratings.
- **Time:** 2016 has the most recorded ratings (1,918,739). Activity changes across the years.
- **Movie coverage:** 52,471 of 84,432 rated movies (62.1%) have fewer than 10 ratings. The full movie list contains 87,585 titles, so some titles have no entry in the rating statistics.

## What This Means

Many movies have very few ratings, so their average scores might be misleading. Popular movies aren't always the best choice for every person. Users also rate movies at different rates and with different scoring habits. These patterns support comparing a simple popularity list with more personalized recommendations.

## Limitations

Ratings show feedback, not everything people watched. An unrated movie isn't necessarily disliked. Genre counts overlap because one movie can have several genres. The dataset covers historical activity rather than live trends.

## Conclusion

The EDA shows that movie popularity and user behavior vary a lot. The next step is to compare the recommendation approaches using separate training and test data. All eight charts and the analysis code are available in `eda.ipynb`.
