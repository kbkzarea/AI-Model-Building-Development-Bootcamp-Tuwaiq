<p align="center">
  <img src="images/04_recommend_by_year.png" alt="Share of reviews recommending the airline falls from 68% in 2012 to about 25% in 2023" width="100%">
</p>

<h1 align="center">What Makes Passengers Recommend an Airline?</h1>

<p align="center">
  <b>23,171 passenger reviews, 497 airlines, and one question from management: where should the money go first?</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Reviews-23%2C171-1565C0">
  <img src="https://img.shields.io/badge/Airlines-497-1565C0">
  <img src="https://img.shields.io/badge/Python-pandas%20%7C%20seaborn-3776AB">
  <img src="https://img.shields.io/badge/Type-Exploratory%20Data%20Analysis-555555">
</p>

<p align="center">Kureym Alzarea · AI Model Building &amp; Development Bootcamp, Tuwaiq Academy</p>

<p align="center">
  <a href="Airline_Reviews_EDA_Kureym_Alzarea.ipynb"><b>Notebook</b></a> ·
  <a href="presentation/Airline_Reviews_Presentation.pdf"><b>Presentation (22 slides)</b></a>
</p>

---

## The answer in 30 seconds

| Finding | Number |
|---|---|
| Reviewers who do **not** recommend the airline | **66%** |
| Strongest link to recommending | **Value for money** (correlation 0.85), then ground service (0.80) |
| Weakest link | Inflight entertainment (0.61) and Wi-Fi (0.66) |
| Recommend rate over time | **68%** in 2012, about **25%** in 2022 and 2023 |
| Service that fell the most since 2015 | Value for money, **-0.97 stars** |
| Reviews that mention a cancellation or refund | **1 in 5**, and only 7% of them recommend |

**So the first money should go to ground service and fast refunds, not to screens and Wi-Fi.**

---

## The detective part: a score of 1 was hiding the 10s

The dataset had **no score of 10 at all**, and 1 was the most common score. Something was wrong, so I checked how many passengers recommend the airline at each score:

| Score | Recommend |
|---|---|
| 1 | **20%** |
| 2 | 1% |
| 3 | 4% |
| 9 | 99% |

A real 1 out of 10 should not get 20%. The scraper had saved only the **first character** of the score, so **"10" became "1"**.

We cannot know which 1s are real, so I set them to missing, kept the rows, and used `Recommended` as the main outcome. It is complete for every review.

## Other cleaning decisions

| Problem | Decision | Why |
|---|---|---|
| 120 duplicates, hidden by a row counter column | Removed | Same full review text, collected twice |
| Ratings of 0 on a 1 to 5 scale | Set to missing | 0 means "not rated", not "terrible" |
| 7 flights dated after their own review | Cleared the flight date only | The rest of the review is fine |
| Wi-Fi and ground service missing before 2015 | Kept missing | They were not on the review form yet |
| 1,298 very long reviews | Kept | They are real complaints, not errors |

<img src="images/01_missing_by_year.png" alt="Heatmap: Wi-Fi and Ground Service were not rated before 2015" width="100%">

---

## What the data showed

### Value and the airport matter more than screens

<img src="images/02_correlation.png" alt="Correlation between service ratings and recommending" width="75%">

### Every service fell, and value for money fell the most

<img src="images/05_services_by_year.png" alt="Average rating of each service by year" width="100%">

The same drop appears in airlines with a full review history, so it is not only caused by how the data was collected.

### Cancellations and refunds: the airline's reaction is the problem

<img src="images/08_cancel_refund.png" alt="Share of reviews that mention a cancellation or refund, by year" width="100%">

The share jumped to 39% in 2020. In 2023 it was still 24%, higher than any year before COVID.

### Words tell the story

<img src="images/07_keywords.png" alt="Recommend rate of reviews that mention refund, rude, cancel, delay and friendly" width="85%">

### Saudia and the Gulf

<img src="images/06_gulf_airlines.png" alt="Recommend rate of Gulf airlines" width="85%">

Qatar Airways leads with 64%. Saudia has 26%, ahead of Etihad and flydubai. The biggest gaps with Qatar are value for money and ground service.

---

## Recommendations

1. **Fix ground service:** check-in, boarding and baggage. Add staff before the June and July peak.
2. **Automatic rebooking and fast refunds** when a flight is cancelled.
3. **Show what each ticket includes,** so passengers see the value.
4. **Invest in Economy:** 83% of reviews, and 67% of them do not recommend.
5. **Fix Premium Economy:** it is rated almost like Economy.
6. **Train staff attitude:** reviews with "rude" recommend 6% of the time, and with "friendly" 69%.

## Limits

- The data has at most 100 reviews per airline, so we cannot rank airlines by number of reviews.
- Unhappy passengers write more reviews, so this is not the average passenger.
- Correlation is not proof of cause.
- Review periods are different: Qatar's reviews are all from 2023, Saudia's go back to 2021.

## Run it

Download `Airline_review.csv` from [Kaggle: Airline Reviews](https://www.kaggle.com/datasets/juhibhojani/airline-reviews), put it next to the notebook and run all cells. The notebook already has all the outputs.
