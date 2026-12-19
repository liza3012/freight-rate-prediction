import numpy as np


def add_route_history(train, test):
    train = train.copy()
    test = test.copy()

    train["historical_route_rpm"] = np.nan

    for month in sorted(train["date"].dt.month.unique()):
        past = train[train["date"].dt.month < month]
        current = train["date"].dt.month == month

        if past.empty:
            continue

        history = (
            past["posted_rate"] / past["distance"]
        ).groupby([past["pickup"], past["delivery"]]).median()

        train.loc[current, "historical_route_rpm"] = [
            history.get((pickup, delivery), np.nan)
            for pickup, delivery in zip(
                train.loc[current, "pickup"],
                train.loc[current, "delivery"]
            )
        ]

    history = (
        train["posted_rate"] / train["distance"]
    ).groupby([train["pickup"], train["delivery"]]).median()

    test["historical_route_rpm"] = [
        history.get((pickup, delivery), np.nan)
        for pickup, delivery in zip(test["pickup"], test["delivery"])
    ]

    return train, test