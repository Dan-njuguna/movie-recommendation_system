from datetime import datetime

import pandas as pd

from movie_recommendation_system.recommend.signals import _latest_wins, implicit_ratings


def _df(rows, columns):
    return pd.DataFrame(rows, columns=columns)


T = datetime(2026, 1, 1)


def test_implicit_mapping_and_reaction_precedence():
    reactions = _df([(1, 10, "like", T), (1, 11, "dislike", T), (1, 12, "like", T)], ["userId", "movieId", "reaction", "ts"])
    events = _df(
        [
            (1, 12, "complete", None, T),  # completed, but the like wins
            (1, 13, "complete", None, T),  # completed -> 4
            (1, 14, "abandon", 0.1, T),  # abandoned early -> 2
            (1, 15, "abandon", 0.5, T),  # abandoned late -> no signal
            (1, 16, "progress", 0.95, T),  # watched to 95% -> completed
        ],
        ["userId", "movieId", "event", "progress", "ts"],
    )
    got = implicit_ratings(reactions, events).set_index("movieId")["rating"].to_dict()
    assert got == {10: 5.0, 11: 1.0, 12: 5.0, 13: 4.0, 14: 2.0, 16: 4.0}


def test_later_sources_override_earlier_ones():
    columns = ["userId", "movieId", "rating", "ts"]
    csv = _df([(1, 10, 2.0, T), (1, 11, 3.0, T)], columns)
    implicit = _df([(1, 10, 5.0, T)], columns)
    explicit = _df([(1, 10, 1.5, T)], columns)
    table = _latest_wins([csv, implicit, explicit]).set_index("movieId")["rating"].to_dict()
    assert table == {10: 1.5, 11: 3.0}
