"""Read a tiny, hand-written trust history without training or downloading data."""

from temporal_fl.analysis.participation import client_histories


def main():
    # Each row is a round, each column a client. Values are trust before normalisation.
    trust = [
        [0, 0, 1, 1],
        [0.5, 0, 1, 0],
        [0, 0, 1, 0],
        [1, 0, 1, 0.5],
        [1, 0, 1, 1],
    ]
    records = [
        {"round": t, "trust": row, "flagged": [value == 0 for value in row]}
        for t, row in enumerate(trust, start=6)
    ]
    fields = ("client", "first_zero_after_warmup", "first_return_round",
              "first_relapse_round", "final_positive_streak")
    print("client  first_zero  return  relapse  final_positive_streak")
    for history in client_histories(records, len(trust[0])):
        values = [history[key] if history[key] is not None else "-" for key in fields]
        print("{:>6}  {:>10}  {:>6}  {:>7}  {:>21}".format(*values))


if __name__ == "__main__":
    main()
