"""Small two-GPU parallel speculative decoding smoke test.

The complete experiment uses the same entry point without the size limits shown
here. This example writes ``example_results.csv`` for one task from each of the
eight default scenarios.
"""

from specdecode.experiment import main


if __name__ == "__main__":
    main(
        [
            "--draft-device",
            "cuda:0",
            "--target-device",
            "cuda:1",
            "--draft-lengths",
            "1",
            "2",
            "3",
            "4",
            "5",
            "6",
            "7",
            "8",
            "9",
            "10",
            "--cache-modes",
            "kv",
            "no_kv",
            "--max-tasks",
            "8",
            "--max-new-tokens",
            "32",
            "--output",
            "example_results.csv",
        ]
    )
