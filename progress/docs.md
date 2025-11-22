1. Tries to escape: first attempt at PPO. Model just stood still and ran from skeleton. Maybe not exploratory enough. Increased the entropy coefficient and the epsilon.
    Also up to this point I had not read the `obs_description` file in the repo. Turns out there is `spatial` and `categorical` data. Time to split these and test. Avg reward is ~.69

2.