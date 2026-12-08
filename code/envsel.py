"""Select the environment by the AMII_ENV variable: 'mnist' (default, confirmatory
benchmark) or 'balls' (second environment). Both expose make_streams and TrainClips."""
import os
ENV = os.environ.get("AMII_ENV", "mnist")
if ENV == "balls":
    from data_balls import make_streams, TrainClips
else:
    from data import make_streams, TrainClips
