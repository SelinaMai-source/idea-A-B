"""Run the next stage under the final v4 queue policy."""

import sys

from . import publish

if __name__ == "__main__":
    publish(sys.argv[1])
