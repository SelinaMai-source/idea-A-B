"""Matched comparison panel and component omissions."""

from suite4.core import config

SETTINGS = config("13")
CONTROLS = tuple(SETTINGS["controls"])
ABLATIONS = tuple(SETTINGS["ablations"])


def methods():
    return (SETTINGS["full"], *CONTROLS, *ABLATIONS)
