"""Load the versioned implementation from the numbered study directory."""

from importlib import import_module

panel = import_module("11_CERT_RSI.planner_v5").panel
