"""Installs the attempt-4 firewall's audit hook at the start of every Python process that lists this folder on
PYTHONPATH (leaguetst/rl4/llm/firewall.py); does nothing when LEAGUETST_FIREWALL_ROOTS is unset."""

from leaguetst.rl4.llm.firewall import install_from_env

install_from_env()
