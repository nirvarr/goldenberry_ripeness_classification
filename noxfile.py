"""Automation sessions for the goldenberry project."""
from __future__ import annotations

import pathlib

import nox

ROOT = pathlib.Path(__file__).parent


@nox.session(reuse_venv=True)
def lint(session: nox.Session) -> None:
    """Run Ruff lint checks."""
    session.install("ruff")
    session.run("ruff", "check", "src", "tests", "scripts")


@nox.session(reuse_venv=True)
def typecheck(session: nox.Session) -> None:
    """Type-check the project using mypy."""
    session.install("mypy", "types-requests", "types-Pillow")
    session.run("mypy", "src")


@nox.session(reuse_venv=True)
def tests(session: nox.Session) -> None:
    """Execute the unit test suite."""
    session.install("pytest", "pytest-cov")
    session.install(".")
    session.run("pytest")


@nox.session(reuse_venv=True)
def format(session: nox.Session) -> None:
    """Run Ruff formatter."""
    session.install("ruff")
    session.run("ruff", "format", "src", "tests", "scripts")
