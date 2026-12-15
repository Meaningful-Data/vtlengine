"""Check the installed packages against the requirements declared from vtlengine down.

Used by the Ubuntu workflows (``ubuntu_test_24_04.yml`` and ``ubuntu_test_26_04.yml``), which
install the dependencies with APT (the few that Ubuntu does not package with ``pip install
--no-dependencies``) and vtlengine without its dependencies, or run it from the checkout, so pip
never compares the installed versions with the declared ranges. This
walks the requirements from the ``[project].dependencies`` of ``pyproject.toml`` down, with the
extras each package asks for (``pysdmx[xml]``), and prints the requirements of vtlengine and of
the packages pip installed, each with the installed version.

Any of those that the installed version does not satisfy fails the check. Requirements
declared by APT packages (under ``/usr/lib/python3/dist-packages``) are Ubuntu's: they are
printed only when unmet, and ignored. The requirements of an extra belong to whoever asks for
the extra as well: pysdmx requires ``httpx[http2]``, so the ``h2`` of that extra is enforced
even when httpx comes from APT. Whether an APT version has known vulnerabilities is not
checked either: Ubuntu backports the fixes to the versions it publishes.

Raises SystemExit (exit code 1) after listing every requirement not met; returns normally when
all of them are.
"""

from __future__ import annotations

import tomllib
from collections import deque
from importlib.metadata import Distribution, PackageNotFoundError, distribution
from pathlib import Path

from packaging.requirements import Requirement

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"
APT_SITE_PACKAGES = Path("/usr/lib/python3/dist-packages")


def installed_by_apt(dist: Distribution) -> bool:
    """Whether a distribution lives where APT installs Python packages."""
    return Path(str(dist.locate_file(""))).resolve() == APT_SITE_PACKAGES


def applicable(requirements: list[str], extras: frozenset[str]) -> list[Requirement]:
    """The requirements that apply on this interpreter with these extras."""
    parsed = [Requirement(line) for line in requirements]
    return [
        requirement
        for requirement in parsed
        if requirement.marker is None
        or any(requirement.marker.evaluate({"extra": e}) for e in ("", *sorted(extras)))
    ]


def describe(requirement: Requirement) -> str:
    """The requirement without its marker, e.g. ``pysdmx[xml]<2.0,>=1.24.0``."""
    extras = f"[{','.join(sorted(requirement.extras))}]" if requirement.extras else ""
    return f"{requirement.name}{extras}{requirement.specifier}"


def main() -> None:
    """Walk the requirements from vtlengine down and fail on the unmet ones it enforces."""
    project = tomllib.loads(PYPROJECT.read_text())["project"]
    # Who declares the requirements, the requirements and whether they are enforced.
    pending: deque[tuple[str, list[Requirement], bool]] = deque(
        [(project["name"], applicable(project["dependencies"], frozenset()), True)]
    )
    # A requirement is checked once for each way of taking it, enforced or not.
    reported: set[tuple[str, str, bool]] = set()
    unmet = 0
    while pending:
        parent, requirements, enforced = pending.popleft()
        for requirement in requirements:
            if (parent, str(requirement), enforced) in reported:
                continue
            reported.add((parent, str(requirement), enforced))
            try:
                dist = distribution(requirement.name)
            except PackageNotFoundError:
                status, installed = "MISSING", "not installed"
            else:
                installed = dist.version
                satisfied = requirement.specifier.contains(installed, prereleases=True)
                status = "OK" if satisfied else "CONFLICT"
                name = f"{dist.metadata['Name']} {installed}"
                own = not installed_by_apt(dist)
                base = applicable(dist.requires or [], frozenset())
                with_extras = applicable(dist.requires or [], frozenset(requirement.extras))
                pending.append((name, base, own))
                pending.append((name, [r for r in with_extras if r not in base], own or enforced))
            if status == "OK" and not enforced:
                continue
            note = "" if enforced or status == "OK" else "  (declared by an APT package: ignored)"
            if status != "OK" and enforced:
                unmet += 1
            print(f"{status:<8} {parent} requires {describe(requirement)}: {installed}{note}")
    if unmet:
        raise SystemExit(f"{unmet} requirement(s) not satisfied by the installed packages")
    print("All the requirements checked are satisfied by the installed packages")


if __name__ == "__main__":
    main()
