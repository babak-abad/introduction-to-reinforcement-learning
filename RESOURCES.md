# Resources

Every third-party library this project depends on, together with its maintainer and explicit licence. Entries are grouped as direct dependencies (the libraries the source code actually calls) followed by their transitive dependencies, and each links to its upstream source so the licence can be verified.

This file is the attribution source of truth for the repository; the article that accompanies this project keeps its reference list consistent with it.

---

## Direct dependencies

1. **[Gymnasium](https://gymnasium.farama.org/)** — maintained by the Farama Foundation. Provides the reinforcement-learning API and the **Frozen Lake** (`FrozenLake-v1`) environment used throughout this project. Licence: **MIT**.
   Source: <https://github.com/Farama-Foundation/Gymnasium>

2. **[NumPy](https://numpy.org/)** — maintained by the NumPy community / OpenSSF. Provides the array container for the Q-table and all numerical operations. Licence: **BSD-3-Clause**.
   Source: <https://github.com/numpy/numpy>

3. **[Matplotlib](https://matplotlib.org/)** — maintained by the Matplotlib development team. Used to draw and save the learning-curve figure. Licence: **Matplotlib license (PSF-compatible / BSD-compatible)**.
   Source: <https://github.com/matplotlib/matplotlib>

4. **[Pygame-CE](https://pyga.me/)** — community-maintained fork of Pygame. Acts as the interactive rendering backend through which Gymnasium displays the Frozen Lake animation window. Licence: **zlib/png (ZLIB)**.
   Source: <https://github.com/pygame-community/pygame-ce>

5. **[Pillow](https://python-pillow.org/)** — maintained by the Pillow contributors. Image-handling support library (a dependency of Matplotlib's image backends). Licence: **HPND (Historical Permission Notice and Disclaimer)**.
   Source: <https://github.com/python-pillow/Pillow>

6. **[python-dotenv](https://saurabh-kumar.com/python-dotenv/)** — maintained by Saurabh Kumar and contributors. Reads key-value pairs from a `.env` file into the environment. Licence: **BSD-3-Clause**.
   Source: <https://github.com/theskumar/python-dotenv>

---

## Transitive dependencies

These packages are pulled in automatically by the direct dependencies above and are listed for completeness.

7. **[cloudpickle](https://github.com/cloudpipe/cloudpickle)** — maintained by the cloudpipe community. Extended pickling support used by Gymnasium. Licence: **BSD-3-Clause**.

8. **[contourpy](https://contourpy.readthedocs.io/)** — maintained by Elliott Sales de Andrade and contributors. Contour-rendering backend for Matplotlib. Licence: **BSD-3-Clause**.

9. **[cycler](https://github.com/matplotlib/cycler)** — maintained by the Matplotlib team. Composable keyword-argument cycling used by Matplotlib. Licence: **BSD-3-Clause**.

10. **[Farama-Notifications](https://github.com/Farama-Foundation/Farama-Notifications)** — maintained by the Farama Foundation. Lightweight deprecation-notice helper bundled with Gymnasium. Licence: **MIT**.

11. **[fonttools](https://fonttools.readthedocs.io/)** — maintained by Just van Rossum and contributors. Font file handling for Matplotlib's text rendering. Licence: **MIT**.

12. **[kiwisolver](https://github.com/nucleic/kiwi)** — maintained by the Nucleic development team. Constraint solver used by Matplotlib's layout engine. Licence: **BSD-3-Clause**.

13. **[packaging](https://packaging.pypa.io/)** — maintained by the Python Packaging Authority (PyPA). Core utilities for version and requirement parsing. Licence: **Apache-2.0 OR BSD-3-Clause** (dual-licensed).

14. **[pyparsing](https://github.com/pyparsing/pyparsing/)** — maintained by Paul McGuire. Parsing library used by Matplotlib's `mathtext` engine. Licence: **MIT**.

15. **[python-dateutil](https://dateutil.readthedocs.io/)** — maintained by the dateutil contributors. Extensions to the standard `datetime` module used by Matplotlib. Licence: **Apache-2.0 OR BSD-3-Clause** (dual-licensed).

16. **[six](https://six.readthedocs.io/)** — maintained by Benjamin Peterson. Python 2/3 compatibility helpers (a legacy dependency of python-dateutil). Licence: **MIT**.

17. **[typing_extensions](https://github.com/python/typing_extensions)** — maintained by the Python core team. Backported typing primitives. Licence: **PSF-2.0 (Python Software Foundation License)**.

18. **[dotenv (0.9.9)](https://pypi.org/project/dotenv/0.9.9/)** — legacy `.env` reader package (distinct from `python-dotenv`). Licence: **MIT**.

---

## Notes

- All licences listed above are **permissive** (MIT, BSD, Apache, zlib, HPND, PSF) and permit commercial use; no non-commercial (e.g. CC BY-NC) assets are used in this project.
- Pinned versions are recorded in [`requirements.txt`](requirements.txt); upgrade a version and you should re-check the corresponding upstream licence above.