# QA visualization assets

Files inlined into the self-contained coverage HTML by `qa/coverage_plot.py`.

- `three.min.js` — three.js r159, the final UMD (global `THREE`) build of the
  library, from <https://unpkg.com/three@0.159.0/build/three.min.js>, MIT
  licensed (`THREE_LICENSE.txt` must stay alongside). The UMD build is used
  because a single inline `<script>` keeps the output HTML fully offline
  without ES-module import gymnastics; it logs a one-line deprecation notice
  to the devtools console, which is expected and harmless. Later three.js
  releases ship only ES modules, so upgrading past r159 means switching the
  embedding strategy, not just swapping the file.
- `coverage_app.js` — the CARIS-authored scene application (glyphs, axes,
  hover, legend, controls). It reads `window.QA_COVERAGE_DATA`, which
  `qa/coverage_plot.py` injects; the two files form one contract and change
  together.
