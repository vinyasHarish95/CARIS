# QA report fonts

Google Sans Flex, used and embedded by `qa/reports.py` for exported case PDFs.
The family is licensed under the SIL Open Font License 1.1 (see `OFL.txt`,
which must stay alongside the font files); no Reserved Font Name is declared,
so the instanced faces below may keep the family name.

## Files and provenance

All four faces derive from the official Google Fonts distribution of
Google Sans Flex v21 (<https://fonts.google.com/specimen/Google+Sans+Flex>):

- `GoogleSansFlex-Regular.ttf`, `GoogleSansFlex-Bold.ttf` — the shipped
  `static/GoogleSansFlex_9pt-{Regular,Bold}.ttf` instances, unmodified. The
  9pt optical size is the closest shipped instance to the PDFs' body text
  size.
- `GoogleSansFlex-Italic.ttf`, `GoogleSansFlex-BoldItalic.ttf` — the family
  ships no static italics (slant exists only as the variable font's `slnt`
  axis), so these are instanced from the shipped variable font with
  fontTools at the same design coordinates as the shipped statics plus full
  slant:

  ```text
  fontTools.varLib.instancer.instantiateVariableFont(
      vf,
      {"opsz": 9, "wdth": 100, "wght": 400 or 700,
       "GRAD": 0, "ROND": 0, "slnt": -10},
      updateFontNames=True,
  )
  ```

To update the family, download the current release from Google Fonts,
replace the two shipped statics, re-instance the two italics with the
command above, and replace `OFL.txt` with the shipped license file.

ReportLab cannot drive variable-font axes, which is why static instances are
committed rather than the variable TTF.
