# Final manuscript

- `VLST_manuscript.md`: source text, with pandoc citation keys (`[@key]`).
- `references.json`: CSL-JSON bibliography. Every entry with a DOI was checked against Crossref or DataCite.
- `vancouver-brackets.csl`: NLM/Vancouver numbered style, with numbers in brackets.
- `reference.docx`: Word template (Times New Roman 12 pt, double spacing).
- `figures/`: built by `code/modeling/tools/build_manuscript_figures.py` from stored outputs. Nothing is refitted.

Rebuild:

```bash
.venv/bin/python code/modeling/tools/build_manuscript_figures.py
cd paper/final && pandoc VLST_manuscript.md --citeproc --reference-doc=reference.docx -o VLST_manuscript.docx
```
