# Manuscript

**SpecForge: Numerical Correctness and Cache-Dominated Speculative Decoding on a Laptop GPU**, by Panyam Siva.

[Final PDF](../publication/specforge-paper.pdf) | [LaTeX](main.tex) | [Appendices](appendix.tex) | [Bibliography](references.bib) | [Submission package](../publication/README.md)

From the repository root, use the existing LaTeX distribution and run:

~~~powershell
New-Item -ItemType Directory -Force results/phase10-publication-v1 | Out-Null
Push-Location research/manuscript
tectonic --keep-logs --outdir ../../results/phase10-publication-v1 main.tex
Pop-Location
~~~

Hosted CI uses latexmk. Figure paths refer to frozen repository evidence and the synthesized figure in the publication directory. References appear after the appendices.
