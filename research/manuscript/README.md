# Manuscript

**SpecForge: Numerical Parity and Speculative Decoding on a Memory-Constrained GPU** uses the standard two-column LaTeX article class for a venue-neutral research draft. The manuscript credits Panyam Siva and lists his contact details on the title page.

From the repository root on Windows:

```powershell
New-Item -ItemType Directory -Force results/phase9 | Out-Null
Push-Location research/manuscript
tectonic --keep-logs --outdir ../../results/phase9 main.tex
Pop-Location
pdfinfo results/phase9/main.pdf
```

The GitHub Actions manuscript job publishes the compiled PDF as a workflow artifact. Tectonic may fetch its default LaTeX bundle on first use. The historical figure is read directly from the archived experiment. The [citation ledger](../citation-ledger.md) records primary sources. The [evidence audit](../evidence-audit.md) describes the quantitative traceability and local-only records.

Appendix B includes the controlled Phase 10.2 follow-up. Its evidence is separately archived in the [controlled results](../phase10/controlled-results.md).
