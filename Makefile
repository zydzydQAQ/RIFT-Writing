LATEX    := pdflatex
BIBTEX   := bibtex
PYTHON   := python3
MAIN     := main
LATEX_FLAGS := -interaction=nonstopmode -halt-on-error

GEN_METRICS := generated/generated_metrics.tex
SCHEMATIC_FIGS := \
	figure/02-background/fig2_llm_dvfs_background.pdf \
	figure/04-design/fig5_rift_architecture.pdf \
	figure/04-design/fig6_supervisor_shield.pdf
DATA_FIGS := \
	figure/01-introduction/fig1_intro_pareto.pdf \
	figure/03-motivation/fig3_clock_coupling_power.pdf \
	figure/03-motivation/fig4_crossover_apc.pdf \
	figure/06-evaluation/fig7_eval_live_main.pdf \
	figure/06-evaluation/fig8_eval_des_ratesweep.pdf \
	figure/06-evaluation/fig9_eval_scaleout.pdf \
	figure/06-evaluation/fig10_eval_ablation_diurnal.pdf

TEX_DEPS := $(MAIN).tex usenix-2020-09.sty $(GEN_METRICS) $(wildcard body/*.tex) ref.bib $(SCHEMATIC_FIGS) $(DATA_FIGS)

.PHONY: all ssot ssot-force-draft pdf check check-final qa overleaf clean distclean

all: $(MAIN).pdf

ssot:
	$(PYTHON) scripts/build_ssot.py
	$(PYTHON) scripts/generate_schematics.py

ssot-force-draft:
	$(PYTHON) scripts/build_ssot.py --force-draft
	$(PYTHON) scripts/generate_schematics.py --force-draft

$(GEN_METRICS) $(DATA_FIGS): scripts/build_ssot.py
	$(PYTHON) scripts/build_ssot.py

$(SCHEMATIC_FIGS): scripts/generate_schematics.py
	$(PYTHON) scripts/generate_schematics.py

pdf: $(MAIN).pdf

$(MAIN).pdf: $(TEX_DEPS)
	$(LATEX) $(LATEX_FLAGS) $(MAIN).tex
	$(BIBTEX) $(MAIN)
	$(LATEX) $(LATEX_FLAGS) $(MAIN).tex
	$(LATEX) $(LATEX_FLAGS) $(MAIN).tex

check: $(MAIN).pdf
	@echo "=== OSDI '27 Quality, Format & Prose Lint Check ==="
	$(PYTHON) scripts/lint_paper.py

check-final: $(MAIN).pdf
	@echo "=== OSDI '27 FINAL Submission Gate (Strict Origin/Visio Sources) ==="
	$(PYTHON) scripts/lint_paper.py --strict-figures

qa: $(MAIN).pdf
	mkdir -p qa_pages
	rm -f qa_pages/page-*.png
	pdftoppm -png -r 150 $(MAIN).pdf qa_pages/page
	ls -la qa_pages/

overleaf: $(TEX_DEPS)
	@echo "=== Building & Clean-Room Verifying Overleaf Source Bundle ==="
	$(PYTHON) scripts/package_overleaf.py

clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out \
	      $(MAIN).toc $(MAIN).fls $(MAIN).fdb_latexmk $(MAIN).synctex.gz \
	      body/*.aux generated/*.aux

distclean: clean
	rm -f $(MAIN).pdf
	rm -rf qa_pages dist
